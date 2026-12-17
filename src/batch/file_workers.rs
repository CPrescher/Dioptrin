//! Persistent worker-owned TIFF buffers and Rayon contexts.
#![cfg_attr(not(feature = "python"), allow(dead_code))]
use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// Unordered results of a pooled batch helper, behind the Python
/// `BatchIterator`, which reorders them and stops the stream.
pub(crate) struct StreamingBatch<T> {
    receiver: Receiver<QueueResult<T>>,
}

impl<T> StreamingBatch<T> {
    pub(crate) fn into_receiver(self) -> Receiver<QueueResult<T>> {
        self.receiver
    }

    #[cfg(test)]
    pub(crate) fn into_iter(self) -> impl Iterator<Item = QueueResult<T>> {
        self.receiver.into_iter()
    }
}

/// How often a worker waiting for queue input checks whether its stream was
/// cancelled. Bounds how long a closed stream keeps its workers.
pub(super) const CANCEL_POLL: Duration = Duration::from_millis(50);

/// Shared state of one queue-fed stream: its consumer (the Python
/// `BatchIterator`), its workers (a pool of its own) and the producer thread
/// that pulls items from the caller's iterator or list of arrays.
///
/// - `cancel` stops the stream: idle workers leave their queue wait within
///   [`CANCEL_POLL`], busy ones after their current item, and the producer
///   before pulling another item.
/// - `deliver`/`wait_for_credit` give the producer back-pressure: it may only
///   pull item `i` once fewer than `window` items are pulled but not yet
///   delivered to the caller, which bounds the work queue, the result channel
///   and the consumer's reorder buffer together.
/// - `wait_workers_idle` waits until every worker of the stream has released
///   its share of the integrator.
pub(crate) struct StreamControl {
    cancelled: AtomicBool,
    input_exhausted: AtomicBool,
    state: Mutex<ControlState>,
    changed: Condvar,
}

#[derive(Default)]
struct ControlState {
    active_workers: usize,
    delivered: usize,
}

/// Held by one worker job of a stream; dropping it marks the job finished.
pub(crate) struct WorkerGuard(Arc<StreamControl>);

impl Drop for WorkerGuard {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.active_workers -= 1;
        drop(state);
        self.0.changed.notify_all();
    }
}

impl StreamControl {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            cancelled: AtomicBool::new(false),
            input_exhausted: AtomicBool::new(false),
            state: Mutex::new(ControlState::default()),
            changed: Condvar::new(),
        })
    }

    fn state(&self) -> MutexGuard<'_, ControlState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        // Take the lock so a waiter cannot miss the flag between its check
        // and its wait.
        drop(self.state());
        self.changed.notify_all();
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// The producer reached the end of its input (as opposed to stopping on
    /// an error, a panic or cancellation).
    pub(crate) fn mark_input_exhausted(&self) {
        self.input_exhausted.store(true, Ordering::SeqCst);
    }

    pub(crate) fn input_exhausted(&self) -> bool {
        self.input_exhausted.load(Ordering::SeqCst)
    }

    /// The consumer has handed out the first `count` results.
    pub(crate) fn deliver(&self, count: usize) {
        let mut state = self.state();
        if count > state.delivered {
            state.delivered = count;
            drop(state);
            self.changed.notify_all();
        }
    }

    /// Block until item `index` may be pulled, i.e. fewer than `window` items
    /// are in flight. Returns false once the stream is cancelled.
    pub(crate) fn wait_for_credit(&self, index: usize, window: usize) -> bool {
        let mut state = self.state();
        loop {
            if self.is_cancelled() {
                return false;
            }
            if index < state.delivered.saturating_add(window.max(1)) {
                return true;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Register a worker job; it counts as active until the guard is dropped.
    pub(super) fn worker_started(self: &Arc<Self>) -> WorkerGuard {
        self.state().active_workers += 1;
        WorkerGuard(Arc::clone(self))
    }

    /// Every registered worker job has finished, so the workers are free for
    /// another stream.
    pub(crate) fn workers_idle(&self) -> bool {
        self.state().active_workers == 0
    }

    /// Block until every registered worker job has finished.
    pub(crate) fn wait_workers_idle(&self) {
        let mut state = self.state();
        while state.active_workers > 0 {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

/// Next item from a queue shared by several workers, or None once the queue
/// is closed or the stream cancelled. Waits in slices of [`CANCEL_POLL`] so a
/// cancelled stream frees its workers even while the producer is stuck (for
/// example in a Python generator that waits for a detector frame).
fn next_item(work_rx: &Mutex<Receiver<WorkItem>>, control: &StreamControl) -> Option<WorkItem> {
    let rx = work_rx.lock().expect("work queue lock poisoned");
    loop {
        // Checked after taking the lock too: workers queued on the lock
        // leave at once instead of each waiting out a poll interval.
        if control.is_cancelled() {
            return None;
        }
        match rx.recv_timeout(CANCEL_POLL) {
            Ok(item) => return Some(item),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

struct Job {
    run: Box<dyn FnOnce(&mut TiffFrame) + Send>,
    keep_alive: Arc<FileWorkers>,
}

struct PoolChannels {
    senders: Vec<Sender<Job>>,
    handles: Vec<thread::JoinHandle<()>>,
}

pub(crate) struct FileWorkers {
    inner: Mutex<PoolChannels>,
    num_workers: usize,
    pub(crate) num_threads: usize,
}

impl FileWorkers {
    pub(crate) fn new(workers: usize, threads: usize) -> Result<Arc<Self>, String> {
        let mut senders = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| e.to_string())?;
            let (tx, rx) = mpsc::channel::<Job>();
            // Building the Rayon context before spawning also makes failures
            // observable by the caller rather than silently losing file results.
            let handle = thread::Builder::new()
                .name("dioptrin-file-worker".to_owned())
                .spawn(move || {
                    let mut frame = TiffFrame::default();
                    while let Ok(job) = rx.recv() {
                        pool.install(|| (job.run)(&mut frame));
                        // Release on the owning OS worker, after Rayon returns.
                        // Releasing inside Rayon could join the OS thread that is
                        // waiting for that very Rayon closure to finish.
                        drop(job.keep_alive);
                    }
                })
                .map_err(|e| format!("failed to start a file worker: {e}"))?;
            senders.push(tx);
            handles.push(handle);
        }
        let num_workers = senders.len();
        Ok(Arc::new(Self {
            inner: Mutex::new(PoolChannels { senders, handles }),
            num_workers,
            num_threads: threads,
        }))
    }

    pub(crate) fn workers(&self) -> usize {
        self.num_workers
    }

    pub(super) fn submit(
        self: &Arc<Self>,
        worker: usize,
        job: impl FnOnce(&mut TiffFrame) + Send + 'static,
    ) {
        // A streaming receiver can outlive its Python Integrator. Keep this
        // pool alive until its admitted work finishes, without retaining images
        // or the integrator after the job completes.
        let keep_alive = Arc::clone(self);
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.senders[worker]
            .send(Job {
                run: Box::new(job),
                keep_alive,
            })
            .expect("file worker stopped unexpectedly");
    }

    /// Close worker channels and join all worker OS threads before returning.
    pub(super) fn shutdown(&self) {
        let (senders, handles) = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (
                std::mem::take(&mut guard.senders),
                std::mem::take(&mut guard.handles),
            )
        };
        drop(senders);
        let current = thread::current().id();
        for handle in handles {
            // The final reference may belong to a completed streaming job.
            if handle.thread().id() != current {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for FileWorkers {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(super) fn run_tiff<T: IntegrationTask>(
    task: &T,
    integrator: &Integrator,
    frame: &mut TiffFrame,
    path: &str,
) -> Result<T::Output, String> {
    frame.reload(path).map_err(|e| e.to_string())?;
    integrator.check_frame_shape(frame.dim1, frame.dim2)?;
    Ok(task.execute_tiff(integrator, frame))
}

fn execute<T: IntegrationTask>(
    task: &T,
    integrator: &Integrator,
    frame: &mut TiffFrame,
    path: &str,
) -> Result<T::Output, String> {
    catch_unwind(AssertUnwindSafe(|| run_tiff(task, integrator, frame, path)))
        .unwrap_or_else(|_| Err("integration worker panicked".to_owned()))
}

pub(crate) fn process_files_with_pool<T>(
    filenames: &[String],
    integrator: Arc<Integrator>,
    task: T,
    pool: Arc<FileWorkers>,
) -> Vec<(String, Result<T::Output, String>)>
where
    T: IntegrationTask + Clone + 'static,
{
    let total = filenames.len();
    let stream = process_files_streaming_with_pool(filenames, integrator, task, pool);
    let mut ordered: Vec<_> = (0..total).map(|_| None).collect();
    for (idx, path, res) in stream.into_receiver() {
        ordered[idx] = Some((path, res));
    }
    ordered
        .into_iter()
        .map(|slot| slot.expect("a file worker lost an output"))
        .collect()
}

pub(crate) fn process_files_streaming_with_pool<T>(
    filenames: &[String],
    integrator: Arc<Integrator>,
    task: T,
    pool: Arc<FileWorkers>,
) -> StreamingBatch<T::Output>
where
    T: IntegrationTask + Clone + 'static,
{
    let (tx, rx) = mpsc::channel();
    let active_workers = pool.workers().min(filenames.len());
    if let Some(base) = filenames.len().checked_div(active_workers) {
        let rem = filenames.len() % active_workers;
        let mut start = 0;
        for worker in 0..active_workers {
            let len = base + usize::from(worker < rem);
            let paths = filenames[start..start + len].to_vec();
            let chunk_start = start;
            start += len;
            let integrator = Arc::clone(&integrator);
            let task = task.clone();
            let tx = tx.clone();
            pool.submit(worker, move |frame| {
                for (offset, path) in paths.into_iter().enumerate() {
                    let result = execute(&task, &integrator, frame, &path);
                    if tx.send((chunk_start + offset, path, result)).is_err() {
                        break;
                    }
                }
                // Release the integrator before this job's sender: once the last
                // sender is gone the consumer may change the integrator.
                drop(integrator);
                drop(task);
                drop(tx);
            });
        }
    }
    drop(tx);
    StreamingBatch { receiver: rx }
}

/// Integrate queued items on every worker of `pool`, streaming results.
///
/// The result channel is unbounded, so a worker never blocks on a consumer
/// that stopped reading. Memory is bounded upstream instead, by whatever feeds
/// `work_rx` (the Python stream producer waits for credit from `control`).
/// Cancelling `control` makes every worker return within [`CANCEL_POLL`] (or
/// after the item it is integrating), releasing its share of `integrator`.
pub(crate) fn process_queue_with_pool<T>(
    work_rx: Receiver<WorkItem>,
    integrator: Arc<Integrator>,
    task: T,
    pool: Arc<FileWorkers>,
    control: Arc<StreamControl>,
) -> StreamingBatch<T::Output>
where
    T: IntegrationTask + Clone + 'static,
{
    let (tx, rx) = mpsc::channel();
    submit_queue_jobs(work_rx, &integrator, &task, &pool, &control, &tx);
    drop(tx);
    StreamingBatch { receiver: rx }
}

/// Result of one queued item: its index, name and outcome.
pub(super) type QueueResult<O> = (usize, String, Result<O, String>);

/// Submit one job per worker of `pool` that integrates items from `work_rx`
/// and sends each result to `tx`, until the queue is closed or `control` is
/// cancelled. A panic while integrating an item becomes that item's error.
/// Each job holds a clone of `tx`, released after the job has released the
/// integrator and reported itself finished to `control`.
pub(super) fn submit_queue_jobs<T>(
    work_rx: Receiver<WorkItem>,
    integrator: &Arc<Integrator>,
    task: &T,
    pool: &Arc<FileWorkers>,
    control: &Arc<StreamControl>,
    tx: &Sender<QueueResult<T::Output>>,
) where
    T: IntegrationTask + Clone + 'static,
{
    let work_rx = Arc::new(Mutex::new(work_rx));
    for worker in 0..pool.workers() {
        let work_rx = Arc::clone(&work_rx);
        let tx = tx.clone();
        let integrator = Arc::clone(integrator);
        let task = task.clone();
        let control = Arc::clone(control);
        // Registered before submission, so a consumer that closes the stream
        // at once still waits for this job.
        let active = control.worker_started();
        pool.submit(worker, move |buffer| {
            while let Some(item) = next_item(&work_rx, &control) {
                // An item received just as the stream was cancelled is not
                // integrated: the consumer has stopped waiting for it.
                if control.is_cancelled() {
                    break;
                }
                let (index, name, result) = match item {
                    WorkItem::Path { index, path } => {
                        let result = execute(&task, &integrator, buffer, &path);
                        (index, path, result)
                    }
                    WorkItem::Frame { index, name, frame } => {
                        let result =
                            catch_unwind(AssertUnwindSafe(|| run(&task, &integrator, &frame)))
                                .unwrap_or_else(|_| Err("integration worker panicked".to_owned()));
                        (index, name, result)
                    }
                };
                if control.is_cancelled() || tx.send((index, name, result)).is_err() {
                    break;
                }
            }
            // Release the integrator before reporting the job finished: a
            // closed stream waits for `active` and then lets the caller
            // change the integrator's calibration.
            drop(integrator);
            drop(task);
            drop(active);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integration::IntegrationMethod;
    use std::time::Duration;

    #[test]
    fn workers_reuse_threads_and_outlive_their_caller_without_leaking() {
        let pool = FileWorkers::new(2, 1).unwrap();
        let (tx, rx) = mpsc::channel();
        for pass in 0..2 {
            for worker in 0..2 {
                let tx = tx.clone();
                pool.submit(worker, move |_| {
                    tx.send((pass, worker, thread::current().id())).unwrap();
                });
            }
        }
        let mut ids = std::collections::HashMap::new();
        for _ in 0..4 {
            let (_, worker, id) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            if let Some(old) = ids.insert(worker, id) {
                assert_eq!(old, id);
            }
        }
        let (release_tx, release_rx) = mpsc::channel();
        pool.submit(0, move |_| {
            release_rx.recv().unwrap();
        });
        // The last pool reference is released by a driver worker after Rayon
        // returns. Verify actual worker shutdown rather than just result delivery.
        let weak = Arc::downgrade(&pool);
        drop(pool);
        assert!(weak.strong_count() > 0);
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while weak.strong_count() != 0 && std::time::Instant::now() < deadline {
            thread::yield_now();
        }
        assert_eq!(weak.strong_count(), 0);
        // New pool construction and dropping an unused pool also terminate.
        drop(FileWorkers::new(1, 2).unwrap());
    }

    /// Run `f` on a helper thread and fail instead of hanging the test suite.
    fn within<R: Send + 'static>(secs: u64, f: impl FnOnce() -> R + Send + 'static) -> R {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(Duration::from_secs(secs))
            .expect("operation did not finish in time")
    }

    #[test]
    fn cancel_releases_workers_while_the_queue_stays_open() {
        use crate::geometry::Geometry;
        use crate::poni::Poni;
        let mut poni = Poni::new();
        poni.pixel1 = 1.0;
        poni.pixel2 = 1.0;
        poni.distance = 1.0;
        let integrator = Arc::new(
            Integrator::new(Geometry::new(2, 2, poni)).with_method(IntegrationMethod::Counting),
        );
        let pool = FileWorkers::new(2, 1).unwrap();
        let weak_pool = Arc::downgrade(&pool);
        let control = StreamControl::new();
        // The sender stays alive, like a producer stuck in a blocking
        // generator: without cancellation the workers would wait forever.
        let (work_tx, work_rx) = mpsc::sync_channel(4);
        let frame = Frame {
            name: "f".into(),
            data: vec![1.0; 4],
            dim1: 2,
            dim2: 2,
        };
        work_tx
            .send(WorkItem::Frame {
                index: 0,
                name: "f".into(),
                frame,
            })
            .unwrap();
        let batch = process_queue_with_pool(
            work_rx,
            Arc::clone(&integrator),
            Integration1D { n_bins: 4 },
            pool,
            Arc::clone(&control),
        );
        let rx = batch.into_receiver();
        let (index, _, result) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(index, 0);
        assert!(result.is_ok());
        assert!(Arc::strong_count(&integrator) > 1);
        assert!(!control.workers_idle());

        control.cancel();
        let waiter = Arc::clone(&control);
        within(10, move || waiter.wait_workers_idle());
        assert!(control.workers_idle());
        assert_eq!(Arc::strong_count(&integrator), 1);
        // The jobs released the pool, which shuts its threads down, and the
        // work queue closed, so a blocked producer would see the error.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while weak_pool.strong_count() != 0 && std::time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(weak_pool.strong_count(), 0);
        assert!(
            work_tx
                .send(WorkItem::Path {
                    index: 1,
                    path: String::new()
                })
                .is_err()
        );
        drop(rx);
    }

    #[test]
    fn credit_window_bounds_items_in_flight() {
        let control = StreamControl::new();
        assert!(control.wait_for_credit(0, 2));
        assert!(control.wait_for_credit(1, 2));
        // Item 2 needs the first result delivered.
        let waiter = Arc::clone(&control);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || tx.send(waiter.wait_for_credit(2, 2)).unwrap());
        assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
        control.deliver(1);
        assert!(rx.recv_timeout(Duration::from_secs(10)).unwrap());
        // Cancellation releases a waiting producer with `false`.
        let waiter = Arc::clone(&control);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || tx.send(waiter.wait_for_credit(10, 2)).unwrap());
        assert!(rx.recv_timeout(Duration::from_millis(30)).is_err());
        control.cancel();
        assert!(!rx.recv_timeout(Duration::from_secs(10)).unwrap());
        assert!(!control.wait_for_credit(0, 2));
    }
}

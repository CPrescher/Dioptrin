//! Device side of the CUDA 1D/2D integration (feature `cuda`).
//!
//! `Cuda`, `Plan`, `Kernel`, `Accumulation` and `Layout` are the internal device
//! types; the public [`Cuda1dPlan`] and [`Cuda2dPlan`](super::Cuda2dPlan) wrap a
//! `Plan` in an [`Engine`].
use std::{
    any::Any,
    borrow::Cow,
    collections::HashMap,
    marker::PhantomData,
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Instant,
};

use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, DriverError,
        HostSlice, LaunchConfig, PinnedHostSlice, PushKernelArg, ValidAsZeroBits,
        sys::{CUevent_flags, CUresult},
    },
    nvrtc::{CompileError, CompileOptions, Ptx, compile_ptx_with_opts},
};
use rayon::prelude::*;

use super::{
    Bslz4Dtype, Cuda1dOptions, Cuda1dPlan, CudaError, CudaInfo, CudaPrecision, check_configuration,
    sealed::Frames,
};
use crate::integration::gpu_common::{
    Bslz4Tile, DEFAULT_BATCH_BYTES, FRAMES_PER_LAUNCH, HostTableError, LayoutRounding,
    PARALLEL_STAGE_THRESHOLD, SLOT_BYTES as PINNED_SLOT_BYTES, choose_layout, parse_bslz4_tile,
    stage_slices,
};
pub(super) use crate::integration::gpu_common::{HostTable, Layout};
use crate::integration::{Fixed1dResult, InputOrder, Integrator};

/// CUDA API version of the cudarc bindings selected in `Cargo.toml`
/// (feature `cuda-13040`).
const BINDINGS_VERSION: (u32, u32) = (13, 4);
/// Maximum average entries per bin that prefer `Layout::Thread` (1 thread/bin, ideal for sparse 2D).
const THREAD_MAX_ENTRIES_PER_BIN: usize = 4;

fn map_table_error(error: HostTableError) -> CudaError {
    match error {
        HostTableError::Unsupported(msg) => CudaError::Unsupported(msg),
        HostTableError::InvalidInput(msg) => CudaError::InvalidInput(msg),
        HostTableError::Device(msg) => CudaError::Device(msg),
    }
}

impl From<DriverError> for CudaError {
    fn from(error: DriverError) -> Self {
        Self::Device(error.to_string())
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
}

/// Runs device work, turning a cudarc panic (for example a symbol missing from
/// an older driver) into [`CudaError::Device`].
fn guarded<T>(work: impl FnOnce() -> Result<T, CudaError>) -> Result<T, CudaError> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|payload| {
        Err(CudaError::Device(format!(
            "CUDA call panicked: {}",
            panic_message(payload.as_ref())
        )))
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Accumulation {
    Plain,
    Compensated,
    /// Only the prototype kernel tests use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Double,
}

impl Accumulation {
    #[cfg(test)]
    pub(super) const ALL: [Self; 3] = [Self::Plain, Self::Compensated, Self::Double];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Compensated => "compensated",
            Self::Double => "double",
        }
    }
}

/// Process-wide state of one initialised device: context and compiled module.
pub(super) struct Device {
    pub(super) context: Arc<CudaContext>,
    pub(super) module: Arc<CudaModule>,
    pub(super) info: CudaInfo,
}

/// Returns the cached state of device `ordinal`, initialising it on first use.
/// On failure the returned description holds the reason and every field read
/// before the failure. Failures are not cached.
pub(super) fn device(ordinal: usize) -> Result<Arc<Device>, CudaInfo> {
    static DEVICES: OnceLock<Mutex<HashMap<usize, Arc<Device>>>> = OnceLock::new();
    // Holding the lock across initialisation compiles each device only once.
    // The panic guard below keeps the lock from being poisoned.
    let mut devices = DEVICES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(device) = devices.get(&ordinal) {
        return Ok(Arc::clone(device));
    }
    let mut info = CudaInfo::unavailable(ordinal, true, String::new());
    info.bindings_version = Some(BINDINGS_VERSION);
    let outcome = catch_unwind(AssertUnwindSafe(|| initialise(ordinal, &mut info)));
    match outcome {
        Ok(Ok(device)) => {
            let device = Arc::new(device);
            devices.insert(ordinal, Arc::clone(&device));
            Ok(device)
        }
        Ok(Err(reason)) => {
            info.available = false;
            info.reason = Some(reason);
            Err(info)
        }
        Err(payload) => {
            info.available = false;
            info.reason = Some(format!(
                "CUDA initialisation panicked: {}",
                panic_message(payload.as_ref())
            ));
            Err(info)
        }
    }
}

/// Forward-compatible `compute_70` PTX compiled from `kernels.cu` by
/// `scripts/build_cuda_ptx.sh` (gzip-compressed to save ~3.5 MiB in the crate
/// and downstream binaries). Loaded directly via the NVIDIA driver so runtime
/// NVRTC is not required on Volta+ GPUs.
const PRECOMPILED_PTX_GZ: &[u8] = include_bytes!("kernels.ptx.gz");
/// Minimum compute capability supported by [`PRECOMPILED_PTX_GZ`].
const PRECOMPILED_PTX_MIN_CC: (i32, i32) = (7, 0);

pub(super) fn precompiled_ptx() -> Result<String, String> {
    use std::io::Read;
    let mut decoder = flate2::read::GzDecoder::new(PRECOMPILED_PTX_GZ);
    let mut ptx = String::new();
    decoder
        .read_to_string(&mut ptx)
        .map_err(|e| format!("decompressing precompiled CUDA PTX failed: {e}"))?;
    Ok(ptx)
}

fn initialise(ordinal: usize, info: &mut CudaInfo) -> Result<Device, String> {
    // Probing the libraries first avoids cudarc's missing-library panic.
    // SAFETY: only attempts to dlopen the driver library.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err("the CUDA driver library (libcuda) was not found".into());
    }
    let mut driver_version = 0;
    // SAFETY: valid out pointer; allowed before cuInit.
    if unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver_version) }
        == CUresult::CUDA_SUCCESS
    {
        info.driver_version = Some(driver_version);
    }
    // SAFETY: only attempts to dlopen the NVRTC library.
    let nvrtc_present = unsafe { cudarc::nvrtc::sys::is_culib_present() };
    if nvrtc_present {
        let (mut major, mut minor) = (0, 0);
        // SAFETY: valid out pointers.
        if unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) }
            == cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS
        {
            info.nvrtc_version = Some((major, minor));
        }
    }
    let count = match CudaContext::device_count() {
        Ok(count) => usize::try_from(count).unwrap_or(0),
        Err(error) if error.0 == CUresult::CUDA_ERROR_NO_DEVICE => 0,
        Err(error) => return Err(format!("CUDA driver initialisation failed: {error}")),
    };
    if count == 0 {
        return Err("no CUDA device found".into());
    }
    if ordinal >= count {
        return Err(format!(
            "CUDA device {ordinal} does not exist; {count} device(s) visible"
        ));
    }
    let context = CudaContext::new(ordinal)
        .map_err(|error| format!("creating a context on CUDA device {ordinal} failed: {error}"))?;
    info.device_name = context.name().ok();
    let (major, minor) = context
        .compute_capability()
        .map_err(|error| format!("reading the compute capability failed: {error}"))?;
    info.compute_capability = Some((major, minor));
    info.total_memory_bytes = context.total_mem().ok();

    let mut precompiled_err: Option<String> = None;
    let module = if (major, minor) >= PRECOMPILED_PTX_MIN_CC {
        match precompiled_ptx() {
            Ok(ptx_src) if ptx_src.contains(".version") => {
                match context.load_module(Ptx::from_src(ptx_src)) {
                    Ok(module) => module,
                    Err(error) => {
                        precompiled_err = Some(format!(
                            "loading precompiled PTX for compute capability {major}.{minor} failed ({error})"
                        ));
                        load_via_nvrtc(
                            &context,
                            info,
                            nvrtc_present,
                            major,
                            minor,
                            precompiled_err,
                        )?
                    }
                }
            }
            Ok(_) => load_via_nvrtc(&context, info, nvrtc_present, major, minor, precompiled_err)?,
            Err(err) => {
                precompiled_err = Some(err);
                load_via_nvrtc(&context, info, nvrtc_present, major, minor, precompiled_err)?
            }
        }
    } else {
        load_via_nvrtc(&context, info, nvrtc_present, major, minor, precompiled_err)?
    };
    info.available = true;
    info.reason = None;
    Ok(Device {
        context,
        module,
        info: info.clone(),
    })
}

fn load_via_nvrtc(
    context: &Arc<CudaContext>,
    info: &CudaInfo,
    nvrtc_present: bool,
    major: i32,
    minor: i32,
    precompiled_err: Option<String>,
) -> Result<Arc<CudaModule>, String> {
    if !nvrtc_present {
        return Err(match precompiled_err {
            Some(err) => format!(
                "{err}, and the NVRTC fallback library (libnvrtc) was not found; \
                 update the NVIDIA driver or install a CUDA toolkit with libnvrtc"
            ),
            None => format!(
                "GPU compute capability {major}.{minor} requires NVRTC fallback, \
                 but libnvrtc was not found; put a CUDA toolkit's libnvrtc on the library path"
            ),
        });
    }
    let architecture = format!("compute_{major}{minor}");
    let ptx = compile_ptx_with_opts(
        include_str!("kernels.cu"),
        CompileOptions {
            fmad: Some(false),
            options: vec![
                "--std=c++17".into(),
                format!("--gpu-architecture={architecture}"),
            ],
            ..Default::default()
        },
    )
    .map_err(|error| match error {
        CompileError::CompileError { nvrtc, log, .. } => format!(
            "NVRTC {} could not compile the kernels for {architecture} ({nvrtc:?}): {}",
            info.nvrtc_version
                .map_or_else(|| "?".into(), |(a, b)| format!("{a}.{b}")),
            log.to_string_lossy().trim()
        ),
        other => format!("NVRTC failed for {architecture}: {other}"),
    })?;
    context.load_module(ptx).map_err(|error| {
        format!(
            "loading NVRTC PTX for compute capability {major}.{minor} failed ({error}); check driver and NVRTC compatibility"
        )
    })
}

/// A device and one stream on it. Cloning shares both.
#[derive(Clone)]
pub(super) struct Cuda {
    pub(super) device: Arc<Device>,
    pub(super) stream: Arc<CudaStream>,
}

impl Deref for Cuda {
    type Target = Device;

    fn deref(&self) -> &Device {
        &self.device
    }
}

impl Cuda {
    /// Opens device `ordinal` (initialised once per process) with a new stream.
    pub(super) fn open(ordinal: usize) -> Result<Self, CudaError> {
        let device = device(ordinal).map_err(|info| {
            CudaError::Unavailable(info.reason.unwrap_or_else(|| "unknown reason".into()))
        })?;
        let stream = guarded(|| Ok(device.context.new_stream()?))?;
        Ok(Self { device, stream })
    }

    /// Device 0 for tests, or `None` (a skip) when it is unavailable.
    /// Panics instead when `DIOPTRIN_REQUIRE_CUDA` is set.
    #[cfg(test)]
    pub(super) fn probe() -> Option<Self> {
        match Self::open(0) {
            Ok(cuda) => Some(cuda),
            Err(error) => {
                assert!(!super::tests::cuda_required(), "{error}");
                eprintln!("Skipped CUDA test: {error}");
                None
            }
        }
    }

    #[cfg(test)]
    pub(super) fn prepare(
        &self,
        integrator: &Integrator,
        shape: (usize, usize),
        bins: u32,
    ) -> Result<Plan, CudaError> {
        check_configuration(integrator, shape, bins as usize, None)?;
        with_table(
            integrator,
            shape,
            bins as usize,
            InputOrder::Detector,
            |table| self.upload(table, [1.0_f32], encode_f32),
        )
    }

    #[cfg(test)]
    pub(super) fn prepare_f64(
        &self,
        integrator: &Integrator,
        shape: (usize, usize),
        bins: u32,
    ) -> Result<Plan<f64>, CudaError> {
        check_configuration(integrator, shape, bins as usize, None)?;
        with_table(
            integrator,
            shape,
            bins as usize,
            InputOrder::Detector,
            |table| self.upload(table, [1.0_f64], |weights| Cow::Borrowed(weights)),
        )
    }

    fn upload<T: DeviceRepr + Clone>(
        &self,
        table: &HostTable<'_>,
        unit_weight: [T; 1],
        encode_weights: impl for<'w> FnOnce(&'w [f64]) -> Cow<'w, [T]>,
    ) -> Result<Plan<T>, CudaError> {
        let weights = table.weights.map(encode_weights);
        let (columns, w, weighted) = device_arrays(table, weights.as_deref(), &unit_weight);
        let outcome = guarded(|| {
            let rows = self.stream.clone_htod(&table.rows)?;
            let columns = self.stream.clone_htod(columns)?;
            let weights_device = self.stream.clone_htod(w)?;
            let denominator = self.stream.clone_htod(table.denominator)?;
            self.stream.synchronize()?;
            Ok(Plan {
                cuda: self.clone(),
                pixels: table.pixels,
                bins: table.bins,
                entries: table.entries,
                rows,
                columns,
                weights: weights_device,
                weighted,
                denominator,
            })
        });
        if outcome.is_err() {
            // Copies queued before the failure may still read `weights` and
            // the table's host vectors, which are dropped after returning.
            settle(&self.stream);
        }
        outcome
    }
}

/// Weights of `f32` storage: each `f64` weight rounded to nearest.
pub(super) fn encode_f32(weights: &[f64]) -> Cow<'_, [f32]> {
    Cow::Owned(weights.iter().map(|&w| w as f32).collect())
}

/// Columns and weights that `Cuda::upload` copies, and the kernels'
/// `weighted` flag. A fully masked table gets one dummy column and implicit
/// unit weights (or an empty weight array) one dummy weight, because device
/// buffers cannot be empty; the kernels never read either, since every row is
/// empty or `weighted` is 0.
pub(super) fn device_arrays<'t, T>(
    table: &'t HostTable<'_>,
    weights: Option<&'t [T]>,
    unit_weight: &'t [T; 1],
) -> (&'t [u32], &'t [T], u32) {
    let columns = if table.columns.is_empty() {
        &[0u32][..]
    } else {
        table.columns.as_ref()
    };
    let stored = weights.filter(|w| !w.is_empty()).unwrap_or(unit_weight);
    (columns, stored, u32::from(weights.is_some()))
}

/// Blocks until all work queued on `stream` has executed, for error paths that
/// must not return while an asynchronous copy may still read host memory.
///
/// `CudaStream::synchronize` cannot be used for this: its `bind_to_thread`
/// first takes any error that a `Drop` recorded on the shared context
/// (`CudaContext::check_err`) and then returns it without synchronising. This
/// calls the driver directly instead, so the recorded error stays pending and
/// is reported by the next checked call on the device, possibly by another
/// plan on the same device (cudarc keeps one error slot per context).
/// Failures here are ignored: the caller already returns an error.
fn settle(stream: &CudaStream) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the stream holds an `Arc` of its context, so both handles
        // are alive, and the stream belongs to that context. Binding the
        // context is what `bind_to_thread` does after its error check.
        unsafe {
            cudarc::driver::result::ctx::set_current(stream.context().cu_ctx())?;
            cudarc::driver::result::stream::synchronize(stream.cu_stream())
        }
    }));
}

/// Builds (or reuses) the integrator's masked 1D CSR table and strict `f64`
/// denominators, and passes them to `use_table`. The configuration must
/// already have passed `check_configuration`.
pub(super) fn with_table<R>(
    integrator: &Integrator,
    shape: (usize, usize),
    bins: usize,
    order: InputOrder,
    use_table: impl FnOnce(&HostTable<'_>) -> Result<R, CudaError>,
) -> Result<R, CudaError> {
    crate::integration::gpu_common::with_table_1d(
        integrator,
        shape,
        bins,
        order,
        "CUDA",
        map_table_error,
        use_table,
    )
}

/// Builds (or reuses) the integrator's masked 2D CSR table and strict `f64`
/// denominators, and passes them to `use_table`.
pub(super) fn with_table_2d<R>(
    integrator: &Integrator,
    shape: (usize, usize),
    n_radial: usize,
    n_azimuthal: usize,
    azimuthal_range: Option<(f64, f64)>,
    order: InputOrder,
    use_table: impl FnOnce(&HostTable<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<R, CudaError>,
) -> Result<R, CudaError> {
    crate::integration::gpu_common::with_table_2d(
        integrator,
        shape,
        n_radial,
        n_azimuthal,
        azimuthal_range,
        order,
        "CUDA",
        map_table_error,
        use_table,
    )
}

pub(super) struct Plan<T = f32> {
    pub(super) cuda: Cuda,
    pub(super) pixels: u32,
    pub(super) bins: u32,
    /// Read by the tests only.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) entries: u32,
    pub(super) rows: CudaSlice<u32>,
    pub(super) columns: CudaSlice<u32>,
    pub(super) weights: CudaSlice<T>,
    pub(super) weighted: u32,
    pub(super) denominator: CudaSlice<f64>,
}

/// Prototype batch of the internal kernel tests; public plans use `Engine`.
#[cfg(test)]
pub(super) struct Batch<'a, T = f32, I = T> {
    pub(super) plan: &'a Plan<T>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) input: CudaSlice<I>,
    pub(super) output: CudaSlice<f64>,
    pub(super) frames: u32,
    pub(super) errors: bool,
}

pub(super) struct Kernel<T = f32, I = T> {
    pub(super) function: CudaFunction,
    pub(super) layout: Layout,
    pub(super) errors: bool,
    storage: PhantomData<(T, I)>,
}

#[cfg(test)]
impl<T: DeviceRepr + ValidAsZeroBits> Plan<T> {
    pub(super) fn batch(&self, frames: u32, errors: bool) -> Result<Batch<'_, T>, CudaError> {
        self.batch_with_input(frames, errors, Arc::clone(&self.cuda.stream))
    }

    pub(super) fn batch_with_input<I: DeviceRepr + ValidAsZeroBits>(
        &self,
        frames: u32,
        errors: bool,
        stream: Arc<CudaStream>,
    ) -> Result<Batch<'_, T, I>, CudaError> {
        if frames == 0 || frames > i32::MAX as u32 / self.bins {
            return Err(CudaError::InvalidInput(
                "CUDA batch exceeds the grid limit or is empty".into(),
            ));
        }
        let elements = |per_frame: usize, element_bytes: usize| {
            per_frame
                .checked_mul(frames as usize)
                .filter(|&len| len <= isize::MAX as usize / element_bytes)
                .ok_or_else(|| {
                    CudaError::InvalidInput(
                        "CUDA batch allocation exceeds the addressable range".into(),
                    )
                })
        };
        let input_len = elements(self.pixels as usize, size_of::<I>())?;
        let output_len = elements(
            self.bins as usize * (1 + usize::from(errors)),
            size_of::<f64>(),
        )?;
        Ok(Batch {
            plan: self,
            input: stream.alloc_zeros(input_len)?,
            output: stream.alloc_zeros(output_len)?,
            stream,
            frames,
            errors,
        })
    }
}

impl<T> Plan<T> {
    pub(super) fn load_kernel<I>(
        &self,
        name: &str,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<T, I>, CudaError> {
        let suffix = if errors { "iv" } else { "i" };
        let name = format!("{name}_{}_{suffix}", layout.name());
        let function = self.cuda.module.load_function(&name).map_err(|error| {
            CudaError::Unavailable(format!("CUDA kernel {name} is missing: {error}"))
        })?;
        Ok(Kernel {
            function,
            layout,
            errors,
            storage: PhantomData,
        })
    }
}

impl<T: DeviceRepr> Plan<T> {
    /// Launches `kernel` on the first `frames` frames of `input`, writing the
    /// start of `output`. This is the only place that launches the gather
    /// kernels: the argument order matches `STORED_KERNEL` in `kernels.cu`.
    fn launch<I: DeviceRepr>(
        &self,
        stream: &Arc<CudaStream>,
        kernel: &Kernel<T, I>,
        input: &CudaSlice<I>,
        output: &mut CudaSlice<f64>,
        frames: u32,
    ) -> Result<(), CudaError> {
        let output_per_frame = self.bins as usize * (1 + usize::from(kernel.errors));
        let pixels = self.pixels as usize;
        if frames == 0
            || input.len() < frames as usize * pixels
            || output.len() < frames as usize * output_per_frame
        {
            return Err(CudaError::InvalidInput(
                "CUDA launch exceeds its buffers or is empty".into(),
            ));
        }
        let groups = self.bins.div_ceil(kernel.layout.bins_per_group());
        // Bound one launch on display GPUs with a watchdog.
        let per_launch = FRAMES_PER_LAUNCH;
        for first in (0..frames).step_by(per_launch as usize) {
            let end = (first + per_launch).min(frames);
            let count = end - first;
            let input = input.slice(first as usize * pixels..end as usize * pixels);
            let mut output = output
                .slice_mut(first as usize * output_per_frame..end as usize * output_per_frame);
            let config = LaunchConfig {
                grid_dim: (groups, count.div_ceil(4), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = stream.launch_builder(&kernel.function);
            launch
                .arg(&self.rows)
                .arg(&self.columns)
                .arg(&self.weights)
                .arg(&self.denominator)
                .arg(&input)
                .arg(&mut output)
                .arg(&self.pixels)
                .arg(&self.bins)
                .arg(&self.weighted)
                .arg(&count);
            // SAFETY: the views span exactly the launched frames and the
            // kernel matches the storage type, layout and variance specialization.
            unsafe { launch.launch(config)? };
        }
        Ok(())
    }
}

impl Plan {
    pub(super) fn kernel(
        &self,
        mode: Accumulation,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel, CudaError> {
        self.load_kernel(mode.name(), layout, errors)
    }

    pub(super) fn kernel_u16(
        &self,
        mode: Accumulation,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f32, u16>, CudaError> {
        self.load_kernel(&format!("u16_{}", mode.name()), layout, errors)
    }

    pub(super) fn kernel_u32(
        &self,
        mode: Accumulation,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f32, u32>, CudaError> {
        self.load_kernel(&format!("u32_{}", mode.name()), layout, errors)
    }

    pub(super) fn kernel_i32(
        &self,
        mode: Accumulation,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f32, i32>, CudaError> {
        self.load_kernel(&format!("i32_{}", mode.name()), layout, errors)
    }
}

impl Plan<f64> {
    pub(super) fn kernel(&self, layout: Layout, errors: bool) -> Result<Kernel<f64>, CudaError> {
        self.load_kernel("full_f64", layout, errors)
    }

    pub(super) fn kernel_f32(
        &self,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f64, f32>, CudaError> {
        self.load_kernel("f32_f64", layout, errors)
    }

    pub(super) fn kernel_u16(
        &self,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f64, u16>, CudaError> {
        self.load_kernel("u16_f64", layout, errors)
    }

    pub(super) fn kernel_u32(
        &self,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f64, u32>, CudaError> {
        self.load_kernel("u32_f64", layout, errors)
    }

    pub(super) fn kernel_i32(
        &self,
        layout: Layout,
        errors: bool,
    ) -> Result<Kernel<f64, i32>, CudaError> {
        self.load_kernel("i32_f64", layout, errors)
    }
}

#[cfg(test)]
impl<T: DeviceRepr, I: DeviceRepr> Batch<'_, T, I> {
    pub(super) fn upload(
        &mut self,
        offset: usize,
        frames: &(impl HostSlice<I> + ?Sized),
    ) -> Result<(), CudaError> {
        let pixels = self.plan.pixels as usize;
        let end = offset
            .checked_add(frames.len())
            .filter(|&end| end <= self.input.len());
        if !offset.is_multiple_of(pixels) || !frames.len().is_multiple_of(pixels) {
            return Err(CudaError::InvalidInput(
                "CUDA upload must cover whole frames".into(),
            ));
        }
        let end =
            end.ok_or_else(|| CudaError::InvalidInput("CUDA upload exceeds the batch".into()))?;
        let mut destination = self.input.slice_mut(offset..end);
        Ok(self.stream.memcpy_htod(frames, &mut destination)?)
    }

    pub(super) fn run(&mut self, kernel: &Kernel<T, I>) -> Result<(), CudaError> {
        if self.errors != kernel.errors {
            return Err(CudaError::InvalidInput(
                "CUDA kernel and output strides differ".into(),
            ));
        }
        self.plan.launch(
            &self.stream,
            kernel,
            &self.input,
            &mut self.output,
            self.frames,
        )
    }

    pub(super) fn download(
        &self,
        output: &mut (impl HostSlice<f64> + ?Sized),
    ) -> Result<(), CudaError> {
        if output.len()
            != self.frames as usize * self.plan.bins as usize * (1 + usize::from(self.errors))
        {
            return Err(CudaError::InvalidInput(
                "host output does not match CUDA batch shape".into(),
            ));
        }
        Ok(self
            .stream
            .memcpy_dtoh(&self.output.slice(..output.len()), output)?)
    }
}

/// Returns `true` when `ptr` resides in CUDA page-locked (pinned) host memory,
/// allowing async hardware PCIe DMA directly from the caller's slice without an
/// extra CPU staging copy.
///
/// If no CUDA context is bound on the calling thread, `cuPointerGetAttribute`
/// returns `CUDA_ERROR_INVALID_CONTEXT`, which safely returns `false` and falls
/// back to staging.
fn is_pinned_host(ptr: *const std::ffi::c_void) -> bool {
    if ptr.is_null() {
        return false;
    }
    let mut mem_type: u32 = 0;
    // SAFETY: `cuPointerGetAttribute` queries driver metadata for `ptr` without
    // dereferencing it; non-CUDA host pointers return `CUDA_ERROR_INVALID_VALUE`.
    let status = unsafe {
        cudarc::driver::sys::cuPointerGetAttribute(
            (&mut mem_type as *mut u32).cast(),
            cudarc::driver::sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            ptr as cudarc::driver::sys::CUdeviceptr,
        )
    };
    status == CUresult::CUDA_SUCCESS
        && mem_type == cudarc::driver::sys::CUmemorytype::CU_MEMORYTYPE_HOST as u32
}

/// Owned page-locked byte buffer for Python zero-copy NumPy arrays.
#[cfg(feature = "python")]
pub(super) struct PinnedBytes {
    slice: PinnedHostSlice<u8>,
}

#[cfg(feature = "python")]
impl PinnedBytes {
    pub(super) fn as_mut_ptr(&mut self) -> Result<*mut u8, CudaError> {
        Ok(self.slice.as_mut_ptr()?)
    }
}

/// Active input dtype buffers for one pipeline slot; switching dtypes drops the
/// previous dtype's device and pinned-host allocations automatically.
#[derive(Default)]
enum TypedInputSlot {
    #[default]
    Empty,
    U16 {
        dev: Option<CudaSlice<u16>>,
        pinned: Option<PinnedHostSlice<u16>>,
    },
    U32 {
        dev: Option<CudaSlice<u32>>,
        pinned: Option<PinnedHostSlice<u32>>,
    },
    I32 {
        dev: Option<CudaSlice<i32>>,
        pinned: Option<PinnedHostSlice<i32>>,
    },
    F32 {
        dev: Option<CudaSlice<f32>>,
        pinned: Option<PinnedHostSlice<f32>>,
    },
    F64 {
        dev: Option<CudaSlice<f64>>,
        pinned: Option<PinnedHostSlice<f64>>,
    },
}

macro_rules! typed_slot_accessor {
    ($fn_name:ident, $variant:ident, $ty:ty) => {
        fn $fn_name(
            &mut self,
        ) -> (
            &mut Option<CudaSlice<$ty>>,
            &mut Option<PinnedHostSlice<$ty>>,
        ) {
            if !matches!(self, Self::$variant { .. }) {
                *self = Self::$variant {
                    dev: None,
                    pinned: None,
                };
            }
            match self {
                Self::$variant { dev, pinned } => (dev, pinned),
                _ => unreachable!(),
            }
        }
    };
}

impl TypedInputSlot {
    typed_slot_accessor!(u16, U16, u16);
    typed_slot_accessor!(u32, U32, u32);
    typed_slot_accessor!(i32, I32, i32);
    typed_slot_accessor!(f32, F32, f32);
    typed_slot_accessor!(f64, F64, f64);

    /// Drops cached device/pinned buffers if they belong to a different dtype
    /// than `frames` will use, before other scratch buffers are reserved.
    fn retain_for(&mut self, tables: &Tables, frames: &Frames<'_, '_>) {
        let keep = match (tables, frames) {
            (_, Frames::U16(_)) => matches!(self, Self::U16 { .. }),
            (_, Frames::U32(_)) => matches!(self, Self::U32 { .. }),
            (_, Frames::I32(_)) => matches!(self, Self::I32 { .. }),
            (Tables::Double { .. }, Frames::F64(_)) => matches!(self, Self::F64 { .. }),
            (Tables::Single { .. }, Frames::F32(_) | Frames::F64(_))
            | (Tables::Double { .. }, Frames::F32(_)) => matches!(self, Self::F32 { .. }),
        };
        if !keep {
            *self = Self::Empty;
        }
    }

    /// Drops cached device/pinned buffers if they belong to a different dtype
    /// than `dtype`, before compressed staging buffers are reserved.
    fn retain_for_bslz4(&mut self, dtype: Bslz4Dtype) {
        let keep = match dtype {
            Bslz4Dtype::U16 => matches!(self, Self::U16 { .. }),
            Bslz4Dtype::U32 => matches!(self, Self::U32 { .. }),
            Bslz4Dtype::I32 => matches!(self, Self::I32 { .. }),
        };
        if !keep {
            *self = Self::Empty;
        }
    }
}

/// Device and pinned-host scratch for one pipeline slot, grown on demand and
/// reused across calls.
#[derive(Default)]
struct SlotScratch {
    input: TypedInputSlot,
    /// Planar device results, sized for `[I..., σ...]` per frame.
    output: Option<CudaSlice<f64>>,
    /// Compressed Bitshuffle+LZ4 payloads and block descriptors on device.
    comp_dev: Option<CudaSlice<u8>>,
    descs_dev: Option<CudaSlice<u32>>,
    err_dev: Option<CudaSlice<u32>>,
    /// Pinned host staging for compressed Bitshuffle+LZ4 chunks & descriptors.
    pinned_comp: Option<PinnedHostSlice<u8>>,
    pinned_descs: Option<PinnedHostSlice<u32>>,
    pinned_err: Option<PinnedHostSlice<u32>>,
    /// Pinned host staging for per-frame planar `[I..., σ...]` downloads.
    pinned_out: Option<PinnedHostSlice<f64>>,
}

/// Uploads `frames` of element type `X` into `dev_slot` on `stream`.
/// If the caller's memory is already CUDA-pinned, it DMAs directly with zero
/// CPU copy; otherwise multi-frame tiles stage via Rayon into `pinned_slot`.
fn upload_same_dtype<'s, X: DeviceRepr + ValidAsZeroBits + Copy + Send + Sync>(
    stream: &Arc<CudaStream>,
    frames: &[&[X]],
    pixels: usize,
    values: usize,
    dev_slot: &'s mut Option<CudaSlice<X>>,
    pinned_slot: &mut Option<PinnedHostSlice<X>>,
    stage_to_pinned: bool,
) -> Result<&'s CudaSlice<X>, CudaError> {
    let input = reserve(stream, dev_slot, values)?;
    let all_pinned = frames.iter().all(|s| is_pinned_host(s.as_ptr().cast()));
    if all_pinned {
        let mut offset = 0;
        for slice in frames {
            let mut dev_dst = input.slice_mut(offset..offset + slice.len());
            stream.memcpy_htod(*slice, &mut dev_dst)?;
            offset += slice.len();
        }
    } else if stage_to_pinned {
        let pinned = reserve_pinned(stream.context(), pinned_slot, values)?;
        stage_copy(frames, &mut pinned.as_mut_slice()?[..values], pixels);
        let mut dev_dst = input.slice_mut(..values);
        stream.memcpy_htod(&pinned.as_slice()?[..values], &mut dev_dst)?;
    } else {
        let mut dev_dst = input.slice_mut(..values);
        stream.memcpy_htod(frames[0], &mut dev_dst)?;
    }
    Ok(input)
}

/// Two-slot double-buffered scratch of a public plan.
#[derive(Default)]
struct Scratch {
    slots: [SlotScratch; 2],
}

/// Returns a device buffer of at least `len` elements, replacing a smaller one.
fn reserve<'s, X: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    slot: &'s mut Option<CudaSlice<X>>,
    len: usize,
) -> Result<&'s mut CudaSlice<X>, CudaError> {
    if !slot.as_ref().is_some_and(|buffer| buffer.len() >= len) {
        // Free the smaller buffer before allocating its replacement.
        *slot = None;
        *slot = Some(stream.alloc_zeros(len)?);
    }
    slot.as_mut()
        .ok_or_else(|| CudaError::Device("CUDA scratch allocation is missing".into()))
}

/// Returns a cacheable pinned host buffer of at least `len` elements, replacing
/// a smaller one.
fn reserve_pinned<'s, X: DeviceRepr + ValidAsZeroBits>(
    context: &Arc<CudaContext>,
    slot: &'s mut Option<PinnedHostSlice<X>>,
    len: usize,
) -> Result<&'s mut PinnedHostSlice<X>, CudaError> {
    if !slot.as_ref().is_some_and(|buffer| buffer.len() >= len) {
        *slot = None;
        // SAFETY: `X: ValidAsZeroBits` and the allocation is zero-initialised
        // before any typed slice is created; flags = 0 requests cacheable pages.
        let mut host = unsafe { context.alloc_pinned_with_flags::<X>(len, 0)? };
        unsafe { host.as_mut_ptr()?.write_bytes(0, len) };
        *slot = Some(host);
    }
    slot.as_mut()
        .ok_or_else(|| CudaError::Device("CUDA pinned staging allocation is missing".into()))
}

/// Copies `slices` (either one contiguous stack slice or per-frame slices) into
/// `dst`, using Rayon when large enough to saturate host memory bandwidth.
fn stage_copy<X: Copy + Send + Sync>(slices: &[&[X]], dst: &mut [X], pixels: usize) {
    stage_slices(slices, dst, pixels, |d, s| d.copy_from_slice(s));
}

/// Rounds `f64` frames to `f32` (IEEE 754 round-to-nearest-even, matching
/// `__double2float_rn`) directly into pinned host staging, halving PCIe traffic.
fn stage_f64_to_f32(slices: &[&[f64]], dst: &mut [f32], pixels: usize) {
    stage_slices(slices, dst, pixels, |d, s| {
        for (out, &x) in d.iter_mut().zip(s) {
            *out = x as f32;
        }
    });
}

/// Loads the kernel variants without and with errors.
fn both<K>(make: impl Fn(bool) -> Result<K, CudaError>) -> Result<[K; 2], CudaError> {
    Ok([make(false)?, make(true)?])
}

/// Uploaded table and the kernels a public plan launches, by storage type.
enum Tables {
    /// `f32` weights: gather kernels by input dtype and `errors`.
    Single {
        plan: Plan<f32>,
        gather: [Kernel<f32>; 2],
        u16: [Kernel<f32, u16>; 2],
        u32: [Kernel<f32, u32>; 2],
        i32: [Kernel<f32, i32>; 2],
    },
    /// `f64` weights: gather kernels by input dtype and `errors`.
    Double {
        plan: Plan<f64>,
        wide: [Kernel<f64>; 2],
        narrow: [Kernel<f64, f32>; 2],
        u16: [Kernel<f64, u16>; 2],
        u32: [Kernel<f64, u32>; 2],
        i32: [Kernel<f64, i32>; 2],
    },
}

/// Device state of a public [`Cuda1dPlan`].
pub(super) struct Engine {
    tables: Tables,
    decode_u16: CudaFunction,
    decode_u32: CudaFunction,
    streams: [Arc<CudaStream>; 2],
    pixels: usize,
    bins: usize,
    frame_bytes: usize,
    max_batch_frames: usize,
    explicit_budget: bool,
    scratch: Mutex<Scratch>,
}

/// Execution parameters for [`Engine::run_pipelined`].
struct PipelineConfig {
    count: usize,
    tile: usize,
    errors: bool,
    check_bslz4_err: bool,
    check_budget: bool,
}

impl Engine {
    fn context(&self) -> &Arc<CudaContext> {
        match &self.tables {
            Tables::Single { plan, .. } => &plan.cuda.context,
            Tables::Double { plan, .. } => &plan.cuda.context,
        }
    }

    /// Selects the frame tile size for double-buffered streaming. Uses 4-frame
    /// tiles on large batches to match the 4-frame CSR-tiled CUDA kernels while
    /// keeping pinned host staging bounded.
    fn pipeline_tile(&self, count: usize, elem_bytes: usize) -> usize {
        let cap = self.max_batch_frames.max(1);
        if count <= 1 || self.pixels < PARALLEL_STAGE_THRESHOLD {
            return count.min(cap).max(1);
        }
        let max_slot =
            (PINNED_SLOT_BYTES / self.pixels.saturating_mul(elem_bytes).max(1)).clamp(1, 16);
        let tile = if count >= 8 {
            if max_slot >= 4 { 4 } else { max_slot }
        } else if count >= 4 {
            max_slot.min(2)
        } else {
            1
        };
        tile.min(cap).max(1)
    }

    #[cfg(feature = "python")]
    pub(super) fn alloc_pinned_bytes(
        &self,
        bytes: usize,
    ) -> Result<super::CudaPinnedBytes, CudaError> {
        let alloc_len = bytes.max(1);
        let context = self.context();
        let slice = guarded(|| {
            // SAFETY: `u8: ValidAsZeroBits` and initialized before exposure;
            // flags = 0 allocates cacheable page-locked memory.
            let mut host = unsafe { context.alloc_pinned_with_flags::<u8>(alloc_len, 0)? };
            unsafe { host.as_mut_ptr()?.write_bytes(0, alloc_len) };
            Ok(host)
        })?;
        Ok(super::CudaPinnedBytes {
            buf: PinnedBytes { slice },
        })
    }

    /// Executes a double-buffered two-stream pipeline over `cfg.count` frames in
    /// tiles of `cfg.tile` frames, synchronizing and draining each completed slot
    /// before reusing it (and draining remaining in-flight slots at the end).
    fn run_pipelined(
        &self,
        cfg: PipelineConfig,
        mut enqueue: impl FnMut(
            &mut SlotScratch,
            &Arc<CudaStream>,
            usize,
            usize,
        ) -> Result<(), CudaError>,
        mut drain: impl FnMut(usize, usize, &[f64]),
    ) -> Result<(), CudaError> {
        let per_frame = self.bins * (1 + usize::from(cfg.errors));
        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let outcome = guarded(|| {
            if cfg.check_budget && self.explicit_budget && cfg.count > cfg.tile {
                let chunk_frames = cfg.count.min(self.max_batch_frames);
                let chunk_bytes = chunk_frames.saturating_mul(self.frame_bytes);
                let (_, total) = self.context().mem_get_info()?;
                if chunk_bytes > total {
                    return Err(CudaError::Device(format!(
                        "CUDA chunk of {chunk_frames} frames ({chunk_bytes} bytes) exceeds \
                         total device memory ({total} bytes)"
                    )));
                }
            }
            let mut pending: [Option<(usize, usize)>; 2] = [None, None];
            let sync_and_drain = |slot: &SlotScratch,
                                  stream: &Arc<CudaStream>,
                                  p_first: usize,
                                  p_end: usize,
                                  drain: &mut dyn FnMut(usize, usize, &[f64])|
             -> Result<(), CudaError> {
                stream.synchronize()?;
                if cfg.check_bslz4_err {
                    let err = slot
                        .pinned_err
                        .as_ref()
                        .map_or(Ok(0u32), |p| p.as_slice().map(|s| s[0]))?;
                    if err != 0 {
                        return Err(CudaError::InvalidInput(
                            "corrupt or truncated Bitshuffle/LZ4 compressed block".into(),
                        ));
                    }
                }
                let len = (p_end - p_first) * per_frame;
                let pinned = slot
                    .pinned_out
                    .as_ref()
                    .ok_or_else(|| CudaError::Device("missing pinned output".into()))?;
                drain(p_first, p_end, &pinned.as_slice()?[..len]);
                Ok(())
            };
            for (step, first) in (0..cfg.count).step_by(cfg.tile).enumerate() {
                let end = (first + cfg.tile).min(cfg.count);
                let slot_idx = if self.max_batch_frames == 1 {
                    0
                } else {
                    step % 2
                };
                let stream = &self.streams[slot_idx];
                if let Some((p_first, p_end)) = pending[slot_idx].take() {
                    sync_and_drain(&scratch.slots[slot_idx], stream, p_first, p_end, &mut drain)?;
                }
                enqueue(&mut scratch.slots[slot_idx], stream, first, end)?;
                pending[slot_idx] = Some((first, end));
            }
            for (slot_idx, range) in pending.into_iter().enumerate() {
                if let Some((p_first, p_end)) = range {
                    sync_and_drain(
                        &scratch.slots[slot_idx],
                        &self.streams[slot_idx],
                        p_first,
                        p_end,
                        &mut drain,
                    )?;
                }
            }
            Ok(())
        });
        if outcome.is_err() {
            settle(&self.streams[0]);
            settle(&self.streams[1]);
            *scratch = Scratch::default();
        }
        outcome
    }

    /// Integrates frames in double-buffered pinned tiles across two streams,
    /// calling `drain(first_frame, end_frame, pinned_slice)` directly as each
    /// tile finishes (avoiding any intermediate host copy).
    fn run_with_sink(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
        drain: impl FnMut(usize, usize, &[f64]),
    ) -> Result<(), CudaError> {
        let count = if stacked {
            frames
                .whole_frame_count(self.pixels)
                .map_err(CudaError::InvalidInput)?
        } else {
            frames.len()
        };
        if stacked && frames.len() != 1 {
            return Err(CudaError::InvalidInput(
                "a CUDA stack must be one slice".into(),
            ));
        }
        let pixels = self.pixels;
        let elem_bytes = match (&self.tables, &frames) {
            (_, Frames::U16(_)) => size_of::<u16>(),
            (Tables::Double { .. }, Frames::F64(_)) => size_of::<f64>(),
            _ => size_of::<f32>(),
        };
        let tile = self.pipeline_tile(count, elem_bytes);
        self.run_pipelined(
            PipelineConfig {
                count,
                tile,
                errors,
                check_bslz4_err: false,
                check_budget: true,
            },
            |slot, stream, first, end| {
                let tile_frames = frames.with_tile(stacked, first, end, pixels, |sub| {
                    self.enqueue_tile(slot, stream, sub, errors)
                })?;
                debug_assert_eq!(tile_frames, end - first);
                Ok(())
            },
            drain,
        )
    }

    #[allow(clippy::type_complexity)]
    fn drain_into_vecs(
        bins: usize,
        errors: bool,
        out: &mut [Option<(Vec<f64>, Option<Vec<f64>>)>],
        p_first: usize,
        p_end: usize,
        src: &[f64],
    ) {
        let stride = 1 + usize::from(errors);
        let per_frame = bins * stride;
        for (idx, frame) in src.chunks_exact(per_frame).enumerate() {
            let slot = p_first + idx;
            debug_assert!(slot < p_end);
            if errors {
                let (intensity, err) = frame.split_at(bins);
                out[slot] = Some((intensity.to_vec(), Some(err.to_vec())));
            } else {
                out[slot] = Some((frame.to_vec(), None));
            }
        }
    }

    fn drain_into_slices(
        bins: usize,
        out_intensity: &mut [f64],
        out_errors: &mut Option<&mut [f64]>,
        p_first: usize,
        p_end: usize,
        src: &[f64],
    ) {
        let dst_i = &mut out_intensity[p_first * bins..p_end * bins];
        if let Some(err_buf) = out_errors.as_deref_mut() {
            let dst_e = &mut err_buf[p_first * bins..p_end * bins];
            for ((oi, oe), frame) in dst_i
                .chunks_exact_mut(bins)
                .zip(dst_e.chunks_exact_mut(bins))
                .zip(src.chunks_exact(bins * 2))
            {
                let (si, se) = frame.split_at(bins);
                oi.copy_from_slice(si);
                oe.copy_from_slice(se);
            }
        } else {
            dst_i.copy_from_slice(src);
        }
    }

    /// Integrates frames in double-buffered pinned tiles across two streams,
    /// returning `(intensity, optional_errors)` per frame with no intermediate
    /// host copy.
    #[allow(clippy::type_complexity)]
    pub(super) fn run_raw(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
    ) -> Result<Vec<(Vec<f64>, Option<Vec<f64>>)>, CudaError> {
        let count = if stacked {
            frames
                .whole_frame_count(self.pixels)
                .map_err(CudaError::InvalidInput)?
        } else {
            frames.len()
        };
        let mut out: Vec<Option<(Vec<f64>, Option<Vec<f64>>)>> = vec![None; count];
        let bins = self.bins;
        self.run_with_sink(frames, stacked, errors, |p_first, p_end, src| {
            Self::drain_into_vecs(bins, errors, &mut out, p_first, p_end, src);
        })?;
        Ok(out
            .into_iter()
            .map(|x| x.expect("every frame drained"))
            .collect())
    }

    /// Integrates frames directly into caller-provided contiguous output slices
    /// (`out_intensity.len() == count * bins`, optional `out_errors.len() == count * bins`).
    pub(super) fn run_into(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        out_intensity: &mut [f64],
        mut out_errors: Option<&mut [f64]>,
    ) -> Result<(), CudaError> {
        let errors = out_errors.is_some();
        let bins = self.bins;
        self.run_with_sink(frames, stacked, errors, |p_first, p_end, src| {
            Self::drain_into_slices(bins, out_intensity, &mut out_errors, p_first, p_end, src);
        })
    }

    pub(super) fn run(
        &self,
        frames: Frames<'_, '_>,
        stacked: bool,
        errors: bool,
        radial: &[f64],
    ) -> Result<Vec<Fixed1dResult>, CudaError> {
        Ok(self
            .run_raw(frames, stacked, errors)?
            .into_iter()
            .map(|(intensity, errors)| Fixed1dResult {
                radial: radial.to_vec(),
                intensity,
                errors,
            })
            .collect())
    }

    /// Stages one tile (or DMAs directly if already pinned), enqueues async
    /// H2D, gather kernel and async D2H on `stream`, without synchronising.
    fn enqueue_tile(
        &self,
        slot: &mut SlotScratch,
        stream: &Arc<CudaStream>,
        frames: Frames<'_, '_>,
        errors: bool,
    ) -> Result<usize, CudaError> {
        let pixels = self.pixels;
        let context = self.context();
        let count = frames
            .whole_frame_count(pixels)
            .map_err(CudaError::InvalidInput)?;
        let launched = u32::try_from(count)
            .map_err(|_| CudaError::InvalidInput("too many frames in one chunk".into()))?;
        let values = count * pixels;
        let e = usize::from(errors);
        let out_len = count * self.bins * (1 + e);
        slot.input.retain_for(&self.tables, &frames);
        let output = reserve(stream, &mut slot.output, count * self.bins * 2)?;
        let pinned_out = reserve_pinned(context, &mut slot.pinned_out, count * self.bins * 2)?;
        let stage_to_pinned = count > 1;
        macro_rules! launch_same {
            ($plan:expr, $kernels:expr, $frames:expr, $accessor:ident) => {{
                let (dev, pinned) = slot.input.$accessor();
                let input = upload_same_dtype(
                    stream,
                    $frames,
                    pixels,
                    values,
                    dev,
                    pinned,
                    stage_to_pinned,
                )?;
                $plan.launch(stream, &$kernels[e], input, output, launched)?;
            }};
        }
        match (&self.tables, frames) {
            (Tables::Single { plan, u16, .. }, Frames::U16(f)) => launch_same!(plan, u16, f, u16),
            (Tables::Single { plan, u32, .. }, Frames::U32(f)) => launch_same!(plan, u32, f, u32),
            (Tables::Single { plan, i32, .. }, Frames::I32(f)) => launch_same!(plan, i32, f, i32),
            (Tables::Single { plan, gather, .. }, Frames::F32(f)) => {
                launch_same!(plan, gather, f, f32)
            }
            (Tables::Single { plan, gather, .. }, Frames::F64(f)) => {
                let (dev, pinned_slot) = slot.input.f32();
                let pinned = reserve_pinned(context, pinned_slot, values)?;
                stage_f64_to_f32(f, &mut pinned.as_mut_slice()?[..values], pixels);
                let input = reserve(stream, dev, values)?;
                let mut dev_dst = input.slice_mut(..values);
                stream.memcpy_htod(&pinned.as_slice()?[..values], &mut dev_dst)?;
                plan.launch(stream, &gather[e], input, output, launched)?;
            }
            (Tables::Double { plan, u16, .. }, Frames::U16(f)) => launch_same!(plan, u16, f, u16),
            (Tables::Double { plan, u32, .. }, Frames::U32(f)) => launch_same!(plan, u32, f, u32),
            (Tables::Double { plan, i32, .. }, Frames::I32(f)) => launch_same!(plan, i32, f, i32),
            (Tables::Double { plan, wide, .. }, Frames::F64(f)) => launch_same!(plan, wide, f, f64),
            (Tables::Double { plan, narrow, .. }, Frames::F32(f)) => {
                launch_same!(plan, narrow, f, f32)
            }
        }
        stream.memcpy_dtoh(
            &output.slice(..out_len),
            &mut pinned_out.as_mut_slice()?[..out_len],
        )?;
        Ok(count)
    }

    fn run_bslz4_with_sink(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
        drain: impl FnMut(usize, usize, &[f64]),
    ) -> Result<(), CudaError> {
        let count = chunks.len();
        let tile = self.pipeline_tile(count, dtype.elem_bytes());
        self.run_pipelined(
            PipelineConfig {
                count,
                tile,
                errors,
                check_bslz4_err: true,
                check_budget: false,
            },
            |slot, stream, first, end| {
                self.enqueue_bslz4_tile(slot, stream, &chunks[first..end], dtype, errors)
            },
            drain,
        )
    }

    /// Decompresses raw Bitshuffle+LZ4 HDF5 chunks on the GPU and integrates
    /// them in VRAM across two double-buffered streams.
    #[allow(clippy::type_complexity)]
    pub(super) fn run_bslz4_raw(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
    ) -> Result<Vec<(Vec<f64>, Option<Vec<f64>>)>, CudaError> {
        let mut out: Vec<Option<(Vec<f64>, Option<Vec<f64>>)>> = vec![None; chunks.len()];
        let bins = self.bins;
        self.run_bslz4_with_sink(chunks, dtype, errors, |p_first, p_end, src| {
            Self::drain_into_vecs(bins, errors, &mut out, p_first, p_end, src);
        })?;
        Ok(out
            .into_iter()
            .map(|x| x.expect("every frame drained"))
            .collect())
    }

    pub(super) fn run_bslz4_into(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        out_intensity: &mut [f64],
        mut out_errors: Option<&mut [f64]>,
    ) -> Result<(), CudaError> {
        let errors = out_errors.is_some();
        let bins = self.bins;
        self.run_bslz4_with_sink(chunks, dtype, errors, |p_first, p_end, src| {
            Self::drain_into_slices(bins, out_intensity, &mut out_errors, p_first, p_end, src);
        })
    }

    pub(super) fn run_bslz4(
        &self,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
        radial: &[f64],
    ) -> Result<Vec<Fixed1dResult>, CudaError> {
        Ok(self
            .run_bslz4_raw(chunks, dtype, errors)?
            .into_iter()
            .map(|(intensity, errors)| Fixed1dResult {
                radial: radial.to_vec(),
                intensity,
                errors,
            })
            .collect())
    }

    fn enqueue_bslz4_tile(
        &self,
        slot: &mut SlotScratch,
        stream: &Arc<CudaStream>,
        chunks: &[&[u8]],
        dtype: Bslz4Dtype,
        errors: bool,
    ) -> Result<(), CudaError> {
        let pixels = self.pixels;
        let elem_bytes = dtype.elem_bytes();
        let count = chunks.len();
        let launched = u32::try_from(count)
            .map_err(|_| CudaError::InvalidInput("too many frames in one chunk".into()))?;

        // Pre-scan Bitshuffle+LZ4 block headers (~10 us per Eiger 9M frame).
        let Bslz4Tile {
            descs,
            total_comp,
            max_block_bytes,
        } = parse_bslz4_tile(chunks, pixels, elem_bytes, 49_152)
            .map_err(CudaError::InvalidInput)?;

        let n_blocks = u32::try_from(descs.len() / 4).map_err(|_| {
            CudaError::InvalidInput("Bitshuffle/LZ4 offset exceeds 32-bit range".into())
        })?;
        let values = count * pixels;
        let e = usize::from(errors);
        let out_len = count * self.bins * (1 + e);
        let context = self.context();
        slot.input.retain_for_bslz4(dtype);

        let pinned_c = reserve_pinned(context, &mut slot.pinned_comp, total_comp.max(1))?;
        {
            let dst = &mut pinned_c.as_mut_slice()?[..total_comp];
            if total_comp >= PARALLEL_STAGE_THRESHOLD && chunks.len() > 1 {
                let mut rem = dst;
                let mut dst_slices: Vec<&mut [u8]> = Vec::with_capacity(chunks.len());
                for chunk in chunks {
                    let (head, tail) = rem.split_at_mut(chunk.len());
                    dst_slices.push(head);
                    rem = tail;
                }
                dst_slices
                    .into_par_iter()
                    .zip(chunks.par_iter())
                    .for_each(|(d, s)| d.copy_from_slice(s));
            } else {
                let mut off = 0;
                for chunk in chunks {
                    dst[off..off + chunk.len()].copy_from_slice(chunk);
                    off += chunk.len();
                }
            }
        }
        let pinned_d = reserve_pinned(context, &mut slot.pinned_descs, descs.len().max(1))?;
        pinned_d.as_mut_slice()?[..descs.len()].copy_from_slice(&descs);
        let pinned_e = reserve_pinned(context, &mut slot.pinned_err, 1)?;
        pinned_e.as_mut_slice()?[0] = 0;

        let comp_buf = reserve(stream, &mut slot.comp_dev, total_comp.max(1))?;
        let descs_buf = reserve(stream, &mut slot.descs_dev, descs.len().max(1))?;
        let err_buf = reserve(stream, &mut slot.err_dev, 1)?;
        let output = reserve(stream, &mut slot.output, count * self.bins * 2)?;
        let pinned_out = reserve_pinned(context, &mut slot.pinned_out, count * self.bins * 2)?;

        let mut comp_dst = comp_buf.slice_mut(..total_comp);
        stream.memcpy_htod(&pinned_c.as_slice()?[..total_comp], &mut comp_dst)?;
        let mut descs_dst = descs_buf.slice_mut(..descs.len());
        stream.memcpy_htod(&pinned_d.as_slice()?[..descs.len()], &mut descs_dst)?;
        let mut err_dst = err_buf.slice_mut(..1);
        stream.memcpy_htod(&pinned_e.as_slice()?[..1], &mut err_dst)?;

        let decode_cfg = LaunchConfig {
            grid_dim: (n_blocks, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: max_block_bytes,
        };
        let comp_view = comp_buf.slice(..total_comp);
        let descs_view = descs_buf.slice(..descs.len());
        let mut err_view = err_buf.slice_mut(..1);

        macro_rules! decode_and_launch {
            ($plan:expr, $kernels:expr, $decode_fn:expr, $accessor:ident) => {{
                let (dev_slot, _) = slot.input.$accessor();
                let input = reserve(stream, dev_slot, values)?;
                let mut out_px = input.slice_mut(..values);
                let mut launch = stream.launch_builder($decode_fn);
                launch
                    .arg(&comp_view)
                    .arg(&descs_view)
                    .arg(&mut out_px)
                    .arg(&mut err_view);
                unsafe { launch.launch(decode_cfg)? };
                $plan.launch(stream, &$kernels[e], input, output, launched)?;
            }};
        }
        match (&self.tables, dtype) {
            (Tables::Single { plan, u16, .. }, Bslz4Dtype::U16) => {
                decode_and_launch!(plan, u16, &self.decode_u16, u16);
            }
            (Tables::Single { plan, u32, .. }, Bslz4Dtype::U32) => {
                decode_and_launch!(plan, u32, &self.decode_u32, u32);
            }
            (Tables::Single { plan, i32, .. }, Bslz4Dtype::I32) => {
                decode_and_launch!(plan, i32, &self.decode_u32, i32);
            }
            (Tables::Double { plan, u16, .. }, Bslz4Dtype::U16) => {
                decode_and_launch!(plan, u16, &self.decode_u16, u16);
            }
            (Tables::Double { plan, u32, .. }, Bslz4Dtype::U32) => {
                decode_and_launch!(plan, u32, &self.decode_u32, u32);
            }
            (Tables::Double { plan, i32, .. }, Bslz4Dtype::I32) => {
                decode_and_launch!(plan, i32, &self.decode_u32, i32);
            }
        }
        stream.memcpy_dtoh(&err_buf.slice(..1), &mut pinned_e.as_mut_slice()?[..1])?;
        stream.memcpy_dtoh(
            &output.slice(..out_len),
            &mut pinned_out.as_mut_slice()?[..out_len],
        )?;
        Ok(())
    }
}

fn build_engine(
    cuda: &Cuda,
    table: &HostTable<'_>,
    pixels: usize,
    bins: usize,
    options: &Cuda1dOptions,
    allow_subwarp: bool,
) -> Result<(Engine, usize, usize), CudaError> {
    let stream1 = guarded(|| Ok(cuda.context.new_stream()?))?;
    let streams = [Arc::clone(&cuda.stream), stream1];
    let precision = options.precision();
    let layout = choose_layout(
        table.entries,
        table.bins,
        allow_subwarp,
        THREAD_MAX_ENTRIES_PER_BIN,
        LayoutRounding::ExactProduct,
    );
    let tables = match precision {
        CudaPrecision::F32 | CudaPrecision::F32Compensated => {
            let plan = cuda.upload(table, [1.0_f32], encode_f32)?;
            let mode = if precision == CudaPrecision::F32 {
                Accumulation::Plain
            } else {
                Accumulation::Compensated
            };
            let gather = both(|errors| plan.kernel(mode, layout, errors))?;
            let u16 = both(|errors| plan.kernel_u16(mode, layout, errors))?;
            let u32 = both(|errors| plan.kernel_u32(mode, layout, errors))?;
            let i32 = both(|errors| plan.kernel_i32(mode, layout, errors))?;
            Tables::Single {
                plan,
                gather,
                u16,
                u32,
                i32,
            }
        }
        CudaPrecision::F64 => {
            let plan = cuda.upload(table, [1.0_f64], |weights| Cow::Borrowed(weights))?;
            let wide = both(|errors| plan.kernel(layout, errors))?;
            let narrow = both(|errors| plan.kernel_f32(layout, errors))?;
            let u16 = both(|errors| plan.kernel_u16(layout, errors))?;
            let u32 = both(|errors| plan.kernel_u32(layout, errors))?;
            let i32 = both(|errors| plan.kernel_i32(layout, errors))?;
            Tables::Double {
                plan,
                wide,
                narrow,
                u16,
                u32,
                i32,
            }
        }
    };
    let entries = table.entries as usize;
    let storage = if precision == CudaPrecision::F64 {
        size_of::<f64>()
    } else {
        size_of::<f32>() + size_of::<f64>()
    };
    let frame_bytes = pixels
        .checked_mul(storage)
        .and_then(|bytes| bytes.checked_add(bins.checked_mul(2 * size_of::<f64>())?))
        .ok_or_else(|| CudaError::InvalidInput("one CUDA frame exceeds usize bytes".into()))?;
    let explicit_budget = options.max_batch_bytes().is_some();
    let max_batch_frames = match options.max_batch_bytes() {
        Some(budget) => match budget / frame_bytes {
            0 => {
                return Err(CudaError::InvalidInput(format!(
                    "max_batch_bytes too small for one frame ({budget} < {frame_bytes} bytes)"
                )));
            }
            frames => frames,
        },
        None => {
            let (free, _) = guarded(|| Ok(cuda.context.mem_get_info()?))?;
            match DEFAULT_BATCH_BYTES.min(free / 2) / frame_bytes {
                // A large frame may use more than half of the free memory.
                0 if frame_bytes <= free => 1,
                0 => {
                    return Err(CudaError::Device(format!(
                        "not enough free device memory for one frame ({free} < {frame_bytes} bytes)"
                    )));
                }
                frames => frames,
            }
        }
    };
    // Chunks are counted in u32 by the launch code.
    let max_batch_frames = max_batch_frames.min(u32::MAX as usize);
    let decode_u16 = cuda
        .module
        .load_function("bshuf_lz4_decode_u16")
        .map_err(|error| {
            CudaError::Unavailable(format!(
                "CUDA kernel bshuf_lz4_decode_u16 is missing: {error}"
            ))
        })?;
    let decode_u32 = cuda
        .module
        .load_function("bshuf_lz4_decode_u32")
        .map_err(|error| {
            CudaError::Unavailable(format!(
                "CUDA kernel bshuf_lz4_decode_u32 is missing: {error}"
            ))
        })?;
    let engine = Engine {
        tables,
        decode_u16,
        decode_u32,
        streams,
        pixels,
        bins,
        frame_bytes,
        max_batch_frames,
        explicit_budget,
        scratch: Mutex::new(Scratch::default()),
    };
    Ok((engine, entries, max_batch_frames))
}

/// Steps 6 to 8 of [`Integrator::prepare_cuda1d`]; steps 1 to 4 have passed.
pub(super) fn prepare(
    integrator: &Integrator,
    shape: (usize, usize),
    pixels: usize,
    n_points: usize,
    options: &Cuda1dOptions,
) -> Result<Cuda1dPlan, CudaError> {
    let cuda = Cuda::open(options.device())?;
    let (engine, entries, max_batch_frames, radial) = with_table(
        integrator,
        shape,
        n_points,
        options.input_order(),
        |table| {
            let (engine, entries, max_batch_frames) =
                build_engine(&cuda, table, pixels, n_points, options, false)?;
            Ok((engine, entries, max_batch_frames, table.radial.clone()))
        },
    )?;
    Ok(Cuda1dPlan {
        shape,
        n_points,
        precision: options.precision(),
        device: options.device(),
        device_name: cuda.info.device_name.clone().unwrap_or_default(),
        radial,
        table_entries: entries,
        max_batch_frames,
        engine,
    })
}

/// Steps 6 to 8 of [`Integrator::prepare_cuda2d`]; steps 1 to 4 have passed.
pub(super) fn prepare_2d(
    integrator: &Integrator,
    shape: (usize, usize),
    pixels: usize,
    n_radial: usize,
    n_azimuthal: usize,
    azimuthal_range: Option<(f64, f64)>,
    options: &Cuda1dOptions,
) -> Result<super::Cuda2dPlan, CudaError> {
    let cuda = Cuda::open(options.device())?;
    let total_bins = n_radial
        .checked_mul(n_azimuthal)
        .ok_or_else(|| CudaError::InvalidInput("2D bin count overflows usize".into()))?;
    let (engine, entries, max_batch_frames, radial, azimuthal) = with_table_2d(
        integrator,
        shape,
        n_radial,
        n_azimuthal,
        azimuthal_range,
        options.input_order(),
        |table, radial, azimuthal| {
            let (engine, entries, max_batch_frames) =
                build_engine(&cuda, table, pixels, total_bins, options, true)?;
            Ok((engine, entries, max_batch_frames, radial, azimuthal))
        },
    )?;
    Ok(super::Cuda2dPlan {
        shape,
        n_radial,
        n_azimuthal,
        precision: options.precision(),
        device: options.device(),
        device_name: cuda.info.device_name.clone().unwrap_or_default(),
        radial,
        azimuthal,
        table_entries: entries,
        max_batch_frames,
        engine,
    })
}

/// RAII guard that runs [`settle`] on drop unless disarmed. Declare this
/// *after* host/pinned/device buffers inside [`guarded`] so Rust's reverse
/// drop order synchronises the stream before any buffer is freed on error or
/// panic.
struct SettleOnDrop<'a> {
    stream: &'a CudaStream,
    armed: bool,
}

impl<'a> SettleOnDrop<'a> {
    fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SettleOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            settle(self.stream);
        }
    }
}

/// Per-repeat batch timings (seconds) returned by [`PaperCudaHarness::time_batch`].
///
/// Internal helper for `examples/benchmark_cuda_paper.rs`; not part of the public API.
#[doc(hidden)]
pub struct PaperBatchTimings {
    pub pinned_s: Vec<f64>,
    pub pageable_s: Vec<f64>,
    pub kernel_s: Vec<f64>,
}

/// Internal `f64`-table / `u32`-input runner for `examples/benchmark_cuda_paper.rs`
/// (invoked by `benchmarks/comparison/gpu_compare.py`).
///
/// Not part of the public API.
#[doc(hidden)]
pub struct PaperCudaHarness {
    plan: Plan<f64>,
    kernel: Kernel<f64, u32>,
    radial: Vec<f64>,
    errors: bool,
    layout_name: &'static str,
    single_input: Option<CudaSlice<u32>>,
    single_output: Option<CudaSlice<f64>>,
}

fn alloc_pinned_zeroed<T: DeviceRepr + ValidAsZeroBits>(
    context: &Arc<CudaContext>,
    len: usize,
) -> Result<PinnedHostSlice<T>, CudaError> {
    if len == 0 || len > isize::MAX as usize / size_of::<T>() {
        return Err(CudaError::InvalidInput(
            "CUDA pinned host allocation is empty or exceeds addressable range".into(),
        ));
    }
    // SAFETY: `T: ValidAsZeroBits`, `len` is validated against `isize::MAX`,
    // and we zero-initialize all `len` elements before creating any slice.
    // Flags 0 allocates normal cacheable page-locked host memory.
    let mut host = unsafe { context.alloc_pinned_with_flags::<T>(len, 0)? };
    unsafe { host.as_mut_ptr()?.write_bytes(0, len) };
    Ok(host)
}

fn checked_batch_elements(
    per_frame: usize,
    frames: u32,
    element_bytes: usize,
) -> Result<usize, CudaError> {
    per_frame
        .checked_mul(frames as usize)
        .filter(|&len| len > 0 && len <= isize::MAX as usize / element_bytes)
        .ok_or_else(|| {
            CudaError::InvalidInput("CUDA batch allocation exceeds the addressable range".into())
        })
}

fn sample_seconds(
    repeats: usize,
    mut work: impl FnMut() -> Result<(), CudaError>,
) -> Result<Vec<f64>, CudaError> {
    let iterations = repeats
        .checked_add(2)
        .ok_or_else(|| CudaError::InvalidInput("repeat count overflow".into()))?;
    let mut times = Vec::with_capacity(repeats);
    for i in 0..iterations {
        let start = Instant::now();
        work()?;
        if i >= 2 {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    Ok(times)
}

impl PaperCudaHarness {
    pub fn prepare(
        integrator: &Integrator,
        shape: (usize, usize),
        bins: u32,
        layout: &str,
        errors: bool,
    ) -> Result<Self, CudaError> {
        let layout = Layout::from_name(layout).ok_or_else(|| {
            CudaError::InvalidInput(format!("invalid paper CUDA layout {layout:?}"))
        })?;
        check_configuration(integrator, shape, bins as usize, None)?;
        let cuda = Cuda::open(0)?;
        let (plan, radial) = with_table(
            integrator,
            shape,
            bins as usize,
            InputOrder::Detector,
            |table| {
                let plan = cuda.upload(table, [1.0_f64], |weights| Cow::Borrowed(weights))?;
                Ok((plan, table.radial.clone()))
            },
        )?;
        let kernel = plan.kernel_u32(layout, errors)?;
        Ok(Self {
            plan,
            kernel,
            radial,
            errors,
            layout_name: layout.name(),
            single_input: None,
            single_output: None,
        })
    }

    pub fn device_name(&self) -> Result<String, CudaError> {
        guarded(|| Ok(self.plan.cuda.context.name()?))
    }

    pub fn device_uuid_string(&self) -> Option<String> {
        let uuid = guarded(|| Ok(self.plan.cuda.context.uuid()?)).ok()?;
        let bytes = uuid.bytes.map(|b| b as u8);
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        Some(format!(
            "GPU-{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..],
        ))
    }

    pub fn free_memory_bytes(&self) -> Result<usize, CudaError> {
        guarded(|| Ok(self.plan.cuda.context.mem_get_info()?.0))
    }

    pub fn layout_name(&self) -> &'static str {
        self.layout_name
    }

    pub fn radial(&self) -> &[f64] {
        &self.radial
    }

    fn pattern_len(&self) -> usize {
        self.plan.bins as usize * (1 + usize::from(self.errors))
    }

    /// Allocates and retains the 1-frame device buffers, integrates `pixels`,
    /// and returns the resulting pattern. The retained buffers are reused by
    /// [`Self::time_single_frame`], matching the original paper benchmark's
    /// setup boundary and memory footprint.
    pub fn run_first_frame(&mut self, pixels: &[u32]) -> Result<Vec<f64>, CudaError> {
        let count = self.plan.pixels as usize;
        let pattern = self.pattern_len();
        if pixels.len() != count {
            return Err(CudaError::InvalidInput(
                "CUDA frame length does not match plan shape".into(),
            ));
        }
        let stream = Arc::clone(&self.plan.cuda.stream);
        guarded(|| {
            let mut d_input = stream.alloc_zeros::<u32>(count)?;
            let mut d_output = stream.alloc_zeros::<f64>(pattern)?;
            let mut out = vec![0.0; pattern];
            let mut guard = SettleOnDrop::new(&stream);
            stream.memcpy_htod(pixels, &mut d_input)?;
            self.plan
                .launch(&stream, &self.kernel, &d_input, &mut d_output, 1)?;
            stream.memcpy_dtoh(&d_output, &mut out)?;
            stream.synchronize()?;
            guard.disarm();
            self.single_input = Some(d_input);
            self.single_output = Some(d_output);
            Ok(out)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn time_upload_batch(
        &self,
        d_input: &mut CudaSlice<u32>,
        d_output: &mut CudaSlice<f64>,
        input: &(impl HostSlice<u32> + ?Sized),
        pinned_output: &mut PinnedHostSlice<f64>,
        frames: u32,
        expected: &[f64],
        repeats: usize,
    ) -> Result<Vec<f64>, CudaError> {
        let stream = &self.plan.cuda.stream;
        let timings = sample_seconds(repeats, || {
            stream.memcpy_htod(input, d_input)?;
            self.plan
                .launch(stream, &self.kernel, d_input, d_output, frames)?;
            stream.memcpy_dtoh(d_output, pinned_output)?;
            stream.synchronize()?;
            Ok(())
        })?;
        if !pinned_output
            .as_slice()?
            .chunks_exact(self.pattern_len())
            .all(|row| row == expected)
        {
            return Err(CudaError::Device(
                "batch CUDA output differed from reference".into(),
            ));
        }
        Ok(timings)
    }

    pub fn run_u32_frames(&self, frames: &[&[u32]]) -> Result<Vec<f64>, CudaError> {
        let count = u32::try_from(frames.len())
            .map_err(|_| CudaError::InvalidInput("CUDA frame count exceeds u32::MAX".into()))?;
        if count == 0 || count > i32::MAX as u32 / self.plan.bins {
            return Err(CudaError::InvalidInput(
                "CUDA batch exceeds the grid limit or is empty".into(),
            ));
        }
        let pixels = self.plan.pixels as usize;
        if frames.iter().any(|frame| frame.len() != pixels) {
            return Err(CudaError::InvalidInput(
                "CUDA frame length does not match plan shape".into(),
            ));
        }
        let input_len = checked_batch_elements(pixels, count, size_of::<u32>())?;
        let output_len = checked_batch_elements(self.pattern_len(), count, size_of::<f64>())?;
        let stream = &self.plan.cuda.stream;
        guarded(|| {
            let mut d_input = stream.alloc_zeros::<u32>(input_len)?;
            let mut d_output = stream.alloc_zeros::<f64>(output_len)?;
            let mut out = vec![0.0; output_len];
            let mut guard = SettleOnDrop::new(stream);
            for (index, frame) in frames.iter().enumerate() {
                let start = index * pixels;
                let mut dst = d_input.slice_mut(start..start + pixels);
                stream.memcpy_htod(*frame, &mut dst)?;
            }
            self.plan
                .launch(stream, &self.kernel, &d_input, &mut d_output, count)?;
            stream.memcpy_dtoh(&d_output, &mut out)?;
            stream.synchronize()?;
            guard.disarm();
            Ok(out)
        })
    }

    pub fn time_single_frame(
        &mut self,
        pixels: &[u32],
        frames: u32,
        expected: &[f64],
        repeats: usize,
    ) -> Result<Vec<f64>, CudaError> {
        let count = self.plan.pixels as usize;
        let pattern = self.pattern_len();
        if frames == 0 || pixels.len() != count || expected.len() != pattern {
            return Err(CudaError::InvalidInput(
                "invalid frame or expected output length".into(),
            ));
        }
        let output_len = checked_batch_elements(pattern, frames, size_of::<f64>())?;
        let stream = Arc::clone(&self.plan.cuda.stream);
        guarded(|| {
            let d_input = match &mut self.single_input {
                Some(buf) => buf,
                slot => slot.insert(stream.alloc_zeros::<u32>(count)?),
            };
            let d_output = match &mut self.single_output {
                Some(buf) => buf,
                slot => slot.insert(stream.alloc_zeros::<f64>(pattern)?),
            };
            let mut single_output = vec![0.0; output_len];
            let mut guard = SettleOnDrop::new(&stream);
            let timings = sample_seconds(repeats, || {
                for row in single_output.chunks_exact_mut(pattern) {
                    stream.memcpy_htod(pixels, d_input)?;
                    self.plan
                        .launch(&stream, &self.kernel, d_input, d_output, 1)?;
                    stream.memcpy_dtoh(d_output, row)?;
                    stream.synchronize()?;
                }
                Ok(())
            })?;
            guard.disarm();
            if !single_output
                .chunks_exact(pattern)
                .all(|row| row == expected)
            {
                return Err(CudaError::Device(
                    "single-frame CUDA output differed from reference".into(),
                ));
            }
            Ok(timings)
        })
    }

    pub fn time_batch(
        &self,
        pixels: &[u32],
        frames: u32,
        expected: &[f64],
        repeats: usize,
    ) -> Result<PaperBatchTimings, CudaError> {
        let count = self.plan.pixels as usize;
        let pattern = self.pattern_len();
        if frames == 0
            || frames > i32::MAX as u32 / self.plan.bins
            || pixels.len() != count
            || expected.len() != pattern
        {
            return Err(CudaError::InvalidInput(
                "invalid batch dimensions or expected output length".into(),
            ));
        }
        let input_len = checked_batch_elements(count, frames, size_of::<u32>())?;
        let output_len = checked_batch_elements(pattern, frames, size_of::<f64>())?;
        let stream = &self.plan.cuda.stream;
        let context = &self.plan.cuda.context;
        guarded(|| {
            let mut pinned_input = alloc_pinned_zeroed::<u32>(context, input_len)?;
            for frame in pinned_input.as_mut_slice()?.chunks_exact_mut(count) {
                frame.copy_from_slice(pixels);
            }
            let ordinary = pixels.repeat(frames as usize);
            let mut pinned_output = alloc_pinned_zeroed::<f64>(context, output_len)?;
            let mut d_input = stream.alloc_zeros::<u32>(input_len)?;
            let mut d_output = stream.alloc_zeros::<f64>(output_len)?;
            let mut guard = SettleOnDrop::new(stream);

            let pinned_s = self.time_upload_batch(
                &mut d_input,
                &mut d_output,
                &pinned_input,
                &mut pinned_output,
                frames,
                expected,
                repeats,
            )?;
            let pageable_s = self.time_upload_batch(
                &mut d_input,
                &mut d_output,
                ordinary.as_slice(),
                &mut pinned_output,
                frames,
                expected,
                repeats,
            )?;

            let iterations = repeats
                .checked_add(2)
                .ok_or_else(|| CudaError::InvalidInput("repeat count overflow".into()))?;
            let mut kernel_s = Vec::with_capacity(repeats);
            for i in 0..iterations {
                stream.memcpy_htod(&pinned_input, &mut d_input)?;
                let start = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                self.plan
                    .launch(stream, &self.kernel, &d_input, &mut d_output, frames)?;
                let end = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
                end.synchronize()?;
                if i >= 2 {
                    kernel_s.push(f64::from(start.elapsed_ms(&end)?) / 1e3);
                }
            }
            guard.disarm();
            Ok(PaperBatchTimings {
                pinned_s,
                pageable_s,
                kernel_s,
            })
        })
    }
}

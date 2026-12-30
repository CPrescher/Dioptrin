//! Gathered strips: fixed-mask CSR integration of many different frames.
//!
//! Large arrays usually start at the same offset within a memory page, so
//! pixel `j` of four frames falls into the same cache set and the frames evict
//! each other when a row kernel reads them side by side. Here the table rows
//! are cut into strips. For each strip and each group of four frames, the
//! pixels the strip needs are first copied, in ascending order, into a small
//! interleaved buffer, and the ordinary four-frame row kernel then reads that
//! buffer through strip-local column indices. All groups of frames pass through
//! one block of strips before the next block starts, so the table is read from
//! memory about once per batch.
//!
//! Entry order, weights, kernels and normalisation are those of
//! `cached_results_batch4_uninit`; only where a pixel value is read from
//! changes, so the results are bit-identical.
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::Ordering;

use rayon::prelude::*;

use super::{Columns, Interleaved, PreparedCsr, tile_rows};
use crate::frame::Pixel;

/// Limits of one strip. Its gathered pixels must fit a core's share of the
/// cache, and their number must fit `u16` (checked). Speed is flat around these
/// values (Apple M4 Pro, 1 to 9 megapixels, 2000x360 and 1000x72 bins).
const STRIP_ROWS: usize = 1024;
const STRIP_ENTRIES: usize = 32_768;
/// Table entries in one block: small enough to stay cached between groups of
/// frames, large enough that neighbouring strips of a block, which share image
/// cache lines, follow each other before those lines are evicted.
const BLOCK_ENTRIES: usize = 262_144;
/// How many listed pixels ahead the gather loop prefetches. Without it,
/// gathering is slower than the tiles on 9-megapixel frames.
const PREFETCH_PIXELS: usize = 192;
/// Smallest frame, in bytes, for which gathering is worth the extra copy.
const MIN_FRAME_BYTES: usize = 1 << 20;
/// Frames a table must have seen in batches before its strips are built; the
/// build costs about as much as gathering saves on this many large frames.
const MIN_FRAMES: usize = 32;

struct Strip {
    rows: Range<usize>,
    /// Unique pixels of the strip's entries, ascending.
    pixels: Box<[u32]>,
}

/// Strip-local view of a CSR table. The weights stay in the table itself.
pub(super) struct Gathered {
    strips: Vec<Strip>,
    /// Runs of strips; one group of frames passes through a whole run before
    /// the next group starts.
    blocks: Vec<Range<usize>>,
    /// For every table entry, its pixel's position within the strip's pixels.
    local: Vec<u16>,
    max_pixels: usize,
}

impl Gathered {
    /// `None` when a strip-local index does not fit `u16` (a single row with
    /// more than 65536 pixels) or the table has wide column indices.
    pub(super) fn new(row_ptr: &[usize], cols: &Columns) -> Option<Self> {
        let Columns::Compact(cols) = cols else {
            return None;
        };
        let nbins = row_ptr.len() - 1;
        let mut rows = Vec::new();
        let mut start = 0;
        while start < nbins {
            let mut end = start + 1;
            while end < nbins
                && end - start < STRIP_ROWS
                && row_ptr[end + 1] - row_ptr[start] <= STRIP_ENTRIES
            {
                end += 1;
            }
            rows.push(start..end);
            start = end;
        }

        // Entries before the first row or after the last belong to no strip.
        let mut local = vec![0u16; cols.len()];
        let mut rest = &mut local[row_ptr[0]..];
        let mut jobs = Vec::with_capacity(rows.len());
        for r in &rows {
            let entries = row_ptr[r.start]..row_ptr[r.end];
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(entries.len());
            rest = tail;
            jobs.push((&cols[entries], head));
        }
        let index = |(cols, local): (&[u32], &mut [u16])| -> Option<Box<[u32]>> {
            // Pixel in the high half, position in the low half: sorting groups
            // equal pixels and keeps the way back to each entry.
            u32::try_from(cols.len()).ok()?;
            let mut keys: Vec<u64> = cols
                .iter()
                .enumerate()
                .map(|(k, &j)| (u64::from(j) << 32) | k as u64)
                .collect();
            keys.sort_unstable();
            let mut unique: Vec<u32> = Vec::new();
            for key in keys {
                let pixel = (key >> 32) as u32;
                if unique.last() != Some(&pixel) {
                    unique.push(pixel);
                }
                local[key as u32 as usize] = u16::try_from(unique.len() - 1).ok()?;
            }
            Some(unique.into_boxed_slice())
        };
        // Serial inside a Rayon worker, for the reason given in
        // `PreparedCsr::normalization`.
        let lists: Vec<Box<[u32]>> = if rayon::current_thread_index().is_none() {
            jobs.into_par_iter().map(index).collect::<Option<_>>()?
        } else {
            jobs.into_iter().map(index).collect::<Option<_>>()?
        };

        let max_pixels = lists.iter().map(|l| l.len()).max().unwrap_or(0);
        let strips: Vec<Strip> = rows
            .into_iter()
            .zip(lists)
            .map(|(rows, pixels)| Strip { rows, pixels })
            .collect();
        let mut blocks: Vec<Range<usize>> = Vec::new();
        for i in 0..strips.len() {
            match blocks.last_mut() {
                Some(b)
                    if row_ptr[strips[i].rows.end] - row_ptr[strips[b.start].rows.start]
                        <= BLOCK_ENTRIES =>
                {
                    b.end = i + 1
                }
                _ => blocks.push(i..i + 1),
            }
        }
        Some(Self {
            blocks,
            strips,
            local,
            max_pixels,
        })
    }
}

type Out<'a> = &'a mut [MaybeUninit<f64>];

/// Output slices of one block of strips: one per frame, errors only when
/// requested.
struct BlockOut<'a> {
    y: Vec<Out<'a>>,
    e: Vec<Out<'a>>,
}

/// Cut every frame's output at the block borders and hand each block its part.
fn cut<'a>(
    rows: &[Range<usize>],
    frames: Vec<Out<'a>>,
    outs: &mut [BlockOut<'a>],
    field: impl for<'s> Fn(&'s mut BlockOut<'a>) -> &'s mut Vec<Out<'a>>,
) {
    for mut rest in frames {
        for (rows, out) in rows.iter().zip(outs.iter_mut()) {
            let (head, tail) = rest.split_at_mut(rows.len());
            rest = tail;
            field(out).push(head);
        }
    }
}

/// Split the next `n` elements off each of a group's four outputs.
fn take_rows<'a>(group: &'a mut [Out<'_>], done: usize, n: usize) -> [Out<'a>; 4] {
    let mut frames = group.iter_mut();
    std::array::from_fn(|_| &mut frames.next().expect("four frames")[done..done + n])
}

#[inline(always)]
fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a prefetch is a hint: it neither faults nor changes state.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) p,
            options(nostack, readonly, preserves_flags)
        );
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above; SSE is part of the x86-64 baseline.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(p.cast());
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Copy the listed pixels of four frames side by side into `buffer`.
///
/// # Safety
/// Every listed pixel must be within every frame.
#[inline(never)]
unsafe fn gather<P: Pixel>(buffer: &mut Vec<[P; 4]>, pixels: &[u32], frames: &[&[P]; 4]) {
    buffer.clear();
    let last = pixels.len().saturating_sub(1);
    buffer.extend(pixels.iter().enumerate().map(|(i, &j)| {
        let j = j as usize;
        // SAFETY: `ahead` and `j` are listed pixels, so within every frame.
        unsafe {
            let ahead = *pixels.get_unchecked((i + PREFETCH_PIXELS).min(last)) as usize;
            std::array::from_fn(|f| {
                prefetch(frames[f].as_ptr().add(ahead));
                *frames[f].get_unchecked(j)
            })
        }
    }));
}

impl PreparedCsr {
    fn gathered(&self) -> Option<&Gathered> {
        self.gathered
            .get_or_init(|| Gathered::new(&self.row_ptr, &self.col_idx))
            .as_ref()
    }

    /// Whether a batch of `frames` frames of `frame_bytes` each should go
    /// through gathered strips. Small frames fit the caches anyway, so the tiles
    /// are as fast there; and a table that only ever sees a few frames would not
    /// earn back building its strips. Counts the frames across calls.
    pub(super) fn should_gather(&self, frames: usize, frame_bytes: usize) -> bool {
        if frame_bytes < MIN_FRAME_BYTES {
            return false;
        }
        let before = self.batch_frames.fetch_add(frames, Ordering::Relaxed);
        before.saturating_add(frames) >= MIN_FRAMES
    }

    /// Integrate `signals` (a multiple of four frames) through gathered
    /// strips. `self` is the table with the mask already compacted. Returns
    /// `false`, with the outputs untouched, when the table cannot be gathered;
    /// otherwise every output element is written.
    ///
    /// Call from outside the Rayon loop over frames: it runs its own parallel
    /// loop over strips.
    pub(super) fn gathered_results<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: &[&[P]],
        norm: &[f64],
        out_y: Vec<&mut [MaybeUninit<f64>]>,
        out_e: Option<Vec<&mut [MaybeUninit<f64>]>>,
    ) -> bool {
        let (groups, tail) = signals.as_chunks::<4>();
        assert!(tail.is_empty(), "gathered strips take frames in fours");
        let nbins = self.row_ptr.len() - 1;
        let out_e = if VAR {
            out_e.expect("VAR=true requires output error slices")
        } else {
            Vec::new()
        };
        assert_eq!(out_y.len(), signals.len());
        assert_eq!(out_e.len(), if VAR { signals.len() } else { 0 });
        for out in out_y.iter().chain(&out_e) {
            assert_eq!(out.len(), nbins, "output slice length mismatch");
        }
        for s in signals {
            self.check_pixels("image", s.len());
        }
        let Some(gathered) = self.gathered() else {
            return false;
        };
        let cached = self.normalization::<FAST>(None, norm);

        let block_rows: Vec<Range<usize>> = gathered
            .blocks
            .iter()
            .map(|b| gathered.strips[b.start].rows.start..gathered.strips[b.end - 1].rows.end)
            .collect();
        let mut outs: Vec<BlockOut> = block_rows
            .iter()
            .map(|_| BlockOut {
                y: Vec::with_capacity(out_y.len()),
                e: Vec::with_capacity(out_e.len()),
            })
            .collect();
        cut(&block_rows, out_y, &mut outs, |out| &mut out.y);
        cut(&block_rows, out_e, &mut outs, |out| &mut out.e);

        let run_group = |buffer: &mut Vec<[P; 4]>,
                         block: &Range<usize>,
                         signals: &[&[P]; 4],
                         ys: &mut [Out],
                         mut es: Option<&mut [Out]>| {
            let mut done = 0;
            for strip in &gathered.strips[block.clone()] {
                // SAFETY: every listed pixel comes from `col_idx`, and
                // `check_pixels` above checked all frames against its maximum.
                unsafe { gather(buffer, &strip.pixels, signals) };
                let n = strip.rows.len();
                let y = take_rows(ys, done, n);
                let e = es.as_deref_mut().map(|e| take_rows(e, done, n));
                done += n;
                // `local` indexes this strip's pixels, all of which are now in
                // `buffer`.
                let source = Interleaved(buffer.as_slice());
                macro_rules! run {
                    ($weights:expr, $weighted:literal) => {
                        tile_rows::<_, _, FAST, VAR, $weighted>(
                            &self.row_ptr,
                            &gathered.local,
                            $weights,
                            source,
                            cached,
                            strip.rows.start,
                            y,
                            e,
                        )
                    };
                }
                match self.values.as_deref() {
                    Some(w) => run!(w, true),
                    None => run!(&[], false),
                }
            }
        };
        let buffer = || Vec::<[P; 4]>::with_capacity(gathered.max_pixels);
        gathered
            .blocks
            .par_iter()
            .zip(outs)
            .for_each(|(block, mut out)| {
                let ys = out.y.par_chunks_exact_mut(4);
                if VAR {
                    groups
                        .par_iter()
                        .zip(ys)
                        .zip(out.e.par_chunks_exact_mut(4))
                        .for_each_init(buffer, |b, ((g, y), e)| run_group(b, block, g, y, Some(e)));
                } else {
                    groups
                        .par_iter()
                        .zip(ys)
                        .for_each_init(buffer, |b, (g, y)| run_group(b, block, g, y, None));
                }
            });
        true
    }
}

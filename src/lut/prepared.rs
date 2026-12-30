//! Internal execution tables. Public LUT builders retain their usize-based API.
//!
//! Pixel order, f64 weights and each arithmetic policy's reduction order are
//! preserved. Only column storage and frame-independent normalization change.
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;

use super::csc::Csc;
use crate::frame::Pixel;
use crate::integration::{MaskMode, SparseLayout};
use rayon::prelude::*;

use super::{IntermediateResult1d, IntermediateResult2d, Lut1d, Lut2d};

mod gathered;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Columns {
    Compact(Vec<u32>),
    Wide(Vec<usize>),
}

impl Columns {
    fn new(indices: Vec<usize>) -> Self {
        // Check before converting; never truncate an unusually large detector.
        if indices.iter().all(|&j| u32::try_from(j).is_ok()) {
            Self::Compact(indices.iter().map(|&j| j as u32).collect())
        } else {
            Self::Wide(indices)
        }
    }

    pub(crate) fn get(&self, k: usize) -> usize {
        match self {
            Self::Compact(v) => v[k] as usize,
            Self::Wide(v) => v[k],
        }
    }

    #[cfg(test)]
    pub(crate) fn as_ptr(&self) -> *const () {
        match self {
            Self::Compact(v) => v.as_ptr().cast(),
            Self::Wide(v) => v.as_ptr().cast(),
        }
    }
}

trait PixelIndex: Copy + Sync {
    fn pixel(self) -> usize;
}
impl PixelIndex for u16 {
    #[inline(always)]
    fn pixel(self) -> usize {
        self as usize
    }
}
impl PixelIndex for u32 {
    #[inline(always)]
    fn pixel(self) -> usize {
        self as usize
    }
}
impl PixelIndex for usize {
    #[inline(always)]
    fn pixel(self) -> usize {
        self
    }
}

/// Where the four-frame kernels read pixel values from.
trait FrameTile: Copy {
    /// Value of pixel `j` in each of the four frames.
    ///
    /// # Safety
    /// `j` must be within every frame.
    unsafe fn load(self, j: usize) -> [f64; 4];
}

/// Four separate frames, addressed by detector pixel.
struct Separate<'a, P>([&'a [P]; 4]);
/// Four frames gathered side by side, addressed by strip-local index.
struct Interleaved<'a, P>(&'a [[P; 4]]);

impl<P> Clone for Separate<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P> Copy for Separate<'_, P> {}
impl<P> Clone for Interleaved<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P> Copy for Interleaved<'_, P> {}

impl<P: Pixel> FrameTile for Separate<'_, P> {
    #[inline(always)]
    unsafe fn load(self, j: usize) -> [f64; 4] {
        let [s0, s1, s2, s3] = self.0;
        // SAFETY: the caller guarantees `j` is within every frame.
        unsafe {
            [
                s0.get_unchecked(j).to_f64(),
                s1.get_unchecked(j).to_f64(),
                s2.get_unchecked(j).to_f64(),
                s3.get_unchecked(j).to_f64(),
            ]
        }
    }
}
impl<P: Pixel> FrameTile for Interleaved<'_, P> {
    #[inline(always)]
    unsafe fn load(self, j: usize) -> [f64; 4] {
        // SAFETY: the caller guarantees `j` is within the gathered buffer.
        let x = unsafe { self.0.get_unchecked(j) };
        [x[0].to_f64(), x[1].to_f64(), x[2].to_f64(), x[3].to_f64()]
    }
}

pub(crate) struct PreparedCsr {
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_idx: Columns,
    pub(crate) values: Option<Vec<f64>>,
    strict_norm: OnceLock<Vec<f64>>,
    fast_norm: OnceLock<Vec<f64>>,
    mode: MaskMode,
    fixed: OnceLock<Option<Box<PreparedCsr>>>,
    csc: OnceLock<Option<Csc>>,
    /// Strip-local columns for batches of different frames; geometry only.
    gathered: OnceLock<Option<gathered::Gathered>>,
    /// Large frames this table has integrated in batches so far.
    batch_frames: AtomicUsize,
    fixed_pixels: OnceLock<Vec<u32>>,
    fixed_csc_enabled: bool,
    prefer_csc: bool,
    /// One more than the largest pixel index in `col_idx`: the shortest image,
    /// mask or normalization array the unchecked kernels may read through
    /// this table.
    min_pixels: usize,
}

pub(crate) struct Prepared1d {
    csr: PreparedCsr,
    hist_min: f64,
    hist_step: f64,
}
pub(crate) struct Prepared2d {
    csr: PreparedCsr,
    pub(crate) n_tth: usize,
    pub(crate) n_azimuthal: usize,
}

impl std::ops::Deref for Prepared1d {
    type Target = PreparedCsr;
    fn deref(&self) -> &PreparedCsr {
        &self.csr
    }
}
impl std::ops::Deref for Prepared2d {
    type Target = PreparedCsr;
    fn deref(&self) -> &PreparedCsr {
        &self.csr
    }
}

impl PreparedCsr {
    fn new(row_ptr: Vec<usize>, col_idx: Vec<usize>, values: Option<Vec<f64>>) -> Self {
        // The kernels in `row` index without bounds checks, so establish once
        // that the table itself is well formed; `check_pixels` then covers the
        // per-call arrays.
        let nnz = col_idx.len();
        assert!(
            row_ptr.windows(2).all(|r| r[0] <= r[1])
                && row_ptr.last().is_none_or(|&end| end <= nnz),
            "lookup table row pointers must be non-decreasing and within its column indices"
        );
        assert!(
            values.as_ref().is_none_or(|v| v.len() == nnz),
            "lookup table weights must match its column indices"
        );
        let min_pixels = col_idx.iter().max().map_or(0, |&j| {
            j.checked_add(1)
                .expect("lookup table pixel index is too large")
        });
        Self {
            min_pixels,
            row_ptr,
            col_idx: Columns::new(col_idx),
            values,
            strict_norm: OnceLock::new(),
            fast_norm: OnceLock::new(),
            mode: MaskMode::Fixed,
            fixed: OnceLock::new(),
            csc: OnceLock::new(),
            gathered: OnceLock::new(),
            batch_frames: AtomicUsize::new(0),
            fixed_pixels: OnceLock::new(),
            fixed_csc_enabled: false,
            prefer_csc: true,
        }
    }

    pub(crate) fn clear_normalization(&mut self) {
        self.strict_norm.take();
        self.fast_norm.take();
        if let Some(Some(fixed)) = self.fixed.get_mut() {
            fixed.clear_normalization();
        }
    }

    pub(crate) fn invalidate_mask(&mut self) {
        self.fixed.take();
        self.fixed_pixels.take();
        self.clear_normalization();
        // CSC contains geometry only and remains valid for a different mask.
    }

    pub(crate) fn set_mask_mode(&mut self, mode: MaskMode) {
        if self.mode != mode {
            // A policy switch changes execution, not geometry, mask or
            // corrections. Keep both prepared layouts and denominators valid;
            // their actual input setters invalidate the relevant state.
            self.mode = mode;
        }
    }

    fn fixed_table(&self, mask: Option<&[u8]>) -> &Self {
        let Some(mask) = mask else {
            return self;
        };
        self.fixed
            .get_or_init(|| {
                let parallel =
                    rayon::current_thread_index().is_none() && self.col_idx_len() >= 262_144;
                let all_zero = if parallel {
                    mask.par_iter().all(|&x| x == 0)
                } else {
                    mask.iter().all(|&x| x == 0)
                };
                if all_zero {
                    return None;
                }
                if parallel {
                    let nbins = self.row_ptr.len() - 1;
                    let counts: Vec<usize> = (0..nbins)
                        .into_par_iter()
                        .map(|r| {
                            let mut c = 0usize;
                            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                                if mask[self.col_idx.get(k)] == 0 {
                                    c += 1;
                                }
                            }
                            c
                        })
                        .collect();
                    let mut row_ptr = Vec::with_capacity(nbins + 1);
                    row_ptr.push(0);
                    let mut total = 0usize;
                    for c in counts {
                        total += c;
                        row_ptr.push(total);
                    }
                    let mut columns = vec![0usize; total];
                    let mut weights = self.values.as_ref().map(|_| vec![0.0f64; total]);
                    const ROW_BLOCK: usize = 1024;
                    let mut blocks = Vec::with_capacity(nbins.div_ceil(ROW_BLOCK));
                    let mut cols_rest = columns.as_mut_slice();
                    let has_weights = weights.is_some();
                    let mut vals_rest = weights.as_deref_mut().unwrap_or(&mut []);
                    for start in (0..nbins).step_by(ROW_BLOCK) {
                        let end = (start + ROW_BLOCK).min(nbins);
                        let len = row_ptr[end] - row_ptr[start];
                        let (cols, cols_tail) = std::mem::take(&mut cols_rest).split_at_mut(len);
                        cols_rest = cols_tail;
                        let vals = if has_weights {
                            let (v, v_tail) = std::mem::take(&mut vals_rest).split_at_mut(len);
                            vals_rest = v_tail;
                            Some(v)
                        } else {
                            None
                        };
                        blocks.push((start..end, cols, vals));
                    }
                    blocks.into_par_iter().for_each(|(range, cols, mut vals)| {
                        let mut pos = 0usize;
                        for r in range {
                            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                                let pixel = self.col_idx.get(k);
                                if mask[pixel] == 0 {
                                    cols[pos] = pixel;
                                    if let Some(v) = vals.as_deref_mut() {
                                        v[pos] = self.values.as_ref().unwrap()[k];
                                    }
                                    pos += 1;
                                }
                            }
                        }
                    });
                    return Some(Box::new(Self::new(row_ptr, columns, weights)));
                }
                let mut row_ptr = Vec::with_capacity(self.row_ptr.len());
                let mut columns = Vec::with_capacity(self.col_idx_len());
                let mut weights = self.values.as_ref().map(|w| Vec::with_capacity(w.len()));
                row_ptr.push(0);
                for row in self.row_ptr.windows(2) {
                    for k in row[0]..row[1] {
                        let pixel = self.col_idx.get(k);
                        if mask[pixel] == 0 {
                            columns.push(pixel);
                            if let Some(w) = weights.as_mut() {
                                w.push(self.values.as_ref().unwrap()[k]);
                            }
                        }
                    }
                    row_ptr.push(columns.len());
                }
                Some(Box::new(Self::new(row_ptr, columns, weights)))
            })
            .as_deref()
            .unwrap_or(self)
    }

    #[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
    pub(crate) fn fixed_csr_parts<'a>(
        &'a self,
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> (&'a Self, &'a [f64]) {
        let table = self.fixed_table(mask);
        (table, table.normalization::<false>(None, norm))
    }

    /// Bounds check for the unchecked kernels: every array they read through
    /// this table must cover all pixels the table addresses. The Integrator
    /// only pairs a table with arrays of the shape it was built for, so this
    /// can fail only on a logic error; it turns that into a panic instead of
    /// an out-of-bounds read.
    #[inline]
    fn check_pixels(&self, what: &str, len: usize) {
        assert!(
            len >= self.min_pixels,
            "lookup table addresses {} pixels but the {what} has only {len}; \
             the table was built for a different image shape",
            self.min_pixels
        );
    }

    fn col_idx_len(&self) -> usize {
        *self.row_ptr.last().unwrap_or(&0)
    }

    fn dynamic_csc(&self, npix: usize) -> Option<&Csc> {
        self.csc
            .get_or_init(|| Csc::new(&self.row_ptr, &self.col_idx, self.values.as_deref(), npix))
            .as_ref()
    }

    fn normalization<const FAST: bool>(&self, mask: Option<&[u8]>, norm: &[f64]) -> &[f64] {
        let cache = if FAST {
            &self.fast_norm
        } else {
            &self.strict_norm
        };
        cache.get_or_init(|| {
            self.check_pixels("normalization", norm.len());
            if let Some(mask) = mask {
                self.check_pixels("mask", mask.len());
            }
            // Serial initialization cannot block a Rayon worker waiting for work
            // queued behind another worker initializing this same OnceLock.
            let nbins = self.row_ptr.len() - 1;
            let parallel = rayon::current_thread_index().is_none() && nbins >= 4096;
            macro_rules! build {
                ($cols:expr) => {
                    if parallel {
                        (0..nbins)
                            .into_par_iter()
                            .map(|i| {
                                self.sum::<_, f64, FAST, false, true, false, false>(
                                    i,
                                    $cols,
                                    mask,
                                    &[],
                                    norm,
                                )[1]
                            })
                            .collect()
                    } else {
                        (0..nbins)
                            .map(|i| {
                                self.sum::<_, f64, FAST, false, true, false, false>(
                                    i,
                                    $cols,
                                    mask,
                                    &[],
                                    norm,
                                )[1]
                            })
                            .collect()
                    }
                };
            }
            match &self.col_idx {
                Columns::Compact(c) => build!(c),
                Columns::Wide(c) => build!(c),
            }
        })
    }

    pub(crate) fn prepare_normalization(&self, mask: Option<&[u8]>, norm: &[f64], fast: bool) {
        match self.mode {
            MaskMode::Fixed => {
                if fast
                    && self.fixed_csc_enabled
                    && self.prefer_csc
                    && let Some(csc) = self.dynamic_csc(norm.len())
                {
                    self.fixed_pixels.get_or_init(|| csc.active_pixels(mask));
                    self.normalization::<true>(mask, norm);
                    return;
                }
                let table = self.fixed_table(mask);
                if fast {
                    table.normalization::<true>(None, norm);
                } else {
                    table.normalization::<false>(None, norm);
                }
            }
            MaskMode::Dynamic if fast && self.prefer_csc => {
                self.dynamic_csc(norm.len());
            }
            MaskMode::Dynamic => {}
        }
    }

    #[inline(always)]
    fn sum<
        I: PixelIndex,
        P: Pixel,
        const FAST: bool,
        const SIGNAL: bool,
        const NORM: bool,
        const VAR: bool,
        const COUNT: bool,
    >(
        &self,
        i: usize,
        cols: &[I],
        mask: Option<&[u8]>,
        signal: &[P],
        norm: &[f64],
    ) -> [f64; 4] {
        let start = self.row_ptr[i];
        let end = self.row_ptr[i + 1];
        match (self.values.as_deref(), mask) {
            (Some(w), Some(m)) => row::<I, P, FAST, SIGNAL, NORM, VAR, COUNT, true, true>(
                start, end, cols, w, m, signal, norm,
            ),
            (Some(w), None) => row::<I, P, FAST, SIGNAL, NORM, VAR, COUNT, true, false>(
                start,
                end,
                cols,
                w,
                &[],
                signal,
                norm,
            ),
            (None, Some(m)) => row::<I, P, FAST, SIGNAL, NORM, VAR, COUNT, false, true>(
                start,
                end,
                cols,
                &[],
                m,
                signal,
                norm,
            ),
            (None, None) => row::<I, P, FAST, SIGNAL, NORM, VAR, COUNT, false, false>(
                start,
                end,
                cols,
                &[],
                &[],
                signal,
                norm,
            ),
        }
    }

    fn cached_results<const FAST: bool, const VAR: bool, const COUNT: bool, P: Pixel>(
        &self,
        signal: &[P],
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> Vec<[f64; 4]> {
        let cached = self.normalization::<FAST>(mask, norm);
        self.check_pixels("image", signal.len());
        if let Some(mask) = mask {
            self.check_pixels("mask", mask.len());
        }
        macro_rules! run {
            ($cols:expr) => {
                (0..self.row_ptr.len() - 1)
                    .into_par_iter()
                    .map(|i| {
                        let mut sums = self.sum::<_, P, FAST, true, false, VAR, COUNT>(
                            i,
                            $cols,
                            mask,
                            signal,
                            &[],
                        );
                        sums[1] = cached[i];
                        sums
                    })
                    .collect()
            };
        }
        match &self.col_idx {
            Columns::Compact(c) => run!(c),
            Columns::Wide(c) => run!(c),
        }
    }

    /// 4-frame SIMD-tiled fixed-mask CSR integration writing directly into
    /// caller-provided output slices. Bit-identical to 1-frame `cached_results`.
    fn cached_results_batch4_into<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        norm: &[f64],
        out_y: [&mut [f64]; 4],
        out_e: Option<[&mut [f64]; 4]>,
        parallel_rows: bool,
    ) {
        let [y0, y1, y2, y3] = out_y;
        self.cached_results_batch4_uninit::<FAST, VAR, P>(
            signals,
            norm,
            [
                slice_as_uninit_mut(y0),
                slice_as_uninit_mut(y1),
                slice_as_uninit_mut(y2),
                slice_as_uninit_mut(y3),
            ],
            out_e.map(|[e0, e1, e2, e3]| {
                [
                    slice_as_uninit_mut(e0),
                    slice_as_uninit_mut(e1),
                    slice_as_uninit_mut(e2),
                    slice_as_uninit_mut(e3),
                ]
            }),
            parallel_rows,
        );
    }

    fn cached_results_batch4_uninit<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        norm: &[f64],
        out_y: [&mut [std::mem::MaybeUninit<f64>]; 4],
        out_e: Option<[&mut [std::mem::MaybeUninit<f64>]; 4]>,
        parallel_rows: bool,
    ) {
        let cached = self.normalization::<FAST>(None, norm);
        for s in signals {
            self.check_pixels("image", s.len());
        }
        let nbins = self.row_ptr.len() - 1;
        for y in &out_y {
            assert_eq!(y.len(), nbins, "output intensity slice length mismatch");
        }
        if VAR {
            let errs = out_e
                .as_ref()
                .expect("VAR=true requires output error slices");
            for e in errs {
                assert_eq!(e.len(), nbins, "output error slice length mismatch");
            }
        }
        let source = Separate(signals);
        macro_rules! run_strip {
            ($cols:expr, $weights:expr, $weighted:expr, $row_start:expr, $y:expr, $e:expr) => {
                tile_rows::<_, _, FAST, VAR, $weighted>(
                    &self.row_ptr,
                    $cols,
                    $weights,
                    source,
                    cached,
                    $row_start,
                    $y,
                    $e,
                )
            };
        }
        macro_rules! run_rows {
            ($cols:expr, $weights:expr, $weighted:expr) => {{
                if parallel_rows && nbins >= 256 {
                    let strip = (nbins / (rayon::current_num_threads().max(1) * 2)).clamp(64, 4096);
                    let [y0, y1, y2, y3] = out_y;
                    if VAR {
                        let [e0, e1, e2, e3] = out_e.unwrap();
                        y0.par_chunks_mut(strip)
                            .zip(y1.par_chunks_mut(strip))
                            .zip(y2.par_chunks_mut(strip))
                            .zip(y3.par_chunks_mut(strip))
                            .zip(e0.par_chunks_mut(strip))
                            .zip(e1.par_chunks_mut(strip))
                            .zip(e2.par_chunks_mut(strip))
                            .zip(e3.par_chunks_mut(strip))
                            .enumerate()
                            .for_each(
                                |(idx, (((((((cy0, cy1), cy2), cy3), ce0), ce1), ce2), ce3))| {
                                    run_strip!(
                                        $cols,
                                        $weights,
                                        $weighted,
                                        idx * strip,
                                        [cy0, cy1, cy2, cy3],
                                        Some([ce0, ce1, ce2, ce3])
                                    );
                                },
                            );
                    } else {
                        y0.par_chunks_mut(strip)
                            .zip(y1.par_chunks_mut(strip))
                            .zip(y2.par_chunks_mut(strip))
                            .zip(y3.par_chunks_mut(strip))
                            .enumerate()
                            .for_each(|(idx, (((cy0, cy1), cy2), cy3))| {
                                run_strip!(
                                    $cols,
                                    $weights,
                                    $weighted,
                                    idx * strip,
                                    [cy0, cy1, cy2, cy3],
                                    None
                                );
                            });
                    }
                } else {
                    run_strip!($cols, $weights, $weighted, 0, out_y, out_e);
                }
            }};
        }
        match (&self.col_idx, self.values.as_deref()) {
            (Columns::Compact(c), Some(w)) => run_rows!(c, w, true),
            (Columns::Compact(c), None) => run_rows!(c, &[], false),
            (Columns::Wide(c), Some(w)) => run_rows!(c, w, true),
            (Columns::Wide(c), None) => run_rows!(c, &[], false),
        }
    }

    /// 4-frame SIMD-tiled fixed-mask CSR integration (mask already compacted).
    /// Bit-identical to 1-frame `cached_results` for both `FAST = true` and
    /// `FAST = false`.
    fn cached_results_batch4<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        norm: &[f64],
        parallel_rows: bool,
    ) -> [(Vec<f64>, Vec<f64>); 4] {
        let nbins = self.row_ptr.len() - 1;
        let mut intensities: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(nbins));
        let mut errors: [Vec<f64>; 4] = std::array::from_fn(|_| {
            if VAR {
                Vec::with_capacity(nbins)
            } else {
                Vec::new()
            }
        });
        {
            let [y0, y1, y2, y3] = &mut intensities;
            let [e0, e1, e2, e3] = &mut errors;
            let out_e = VAR.then(|| {
                [
                    &mut e0.spare_capacity_mut()[..nbins],
                    &mut e1.spare_capacity_mut()[..nbins],
                    &mut e2.spare_capacity_mut()[..nbins],
                    &mut e3.spare_capacity_mut()[..nbins],
                ]
            });
            self.cached_results_batch4_uninit::<FAST, VAR, P>(
                signals,
                norm,
                [
                    &mut y0.spare_capacity_mut()[..nbins],
                    &mut y1.spare_capacity_mut()[..nbins],
                    &mut y2.spare_capacity_mut()[..nbins],
                    &mut y3.spare_capacity_mut()[..nbins],
                ],
                out_e,
                parallel_rows,
            );
        }
        // SAFETY: `cached_results_batch4_uninit` writes every element in `0..nbins`.
        unsafe {
            for y in &mut intensities {
                y.set_len(nbins);
            }
            if VAR {
                for e in &mut errors {
                    e.set_len(nbins);
                }
            }
        }
        let mut it_i = intensities.into_iter();
        let mut it_e = errors.into_iter();
        std::array::from_fn(|_| (it_i.next().unwrap(), it_e.next().unwrap()))
    }

    fn results<const FAST: bool, const VAR: bool, const COUNT: bool, P: Pixel>(
        &self,
        signal: &[P],
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> Vec<[f64; 4]> {
        if self.mode == MaskMode::Fixed {
            if FAST
                && self.fixed_csc_enabled
                && self.prefer_csc
                && let Some(csc) = self.dynamic_csc(norm.len())
            {
                let pixels = self.fixed_pixels.get_or_init(|| csc.active_pixels(mask));
                let cached_norm = self.normalization::<true>(mask, norm);
                return csc.fixed_results::<VAR, COUNT, P>(signal, pixels, cached_norm);
            }
            return self
                .fixed_table(mask)
                .cached_results::<FAST, VAR, COUNT, P>(signal, None, norm);
        }
        if FAST
            && self.prefer_csc
            && let Some(csc) = self.dynamic_csc(norm.len())
        {
            return csc.results::<VAR, COUNT, P>(signal, mask, norm);
        }
        // Strict reduction order (or a table too large for compact CSC).
        self.check_pixels("image", signal.len());
        self.check_pixels("normalization", norm.len());
        if let Some(mask) = mask {
            self.check_pixels("mask", mask.len());
        }
        macro_rules! run {
            ($cols:expr) => {
                (0..self.row_ptr.len() - 1)
                    .into_par_iter()
                    .map(|i| {
                        self.sum::<_, P, FAST, true, true, VAR, COUNT>(i, $cols, mask, signal, norm)
                    })
                    .collect()
            };
        }
        match &self.col_idx {
            Columns::Compact(c) => run!(c),
            Columns::Wide(c) => run!(c),
        }
    }

    fn normalized<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        s: &[P],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let rows = self.results::<FAST, VAR, false, P>(s, m, n);
        Self::normalize_rows::<VAR>(rows)
    }

    fn normalize_rows<const VAR: bool>(rows: Vec<[f64; 4]>) -> (Vec<f64>, Vec<f64>) {
        let mut intensity = Vec::with_capacity(rows.len());
        let mut errors = Vec::with_capacity(if VAR { rows.len() } else { 0 });
        for [signal, norm, variance, _] in rows {
            let (y, e) = normalize_bin::<VAR>(signal, norm, variance);
            intensity.push(y);
            if VAR {
                errors.push(e);
            }
        }
        (intensity, errors)
    }

    fn raw<const FAST: bool, const VAR: bool>(
        &self,
        s: &[f64],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Option<Vec<f64>>, Vec<f64>) {
        let rows = self.results::<FAST, VAR, true, f64>(s, m, n);
        let mut signal = Vec::with_capacity(rows.len());
        let mut norm = Vec::with_capacity(rows.len());
        let mut variance = VAR.then(|| Vec::with_capacity(rows.len()));
        let mut count = Vec::with_capacity(rows.len());
        for [s, n, v, c] in rows {
            signal.push(s);
            norm.push(n);
            count.push(c);
            if let Some(ref mut values) = variance {
                values.push(v);
            }
        }
        (signal, norm, variance, count)
    }
}

impl Prepared1d {
    pub(crate) fn input_columns(&self, mask: Option<&[u8]>, shape: (usize, usize)) -> Columns {
        let table = self.fixed_table(mask);
        let (height, width) = shape;
        Columns::new(
            (0..table.col_idx_len())
                .map(|k| {
                    let j = table.col_idx.get(k);
                    (height - 1 - j / width) * width + j % width
                })
                .collect(),
        )
    }

    /// Frame-parallel callers execute rows on their own worker; interactive
    /// callers can schedule independent rows in parallel. Only input addresses
    /// change; coefficient and summation order within each bin do not.
    /// `FixedCsr1dInputPlan` checks the complete frame length against its fixed
    /// shape before calling this method; that also covers flipped columns,
    /// whose largest index can exceed the original table's `min_pixels`.
    pub(crate) fn integrate_input<const VAR: bool, P: Pixel, const PARALLEL: bool>(
        &self,
        signal: &[P],
        mask: Option<&[u8]>,
        norm: &[f64],
        columns: Option<&Columns>,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let table = self.fixed_table(mask);
        let cached = table.normalization::<false>(None, norm);
        let columns = columns.unwrap_or(&table.col_idx);
        macro_rules! rows {
            ($cols:expr) => {{
                let row = |i| {
                    let mut sums = table.sum::<_, P, false, true, false, VAR, false>(
                        i,
                        $cols,
                        None,
                        signal,
                        &[],
                    );
                    sums[1] = cached[i];
                    sums
                };
                if PARALLEL {
                    (0..table.row_ptr.len() - 1)
                        .into_par_iter()
                        .map(row)
                        .collect()
                } else {
                    (0..table.row_ptr.len() - 1).map(row).collect()
                }
            }};
        }
        let rows = match columns {
            Columns::Compact(cols) => rows!(cols),
            Columns::Wide(cols) => rows!(cols),
        };
        let (y, e) = PreparedCsr::normalize_rows::<VAR>(rows);
        (self.bins(), y, e)
    }

    pub(crate) fn dynamic_csc(&self, pixels: usize) -> Option<&super::csc::Csc> {
        self.csr.dynamic_csc(pixels)
    }
    /// Execute the existing fast CSR kernel without changing this plan's CSC
    /// policy or its streamed workers. Mask compaction/normalization stay cached.
    pub(crate) fn integrate_fixed_csr<const VAR: bool>(
        &self,
        data: &[f64],
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let table = self.csr.fixed_table(mask);
        let rows = table.cached_results::<true, VAR, false, f64>(data, None, norm);
        let (y, e) = PreparedCsr::normalize_rows::<VAR>(rows);
        (self.bins(), y, e)
    }

    pub(crate) fn fixed_csc(&self) -> Option<&Csc> {
        self.csr.csc.get()?.as_ref()
    }
    pub(crate) fn fixed_pixels(&self) -> &[u32] {
        self.csr.fixed_pixels.get().expect("prepared fixed pixels")
    }
    pub(crate) fn fixed_bin_norm(&self) -> &[f64] {
        self.csr.fast_norm.get().expect("prepared normalization")
    }

    pub(crate) fn set_sparse_layout(&mut self, layout: SparseLayout) {
        self.csr.prefer_csc = layout == SparseLayout::Csc;
    }
    pub(crate) fn set_mask_mode(&mut self, mode: MaskMode) {
        self.csr.set_mask_mode(mode);
    }
    pub(crate) fn invalidate_mask(&mut self) {
        self.csr.invalidate_mask();
    }

    pub(crate) fn new(l: Lut1d) -> Self {
        let mut csr = PreparedCsr::new(l.row_ptr, l.col_idx, l.values);
        // Fast 1D uses one geometry-only CSC for both mask policies. 2D and
        // strict arithmetic retain their existing CSR implementations.
        csr.fixed_csc_enabled = true;
        Self {
            csr,
            hist_min: l.hist_min,
            hist_step: l.hist_step,
        }
    }
    pub(crate) fn bins(&self) -> Vec<f64> {
        crate::math::histogram::bins(self.row_ptr.len() - 1, self.hist_min, self.hist_step)
    }
    pub(crate) fn invalidate_normalization(&mut self) {
        self.csr.clear_normalization();
    }
    pub(crate) fn integrate<const FAST: bool, const VAR: bool>(
        &self,
        s: &[f64],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        self.integrate_pixels::<FAST, VAR, f64>(s, m, n)
    }

    /// Returns whether `integrate_batch4` will take the tiled path for `(fast, var)`.
    pub(crate) fn can_batch4(&self, _fast: bool, _var: bool) -> bool {
        self.csr.mode == MaskMode::Fixed
    }

    /// 4-frame SIMD-tiled fixed-mask 1D integration on both fast CSC and CSR
    /// (fast or strict, intensity or intensity and errors) paths. Returns `None`
    /// for dynamic masks.
    #[allow(clippy::type_complexity)]
    pub(crate) fn integrate_batch4<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        mask: Option<&[u8]>,
        norm: &[f64],
        parallel: bool,
    ) -> Option<[(Vec<f64>, Vec<f64>, Vec<f64>); 4]> {
        if self.csr.mode != MaskMode::Fixed {
            return None;
        }
        let bins = self.bins();
        if FAST
            && self.csr.fixed_csc_enabled
            && self.csr.prefer_csc
            && let Some(csc) = self.csr.dynamic_csc(norm.len())
        {
            let pixels = self
                .csr
                .fixed_pixels
                .get_or_init(|| csc.active_pixels(mask));
            let cached_norm = self.csr.normalization::<true>(mask, norm);
            let out = csc.fixed_results_batch4::<VAR, P>(signals, pixels, cached_norm, parallel);
            return Some(out.map(|(y, e)| (bins.clone(), y, e)));
        }
        let table = self.csr.fixed_table(mask);
        let out = table.cached_results_batch4::<FAST, VAR, P>(signals, norm, parallel);
        Some(out.map(|(y, e)| (bins.clone(), y, e)))
    }
    /// Strict CSR fallback for independently supplied variances. Preserve every
    /// unmasked contribution, including non-finite signal and zero/negative
    /// weights, just as the ordinary integration kernel does. The spread kernel
    /// intentionally filters those samples and must not implement this path.
    pub(crate) fn integrate_with_variances(
        &self,
        signal: &[f64],
        variance: &[f64],
        mask: Option<&[u8]>,
        normalization: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let rows = (0..self.row_ptr.len() - 1)
            .into_par_iter()
            .map(|r| {
                let mut sums = [0.; 4];
                for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                    let j = self.col_idx.get(k);
                    if mask.is_some_and(|m| m[j] != 0) {
                        continue;
                    }
                    let weight = self.values.as_ref().map_or(1., |v| v[k]);
                    sums[0] += weight * signal[j];
                    sums[1] += weight * normalization[j];
                    sums[2] += weight * weight * variance[j];
                }
                sums
            })
            .collect();
        let (intensity, errors) = PreparedCsr::normalize_rows::<true>(rows);
        (self.bins(), intensity, errors)
    }
    pub(crate) fn integrate_pixels<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        s: &[P],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (y, e) = self.normalized::<FAST, VAR, P>(s, m, n);
        (self.bins(), y, e)
    }
    pub(crate) fn raw1d<const FAST: bool, const VAR: bool>(
        &self,
        s: &[f64],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> IntermediateResult1d {
        let (sum_signal, sum_norm, sum_variance, count) = self.raw::<FAST, VAR>(s, m, n);
        IntermediateResult1d {
            bins: self.bins(),
            sum_signal,
            sum_norm,
            sum_variance,
            count,
        }
    }
}
impl Prepared2d {
    /// Produce fixed-mask intensity in the CSR row pass using the cached denominators.
    pub(crate) fn fixed_intensity<const FAST: bool, P: Pixel>(
        &self,
        signal: &[P],
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> Vec<f64> {
        self.fixed_normalized::<FAST, false, P>(signal, mask, norm)
            .0
    }

    /// Fixed-mask intensity (and, when `VAR`, Poisson sigma) normalised inside
    /// the row-parallel CSR pass with the cached denominators, written
    /// straight into the output vectors. Same row kernel, reduction order and
    /// `normalize_bin` arithmetic as `cached_results` + `normalize_rows`, so
    /// bit-identical to that path, without its 32-byte-per-bin intermediate
    /// and serial post-pass.
    fn fixed_normalized<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signal: &[P],
        mask: Option<&[u8]>,
        norm: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let table = self.fixed_table(mask);
        table.check_pixels("image", signal.len());
        let normalization = table.normalization::<FAST>(None, norm);
        let mut intensity = Vec::new();
        let mut errors = Vec::new();
        macro_rules! run {
            ($cols:expr) => {{
                let bins = (0..table.row_ptr.len() - 1).into_par_iter().map(|i| {
                    let [s, _, v, _] = table.sum::<_, P, FAST, true, false, VAR, false>(
                        i,
                        $cols,
                        None,
                        signal,
                        &[],
                    );
                    normalize_bin::<VAR>(s, normalization[i], v)
                });
                if VAR {
                    bins.unzip_into_vecs(&mut intensity, &mut errors);
                } else {
                    intensity = bins.map(|(y, _)| y).collect();
                }
            }};
        }
        match &table.col_idx {
            Columns::Compact(c) => run!(c),
            Columns::Wide(c) => run!(c),
        }
        (intensity, errors)
    }
    pub(crate) fn raw2d_with_variances(
        &self,
        data: &[f64],
        variance: &[f64],
        mask: Option<&[u8]>,
        normalization: &[f64],
    ) -> IntermediateResult2d {
        let rows: Vec<_> = (0..self.row_ptr.len() - 1)
            .into_par_iter()
            .map(|r| {
                let (mut signal, mut norm, mut var, mut count) = (0.0, 0.0, 0.0, 0.0);
                for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                    let j = self.col_idx.get(k);
                    if mask.is_some_and(|m| m[j] != 0) {
                        continue;
                    }
                    let w = self.values.as_ref().map_or(1.0, |v| v[k]);
                    signal += w * data[j];
                    norm += w * normalization[j];
                    var += w * w * variance[j];
                    count += w;
                }
                (signal, norm, var, count)
            })
            .collect();
        IntermediateResult2d {
            sum_signal: rows.iter().map(|r| r.0).collect(),
            sum_norm: rows.iter().map(|r| r.1).collect(),
            sum_variance: Some(rows.iter().map(|r| r.2).collect()),
            count: rows.iter().map(|r| r.3).collect(),
            n_radial: self.n_tth,
            n_azimuthal: self.n_azimuthal,
        }
    }

    pub(crate) fn set_mask_mode(&mut self, mode: MaskMode) {
        self.csr.set_mask_mode(mode);
    }
    pub(crate) fn invalidate_mask(&mut self) {
        self.csr.invalidate_mask();
    }

    pub(crate) fn new(l: Lut2d) -> Self {
        Self {
            csr: PreparedCsr::new(l.row_ptr, l.col_idx, l.values),
            n_tth: l.n_tth,
            n_azimuthal: l.n_azimuthal,
        }
    }
    pub(crate) fn invalidate_normalization(&mut self) {
        self.csr.clear_normalization();
    }
    pub(crate) fn integrate<const FAST: bool, const VAR: bool>(
        &self,
        s: &[f64],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        self.integrate_pixels::<FAST, VAR, f64>(s, m, n)
    }

    /// Returns whether `integrate_batch4` will take the 4-frame tiled CSR path.
    /// Every fixed-mask `(fast, var)` combination is eligible.
    pub(crate) fn can_batch4(&self, _fast: bool, _var: bool) -> bool {
        self.csr.mode == MaskMode::Fixed
    }

    /// 4-frame SIMD-tiled fixed-mask 2D CSR integration writing directly into
    /// caller-provided output slices. Returns `false` if ineligible.
    pub(crate) fn integrate_batch4_into<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        mask: Option<&[u8]>,
        norm: &[f64],
        out_y: [&mut [f64]; 4],
        out_e: Option<[&mut [f64]; 4]>,
        parallel: bool,
    ) -> bool {
        if !self.can_batch4(FAST, VAR) {
            return false;
        }
        let table = self.csr.fixed_table(mask);
        table.cached_results_batch4_into::<FAST, VAR, P>(signals, norm, out_y, out_e, parallel);
        true
    }

    /// 4-frame SIMD-tiled fixed-mask 2D CSR integration (fast or strict,
    /// intensity or intensity and errors). Returns `None` for dynamic masks.
    #[allow(clippy::type_complexity)]
    pub(crate) fn integrate_batch4<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: [&[P]; 4],
        mask: Option<&[u8]>,
        norm: &[f64],
        parallel: bool,
    ) -> Option<[(Vec<f64>, Vec<f64>); 4]> {
        if !self.can_batch4(FAST, VAR) {
            return None;
        }
        let table = self.csr.fixed_table(mask);
        Some(table.cached_results_batch4::<FAST, VAR, P>(signals, norm, parallel))
    }

    /// Fixed-mask integration of a multiple of four frames through gathered
    /// strips (see [`gathered`]), bit-identical to `integrate_batch4`. Returns
    /// `false`, with nothing written, when the four-frame tiles should run
    /// instead; otherwise every output element is written.
    pub(crate) fn integrate_frames_gathered<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        signals: &[&[P]],
        mask: Option<&[u8]>,
        norm: &[f64],
        out_y: Vec<&mut [std::mem::MaybeUninit<f64>]>,
        out_e: Option<Vec<&mut [std::mem::MaybeUninit<f64>]>>,
    ) -> bool {
        if !self.can_batch4(FAST, VAR) {
            return false;
        }
        let table = self.csr.fixed_table(mask);
        let frame_bytes = signals.first().map_or(0, |s| std::mem::size_of_val(*s));
        table.should_gather(signals.len(), frame_bytes)
            && table.gathered_results::<FAST, VAR, P>(signals, norm, out_y, out_e)
    }
    pub(crate) fn integrate_pixels<const FAST: bool, const VAR: bool, P: Pixel>(
        &self,
        s: &[P],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        if self.mode == MaskMode::Fixed {
            self.fixed_normalized::<FAST, VAR, P>(s, m, n)
        } else {
            self.normalized::<FAST, VAR, P>(s, m, n)
        }
    }
    pub(crate) fn raw2d<const FAST: bool, const VAR: bool>(
        &self,
        s: &[f64],
        m: Option<&[u8]>,
        n: &[f64],
    ) -> IntermediateResult2d {
        let (sum_signal, sum_norm, sum_variance, count) = self.raw::<FAST, VAR>(s, m, n);
        IntermediateResult2d {
            sum_signal,
            sum_norm,
            sum_variance,
            count,
            n_radial: self.n_tth,
            n_azimuthal: self.n_azimuthal,
        }
    }
}

/// Normalise one bin: intensity `signal / norm` and, when `VAR`, the sigma
/// `sqrt(max(variance / norm², 0))`, both zero where `norm == 0`. The CSR
/// output paths (2D row-parallel, the 4-frame tiles of 1D and 2D, and the
/// `normalize_rows` post-pass used by 1D and the 2D dynamic-mask path) all go
/// through this one function so their results stay bit-identical. Keep the division
/// and square-root order, including zero normalization and nonfinite inputs;
/// do not precompute reciprocals.
#[inline(always)]
fn normalize_bin<const VAR: bool>(signal: f64, norm: f64, variance: f64) -> (f64, f64) {
    let intensity = if norm == 0.0 { 0.0 } else { signal / norm };
    if !VAR {
        return (intensity, 0.0);
    }
    let v = if norm == 0.0 {
        0.0
    } else {
        variance / (norm * norm)
    };
    (intensity, v.max(0.0).sqrt())
}

#[inline]
fn slice_as_uninit_mut(slice: &mut [f64]) -> &mut [std::mem::MaybeUninit<f64>] {
    // SAFETY: `MaybeUninit<f64>` has identical size/alignment to `f64`, and the
    // callee initializes every element before returning.
    unsafe {
        std::slice::from_raw_parts_mut(
            slice.as_mut_ptr().cast::<std::mem::MaybeUninit<f64>>(),
            slice.len(),
        )
    }
}

#[inline(always)]
pub(super) fn madd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

#[inline(always)]
fn row<
    I: PixelIndex,
    P: Pixel,
    const FAST: bool,
    const SIGNAL: bool,
    const NORM: bool,
    const VAR: bool,
    const COUNT: bool,
    const WEIGHT: bool,
    const MASK: bool,
>(
    start: usize,
    end: usize,
    cols: &[I],
    weights: &[f64],
    mask: &[u8],
    signal: &[P],
    norm: &[f64],
) -> [f64; 4] {
    let mut s = [0.0; 4];
    let mut n = [0.0; 4];
    let mut v = [0.0; 4];
    let mut c = [0.0; 4];
    let mut k = start;
    // SAFETY: `PreparedCsr::new` checks that row pointers and weights fit the
    // column indices. Callers establish array bounds through `check_pixels`
    // or frozen-plan frame dimensions. The typed input plan checks the full
    // frame before using its private, shape-validated flipped columns.
    // Const branches avoid reads of absent arrays. Compact conversion checks
    // every index before narrowing.
    unsafe {
        macro_rules! visit {
            ($lane:expr, $at:expr) => {{
                let lane = $lane;
                let j = cols.get_unchecked($at).pixel();
                if !MASK || *mask.get_unchecked(j) == 0 {
                    let w = if WEIGHT {
                        *weights.get_unchecked($at)
                    } else {
                        1.0
                    };
                    if SIGNAL {
                        let x = signal.get_unchecked(j).to_f64();
                        if WEIGHT {
                            s[lane] = if FAST {
                                madd(w, x, s[lane])
                            } else {
                                s[lane] + w * x
                            };
                            if VAR {
                                let variance = x.max(0.0);
                                v[lane] = if FAST {
                                    madd(w * w, variance, v[lane])
                                } else {
                                    v[lane] + w * w * variance
                                };
                            }
                        } else {
                            s[lane] += x;
                            if VAR {
                                v[lane] += x.max(0.0);
                            }
                        }
                    }
                    if NORM {
                        let x = *norm.get_unchecked(j);
                        n[lane] = if WEIGHT {
                            if FAST {
                                madd(w, x, n[lane])
                            } else {
                                n[lane] + w * x
                            }
                        } else {
                            n[lane] + x
                        };
                    }
                    if COUNT {
                        c[lane] += w;
                    }
                }
            }};
        }
        if FAST {
            while k + 4 <= end {
                for lane in 0..4 {
                    visit!(lane, k + lane);
                }
                k += 4;
            }
            for lane in 0..end - k {
                visit!(lane, k + lane);
            }
        } else {
            while k < end {
                visit!(0, k);
                k += 1;
            }
        }
    }
    let reduce = |x: [f64; 4]| {
        if FAST {
            (x[0] + x[1]) + (x[2] + x[3])
        } else {
            x[0]
        }
    };
    [reduce(s), reduce(n), reduce(v), reduce(c)]
}

/// Integrate and normalise the consecutive rows `row_start..` of a four-frame
/// tile, one output element per row. `cols` index into `source`; the caller
/// has checked that they are within it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile_rows<I: PixelIndex, S: FrameTile, const FAST: bool, const VAR: bool, const WEIGHT: bool>(
    row_ptr: &[usize],
    cols: &[I],
    weights: &[f64],
    source: S,
    cached: &[f64],
    row_start: usize,
    [y0, y1, y2, y3]: [&mut [std::mem::MaybeUninit<f64>]; 4],
    mut errors: Option<[&mut [std::mem::MaybeUninit<f64>]; 4]>,
) {
    for local in 0..y0.len() {
        let i = row_start + local;
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        let (sig, var) = if FAST && VAR {
            row_batch4_fast_var::<_, _, WEIGHT>(start, end, cols, weights, source)
        } else {
            row_batch4::<_, _, FAST, VAR, WEIGHT>(start, end, cols, weights, source)
        };
        let n = cached[i];
        let (y0v, e0v) = normalize_bin::<VAR>(sig[0], n, var[0]);
        let (y1v, e1v) = normalize_bin::<VAR>(sig[1], n, var[1]);
        let (y2v, e2v) = normalize_bin::<VAR>(sig[2], n, var[2]);
        let (y3v, e3v) = normalize_bin::<VAR>(sig[3], n, var[3]);
        y0[local].write(y0v);
        y1[local].write(y1v);
        y2[local].write(y2v);
        y3[local].write(y3v);
        if VAR {
            let [e0, e1, e2, e3] = errors.as_mut().unwrap();
            e0[local].write(e0v);
            e1[local].write(e1v);
            e2[local].write(e2v);
            e3[local].write(e3v);
        }
    }
}

/// 4-frame tile for intensity (fast or strict) and strict variance: each
/// frame with exactly the lanes and reduction order of `row` for the same
/// `FAST`/`VAR`. Fast math with variance uses `row_batch4_fast_var` instead.
#[inline(always)]
fn row_batch4<
    I: PixelIndex,
    S: FrameTile,
    const FAST: bool,
    const VAR: bool,
    const WEIGHT: bool,
>(
    start: usize,
    end: usize,
    cols: &[I],
    weights: &[f64],
    source: S,
) -> ([f64; 4], [f64; 4]) {
    let mut s = [[0.0f64; 4]; 4];
    let mut v = [[0.0f64; 4]; 4];
    let mut k = start;
    // SAFETY: `PreparedCsr::new` checks row_ptr/weights against col_idx, and
    // the callers of `tile_rows` guarantee that `cols` stay within `source`
    // (`check_pixels` for separate frames, the strip's pixel list for
    // gathered ones).
    unsafe {
        macro_rules! visit {
            ($lane:expr, $at:expr) => {{
                let lane = $lane;
                let j = cols.get_unchecked($at).pixel();
                let x = source.load(j);
                if WEIGHT {
                    let w = *weights.get_unchecked($at);
                    for f in 0..4 {
                        s[lane][f] = if FAST {
                            madd(w, x[f], s[lane][f])
                        } else {
                            s[lane][f] + w * x[f]
                        };
                    }
                    if VAR {
                        let w2 = w * w;
                        for f in 0..4 {
                            let xp = x[f].max(0.0);
                            v[lane][f] = if FAST {
                                madd(w2, xp, v[lane][f])
                            } else {
                                v[lane][f] + w2 * xp
                            };
                        }
                    }
                } else {
                    for f in 0..4 {
                        s[lane][f] += x[f];
                    }
                    if VAR {
                        for f in 0..4 {
                            v[lane][f] += x[f].max(0.0);
                        }
                    }
                }
            }};
        }
        if FAST {
            while k + 4 <= end {
                for lane in 0..4 {
                    visit!(lane, k + lane);
                }
                k += 4;
            }
            for lane in 0..end - k {
                visit!(lane, k + lane);
            }
        } else {
            while k < end {
                visit!(0, k);
                k += 1;
            }
        }
    }
    let reduce = |a: [[f64; 4]; 4]| -> [f64; 4] {
        if FAST {
            std::array::from_fn(|f| (a[0][f] + a[1][f]) + (a[2][f] + a[3][f]))
        } else {
            a[0]
        }
    };
    (reduce(s), reduce(v))
}

/// Signal and Poisson variance (`max(x, 0)`) of four frames in one pass over
/// a CSR row. Each frame keeps exactly the lanes, per-lane operations and
/// reduction order of `row::<FAST = true, SIGNAL = true, VAR = true>`:
/// entry `k` of a row goes to lane `(k - start) % 4` (the remainder to lanes
/// 0, 1, 2), and the lanes reduce as `(l0 + l1) + (l2 + l3)`.
/// Only the number of frames gathered per table pass changes.
///
/// Layout: one 8-wide accumulator per lane, `[signal f0..f3, variance
/// f0..f3]`, updated as `acc[i] = madd(ww[i], xx[i], acc[i])` with
/// `ww = [w; 4] ++ [w*w; 4]` and `xx = x ++ max(x, 0)`. One uniform 8-wide
/// operation is meant to let the compiler keep each lane in vector registers.
/// Observed during development (not guaranteed by anything here): compiled for
/// x86-64-v3 (AVX2+FMA), this kernel used only packed `vfmadd` and no stack
/// spills, whereas the old two-`[[f64; 4]; 4]` form spilled, the register
/// pressure once given as the reason to exclude this combination from tiling.
/// Only Apple M4 speed was measured. Lanes are named variables, and the remainder uses
/// constant lanes, so no accumulator is indexed dynamically. Strict
/// arithmetic keeps `row_batch4`: one accumulator lane per frame gains
/// nothing from this layout and measured slower with it on Apple M4.
#[inline(always)]
fn row_batch4_fast_var<I: PixelIndex, S: FrameTile, const WEIGHT: bool>(
    start: usize,
    end: usize,
    cols: &[I],
    weights: &[f64],
    source: S,
) -> ([f64; 4], [f64; 4]) {
    let zero = [0.0f64; 8];
    let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
    let mut k = start;
    // SAFETY: `PreparedCsr::new` checks row_ptr/weights against col_idx, and
    // the callers of `tile_rows` guarantee that `cols` stay within `source`
    // (`check_pixels` for separate frames, the strip's pixel list for
    // gathered ones).
    unsafe {
        macro_rules! visit {
            ($acc:ident, $at:expr) => {{
                let at = $at;
                let j = cols.get_unchecked(at).pixel();
                let x = source.load(j);
                // `f64::max` allows LLVM's SLP vectorizer to pair variance
                // accumulators in NEON registers with zero spills on AArch64;
                // `if x > 0.0 { x } else { 0.0 }` breaks pairing and spills.
                let xx = [
                    x[0],
                    x[1],
                    x[2],
                    x[3],
                    x[0].max(0.0),
                    x[1].max(0.0),
                    x[2].max(0.0),
                    x[3].max(0.0),
                ];
                $acc = if WEIGHT {
                    let w = *weights.get_unchecked(at);
                    let w2 = w * w;
                    let ww = [w, w, w, w, w2, w2, w2, w2];
                    std::array::from_fn(|i| madd(ww[i], xx[i], $acc[i]))
                } else {
                    std::array::from_fn(|i| $acc[i] + xx[i])
                };
            }};
        }
        while k + 4 <= end {
            visit!(a0, k);
            visit!(a1, k + 1);
            visit!(a2, k + 2);
            visit!(a3, k + 3);
            k += 4;
        }
        if k < end {
            visit!(a0, k);
        }
        if k + 1 < end {
            visit!(a1, k + 1);
        }
        if k + 2 < end {
            visit!(a2, k + 2);
        }
    }
    let total: [f64; 8] = std::array::from_fn(|i| (a0[i] + a1[i]) + (a2[i] + a3[i]));
    (
        [total[0], total[1], total[2], total[3]],
        [total[4], total[5], total[6], total[7]],
    )
}

#[cfg(test)]
#[path = "prepared_tests.rs"]
mod tests;

#[cfg(test)]
mod explicit_variance_tests {
    use super::*;

    #[test]
    fn fractional_variance_uses_squared_weights_and_respects_mask() {
        let lut = Prepared2d::new(Lut2d {
            row_ptr: vec![0, 2, 3],
            col_idx: vec![0, 1, 0],
            values: Some(vec![0.25, 0.5, 0.75]),
            n_tth: 2,
            n_azimuthal: 1,
        });
        let r = lut.raw2d_with_variances(&[-4.0, 2.0], &[9.0, 25.0], Some(&[0, 1]), &[2.0, 4.0]);
        assert_eq!(r.sum_signal, [-1.0, -3.0]);
        assert_eq!(r.sum_norm, [0.5, 1.5]);
        assert_eq!(r.sum_variance.unwrap(), [0.5625, 5.0625]);
        assert_eq!(r.count, [0.25, 0.75]);
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    #[should_panic(expected = "lookup table addresses 6 pixels but the image has only 4")]
    fn fixed_intensity_rejects_an_image_shorter_than_its_table() {
        table().integrate::<true, false>(&[2.; 4], None, &[1.; 6]);
    }

    #[test]
    #[should_panic(expected = "lookup table pixel index is too large")]
    fn rejects_an_overflowing_pixel_bound_in_release_too() {
        Prepared2d::new(Lut2d {
            row_ptr: vec![0, 1],
            col_idx: vec![usize::MAX],
            values: None,
            n_tth: 1,
            n_azimuthal: 1,
        });
    }

    fn table() -> Prepared2d {
        // Addresses pixels 0..=5.
        Prepared2d::new(Lut2d {
            row_ptr: vec![0, 2, 4],
            col_idx: vec![0, 5, 1, 3],
            values: Some(vec![0.5; 4]),
            n_tth: 2,
            n_azimuthal: 1,
        })
    }

    #[test]
    fn integrates_arrays_that_cover_the_table() {
        for fast in [false, true] {
            let (y, _) = if fast {
                table().integrate::<true, false>(&[2.0; 6], None, &[1.0; 6])
            } else {
                table().integrate::<false, false>(&[2.0; 6], None, &[1.0; 6])
            };
            assert_eq!(y, [2.0, 2.0]);
        }
    }

    #[test]
    #[should_panic(expected = "lookup table addresses 6 pixels but the image has only 4")]
    fn rejects_an_image_shorter_than_the_table() {
        table().integrate::<true, false>(&[2.0; 4], None, &[1.0; 6]);
    }

    #[test]
    #[should_panic(expected = "lookup table addresses 6 pixels but the normalization has only 4")]
    fn rejects_a_normalization_shorter_than_the_table() {
        table().integrate::<false, false>(&[2.0; 6], None, &[1.0; 4]);
    }

    #[test]
    #[should_panic(expected = "lookup table addresses 6 pixels but the mask has only 4")]
    fn rejects_a_mask_shorter_than_the_table() {
        let mut table = table();
        table.set_mask_mode(MaskMode::Dynamic);
        table.raw2d::<false, false>(&[2.0; 6], Some(&[0; 4]), &[1.0; 6]);
    }

    #[test]
    #[should_panic(expected = "row pointers")]
    fn rejects_row_pointers_beyond_the_column_indices() {
        Prepared2d::new(Lut2d {
            row_ptr: vec![0, 9],
            col_idx: vec![0, 1],
            values: None,
            n_tth: 1,
            n_azimuthal: 1,
        });
    }
}

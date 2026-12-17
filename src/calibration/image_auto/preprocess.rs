//! Step 1 & 2: Valid-pixel masking, background subtraction, local noise grid,
//! and robust peak extraction.

use std::collections::VecDeque;

use rayon::prelude::*;

use super::super::massif::gaussian_blur;

// ---------- Step 1: Automatic valid-pixel mask ----------

fn subsample_median_and_mad(values: &[f64], predicate: impl Fn(f64) -> bool) -> (f64, f64) {
    let step = (values.len() / 16_384).max(1);
    let mut sample: Vec<f64> = values
        .iter()
        .step_by(step)
        .copied()
        .filter(|&v| predicate(v))
        .collect();
    if sample.is_empty() {
        return (0.0, 0.0);
    }
    let mid = sample.len() / 2;
    sample.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = sample[mid];
    let mut dev: Vec<f64> = sample.iter().map(|&v| (v - med).abs()).collect();
    dev.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    (med, 1.4826 * dev[mid])
}

pub(super) fn build_valid_mask(
    image: &[f64],
    user_mask: Option<&[bool]>,
    dim1: usize,
    dim2: usize,
    explicit_upper_limit: Option<f64>,
) -> (Vec<bool>, f64, f64) {
    let n = dim1 * dim2;
    // Auto-detect flat-topped hardware saturation plateaus at any bit depth
    // (12-bit 4095, 14-bit 16383, 16-bit 65535, 20-bit, or dark-subtracted
    // ceilings) when the caller did not pass an explicit `intensity_limit`.
    // Skips user-masked pixels and requires >= 8 cardinally-adjacent pixel
    // pairs near `max_v` (`>= 0.995 * max_v`, `|v - nb| <= 0.005 * max_v`) so
    // unsaturated bright 32-bit/summed powder rings are not falsely masked.
    let upper_limit = match explicit_upper_limit {
        Some(lim) => lim,
        None => {
            let max_v = (0..n)
                .into_par_iter()
                .filter_map(|k| {
                    if user_mask.is_some_and(|m| m[k]) {
                        return None;
                    }
                    let v = image[k];
                    (v.is_finite() && v < 4.0e9).then_some(v)
                })
                .reduce(|| 0.0_f64, f64::max);
            if max_v >= 4_000.0 && dim1 >= 2 && dim2 >= 2 {
                let sat_thresh = 0.995 * max_v;
                let flat_eps = 0.005 * max_v;
                let flat_pairs: usize = (0..dim1)
                    .into_par_iter()
                    .map(|i| {
                        let row = i * dim2;
                        let mut pairs = 0usize;
                        for j in 0..dim2 {
                            let idx = row + j;
                            if user_mask.is_some_and(|m| m[idx]) {
                                continue;
                            }
                            let v = image[idx];
                            if v.is_finite() && v < 4.0e9 && v >= sat_thresh {
                                if j + 1 < dim2
                                    && !user_mask.is_some_and(|m| m[idx + 1])
                                    && (v - image[idx + 1]).abs() <= flat_eps
                                {
                                    pairs += 1;
                                }
                                if i + 1 < dim1
                                    && !user_mask.is_some_and(|m| m[idx + dim2])
                                    && (v - image[idx + dim2]).abs() <= flat_eps
                                {
                                    pairs += 1;
                                }
                            }
                        }
                        pairs
                    })
                    .sum();
                if flat_pairs >= 8 {
                    0.995 * max_v
                } else {
                    4.0e9
                }
            } else {
                4.0e9
            }
        }
    };
    let (p50_finite, sigma_finite) =
        subsample_median_and_mad(image, |v| v.is_finite() && v < upper_limit);
    let (p50_pos, _) =
        subsample_median_and_mad(image, |v| v.is_finite() && v > 0.0 && v < upper_limit);

    // Positive-baseline images (e.g. photon-counting Pilatus/Eiger or CCD with dark offset)
    // use negative values as sentinel gap/bad-pixel markers (-1, -2). Dark-subtracted float
    // images have background noise fluctuating around 0, so we only mask extreme negative
    // outliers or contiguous exact -1/-2 gap lines there.
    let positive_baseline = p50_finite > 5.0 && (p50_finite - 4.0 * sigma_finite) > 0.0;
    let neg_outlier_floor = p50_finite - 10.0 * sigma_finite.max(1.0);
    let mask_zero_border = p50_pos > 20.0;

    let mut valid = vec![true; n];
    for idx in 0..n {
        if let Some(m) = user_mask
            && m[idx]
        {
            valid[idx] = false;
            continue;
        }
        let v = image[idx];
        if !v.is_finite() || v >= upper_limit {
            valid[idx] = false;
            continue;
        }
        if positive_baseline {
            if v < 0.0 {
                valid[idx] = false;
            }
        } else if v < neg_outlier_floor
            || ((v == -1.0 || v == -2.0) && has_same_cardinal_neighbor(image, dim1, dim2, idx, v))
        {
            valid[idx] = false;
        }
    }

    // Automatically detect internal exact-zero module gap rows/columns (e.g.
    // Pilatus/Eiger/Jungfrau gaps encoded as 0.0 rather than -1.0) on images
    // with a positive background baseline. Single row-major pass for cache locality.
    if p50_pos > 10.0 && dim1 >= 32 && dim2 >= 32 {
        let row_zero_thresh = (dim2 * 3) / 4;
        let col_zero_thresh = (dim1 * 3) / 4;
        let mut gap_rows = vec![false; dim1];
        let mut col_zeros = vec![0usize; dim2];
        for i in 0..dim1 {
            let row = i * dim2;
            let mut zc = 0usize;
            for j in 0..dim2 {
                if image[row + j] == 0.0 {
                    zc += 1;
                    col_zeros[j] += 1;
                }
            }
            if zc >= row_zero_thresh {
                gap_rows[i] = true;
            }
        }
        let gap_cols: Vec<bool> = col_zeros
            .into_iter()
            .map(|c| c >= col_zero_thresh)
            .collect();
        for i in 0..dim1 {
            if gap_rows[i] {
                let lo = i.saturating_sub(1);
                let hi = (i + 1).min(dim1 - 1);
                for ii in lo..=hi {
                    let row = ii * dim2;
                    for j in 0..dim2 {
                        valid[row + j] = false;
                    }
                }
            }
        }
        for j in 0..dim2 {
            if gap_cols[j] {
                let lo = j.saturating_sub(1);
                let hi = (j + 1).min(dim2 - 1);
                for i in 0..dim1 {
                    let row = i * dim2;
                    for jj in lo..=hi {
                        valid[row + jj] = false;
                    }
                }
            }
        }
    }

    // Flood-fill exact-zero regions connected to the image border (e.g. MarCCD circular
    // active-area corners) and dilate by 1 px so no partial-zero rim stays valid.
    if mask_zero_border {
        let mut border_zero = vec![false; n];
        let mut queue: VecDeque<usize> = VecDeque::new();
        for j in 0..dim2 {
            for &idx in &[j, (dim1 - 1) * dim2 + j] {
                if image[idx] == 0.0 && !border_zero[idx] {
                    border_zero[idx] = true;
                    queue.push_back(idx);
                }
            }
        }
        for i in 1..(dim1 - 1) {
            for &idx in &[i * dim2, i * dim2 + dim2 - 1] {
                if image[idx] == 0.0 && !border_zero[idx] {
                    border_zero[idx] = true;
                    queue.push_back(idx);
                }
            }
        }
        while let Some(p) = queue.pop_front() {
            let i = p / dim2;
            let j = p % dim2;
            let nbrs = [
                (i > 0).then(|| p - dim2),
                (i + 1 < dim1).then(|| p + dim2),
                (j > 0).then(|| p - 1),
                (j + 1 < dim2).then(|| p + 1),
            ];
            for q in nbrs.into_iter().flatten() {
                if image[q] == 0.0 && !border_zero[q] {
                    border_zero[q] = true;
                    queue.push_back(q);
                }
            }
        }
        for i in 0..dim1 {
            let row = i * dim2;
            for j in 0..dim2 {
                let idx = row + j;
                if border_zero[idx] {
                    valid[idx] = false;
                    // 1-px dilation around border-zero regions.
                    if i > 0 {
                        valid[idx - dim2] = false;
                    }
                    if i + 1 < dim1 {
                        valid[idx + dim2] = false;
                    }
                    if j > 0 {
                        valid[idx - 1] = false;
                    }
                    if j + 1 < dim2 {
                        valid[idx + 1] = false;
                    }
                }
            }
        }
    }

    let valid_median = {
        let step = (n / 16_384).max(1);
        let mut sample = Vec::with_capacity(16_384);
        let mut k = 0;
        while k < n {
            if valid[k] {
                sample.push(image[k]);
            }
            k += step;
        }
        if sample.is_empty() {
            0.0
        } else {
            let mid = sample.len() / 2;
            sample.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            sample[mid]
        }
    };

    (valid, valid_median, upper_limit)
}

#[inline]
fn has_same_cardinal_neighbor(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    idx: usize,
    val: f64,
) -> bool {
    let i = idx / dim2;
    let j = idx % dim2;
    (i > 0 && image[idx - dim2] == val)
        || (i + 1 < dim1 && image[idx + dim2] == val)
        || (j > 0 && image[idx - 1] == val)
        || (j + 1 < dim2 && image[idx + 1] == val)
}

/// Check whether all pixels within `±margin` of `(i, j)` are valid.
#[inline]
fn neighborhood_valid(
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    i: usize,
    j: usize,
    margin: usize,
) -> bool {
    if i < margin || j < margin || i + margin >= dim1 || j + margin >= dim2 {
        return false;
    }
    for di in (i - margin)..=(i + margin) {
        let row = di * dim2;
        for dj in (j - margin)..=(j + margin) {
            if !valid[row + dj] {
                return false;
            }
        }
    }
    true
}

// ---------- Step 2: Robust image-wide peak extraction ----------

/// 1D horizontal sliding-window box blur (`f32` storage, `f64` accumulator)
/// with clamp-to-edge boundaries. Strictly O(1) per pixel regardless of
/// `radius`, parallelized across rows.
fn box_blur_horizontal_f32(src: &[f32], dst: &mut [f32], dim1: usize, dim2: usize, radius: usize) {
    if dim1 == 0 || dim2 == 0 {
        return;
    }
    let w = 2 * radius + 1;
    let inv_w = 1.0 / w as f64;
    dst.par_chunks_mut(dim2)
        .enumerate()
        .for_each(|(i, out_row)| {
            let in_row = &src[i * dim2..(i + 1) * dim2];
            let mut acc = in_row[0] as f64 * (radius + 1) as f64;
            for k in 1..=radius {
                acc += in_row[k.min(dim2 - 1)] as f64;
            }
            let last = dim2 - 1;
            for x in 0..dim2 {
                out_row[x] = (acc * inv_w) as f32;
                let add_idx = (x + radius + 1).min(last);
                let sub_idx = x.saturating_sub(radius);
                acc += in_row[add_idx] as f64 - in_row[sub_idx] as f64;
            }
        });
}

/// Cache-friendly tiled parallel transpose `(dim1 × dim2) -> (dim2 × dim1)`.
fn transpose_f32(src: &[f32], dst: &mut [f32], dim1: usize, dim2: usize) {
    const TILE: usize = 32;
    dst.par_chunks_mut(TILE * dim1)
        .enumerate()
        .for_each(|(tile_j, dst_strip)| {
            let j0 = tile_j * TILE;
            let j_end = (j0 + TILE).min(dim2);
            for i0 in (0..dim1).step_by(TILE) {
                let i_end = (i0 + TILE).min(dim1);
                for i in i0..i_end {
                    let src_row = i * dim2;
                    for j in j0..j_end {
                        dst_strip[(j - j0) * dim1 + i] = src[src_row + j];
                    }
                }
            }
        });
}

/// Fast, low-memory 3-pass separable box blur (`f32`, reusing 2 scratch buffers)
/// approximating a Gaussian of standard deviation `sigma`.
pub(super) fn fast_gaussian_blur_bg_f32(
    src: &[f32],
    dim1: usize,
    dim2: usize,
    sigma: f64,
) -> Vec<f32> {
    let r = ((sigma * sigma + 0.25).sqrt() - 0.5).round().max(1.0) as usize;
    let n = dim1 * dim2;
    let mut a = vec![0.0_f32; n];
    let mut b = vec![0.0_f32; n];

    // 3 horizontal passes: src -> a -> b -> a
    box_blur_horizontal_f32(src, &mut a, dim1, dim2, r);
    box_blur_horizontal_f32(&a, &mut b, dim1, dim2, r);
    box_blur_horizontal_f32(&b, &mut a, dim1, dim2, r);

    // Transpose a -> b, run 3 horizontal passes on columns (b -> a -> b -> a), transpose a -> b.
    transpose_f32(&a, &mut b, dim1, dim2);
    box_blur_horizontal_f32(&b, &mut a, dim2, dim1, r);
    box_blur_horizontal_f32(&a, &mut b, dim2, dim1, r);
    box_blur_horizontal_f32(&b, &mut a, dim2, dim1, r);
    transpose_f32(&a, &mut b, dim2, dim1);
    b
}

/// Select up to `max_peaks` strongest peaks while guaranteeing spatial
/// representation across an `8×8` detector tile grid for genuinely strong
/// peaks (`>= tile_min_score`), so bright inner rings or single-crystal spots
/// cannot starve fainter outer rings without filling empty tiles with noise.
fn select_spatially_balanced_peaks(
    mut candidates: Vec<(f64, f64, f64)>,
    dim1: usize,
    dim2: usize,
    max_peaks: usize,
    tile_min_score: f64,
) -> Vec<(f64, f64)> {
    candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
    if candidates.len() <= max_peaks {
        return candidates.into_iter().map(|(d1, d2, _)| (d1, d2)).collect();
    }

    const TILES: usize = 8;
    let per_tile_quota = (max_peaks / (TILES * TILES)).max(16);
    let mut tile_counts = [0usize; TILES * TILES];
    let mut selected = Vec::with_capacity(max_peaks);
    let mut overflow = Vec::new();

    for &(d1, d2, score) in &candidates {
        let ti = ((d1 / dim1 as f64) * TILES as f64).clamp(0.0, (TILES - 1) as f64) as usize;
        let tj = ((d2 / dim2 as f64) * TILES as f64).clamp(0.0, (TILES - 1) as f64) as usize;
        let t = ti * TILES + tj;
        if score >= tile_min_score && tile_counts[t] < per_tile_quota && selected.len() < max_peaks
        {
            tile_counts[t] += 1;
            selected.push((d1, d2, score));
        } else {
            overflow.push((d1, d2, score));
        }
    }

    let remaining = max_peaks.saturating_sub(selected.len());
    selected.extend(overflow.into_iter().take(remaining));
    selected.sort_by(|a, b| b.2.total_cmp(&a.2));
    selected.into_iter().map(|(d1, d2, _)| (d1, d2)).collect()
}

/// Coarse `8×8` spatially-varying residual noise model (`med`, `sigma`) with
/// bilinear interpolation across tile centers. Prevents bright/noisy regions
/// near an off-center beam from inflating the threshold and blinding fainter
/// sections of the same Debye–Scherrer ring.
pub(super) struct LocalNoiseGrid {
    dim1: usize,
    dim2: usize,
    med: [f64; 64],
    sigma: [f64; 64],
    sigma_unclamped: [f64; 64],
    valid_tiles: usize,
    tile_valid: [bool; 64],
}

impl LocalNoiseGrid {
    const TILES: usize = 8;

    fn build(
        residual: &[f64],
        valid: &[bool],
        dim1: usize,
        dim2: usize,
        global_med: f64,
        global_sigma: f64,
    ) -> Self {
        let mut buckets: Vec<Vec<f64>> = (0..64).map(|_| Vec::with_capacity(512)).collect();
        // 2D-strided sampling (~180×180 grid) so every tile is sampled evenly
        // across both rows and columns (avoids 1D-stride column aliasing on
        // power-of-two detectors like 2048×2048 or 4096×4096).
        let row_step = (dim1 / 180).max(1);
        let col_step = (dim2 / 180).max(1);
        let mut i = 0;
        while i < dim1 {
            let ti = ((i * Self::TILES) / dim1.max(1)).min(Self::TILES - 1);
            let row_off = i * dim2;
            let mut j = 0;
            while j < dim2 {
                let k = row_off + j;
                if valid[k] {
                    let tj = ((j * Self::TILES) / dim2.max(1)).min(Self::TILES - 1);
                    buckets[ti * Self::TILES + tj].push(residual[k]);
                }
                j += col_step;
            }
            i += row_step;
        }

        let use_local = dim1.min(dim2) >= 768;
        let sigma_lo = 0.65 * global_sigma;
        let sigma_lo_raw = 0.30 * global_sigma;
        let sigma_hi = 2.5 * global_sigma;
        let mut med = [global_med; 64];
        let mut sigma = [global_sigma; 64];
        let mut sigma_unclamped = [global_sigma; 64];
        let mut tile_valid = [false; 64];
        let mut valid_tiles = 0usize;

        for t in 0..64 {
            let b = &mut buckets[t];
            if b.len() >= 24 {
                tile_valid[t] = true;
                valid_tiles += 1;
                if use_local {
                    let mid = b.len() / 2;
                    b.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    let m = b[mid];
                    let mut dev: Vec<f64> = b.iter().map(|&v| (v - m).abs()).collect();
                    dev.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                    let raw_s = 1.4826 * dev[mid];
                    med[t] = m;
                    sigma[t] = raw_s.clamp(sigma_lo, sigma_hi);
                    sigma_unclamped[t] = raw_s.clamp(sigma_lo_raw, sigma_hi);
                }
            }
        }

        Self {
            dim1,
            dim2,
            med,
            sigma,
            sigma_unclamped,
            valid_tiles: valid_tiles.max(1),
            tile_valid,
        }
    }

    /// Bilinearly interpolated `(med, sigma)` at pixel `(i, j)`.
    #[inline]
    pub(super) fn at(&self, i: f64, j: f64) -> (f64, f64) {
        self.interp(i, j, &self.sigma)
    }

    /// Bilinearly interpolated `(med, sigma_unclamped)` at pixel `(i, j)` for
    /// known-geometry outer-ring extension into quiet detector regions.
    #[inline]
    pub(super) fn at_unclamped(&self, i: f64, j: f64) -> (f64, f64) {
        self.interp(i, j, &self.sigma_unclamped)
    }

    #[inline]
    fn interp(&self, i: f64, j: f64, sig_grid: &[f64; 64]) -> (f64, f64) {
        let fy = (i / self.dim1.max(1) as f64) * Self::TILES as f64 - 0.5;
        let fx = (j / self.dim2.max(1) as f64) * Self::TILES as f64 - 0.5;
        let fy = fy.clamp(0.0, (Self::TILES - 1) as f64);
        let fx = fx.clamp(0.0, (Self::TILES - 1) as f64);
        let y0 = fy.floor() as usize;
        let x0 = fx.floor() as usize;
        let y1 = (y0 + 1).min(Self::TILES - 1);
        let x1 = (x0 + 1).min(Self::TILES - 1);
        let wy = fy - y0 as f64;
        let wx = fx - x0 as f64;

        let i00 = y0 * Self::TILES + x0;
        let i01 = y0 * Self::TILES + x1;
        let i10 = y1 * Self::TILES + x0;
        let i11 = y1 * Self::TILES + x1;

        let m_top = self.med[i00] * (1.0 - wx) + self.med[i01] * wx;
        let m_bot = self.med[i10] * (1.0 - wx) + self.med[i11] * wx;
        let s_top = sig_grid[i00] * (1.0 - wx) + sig_grid[i01] * wx;
        let s_bot = sig_grid[i10] * (1.0 - wx) + sig_grid[i11] * wx;
        (
            m_top * (1.0 - wy) + m_bot * wy,
            s_top * (1.0 - wy) + s_bot * wy,
        )
    }

    #[inline]
    fn tile_index(&self, d1: f64, d2: f64) -> usize {
        let ti = ((d1 / self.dim1.max(1) as f64) * Self::TILES as f64)
            .clamp(0.0, (Self::TILES - 1) as f64) as usize;
        let tj = ((d2 / self.dim2.max(1) as f64) * Self::TILES as f64)
            .clamp(0.0, (Self::TILES - 1) as f64) as usize;
        ti * Self::TILES + tj
    }
}

pub(super) fn compute_residual_and_noise(
    image: &[f64],
    valid: &[bool],
    dim1: usize,
    dim2: usize,
) -> (Vec<f64>, Vec<f64>, LocalNoiseGrid, f64) {
    let n = dim1 * dim2;
    // Mask-aware normalized convolution: multiply by validity mask, blur both
    // signal and mask, then divide. Buffers are dropped promptly and the large
    // background blur runs sequentially in f32 (each blur already saturates
    // all Rayon threads) to keep peak RSS low on 4096×4096 detectors.
    let (smooth, bg_mask_f32): (Vec<f64>, Vec<f32>) = {
        let masked_img: Vec<f64> = image
            .par_iter()
            .zip(valid.par_iter())
            .map(|(&v, &ok)| if ok { v } else { 0.0 })
            .collect();
        let smooth_num = gaussian_blur(&masked_img, dim1, dim2, 0.8);
        drop(masked_img);

        let mask_f64: Vec<f64> = valid
            .par_iter()
            .map(|&ok| if ok { 1.0 } else { 0.0 })
            .collect();
        let smooth_den = gaussian_blur(&mask_f64, dim1, dim2, 0.8);
        drop(mask_f64);

        let mut smooth_out = vec![0.0_f64; n];
        let mut bg_mask = vec![0.0_f32; n];
        smooth_out
            .par_iter_mut()
            .zip(bg_mask.par_iter_mut())
            .enumerate()
            .for_each(|(k, (s, m))| {
                if valid[k] && smooth_den[k] > 0.25 {
                    *s = smooth_num[k] / smooth_den[k];
                    *m = 1.0_f32;
                }
            });
        (smooth_out, bg_mask)
    };

    let sigma_bg = (dim1.max(dim2) as f64 / 80.0).clamp(6.0, 20.0);
    let residual: Vec<f64> = {
        let smooth_f32: Vec<f32> = smooth.par_iter().map(|&v| v as f32).collect();
        let bg_num = fast_gaussian_blur_bg_f32(&smooth_f32, dim1, dim2, sigma_bg);
        drop(smooth_f32);
        let bg_den = fast_gaussian_blur_bg_f32(&bg_mask_f32, dim1, dim2, sigma_bg);
        drop(bg_mask_f32);

        smooth
            .par_iter()
            .zip(bg_num.par_iter())
            .zip(bg_den.par_iter())
            .zip(valid.par_iter())
            .map(|(((&s, &bn), &bd), &ok)| {
                if ok && bd > 0.15 {
                    s - (bn / bd) as f64
                } else {
                    0.0
                }
            })
            .collect()
    };

    // Robust median and MAD of residual over valid pixels (subsampled).
    let step = (n / 32_768).max(1);
    let mut r_sample = Vec::with_capacity(32_768);
    let mut k = 0;
    while k < n {
        if valid[k] {
            r_sample.push(residual[k]);
        }
        k += step;
    }
    if r_sample.is_empty() {
        let noise = LocalNoiseGrid::build(&residual, valid, dim1, dim2, 0.0, 0.0);
        return (smooth, residual, noise, 0.0);
    }
    let mid = r_sample.len() / 2;
    r_sample.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med_r = r_sample[mid];

    let mut abs_dev: Vec<f64> = r_sample.iter().map(|&v| (v - med_r).abs()).collect();
    abs_dev.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let mut sigma_r = 1.4826 * abs_dev[mid];
    if sigma_r < 1e-12 {
        let mean_r = r_sample.iter().sum::<f64>() / r_sample.len() as f64;
        let var_r = r_sample
            .iter()
            .map(|&v| (v - mean_r) * (v - mean_r))
            .sum::<f64>()
            / r_sample.len() as f64;
        sigma_r = var_r.sqrt();
    }
    let noise = LocalNoiseGrid::build(&residual, valid, dim1, dim2, med_r, sigma_r);
    (smooth, residual, noise, sigma_r)
}

pub(super) fn extract_robust_peaks(
    image: &[f64],
    valid: &[bool],
    _valid_median: f64,
    dim1: usize,
    dim2: usize,
    max_peaks: usize,
    peak_threshold_sigma: Option<f64>,
) -> (Vec<(f64, f64)>, Vec<f64>, LocalNoiseGrid, f64, f64) {
    let (smooth, residual, noise, sigma_r) = compute_residual_and_noise(image, valid, dim1, dim2);
    if sigma_r < 1e-12 {
        return (Vec::new(), residual, noise, 0.0, 3.5);
    }
    let (peaks, used_sigma) = scan_robust_peaks(
        image,
        &smooth,
        &residual,
        &noise,
        sigma_r,
        valid,
        dim1,
        dim2,
        max_peaks,
        peak_threshold_sigma,
    );
    (peaks, residual, noise, sigma_r, used_sigma)
}

pub(super) fn scan_robust_peaks(
    image: &[f64],
    smooth: &[f64],
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    max_peaks: usize,
    peak_threshold_sigma: Option<f64>,
) -> (Vec<(f64, f64)>, f64) {
    let n = dim1 * dim2;

    // Estimate raw (unsmoothed) pixel noise σ from |image - smooth| MAD so
    // isolated single-pixel hot-pixel rejection scales with raw noise rather
    // than the ~3× smaller smoothed residual σ.
    let step = (n / 32_768).max(1);
    let mut raw_dev = Vec::with_capacity(32_768);
    let mut k = 0;
    while k < n {
        if valid[k] {
            raw_dev.push((image[k] - smooth[k]).abs());
        }
        k += step;
    }
    let sigma_raw = if !raw_dev.is_empty() {
        let rmid = raw_dev.len() / 2;
        raw_dev.select_nth_unstable_by(rmid, |a, b| a.total_cmp(b));
        (1.4826 * raw_dev[rmid]).max(sigma_r)
    } else {
        sigma_r
    };

    // Treat `peak_threshold_sigma` (e.g. 3.0 forwarded from a GUI) as the
    // starting point for uniformity-guided threshold adaptation: scan once at
    // `scan_floor` using locally normalized SNR `(res - med_loc) / sigma_loc`,
    // then select the cleanest threshold that gives uniform tile coverage
    // without flooding into the noise floor.
    let s0 = match peak_threshold_sigma {
        Some(s) if s.is_finite() => s.clamp(1.5, 20.0),
        _ => 3.5,
    };
    let scan_floor = (s0 * 0.55).clamp(1.8, s0);

    let valid_margin: usize = if dim1.min(dim2) >= 128 { 3 } else { 2 };
    let nms_r: isize = if dim1.max(dim2) >= 900 { 2 } else { 1 };
    let border = valid_margin.max(nms_r as usize);
    let row_end = dim1.saturating_sub(border);
    let col_end = dim2.saturating_sub(border);

    let all_candidates: Vec<(f64, f64, f64)> = (border..row_end)
        .into_par_iter()
        .flat_map_iter(|i| {
            let row = i * dim2;
            let i_f = i as f64;
            let mut row_cands = Vec::new();
            for j in border..col_end {
                let idx = row + j;
                let res_v = residual[idx];
                let (m_loc, s_loc) = noise.at(i_f, j as f64);
                let local_snr = (res_v - m_loc) / s_loc;
                if local_snr <= scan_floor {
                    continue;
                }
                if !neighborhood_valid(valid, dim1, dim2, i, j, valid_margin) {
                    continue;
                }
                // Reject isolated single-pixel hot pixels / cosmic rays:
                // require both a huge raw excess (> 12σ_raw) AND that even
                // the single brightest 8-neighbor sits near background
                // (< 12% of the center excess). Preserves real Pilatus
                // 1-px Bragg spots (which extend along the ring azimuth).
                let local_bg = smooth[idx] - res_v;
                let raw_ex = image[idx] - local_bg;
                if raw_ex > 12.0 * sigma_raw {
                    let mut n_max1 = f64::NEG_INFINITY;
                    for di in -1isize..=1 {
                        let nr = (i as isize + di) as usize * dim2;
                        for dj in -1isize..=1 {
                            if di == 0 && dj == 0 {
                                continue;
                            }
                            let nv = image[nr + (j as isize + dj) as usize];
                            if nv > n_max1 {
                                n_max1 = nv;
                            }
                        }
                    }
                    if (n_max1 - local_bg).max(0.0) < 0.12 * raw_ex {
                        continue;
                    }
                }

                let v = smooth[idx];
                let mut is_max = true;
                'nbr: for di in -nms_r..=nms_r {
                    let nr = (i as isize + di) as usize * dim2;
                    for dj in -nms_r..=nms_r {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let nc = (j as isize + dj) as usize;
                        if smooth[nr + nc] > v {
                            is_max = false;
                            break 'nbr;
                        }
                    }
                }
                if !is_max {
                    continue;
                }
                // Parabolic sub-pixel refinement along row and col.
                let vm_r = smooth[(i - 1) * dim2 + j];
                let vp_r = smooth[(i + 1) * dim2 + j];
                let denom_r = vm_r - 2.0 * v + vp_r;
                let off_r = if denom_r.abs() > 1e-12 {
                    (0.5 * (vm_r - vp_r) / denom_r).clamp(-0.5, 0.5)
                } else {
                    0.0
                };

                let vm_c = smooth[idx - 1];
                let vp_c = smooth[idx + 1];
                let denom_c = vm_c - 2.0 * v + vp_c;
                let off_c = if denom_c.abs() > 1e-12 {
                    (0.5 * (vm_c - vp_c) / denom_c).clamp(-0.5, 0.5)
                } else {
                    0.0
                };

                row_cands.push((i_f + off_r, j as f64 + off_c, local_snr));
            }
            row_cands
        })
        .collect();

    // Evaluate spatial tile coverage & count at a threshold in O(|all_candidates|).
    let eval_sigma = |thr: f64| -> (usize, f64) {
        let mut counts = [0usize; 64];
        let mut total = 0usize;
        for &(d1, d2, snr) in &all_candidates {
            if snr > thr {
                counts[noise.tile_index(d1, d2)] += 1;
                total += 1;
            }
        }
        let occupied = (0..64)
            .filter(|&t| noise.tile_valid[t] && counts[t] >= 2)
            .count();
        (total, occupied as f64 / noise.valid_tiles as f64)
    };

    let noise_cap = (n / 25).max(30_000);
    let (n0, cov0) = eval_sigma(s0);
    let mut used_sigma = s0;

    if n0 > noise_cap {
        // Starting threshold flooded into background noise — step upward until clean.
        for mult in [1.35, 1.75, 2.25] {
            let cand_s = (s0 * mult).min(20.0);
            let (nc, cov) = eval_sigma(cand_s);
            if nc >= 40 && cov >= 0.35 {
                used_sigma = cand_s;
                if nc <= noise_cap {
                    break;
                }
            }
        }
    } else if n0 < 40 || (cov0 < 0.50 && n0 < (n / 400).max(1000)) {
        // Sparse or uneven coverage at `s0` — step downward to pick up fainter
        // ring arcs uniformly without entering the background noise floor.
        let mut best_cov = cov0;
        let mut best_n = n0;
        for mult in [0.80, 0.65, 0.55] {
            let cand_s = (s0 * mult).max(scan_floor);
            if cand_s >= used_sigma - 0.05 {
                continue;
            }
            let (nc, cov) = eval_sigma(cand_s);
            if nc > noise_cap {
                break;
            }
            // Guard against flooding into the background noise floor: a sudden
            // >2.2× jump in peak count relative to `n0` signals random noise
            // peaks rather than missing ring arcs; stop stepping down.
            if n0 >= 40 && nc > (n0 as f64 * 2.2) as usize {
                break;
            }
            if (best_n < 40 && nc > best_n) || (cov >= best_cov + 0.08) {
                used_sigma = cand_s;
                best_cov = cov;
                best_n = nc;
                if best_cov >= 0.60 && best_n >= 200 {
                    break;
                }
            }
        }
    }

    let candidates: Vec<(f64, f64, f64)> = all_candidates
        .into_iter()
        .filter(|&(_, _, snr)| snr > used_sigma)
        .collect();

    let tile_min_score = (used_sigma + 1.5).max(4.5);
    let peaks = select_spatially_balanced_peaks(candidates, dim1, dim2, max_peaks, tile_min_score);
    (peaks, used_sigma)
}

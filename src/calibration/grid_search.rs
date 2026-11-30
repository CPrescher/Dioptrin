#![allow(clippy::too_many_arguments, clippy::type_complexity)]
//! Coarse grid search bootstrap for `auto_calibrate`.
//!
//! Bypasses ellipse fitting entirely. Given a set of peak coordinates and a
//! calibrant, we sample a coarse grid in `(distance, rot1, rot2, poni1, poni2)`
//! and score each candidate by summing Gaussian weights of peak residuals
//! within a 2θ tolerance of the nearest calibrant ring. The grid winner is then handed to L-M
//! refinement which can recover the exact geometry from a reasonable basin.
//!
//! Why this works where ellipse-fit-based bootstraps fail:
//!
//! - On a strip detector or any geometry that shows only short arcs of each
//!   ring, 5-point ellipse RANSAC is numerically degenerate — a 30-px arc fits
//!   many ellipses with very different eccentricities to within tolerance.
//! - The 2θ forward model is well-behaved everywhere on the detector, so a
//!   direct "is this peak near a predicted ring?" score is robust.
//! - Scoring is parallel across grid cells; cost scales with the number of
//!   cells, sampled peaks, and calibrant rings.

use super::calibrant::Calibrant;
use crate::poni::Poni;
use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct GridSearchOptions {
    /// Distance search range in metres, sampled logarithmically.
    pub distance_min: f64,
    pub distance_max: f64,
    pub distance_steps: usize,
    /// Half-range of the rotation grid in radians: rot1, rot2 ∈ [-rot_max, +rot_max].
    pub rot_max: f64,
    pub rot_steps: usize,
    /// PONI hint search radius in pixels (around `(poni_d1_hint_px, poni_d2_hint_px)`).
    pub poni_search_radius_px: f64,
    /// Number of PONI grid points per axis (1 = use hint only).
    pub poni_grid_steps: usize,
    /// 2θ tolerance (radians) — a peak is an "inlier" for a candidate
    /// geometry when its predicted 2θ is within this much of any
    /// calibrant ring.
    pub tolerance_rad: f64,
    /// Cap peaks used for grid scoring (uniform stride subsample).
    /// L-M refinement afterwards still uses all peaks.
    pub max_peaks_for_grid: usize,
    /// Maximum calibrant ring index considered when scoring.
    pub max_ring_index: usize,
    /// Return the top-N grid cells (by Gaussian-weighted residual score) for
    /// downstream L-M refine-and-pick disambiguation.
    pub top_k: usize,
}

impl Default for GridSearchOptions {
    fn default() -> Self {
        Self {
            distance_min: 0.05,
            distance_max: 0.6,
            distance_steps: 14,
            rot_max: 60.0_f64.to_radians(),
            rot_steps: 13,
            poni_search_radius_px: 200.0,
            poni_grid_steps: 5,
            tolerance_rad: 2.0e-3,
            max_peaks_for_grid: 400,
            max_ring_index: 12,
            top_k: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GridSearchResult {
    pub poni: Poni,
    /// Inlier count at the winning cell.
    pub n_inliers: usize,
    /// Total grid cells evaluated.
    pub n_cells: usize,
}

#[derive(Debug, Clone)]
pub struct GridSearchCandidate {
    pub poni: Poni,
    pub n_inliers: usize,
    pub n_rings_hit: usize,
}

#[derive(Copy, Clone)]
struct TrigConsts {
    sr1: f64,
    cr1: f64,
    sr2: f64,
    cr2: f64,
}

impl TrigConsts {
    fn new(rot1: f64, rot2: f64) -> Self {
        Self {
            sr1: rot1.sin(),
            cr1: rot1.cos(),
            sr2: rot2.sin(),
            cr2: rot2.cos(),
        }
    }
}

/// 2θ at a detector pixel — inlined, rot3 = 0, pyFAI pixel-center convention.
#[inline]
fn tth_at(
    d1: f64,
    d2: f64,
    distance: f64,
    poni1: f64,
    poni2: f64,
    pixel1: f64,
    pixel2: f64,
    tc: &TrigConsts,
) -> f64 {
    let p1 = (d1 + 0.5) * pixel1 - poni1;
    let p2 = (d2 + 0.5) * pixel2 - poni2;
    let p3 = distance;
    // Forward model from src/calibration/refinement.rs::tth_at, specialised for rot3=0.
    let x = p1 * tc.cr2 + p2 * tc.sr1 * tc.sr2 - p3 * tc.cr1 * tc.sr2;
    let y = p2 * tc.cr1 + p3 * tc.sr1;
    let z = p1 * tc.sr2 - p2 * tc.cr2 * tc.sr1 + p3 * tc.cr1 * tc.cr2;
    (x * x + y * y).sqrt().atan2(z)
}

/// Linear range helper: equally spaced from `lo` to `hi` with `n` points
/// (or single value `lo` if `n == 1`).
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    let step = (hi - lo) / (n - 1) as f64;
    (0..n).map(|i| lo + i as f64 * step).collect()
}

/// Geometric range helper: log-spaced from `lo` to `hi` with `n` points.
fn logspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![lo];
    }
    let ratio = (hi / lo).powf(1.0 / (n - 1) as f64);
    (0..n).map(|i| lo * ratio.powi(i as i32)).collect()
}

/// Grid search for a starting geometry.
///
/// `poni_d1_hint_px`, `poni_d2_hint_px` — best guess for the PONI in pixel
/// coordinates (typically the centroid of the peaks, or an explicit user hint).
/// The grid samples a square of radius `poni_search_radius_px` around this point.
pub fn grid_search(
    peaks: &[(f64, f64)],
    poni_d1_hint_px: f64,
    poni_d2_hint_px: f64,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &GridSearchOptions,
) -> Option<GridSearchResult> {
    if peaks.is_empty() {
        return None;
    }

    let tth_targets: Vec<f64> = calibrant
        .two_theta_rad(wavelength_m)
        .into_iter()
        .take(options.max_ring_index)
        .flatten()
        .collect();
    if tth_targets.is_empty() {
        return None;
    }

    // Deterministic uniform-stride subsample of peaks.
    let working: Vec<(f64, f64)> = if peaks.len() > options.max_peaks_for_grid {
        let step = peaks.len().div_ceil(options.max_peaks_for_grid);
        peaks.iter().step_by(step).copied().collect()
    } else {
        peaks.to_vec()
    };

    let distances = logspace(
        options.distance_min,
        options.distance_max,
        options.distance_steps,
    );
    let rots = linspace(-options.rot_max, options.rot_max, options.rot_steps);
    let poni_offsets = linspace(
        -options.poni_search_radius_px,
        options.poni_search_radius_px,
        options.poni_grid_steps,
    );

    let mut cells: Vec<(f64, f64, f64, f64, f64)> =
        Vec::with_capacity(distances.len() * rots.len().pow(2) * poni_offsets.len().pow(2));
    for &d in &distances {
        for &r1 in &rots {
            for &r2 in &rots {
                for &off1 in &poni_offsets {
                    for &off2 in &poni_offsets {
                        let p1 = (poni_d1_hint_px + off1 + 0.5) * pixel1;
                        let p2 = (poni_d2_hint_px + off2 + 0.5) * pixel2;
                        cells.push((d, p1, p2, r1, r2));
                    }
                }
            }
        }
    }
    if cells.is_empty() {
        return None;
    }

    let tol = options.tolerance_rad;
    // Gaussian-weighted score: each peak with residual `r` to its nearest
    // ring contributes `exp(-r² / 2σ²)` with `σ = 0.4 · tol`. Peaks at
    // residual ~0 score ≈ 1; peaks at residual tol score ≈ 0.044. This
    // rewards tight concentration around predicted rings (the true basin)
    // over loose "many peaks within tolerance" (wrong-anchor basins).
    let sigma = (0.4 * tol).max(1.0e-6);
    let two_sigma2 = 2.0 * sigma * sigma;
    let scored: Vec<(f64, usize, (f64, f64, f64, f64, f64))> = cells
        .par_iter()
        .map(|&(d, p1, p2, r1, r2)| {
            let tc = TrigConsts::new(r1, r2);
            let mut weight_sum = 0.0_f64;
            let mut count = 0usize;
            for &(d1, d2) in &working {
                let tth = tth_at(d1, d2, d, p1, p2, pixel1, pixel2, &tc);
                let mut best_r = tol;
                for &t in &tth_targets {
                    let r = (tth - t).abs();
                    if r < best_r {
                        best_r = r;
                    }
                }
                if best_r < tol {
                    weight_sum += (-(best_r * best_r) / two_sigma2).exp();
                    count += 1;
                }
            }
            (weight_sum, count, (d, p1, p2, r1, r2))
        })
        .collect();

    let &(_, best_count, (d, p1, p2, r1, r2)) = scored
        .iter()
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
        .filter(|s| s.1 > 0)?;

    let mut poni = Poni::new();
    poni.pixel1 = pixel1;
    poni.pixel2 = pixel2;
    poni.distance = d;
    poni.poni1 = p1;
    poni.poni2 = p2;
    poni.rot1 = r1;
    poni.rot2 = r2;
    poni.rot3 = 0.0;
    poni.wavelength = wavelength_m;

    Some(GridSearchResult {
        poni,
        n_inliers: best_count,
        n_cells: cells.len(),
    })
}

/// Compact LUT entry for `sin(2θ / 2)` lookup in the hot 5D grid loop.
#[derive(Copy, Clone)]
struct RingLutEntry {
    s_near: f32,
    local_tol: f32,
    inv_tol: f32,
    ring_idx: u16,
}

/// Precomputed O(1) lookup table mapping `s = sin(2θ / 2)` to its nearest
/// calibrant ring, with a spacing-aware tolerance so dense high-order rings
/// cannot absorb arbitrary peaks at an artificially tiny detector distance
/// while never shrinking below the coarse grid discretization error.
///
/// Indexing by `sin(2θ / 2) = sqrt(0.5 * (1 - z / ||r||))` avoids `atan2` in
/// the inner 5D grid loop while staying nearly linear in `2θ` over `(0, π)`.
struct RingLut {
    inv_step: f32,
    entries: Vec<RingLutEntry>,
}

impl RingLut {
    const STEP: f64 = 1.0e-4;

    fn build(tth_targets: &[f64], tol_rad: f64) -> Option<Self> {
        if tth_targets.is_empty() {
            return None;
        }
        let s_targets: Vec<f64> = tth_targets.iter().map(|&t| (0.5 * t).sin()).collect();
        let max_s =
            (s_targets.iter().copied().fold(0.0_f64, f64::max) + 0.5 * tol_rad + Self::STEP)
                .min(1.0);
        let n_bins = ((max_s / Self::STEP).ceil() as usize).clamp(1, 10_001);

        let n_rings = tth_targets.len();
        let min_local_tol_rad = (0.15 * tol_rad).min(1.0e-3);
        let mut ring_params: Vec<(f32, f32)> = Vec::with_capacity(n_rings);
        for k in 0..n_rings {
            let gap_lo = if k > 0 {
                (tth_targets[k] - tth_targets[k - 1]).abs()
            } else {
                f64::INFINITY
            };
            let gap_hi = if k + 1 < n_rings {
                (tth_targets[k + 1] - tth_targets[k]).abs()
            } else {
                f64::INFINITY
            };
            let spacing = gap_lo.min(gap_hi);
            let local_tol_rad = if spacing.is_finite() {
                tol_rad.min(0.45 * spacing).max(min_local_tol_rad)
            } else {
                tol_rad
            };
            // Convert angular tolerance to sin(2θ / 2) tolerance via d(sin(θ))/d(2θ) = 0.5 cos(θ).
            let local_tol_s =
                (0.5 * (0.5 * tth_targets[k]).cos().max(0.05) * local_tol_rad).max(1.0e-6) as f32;
            ring_params.push((local_tol_s, 1.0_f32 / local_tol_s));
        }

        let mut entries = Vec::with_capacity(n_bins);
        let mut cursor = 0usize;
        for b in 0..n_bins {
            let s = (b as f64 + 0.5) * Self::STEP;
            while cursor + 1 < n_rings
                && (s_targets[cursor + 1] - s).abs() <= (s_targets[cursor] - s).abs()
            {
                cursor += 1;
            }
            let (local_tol, inv_tol) = ring_params[cursor];
            entries.push(RingLutEntry {
                s_near: s_targets[cursor] as f32,
                local_tol,
                inv_tol,
                ring_idx: cursor as u16,
            });
        }

        Some(Self {
            inv_step: (1.0 / Self::STEP) as f32,
            entries,
        })
    }

    #[inline(always)]
    fn lookup(&self, s: f32) -> Option<RingLutEntry> {
        let idx = (s * self.inv_step) as usize;
        self.entries.get(idx).copied()
    }
}

type ScoredCell = (f32, usize, usize, (f64, f64, f64, f64, f64));

/// Shared parallel scorer grouped by `(r1, r2)` rotation pairs.
///
/// Hoisting the rotation matrix lets us pre-rotate all working peaks once per
/// `(r1, r2)` pair so each `(d, p1, p2)` cell only adds a 3-vector offset.
/// Each `(r1, r2)` slice retains only its local top cells before merging and
/// greedy basin deduplication.
#[allow(clippy::too_many_arguments)]
fn score_rot_grid_top_k(
    rots: &[f64],
    distances: &[f64],
    offsets: &[f64],
    hint_d1_px: f64,
    hint_d2_px: f64,
    beam_centered: bool,
    working: &[(f64, f64)],
    lut: &RingLut,
    pixel1: f64,
    pixel2: f64,
    wavelength_m: f64,
    top_k: usize,
) -> Vec<GridSearchCandidate> {
    if rots.is_empty() || distances.is_empty() || offsets.is_empty() || working.is_empty() {
        return Vec::new();
    }

    let working_m: Vec<(f64, f64)> = working
        .iter()
        .map(|&(d1, d2)| ((d1 + 0.5) * pixel1, (d2 + 0.5) * pixel2))
        .collect();

    let mut rot_pairs: Vec<(f64, f64)> = Vec::with_capacity(rots.len() * rots.len());
    for &r1 in rots {
        if beam_centered && r1.cos().abs() < 1e-4 {
            continue;
        }
        for &r2 in rots {
            rot_pairs.push((r1, r2));
        }
    }

    let base_p1: Vec<f64> = offsets
        .iter()
        .map(|&off1| (hint_d1_px + off1 + 0.5) * pixel1)
        .collect();
    let base_p2: Vec<f64> = offsets
        .iter()
        .map(|&off2| (hint_d2_px + off2 + 0.5) * pixel2)
        .collect();

    let k_target = top_k.max(1);

    let mut merged: Vec<ScoredCell> = rot_pairs
        .par_iter()
        .flat_map(|&(r1, r2)| {
            let tc = TrigConsts::new(r1, r2);
            let r00 = tc.cr2;
            let r01 = tc.sr1 * tc.sr2;
            let r02 = -tc.cr1 * tc.sr2;
            let r11 = tc.cr1;
            let r12 = tc.sr1;
            let r20 = tc.sr2;
            let r21 = -tc.cr2 * tc.sr1;
            let r22 = tc.cr1 * tc.cr2;

            // Pre-rotate all working peaks once for this (r1, r2).
            let rot_peaks: Vec<[f32; 3]> = working_m
                .iter()
                .map(|&(ym, xm)| {
                    [
                        (ym * r00 + xm * r01) as f32,
                        (xm * r11) as f32,
                        (ym * r20 + xm * r21) as f32,
                    ]
                })
                .collect();

            let (shift1_per_d, shift2_per_d) = if beam_centered {
                (-r2.tan() / tc.cr1, tc.sr1 / tc.cr1)
            } else {
                (0.0, 0.0)
            };

            // Keep every distinct 2D local maximum on the `(p1, p2)` plane for
            // each distance `d` at this `(r1, r2)`. Adjacent cells in a wide
            // false PONI basin can never crowd out a separate true PONI basin,
            // while keeping memory orders of magnitude smaller than storing all
            // cells.
            let n1 = base_p1.len();
            let n2 = base_p2.len();
            let mut plane_scores = vec![0.0_f32; n1 * n2];
            let mut plane_meta = vec![(0usize, 0usize); n1 * n2];
            let mut per_d_best: Vec<ScoredCell> = Vec::with_capacity(distances.len() * 4);

            for &d in distances {
                let s1 = d * shift1_per_d;
                let s2 = d * shift2_per_d;
                let d_r02 = d * r02;
                let d_r12 = d * r12;
                let d_r22 = d * r22;

                for (i1, &bp1) in base_p1.iter().enumerate() {
                    let p1 = bp1 + s1;
                    let p1_r00 = -p1 * r00 + d_r02;
                    let p1_r20 = -p1 * r20 + d_r22;
                    let row_off = i1 * n2;

                    for (i2, &bp2) in base_p2.iter().enumerate() {
                        let p2 = bp2 + s2;
                        let ox = (p1_r00 - p2 * r01) as f32;
                        let oy = (-p2 * r11 + d_r12) as f32;
                        let oz = (p1_r20 - p2 * r21) as f32;

                        let mut ring_mask_lo = 0u64;
                        let mut ring_mask_hi = 0u64;
                        let mut weight_sum = 0.0_f32;
                        let mut count = 0usize;

                        for &[px, py, pz] in &rot_peaks {
                            let x = px + ox;
                            let y = py + oy;
                            let z = pz + oz;
                            let norm2 = x * x + y * y + z * z;
                            if norm2 <= 0.0 {
                                continue;
                            }
                            let norm = norm2.sqrt();
                            // Cancellation-free sin(2θ / 2) for small 2θ (e.g. AgBh at 0.1 Å):
                            // sin²(θ) = (1 - z/n)/2 = (x² + y²) / (2 * n * (n + z)) when z >= 0.
                            let s = if z >= 0.0 {
                                let r2 = x * x + y * y;
                                (r2 / (2.0_f32 * norm * (norm + z))).sqrt()
                            } else {
                                (0.5_f32 * (1.0 - (z / norm).clamp(-1.0, 1.0)))
                                    .max(0.0)
                                    .sqrt()
                            };
                            if let Some(e) = lut.lookup(s) {
                                let r = (s - e.s_near).abs();
                                if r < e.local_tol {
                                    if e.ring_idx < 64 {
                                        ring_mask_lo |= 1u64 << e.ring_idx;
                                    } else if e.ring_idx < 128 {
                                        ring_mask_hi |= 1u64 << (e.ring_idx - 64);
                                    }
                                    let u = r * e.inv_tol;
                                    weight_sum += (-3.125_f32 * u * u).exp();
                                    count += 1;
                                }
                            }
                        }

                        plane_scores[row_off + i2] = weight_sum;
                        plane_meta[row_off + i2] = if count > 0 {
                            (
                                (ring_mask_lo.count_ones() + ring_mask_hi.count_ones()) as usize,
                                count,
                            )
                        } else {
                            (0, 0)
                        };
                    }
                }

                for (i1, &bp1) in base_p1.iter().enumerate() {
                    let row_off = i1 * n2;
                    for (i2, &bp2) in base_p2.iter().enumerate() {
                        let idx = row_off + i2;
                        let sc = plane_scores[idx];
                        let (n_rings, count) = plane_meta[idx];
                        if count == 0 || sc <= 0.0 {
                            continue;
                        }
                        let is_local_max = (i1 == 0 || sc >= plane_scores[idx - n2])
                            && (i1 + 1 == n1 || sc >= plane_scores[idx + n2])
                            && (i2 == 0 || sc >= plane_scores[idx - 1])
                            && (i2 + 1 == n2 || sc >= plane_scores[idx + 1]);
                        if is_local_max {
                            let p1 = bp1 + s1;
                            let p2 = bp2 + s2;
                            per_d_best.push((sc, n_rings, count, (d, p1, p2, r1, r2)));
                        }
                    }
                }
            }
            per_d_best
        })
        .collect();

    merged.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Greedy basin deduplication so `top_k` explores distinct local optima.
    let mut chosen: Vec<ScoredCell> = Vec::with_capacity(k_target);
    let p_tol1 = 35.0 * pixel1;
    let p_tol2 = 35.0 * pixel2;
    let rot_tol = 4.0_f64.to_radians();

    for entry in merged {
        if entry.2 == 0 {
            continue;
        }
        let (d, p1, p2, r1, r2) = entry.3;
        let too_close = chosen.iter().any(|(_, _, _, (cd, cp1, cp2, cr1, cr2))| {
            (d / cd - 1.0).abs() < 0.08
                && (r1 - cr1).abs() < rot_tol
                && (r2 - cr2).abs() < rot_tol
                && (p1 - cp1).abs() < p_tol1
                && (p2 - cp2).abs() < p_tol2
        });
        if !too_close {
            chosen.push(entry);
            if chosen.len() >= k_target {
                break;
            }
        }
    }

    chosen
        .into_iter()
        .map(|(_weight, n_rings, n_inliers, (d, p1, p2, r1, r2))| {
            let mut poni = Poni::new();
            poni.pixel1 = pixel1;
            poni.pixel2 = pixel2;
            poni.distance = d;
            poni.poni1 = p1;
            poni.poni2 = p2;
            poni.rot1 = r1;
            poni.rot2 = r2;
            poni.rot3 = 0.0;
            poni.wavelength = wavelength_m;
            GridSearchCandidate {
                poni,
                n_inliers,
                n_rings_hit: n_rings,
            }
        })
        .collect()
}

/// Like `grid_search` but returns the top-K cells (sorted best-first by
/// residual concentration score). Each candidate is independent of the others;
/// the caller is expected to L-M refine each and pick the lowest-residual
/// result to disambiguate between basins with similar grid-score.
#[allow(clippy::too_many_arguments)]
pub fn grid_search_top_k(
    peaks: &[(f64, f64)],
    poni_d1_hint_px: f64,
    poni_d2_hint_px: f64,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &GridSearchOptions,
) -> Vec<GridSearchCandidate> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let mut tth_targets: Vec<f64> = calibrant
        .two_theta_rad(wavelength_m)
        .into_iter()
        .take(options.max_ring_index)
        .flatten()
        .collect();
    tth_targets.sort_by(|a, b| a.total_cmp(b));
    let lut = match RingLut::build(&tth_targets, options.tolerance_rad) {
        Some(l) => l,
        None => return Vec::new(),
    };

    let working: Vec<(f64, f64)> = if peaks.len() > options.max_peaks_for_grid {
        let step = peaks.len().div_ceil(options.max_peaks_for_grid);
        peaks.iter().step_by(step).copied().collect()
    } else {
        peaks.to_vec()
    };

    let distances = logspace(
        options.distance_min,
        options.distance_max,
        options.distance_steps,
    );
    let rots = linspace(-options.rot_max, options.rot_max, options.rot_steps);
    let poni_offsets = linspace(
        -options.poni_search_radius_px,
        options.poni_search_radius_px,
        options.poni_grid_steps,
    );

    score_rot_grid_top_k(
        &rots,
        &distances,
        &poni_offsets,
        poni_d1_hint_px,
        poni_d2_hint_px,
        false,
        &working,
        &lut,
        pixel1,
        pixel2,
        wavelength_m,
        options.top_k,
    )
}

/// Variant of [`grid_search_top_k`] parameterized around the **direct-beam
/// intersection** `(beam_d1_hint_px, beam_d2_hint_px)` rather than the PONI.
///
/// For a detector tilted by `(rot1, rot2)` while the beam stays near the
/// detector, the PONI shifts away from the beam by
/// `(-D · tan(rot2) / cos(rot1), +D · tan(rot1))`, which can easily exceed a
/// local PONI search box around the detector center. Parameterizing by the
/// beam position covers this regime directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grid_search_top_k_beam_centered(
    peaks: &[(f64, f64)],
    beam_d1_hint_px: f64,
    beam_d2_hint_px: f64,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &GridSearchOptions,
) -> Vec<GridSearchCandidate> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let mut tth_targets: Vec<f64> = calibrant
        .two_theta_rad(wavelength_m)
        .into_iter()
        .take(options.max_ring_index)
        .flatten()
        .collect();
    tth_targets.sort_by(|a, b| a.total_cmp(b));
    let lut = match RingLut::build(&tth_targets, options.tolerance_rad) {
        Some(l) => l,
        None => return Vec::new(),
    };

    let working: Vec<(f64, f64)> = if peaks.len() > options.max_peaks_for_grid {
        let step = peaks.len().div_ceil(options.max_peaks_for_grid);
        peaks.iter().step_by(step).copied().collect()
    } else {
        peaks.to_vec()
    };

    let distances = logspace(
        options.distance_min,
        options.distance_max,
        options.distance_steps,
    );
    let rots = linspace(-options.rot_max, options.rot_max, options.rot_steps);
    let beam_offsets = linspace(
        -options.poni_search_radius_px,
        options.poni_search_radius_px,
        options.poni_grid_steps,
    );

    score_rot_grid_top_k(
        &rots,
        &distances,
        &beam_offsets,
        beam_d1_hint_px,
        beam_d2_hint_px,
        true,
        &working,
        &lut,
        pixel1,
        pixel2,
        wavelength_m,
        options.top_k,
    )
}

/// Detect the top reflection-symmetry axes of a tilted diffraction peak set in
/// isotropic metric detector coordinates `(m1, m2) = ((d1 + 0.5) * pixel1, (d2 + 0.5) * pixel2)`.
///
/// Every Debye–Scherrer conic section (ellipse, parabola, or hyperbola) on a
/// flat tilted detector is mirror-symmetric across the line formed by
/// intersecting the detector plane with the plane containing the incident beam
/// and the detector normal. Both the PONI and the direct beam lie on this line.
///
/// Returns up to `max_axes` distinct axes `(theta_rad, s_m)` ordered best-first,
/// where the line satisfies `m1 * cos(theta) + m2 * sin(theta) = s_m`.
fn find_symmetry_axes(
    peaks: &[(f64, f64)],
    dim1: usize,
    dim2: usize,
    pixel1: f64,
    pixel2: f64,
    max_axes: usize,
) -> Vec<(f64, f64)> {
    if peaks.len() < 30 || dim1 == 0 || dim2 == 0 || max_axes == 0 {
        return Vec::new();
    }

    let h_m = dim1 as f64 * pixel1;
    let w_m = dim2 as f64 * pixel2;
    let max_span_m = h_m.max(w_m);
    if !max_span_m.is_finite() || max_span_m <= 0.0 {
        return Vec::new();
    }

    const GRID_MAX: usize = 160;
    let scale = GRID_MAX as f64 / max_span_m;
    let gh = ((h_m * scale).ceil() as usize).clamp(16, GRID_MAX);
    let gw = ((w_m * scale).ceil() as usize).clamp(16, GRID_MAX);

    // Subsample up to 2500 peaks in scaled metric coordinates.
    let step = peaks.len().div_ceil(2500);
    let pts: Vec<(f64, f64)> = peaks
        .iter()
        .step_by(step)
        .map(|&(d1, d2)| ((d1 + 0.5) * pixel1 * scale, (d2 + 0.5) * pixel2 * scale))
        .collect();

    // Splat into a 2D density grid and apply a light separable Gaussian blur (sigma = 1.2 cells).
    let mut raw = vec![0.0_f64; gh * gw];
    for &(y, x) in &pts {
        let yi = (y.floor() as isize).clamp(0, gh as isize - 1) as usize;
        let xi = (x.floor() as isize).clamp(0, gw as isize - 1) as usize;
        let cell = &mut raw[yi * gw + xi];
        *cell = (*cell + 1.0).min(3.0);
    }

    // Separable Gaussian kernel, radius = 4, sigma = 1.2
    const KRAD: usize = 4;
    let mut kernel = [0.0_f64; 2 * KRAD + 1];
    let sigma = 1.2_f64;
    let mut ksum = 0.0;
    for (idx, kv) in kernel.iter_mut().enumerate() {
        let d = idx as f64 - KRAD as f64;
        let v = (-0.5 * (d / sigma).powi(2)).exp();
        *kv = v;
        ksum += v;
    }
    for kv in &mut kernel {
        *kv /= ksum;
    }

    let mut tmp = vec![0.0_f64; gh * gw];
    for r in 0..gh {
        let row = &raw[r * gw..(r + 1) * gw];
        let out = &mut tmp[r * gw..(r + 1) * gw];
        for (c, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (ki, &kv) in kernel.iter().enumerate() {
                let cc =
                    (c as isize + ki as isize - KRAD as isize).clamp(0, gw as isize - 1) as usize;
                acc += row[cc] * kv;
            }
            *dst = acc;
        }
    }
    let mut blurred = vec![0.0_f32; gh * gw];
    let mut max_val = 0.0_f64;
    for r in 0..gh {
        for c in 0..gw {
            let mut acc = 0.0;
            for (ki, &kv) in kernel.iter().enumerate() {
                let rr =
                    (r as isize + ki as isize - KRAD as isize).clamp(0, gh as isize - 1) as usize;
                acc += tmp[rr * gw + c] * kv;
            }
            if acc > max_val {
                max_val = acc;
            }
            blurred[r * gw + c] = acc as f32;
        }
    }
    if max_val <= 1e-12 {
        return Vec::new();
    }
    let inv_max = (1.0 / max_val) as f32;
    for v in &mut blurred {
        *v *= inv_max;
    }

    let min_overlap = (pts.len() / 12).max(40);
    let score_line = |theta: f64, s_grid: f64| -> f64 {
        let (st, ct) = theta.sin_cos();
        let mut sum = 0.0_f64;
        let mut n_in = 0usize;
        for &(y, x) in &pts {
            let d = y * ct + x * st - s_grid;
            // Skip points lying right on the candidate axis: they reflect onto
            // themselves regardless of symmetry, which would bias lines that
            // merely run along a dense hyperbola branch.
            if d.abs() < 2.0 {
                continue;
            }
            let ry = (y - 2.0 * d * ct).floor() as isize;
            let rx = (x - 2.0 * d * st).floor() as isize;
            if ry >= 0 && ry < gh as isize && rx >= 0 && rx < gw as isize {
                sum += blurred[ry as usize * gw + rx as usize] as f64;
                n_in += 1;
            }
        }
        if n_in < min_overlap {
            return 0.0;
        }
        let mean = sum / n_in as f64;
        mean * (n_in as f64).powf(0.25)
    };

    // Coarse scan: 60 angles in [0, pi) x 60 offsets across the peak projection span.
    let n_angles = 60usize;
    let n_offsets = 60usize;
    let mut coarse: Vec<(f64, f64, f64)> = (0..n_angles)
        .into_par_iter()
        .flat_map(|ai| {
            let theta = std::f64::consts::PI * (ai as f64) / (n_angles as f64);
            let (st, ct) = theta.sin_cos();
            let mut pmin = f64::INFINITY;
            let mut pmax = f64::NEG_INFINITY;
            for &(y, x) in &pts {
                let p = y * ct + x * st;
                if p < pmin {
                    pmin = p;
                }
                if p > pmax {
                    pmax = p;
                }
            }
            let margin = 0.05 * (pmax - pmin);
            let lo = pmin + margin;
            let hi = pmax - margin;
            if hi <= lo {
                return Vec::new();
            }
            let mut local = Vec::with_capacity(n_offsets);
            for oi in 0..n_offsets {
                let s_g = lo + (hi - lo) * (oi as f64) / ((n_offsets - 1) as f64);
                let sc = score_line(theta, s_g);
                if sc > 0.0 {
                    local.push((sc, theta, s_g));
                }
            }
            local
        })
        .collect();

    coarse.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Deduplicate distinct symmetry axes: reject candidates within 12° AND
    // within 8% of the grid span in offset, and allow at most 1 axis per 12°
    // wedge so a broad false parallel-band reflection cannot crowd out the
    // true perpendicular conic symmetry axis.
    let ang_tol = 12.0_f64.to_radians();
    let mut chosen: Vec<(f64, f64)> = Vec::with_capacity(max_axes);
    for &(_, th, sg) in &coarse {
        let too_close = chosen.iter().any(|&(cth, _)| {
            let dth = (th - cth).abs();
            dth < ang_tol || (std::f64::consts::PI - dth).abs() < ang_tol
        });
        if !too_close {
            // Polish locally around (th, sg): +-3 deg in 0.75 deg steps x +-3 cells in 0.5 cell steps.
            let mut best_sc = score_line(th, sg);
            let mut best_th = th;
            let mut best_sg = sg;
            for dt_i in -4..=4 {
                let cand_th = th + (dt_i as f64) * 0.75_f64.to_radians();
                for ds_i in -6..=6 {
                    let cand_sg = sg + (ds_i as f64) * 0.5;
                    let sc = score_line(cand_th, cand_sg);
                    if sc > best_sc {
                        best_sc = sc;
                        best_th = cand_th;
                        best_sg = cand_sg;
                    }
                }
            }
            // Canonicalize theta into [0, pi).
            let mut canon_th = best_th.rem_euclid(std::f64::consts::PI);
            let mut canon_sg = best_sg;
            if (best_th - canon_th).abs() > 0.5 * std::f64::consts::PI {
                canon_sg = -canon_sg;
            }
            if canon_th >= std::f64::consts::PI {
                canon_th = 0.0;
                canon_sg = -canon_sg;
            }
            chosen.push((canon_th, canon_sg));
            if chosen.len() >= max_axes {
                break;
            }
        }
    }

    chosen
        .into_iter()
        .map(|(th, sg)| (th, sg / scale))
        .collect()
}

/// Symmetry-axis-guided high-tilt grid search (`38°..84°` detector tilt) for
/// extreme-tilt flat-panel geometries where rings become parabolic/hyperbolic
/// and the PONI can lie far from the peak centroid.
///
/// First detects the top reflection-symmetry axes `(theta, s_m)` of the peak
/// pattern (which constrain both the tilt direction `psi = theta ± pi/2` and the
/// transverse PONI coordinate `s_m`), reducing the 5D search to a fast, dense
/// slice along each symmetry axis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grid_search_top_k_extreme_tilt(
    peaks: &[(f64, f64)],
    dim1: usize,
    dim2: usize,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &GridSearchOptions,
) -> Vec<GridSearchCandidate> {
    if peaks.is_empty() || dim1 == 0 || dim2 == 0 {
        return Vec::new();
    }

    let axes = find_symmetry_axes(peaks, dim1, dim2, pixel1, pixel2, 4);
    if axes.is_empty() {
        return Vec::new();
    }

    let mut tth_targets: Vec<f64> = calibrant
        .two_theta_rad(wavelength_m)
        .into_iter()
        .take(options.max_ring_index)
        .flatten()
        .collect();
    tth_targets.sort_by(|a, b| a.total_cmp(b));
    let lut = match RingLut::build(&tth_targets, options.tolerance_rad) {
        Some(l) => l,
        None => return Vec::new(),
    };

    let working: Vec<(f64, f64)> = if peaks.len() > options.max_peaks_for_grid {
        let step = peaks.len().div_ceil(options.max_peaks_for_grid);
        peaks.iter().step_by(step).copied().collect()
    } else {
        peaks.to_vec()
    };
    let working_m: Vec<(f64, f64)> = working
        .iter()
        .map(|&(d1, d2)| ((d1 + 0.5) * pixel1, (d2 + 0.5) * pixel2))
        .collect();

    let distances = logspace(
        options.distance_min,
        options.distance_max,
        options.distance_steps,
    );
    let alpha_max = options
        .rot_max
        .clamp(45.0_f64.to_radians(), 85.0_f64.to_radians());
    let alphas = linspace(38.0_f64.to_radians(), alpha_max, options.rot_steps.max(9));
    let dpsis = [-3.5_f64.to_radians(), 0.0, 3.5_f64.to_radians()];
    let n_t_steps = options.poni_grid_steps.max(15);

    let h_m = dim1 as f64 * pixel1;
    let w_m = dim2 as f64 * pixel2;
    let corners = [(0.0, 0.0), (0.0, w_m), (h_m, 0.0), (h_m, w_m)];

    let per_axis_k = (options.top_k / axes.len().max(1)).max(12);
    let p_tol1 = 35.0 * pixel1;
    let p_tol2 = 35.0 * pixel2;
    let rot_tol = 4.0_f64.to_radians();
    let mut chosen: Vec<ScoredCell> = Vec::with_capacity(per_axis_k * axes.len());

    for &(theta, s_m) in &axes {
        let (st, ct) = theta.sin_cos();
        // Unit normal u = (ct, st), unit tangent v = (-st, ct) along symmetry line.
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for &(c1, c2) in &corners {
            let t = -c1 * st + c2 * ct;
            if t < t_min {
                t_min = t;
            }
            if t > t_max {
                t_max = t;
            }
        }
        let span = t_max - t_min;
        let t_vals = linspace(t_min - 0.35 * span, t_max + 0.35 * span, n_t_steps);
        let ds = 0.010 * span;
        let s_vals = [s_m - 2.0 * ds, s_m - ds, s_m, s_m + ds, s_m + 2.0 * ds];

        // Build rotation pairs (r1, r2) for both tilt directions along the symmetry axis.
        let mut rot_pairs: Vec<(f64, f64)> = Vec::with_capacity(alphas.len() * 2 * dpsis.len());
        for &alpha in &alphas {
            let (sa, ca) = alpha.sin_cos();
            for sign in [-1.0_f64, 1.0_f64] {
                let psi0 = theta + sign * std::f64::consts::FRAC_PI_2;
                for &dpsi in &dpsis {
                    let psi = psi0 + dpsi;
                    let (sp, cp) = psi.sin_cos();
                    let r2 = (sa * cp).clamp(-1.0, 1.0).asin();
                    let r1 = (-sa * sp).atan2(ca);
                    rot_pairs.push((r1, r2));
                }
            }
        }

        let n_s = s_vals.len();
        let n_t = t_vals.len();

        let mut axis_cells: Vec<ScoredCell> = rot_pairs
            .par_iter()
            .flat_map(|&(r1, r2)| {
                let tc = TrigConsts::new(r1, r2);
                let r00 = tc.cr2;
                let r01 = tc.sr1 * tc.sr2;
                let r02 = -tc.cr1 * tc.sr2;
                let r11 = tc.cr1;
                let r12 = tc.sr1;
                let r20 = tc.sr2;
                let r21 = -tc.cr2 * tc.sr1;
                let r22 = tc.cr1 * tc.cr2;

                let rot_peaks: Vec<[f32; 3]> = working_m
                    .iter()
                    .map(|&(ym, xm)| {
                        [
                            (ym * r00 + xm * r01) as f32,
                            (xm * r11) as f32,
                            (ym * r20 + xm * r21) as f32,
                        ]
                    })
                    .collect();

                let mut plane_scores = vec![0.0_f32; n_s * n_t];
                let mut plane_meta = vec![(0usize, 0usize); n_s * n_t];
                let mut per_d_best: Vec<ScoredCell> = Vec::with_capacity(distances.len() * 4);

                for &d in &distances {
                    let d_r02 = d * r02;
                    let d_r12 = d * r12;
                    let d_r22 = d * r22;

                    for (is, &sv) in s_vals.iter().enumerate() {
                        let row_off = is * n_t;
                        for (it, &tv) in t_vals.iter().enumerate() {
                            let p1 = sv * ct - tv * st;
                            let p2 = sv * st + tv * ct;
                            let ox = (-p1 * r00 - p2 * r01 + d_r02) as f32;
                            let oy = (-p2 * r11 + d_r12) as f32;
                            let oz = (-p1 * r20 - p2 * r21 + d_r22) as f32;

                            let mut ring_mask_lo = 0u64;
                            let mut ring_mask_hi = 0u64;
                            let mut weight_sum = 0.0_f32;
                            let mut count = 0usize;

                            for &[px, py, pz] in &rot_peaks {
                                let x = px + ox;
                                let y = py + oy;
                                let z = pz + oz;
                                let norm2 = x * x + y * y + z * z;
                                if norm2 <= 0.0 {
                                    continue;
                                }
                                let norm = norm2.sqrt();
                                let s = if z >= 0.0 {
                                    let r2_xy = x * x + y * y;
                                    (r2_xy / (2.0_f32 * norm * (norm + z))).sqrt()
                                } else {
                                    (0.5_f32 * (1.0 - (z / norm).clamp(-1.0, 1.0)))
                                        .max(0.0)
                                        .sqrt()
                                };
                                if let Some(e) = lut.lookup(s) {
                                    let r = (s - e.s_near).abs();
                                    if r < e.local_tol {
                                        if e.ring_idx < 64 {
                                            ring_mask_lo |= 1u64 << e.ring_idx;
                                        } else if e.ring_idx < 128 {
                                            ring_mask_hi |= 1u64 << (e.ring_idx - 64);
                                        }
                                        let u = r * e.inv_tol;
                                        weight_sum += (-3.125_f32 * u * u).exp();
                                        count += 1;
                                    }
                                }
                            }

                            plane_scores[row_off + it] = weight_sum;
                            plane_meta[row_off + it] = if count > 0 {
                                (
                                    (ring_mask_lo.count_ones() + ring_mask_hi.count_ones())
                                        as usize,
                                    count,
                                )
                            } else {
                                (0, 0)
                            };
                        }
                    }

                    for (is, &sv) in s_vals.iter().enumerate() {
                        let row_off = is * n_t;
                        for (it, &tv) in t_vals.iter().enumerate() {
                            let idx = row_off + it;
                            let sc = plane_scores[idx];
                            let (n_rings, count) = plane_meta[idx];
                            if count == 0 || sc <= 0.0 {
                                continue;
                            }
                            let is_local_max = (is == 0 || sc >= plane_scores[idx - n_t])
                                && (is + 1 == n_s || sc >= plane_scores[idx + n_t])
                                && (it == 0 || sc >= plane_scores[idx - 1])
                                && (it + 1 == n_t || sc >= plane_scores[idx + 1]);
                            if is_local_max {
                                let p1 = sv * ct - tv * st;
                                let p2 = sv * st + tv * ct;
                                per_d_best.push((sc, n_rings, count, (d, p1, p2, r1, r2)));
                            }
                        }
                    }
                }
                per_d_best
            })
            .collect();

        axis_cells.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut axis_chosen = 0usize;
        for entry in axis_cells {
            if entry.2 == 0 {
                continue;
            }
            let (d, p1, p2, r1, r2) = entry.3;
            let too_close = chosen.iter().any(|(_, _, _, (cd, cp1, cp2, cr1, cr2))| {
                (d / cd - 1.0).abs() < 0.08
                    && (r1 - cr1).abs() < rot_tol
                    && (r2 - cr2).abs() < rot_tol
                    && (p1 - cp1).abs() < p_tol1
                    && (p2 - cp2).abs() < p_tol2
            });
            if !too_close {
                chosen.push(entry);
                axis_chosen += 1;
                if axis_chosen >= per_axis_k {
                    break;
                }
            }
        }
    }

    chosen.sort_by(|a, b| b.0.total_cmp(&a.0));

    chosen
        .into_iter()
        .map(|(_weight, n_rings, n_inliers, (d, p1, p2, r1, r2))| {
            let mut poni = Poni::new();
            poni.pixel1 = pixel1;
            poni.pixel2 = pixel2;
            poni.distance = d;
            poni.poni1 = p1;
            poni.poni2 = p2;
            poni.rot1 = r1;
            poni.rot2 = r2;
            poni.rot3 = 0.0;
            poni.wavelength = wavelength_m;
            GridSearchCandidate {
                poni,
                n_inliers,
                n_rings_hit: n_rings,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::Calibrant;
    use crate::geometry::Geometry;

    fn synthetic_calibrant() -> Calibrant {
        // FCC, a = 5.6 Å (≈ CeO2)
        let a_ang = 5.6;
        let ds: Vec<f64> = [
            (1, 1, 1),
            (2, 0, 0),
            (2, 2, 0),
            (3, 1, 1),
            (2, 2, 2),
            (4, 0, 0),
        ]
        .iter()
        .map(|&(h, k, l)| {
            let h2 = (h * h + k * k + l * l) as f64;
            a_ang / h2.sqrt()
        })
        .collect();
        Calibrant::from_d_spacings("fake_fcc", ds)
    }

    /// Sample the detector with the real Geometry forward model and return
    /// pixel coordinates (pyFAI INDEX form: integer = pixel corner, center at
    /// index + 0.5) where 2θ ≈ ring_k. Works for arbitrary tilts.
    fn make_peaks_for(
        geometry: &Geometry,
        n_per_ring: usize,
        ring_count: usize,
    ) -> Vec<(f64, f64)> {
        let wavelength = geometry.poni.wavelength;
        let cal = synthetic_calibrant();
        let tths: Vec<f64> = cal
            .two_theta_rad(wavelength)
            .into_iter()
            .take(ring_count)
            .flatten()
            .collect();
        let dim1 = geometry.dim1() as f64;
        let dim2 = geometry.dim2() as f64;
        // Probe on a dense grid; INDEX coordinates (integer = pixel corner).
        let probe_n = 200usize;
        let mut idx_d1 = Vec::with_capacity(probe_n * probe_n);
        let mut idx_d2 = Vec::with_capacity(probe_n * probe_n);
        // Geometry::calc_tth applies `d * pixel` directly (no +0.5), so to
        // evaluate at pixel CENTER we pass `index + 0.5`.
        let mut center_d1 = Vec::with_capacity(probe_n * probe_n);
        let mut center_d2 = Vec::with_capacity(probe_n * probe_n);
        for i in 0..probe_n {
            for j in 0..probe_n {
                let i_idx = i as f64 * dim1 / probe_n as f64;
                let j_idx = j as f64 * dim2 / probe_n as f64;
                idx_d1.push(i_idx);
                idx_d2.push(j_idx);
                center_d1.push(i_idx + 0.5);
                center_d2.push(j_idx + 0.5);
            }
        }
        let probe_tth = geometry.calc_tth(&center_d1, &center_d2);

        let mut peaks = Vec::new();
        for &tth_target in &tths {
            let mut hits: Vec<(usize, f64)> = probe_tth
                .iter()
                .enumerate()
                .map(|(i, &t)| (i, (t - tth_target).abs()))
                .filter(|&(_, r)| r < 1.5e-3)
                .collect();
            hits.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            let stride = (hits.len() / n_per_ring.max(1)).max(1);
            for k in (0..hits.len()).step_by(stride).take(n_per_ring) {
                let p = hits[k].0;
                peaks.push((idx_d1[p], idx_d2[p]));
            }
        }
        peaks
    }

    // No standalone "perpendicular" grid-only test: grid scoring alone is
    // intentionally ambiguous on small synthetic patterns (a wrong-D + tilt
    // combination can coincidentally distribute peaks across more rings than
    // truth). The disambiguation is done in `auto_calibrate_grid`, which
    // L-M refines top-K candidates and picks the lowest-RMS result. The
    // end-to-end behavior is covered by `auto_calibrate_recovers_synthetic_geometry`.

    #[test]
    fn grid_search_recovers_tilted_geometry() {
        let mut poni = Poni::new();
        poni.pixel1 = 1e-4;
        poni.pixel2 = 1e-4;
        poni.distance = 0.20;
        poni.poni1 = 512.5 * 1e-4;
        poni.poni2 = 512.5 * 1e-4;
        poni.rot1 = 25.0_f64.to_radians();
        poni.rot2 = 0.0;
        poni.rot3 = 0.0;
        poni.wavelength = 1.0e-10;
        let geom = Geometry::new(1024, 1024, poni.clone());
        let cal = synthetic_calibrant();
        let peaks = make_peaks_for(&geom, 32, 6);
        // Tilted geometry — many peaks fall off the detector
        assert!(peaks.len() > 30, "need enough peaks, got {}", peaks.len());

        let opts = GridSearchOptions {
            distance_min: 0.05,
            distance_max: 0.6,
            distance_steps: 20,
            rot_max: 45.0_f64.to_radians(),
            rot_steps: 11,
            poni_search_radius_px: 100.0,
            poni_grid_steps: 3,
            tolerance_rad: 8.0e-3,
            max_peaks_for_grid: 400,
            max_ring_index: 10,
            top_k: 8,
        };
        let result = grid_search(
            &peaks,
            512.0,
            512.0,
            &cal,
            poni.wavelength,
            poni.pixel1,
            poni.pixel2,
            &opts,
        )
        .expect("grid search should succeed on tilted geometry");

        // With 9° rotation step, expect rot1 within ±10° of truth
        let dr1 = (result.poni.rot1 - poni.rot1).abs();
        assert!(
            dr1 < 12.0_f64.to_radians(),
            "rot1 off by {:.2}°",
            dr1.to_degrees()
        );
        // Distance within ~25%
        let d_rel = (result.poni.distance - poni.distance).abs() / poni.distance;
        assert!(d_rel < 0.3, "distance off by {:.2}%", d_rel * 100.0);
    }

    #[test]
    fn ring_lut_maps_small_and_dense_angles() {
        // Small-angle AgBh-like rings (~2 mrad spacing) plus denser outer rings.
        let targets = vec![0.002, 0.004, 0.006, 0.10, 0.105, 0.40];
        let lut = RingLut::build(&targets, 8.0e-3).expect("build RingLut");
        for (k, &tth) in targets.iter().enumerate() {
            let s = (0.5 * tth).sin() as f32;
            let entry = lut.lookup(s).expect("lookup hit");
            assert_eq!(entry.ring_idx as usize, k);
            assert!((entry.s_near - s).abs() < 1e-4);
            assert!(entry.local_tol > 0.0 && entry.inv_tol.is_finite());
        }
        assert!(lut.lookup(0.99).is_none());
    }

    #[test]
    fn grid_search_top_k_recovers_tilted_geometry_deterministically() {
        let mut poni = Poni::new();
        poni.pixel1 = 100e-6;
        poni.pixel2 = 100e-6;
        poni.distance = 0.2;
        poni.poni1 = 512.0 * 100e-6;
        poni.poni2 = 512.0 * 100e-6;
        poni.rot1 = 22.0_f64.to_radians();
        poni.rot2 = -8.0_f64.to_radians();
        poni.wavelength = 1.0e-10;
        let geom = Geometry::new(1024, 1024, poni.clone());
        let cal = synthetic_calibrant();
        let peaks = make_peaks_for(&geom, 32, 6);

        let opts = GridSearchOptions {
            distance_min: 0.08,
            distance_max: 0.5,
            distance_steps: 14,
            rot_max: 35.0_f64.to_radians(),
            rot_steps: 9,
            poni_search_radius_px: 80.0,
            poni_grid_steps: 3,
            tolerance_rad: 8.0e-3,
            max_peaks_for_grid: 300,
            max_ring_index: 10,
            top_k: 12,
        };
        let a = grid_search_top_k(
            &peaks,
            512.0,
            512.0,
            &cal,
            poni.wavelength,
            poni.pixel1,
            poni.pixel2,
            &opts,
        );
        let b = grid_search_top_k(
            &peaks,
            512.0,
            512.0,
            &cal,
            poni.wavelength,
            poni.pixel1,
            poni.pixel2,
            &opts,
        );
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0].poni.distance, b[0].poni.distance);
        assert!(
            a.iter().any(|c| {
                (c.poni.distance - poni.distance).abs() / poni.distance < 0.25
                    && (c.poni.rot1 - poni.rot1).abs() < 12.0_f64.to_radians()
            }),
            "top_k should include a candidate near the true tilted basin"
        );
    }

    #[test]
    fn find_symmetry_axes_recovers_axis_for_tilted_and_nonsquare_patterns() {
        let cal = synthetic_calibrant();

        // Horizontal symmetry axis near theta = 0 (rot1 = -72°, non-square pixels).
        let mut poni = Poni::new();
        poni.pixel1 = 2.0e-4;
        poni.pixel2 = 3.0e-4;
        poni.distance = 0.16;
        poni.poni1 = 250.0 * poni.pixel1;
        poni.poni2 = 150.0 * poni.pixel2;
        poni.rot1 = -72.0_f64.to_radians();
        poni.rot2 = 0.0;
        poni.wavelength = 5.0e-11;

        let dim1 = 1024usize;
        let dim2 = 1024usize;
        let tc = TrigConsts::new(poni.rot1, poni.rot2);
        let tths: Vec<f64> = cal
            .two_theta_rad(poni.wavelength)
            .into_iter()
            .flatten()
            .collect();
        let mut peaks = Vec::new();
        for r in (0..dim1).step_by(4) {
            for c in (0..dim2).step_by(4) {
                let t = tth_at(
                    r as f64,
                    c as f64,
                    poni.distance,
                    poni.poni1,
                    poni.poni2,
                    poni.pixel1,
                    poni.pixel2,
                    &tc,
                );
                if tths.iter().any(|&tk| (t - tk).abs() < 1.5e-3) {
                    peaks.push((r as f64, c as f64));
                }
            }
        }
        assert!(peaks.len() > 200);
        let axes = find_symmetry_axes(&peaks, dim1, dim2, poni.pixel1, poni.pixel2, 3);
        assert!(!axes.is_empty());
        let (th, s_m) = axes[0];
        let ang_err = th.min(std::f64::consts::PI - th);
        let dist_to_poni_px =
            (poni.poni1 * th.cos() + poni.poni2 * th.sin() - s_m).abs() / poni.pixel1;
        assert!(
            ang_err < 3.0_f64.to_radians(),
            "expected theta near 0/pi, got {:.2}°",
            th.to_degrees()
        );
        assert!(
            dist_to_poni_px < 25.0,
            "expected axis to pass within 25 px of PONI, got {dist_to_poni_px:.1} px (th={:.2}°, s={:.1} px)",
            th.to_degrees(),
            s_m / poni.pixel1
        );
    }
}

//! Candidate verification metrics, rotation matrix helpers, and ring selection.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::detector::Detector;
use crate::poni::Poni;

use super::super::calibrant::Calibrant;
use super::super::refinement::CalibrationResult;
use super::ring_extract::project_ring_pixel;
use super::{AutoCalibrateImageOptions, pixel_p123};

pub(super) fn distance_bounds(options: &AutoCalibrateImageOptions) -> (f64, f64) {
    if let Some(d0) = options.starting_distance
        && d0.is_finite()
        && d0 > 0.0
    {
        let factor = options.distance_tolerance_factor.max(1.1);
        return ((d0 / factor).max(0.01), d0 * factor);
    }
    let lo = options.distance_min.max(0.01);
    let hi = options.distance_max.max(lo * 1.1);
    (lo, hi)
}

/// Count distinct calibrant rings that have at least `min_pts_per_ring` assigned points.
pub(super) fn count_supported_rings(
    assignments: &[Option<usize>],
    min_pts_per_ring: usize,
) -> usize {
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for r in assignments.iter().flatten() {
        *counts.entry(*r).or_insert(0) += 1;
    }
    counts.values().filter(|&&c| c >= min_pts_per_ring).count()
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PeakMatchMetrics {
    pub(super) inlier_frac: f64,
    pub(super) inlier_rms_rad: f64,
    pub(super) ring_recall: f64,
    pub(super) chance_frac: f64,
}

impl Default for PeakMatchMetrics {
    fn default() -> Self {
        Self {
            inlier_frac: 0.0,
            inlier_rms_rad: 0.0,
            ring_recall: 0.0,
            chance_frac: 1.0,
        }
    }
}

pub(super) fn is_verified_calibration(
    res: &CalibrationResult,
    n_rings: usize,
    metrics: &PeakMatchMetrics,
    n_total_peaks: usize,
    d_min: f64,
    d_max: f64,
    has_distance_hint: bool,
) -> bool {
    if !res.poni.distance.is_finite()
        || res.poni.distance <= 0.005
        || !res.rms_rad.is_finite()
        || res.rms_rad >= 1.5e-3
        || n_rings < 3
        || metrics.inlier_frac < 0.45
        || metrics.ring_recall < 0.55
        || !metrics.inlier_rms_rad.is_finite()
        || metrics.inlier_rms_rad >= 1.5e-3
    {
        return false;
    }
    let min_assigned = ((n_total_peaks * 2) / 3).clamp(15, 40);
    if res.assignments.iter().filter(|a| a.is_some()).count() < min_assigned {
        return false;
    }
    if has_distance_hint && (res.poni.distance < d_min * 0.5 || res.poni.distance > d_max * 1.5) {
        return false;
    }
    true
}

/// 3x3 rotation matrix mapping detector frame `(p1, p2, p3)` to lab frame `(x, y, z)`,
/// matching `refinement::tth_at`.
#[inline]
pub(super) fn rotation_matrix(poni: &Poni) -> [[f64; 3]; 3] {
    let (sr1, cr1) = poni.rot1.sin_cos();
    let (sr2, cr2) = poni.rot2.sin_cos();
    let (sr3, cr3) = poni.rot3.sin_cos();
    [
        [
            cr2 * cr3,
            cr3 * sr1 * sr2 - cr1 * sr3,
            -(cr1 * cr3 * sr2 + sr1 * sr3),
        ],
        [
            cr2 * sr3,
            cr1 * cr3 + sr1 * sr2 * sr3,
            cr3 * sr1 - cr1 * sr2 * sr3,
        ],
        [sr2, -cr2 * sr1, cr1 * cr2],
    ]
}

/// Evaluate unbiased image-wide peak agreement with a candidate geometry:
///
/// - Uses a spacing-aware tolerance `min(tol_rad, 0.35 * local_ring_spacing)` so
///   artificially small distances with dense high-order rings cannot score 100%
///   inliers by chance.
/// - Computes `ring_recall` over the predicted calibrant rings inside the
///   observed 2θ span `[p02, p98]` (weighted by calibrant intensity when known),
///   catching sub-multiple aliases (e.g. `D / √2` on LaB6 where half of the
///   predicted rings are completely absent).
pub(super) fn evaluate_peak_match(
    peaks: &[(f64, f64)],
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    calibrant: &Calibrant,
    tol_rad: f64,
    max_ring_index: usize,
    detector: Option<&Arc<Detector>>,
) -> PeakMatchMetrics {
    if peaks.is_empty() {
        return PeakMatchMetrics::default();
    }
    let max_cal_i = calibrant
        .intensities
        .iter()
        .filter_map(|&v| v)
        .fold(0.0_f64, f64::max);

    let mut raw_targets: Vec<(f64, f64)> = calibrant
        .two_theta_rad(poni.wavelength)
        .into_iter()
        .enumerate()
        .take(max_ring_index.max(35))
        .filter_map(|(idx, opt_t)| {
            let t = opt_t?;
            if !t.is_finite() || t <= 1e-4 {
                return None;
            }
            let w = if max_cal_i > 0.0 {
                calibrant
                    .intensities
                    .get(idx)
                    .copied()
                    .flatten()
                    .map(|v| (v / max_cal_i).sqrt().max(0.15))
                    .unwrap_or(0.25)
            } else {
                1.0
            };
            Some((t, w))
        })
        .collect();
    if raw_targets.is_empty() {
        return PeakMatchMetrics::default();
    }
    raw_targets.sort_by(|a, b| a.0.total_cmp(&b.0));

    let n_t = raw_targets.len();
    // (tth, local_tol, weight)
    let mut targets: Vec<(f64, f64, f64)> = Vec::with_capacity(n_t);
    for k in 0..n_t {
        let gap_lo = if k > 0 {
            raw_targets[k].0 - raw_targets[k - 1].0
        } else {
            f64::INFINITY
        };
        let gap_hi = if k + 1 < n_t {
            raw_targets[k + 1].0 - raw_targets[k].0
        } else {
            f64::INFINITY
        };
        let spacing = gap_lo.min(gap_hi);
        let local_tol = if spacing.is_finite() {
            tol_rad.min(0.35 * spacing).max(2.0e-4)
        } else {
            tol_rad
        };
        targets.push((raw_targets[k].0, local_tol, raw_targets[k].1));
    }

    let r = rotation_matrix(poni);
    let mut hits = 0usize;
    let mut sq_err_sum = 0.0_f64;
    let mut ring_hits = vec![0usize; n_t];
    let mut obs_tths = Vec::with_capacity(peaks.len());

    for &(d1, d2) in peaks {
        let (p1, p2, p3) = pixel_p123(detector.map(Arc::as_ref), dim1, dim2, poni, d1, d2);
        let x = p1 * r[0][0] + p2 * r[0][1] + p3 * r[0][2];
        let y = p1 * r[1][0] + p2 * r[1][1] + p3 * r[1][2];
        let z = p1 * r[2][0] + p2 * r[2][1] + p3 * r[2][2];
        let tth = (x * x + y * y).sqrt().atan2(z);
        if !tth.is_finite() {
            continue;
        }
        obs_tths.push(tth);

        let pos = targets.partition_point(|&(t, _, _)| t < tth);
        let mut best_k = usize::MAX;
        let mut best_err = f64::INFINITY;
        for cand_k in [pos.saturating_sub(1), pos] {
            if cand_k < n_t {
                let err = (tth - targets[cand_k].0).abs();
                if err < best_err {
                    best_err = err;
                    best_k = cand_k;
                }
            }
        }
        if best_k != usize::MAX && best_err <= targets[best_k].1 {
            hits += 1;
            sq_err_sum += best_err * best_err;
            ring_hits[best_k] += 1;
        }
    }

    if hits == 0 || obs_tths.is_empty() {
        return PeakMatchMetrics::default();
    }

    let inlier_frac = hits as f64 / peaks.len() as f64;
    let inlier_rms_rad = (sq_err_sum / hits as f64).sqrt();

    // Compute observed 2θ span [p02, p98] (robust to a few stray outlier spots
    // and beamstop-masked inner regions).
    obs_tths.sort_by(|a, b| a.total_cmp(b));
    let n_obs = obs_tths.len();
    let tth_lo = obs_tths[(n_obs / 50).min(n_obs - 1)];
    let tth_hi = obs_tths[((n_obs * 49) / 50).min(n_obs - 1)];

    let min_hits_for_ring = 2usize;
    let tc_det = detector.map(|_| crate::geometry::math::TrigonometricConstants::new(poni));
    let max_shift_px = (0.04 * dim1.max(dim2) as f64).clamp(16.0, 48.0);
    let map_ideal = |d1_i: f64, d2_i: f64| -> Option<(f64, f64)> {
        match (detector, tc_det.as_ref()) {
            (Some(det), Some(tc)) => super::super::distortion::invert_detector_pixel(
                det.as_ref(),
                dim1,
                dim2,
                poni,
                tc,
                d1_i,
                d2_i,
                max_shift_px,
            ),
            _ => Some((d1_i, d2_i)),
        }
    };
    // Direct beam position in pixel coordinates (for checking whether an inner
    // missing ring lies well outside any central beamstop).
    let beam_px = project_ring_pixel(poni, 0.0, 0.0).and_then(|(b1, b2)| map_ideal(b1, b2));
    let mut visible_w = 0.0_f64;
    let mut hit_w = 0.0_f64;
    let mut n_checked = 0usize;
    for (k, &(tth_k, local_tol, w)) in targets.iter().enumerate() {
        if tth_k - local_tol > tth_hi {
            break;
        }
        if tth_k + local_tol < tth_lo {
            // Check whether this inner ring projects cleanly onto valid
            // detector pixels outside a central beamstop (~40 px radius).
            // Catches sub-multiple aliases (e.g. D/√2 on LaB6) where the
            // innermost predicted ring is completely absent.
            let mut n_valid_az = 0usize;
            for a in 0..16 {
                let phi = 2.0 * PI * (a as f64) / 16.0;
                if let Some((d1, d2)) =
                    project_ring_pixel(poni, tth_k, phi).and_then(|(r, c)| map_ideal(r, c))
                    && d1 >= 4.0
                    && d2 >= 4.0
                    && d1 < (dim1 as f64 - 5.0)
                    && d2 < (dim2 as f64 - 5.0)
                {
                    let far_from_beam = beam_px
                        .map(|(b1, b2)| (d1 - b1).hypot(d2 - b2) >= 40.0)
                        .unwrap_or(true);
                    let idx = (d1.round() as usize) * dim2 + (d2.round() as usize);
                    if far_from_beam && valid[idx] {
                        n_valid_az += 1;
                    }
                }
            }
            if n_valid_az < 8 {
                continue;
            }
        }
        visible_w += w;
        if ring_hits[k] >= min_hits_for_ring {
            hit_w += w;
        }
        n_checked += 1;
        if n_checked >= 16 {
            break;
        }
    }
    let ring_recall = if visible_w > 0.0 {
        hit_w / visible_w
    } else {
        0.0
    };

    // Estimate chance hit rate from both (a) the geometric fraction of
    // [tth_lo, tth_hi] covered by ring inlier windows and (b) the empirical hit
    // rate when shifting observed 2θ values off-ring by ±(1.5, 2.5, 3.5) * tol.
    // Taking the maximum catches both uniform noise and peaks piled up in dense
    // high-2θ ring forests under extreme tilt.
    let span_tth = tth_hi - tth_lo;
    let interval_chance = if span_tth > 1e-6 {
        let mut covered = 0.0_f64;
        let mut cur_lo = f64::NEG_INFINITY;
        let mut cur_hi = f64::NEG_INFINITY;
        for &(tth_k, local_tol, _) in &targets {
            let a = (tth_k - local_tol).max(tth_lo);
            let b = (tth_k + local_tol).min(tth_hi);
            if b <= a {
                continue;
            }
            if a <= cur_hi {
                cur_hi = cur_hi.max(b);
            } else {
                if cur_hi > cur_lo {
                    covered += cur_hi - cur_lo;
                }
                cur_lo = a;
                cur_hi = b;
            }
        }
        if cur_hi > cur_lo {
            covered += cur_hi - cur_lo;
        }
        (covered / span_tth).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let shift_offsets = [
        -3.5 * tol_rad,
        -2.5 * tol_rad,
        -1.5 * tol_rad,
        1.5 * tol_rad,
        2.5 * tol_rad,
        3.5 * tol_rad,
    ];
    let mut shifted_hits_total = 0usize;
    for &dt in &shift_offsets {
        for &tth in &obs_tths {
            let t_s = tth + dt;
            if t_s <= 0.0 {
                continue;
            }
            let pos = targets.partition_point(|&(t, _, _)| t < t_s);
            let hit = [pos.saturating_sub(1), pos]
                .into_iter()
                .any(|ck| ck < n_t && (t_s - targets[ck].0).abs() <= targets[ck].1);
            if hit {
                shifted_hits_total += 1;
            }
        }
    }
    let shifted_chance =
        (shifted_hits_total as f64 / (shift_offsets.len() * peaks.len()) as f64).clamp(0.0, 1.0);
    let chance_frac = interval_chance.max(shifted_chance);

    PeakMatchMetrics {
        inlier_frac,
        inlier_rms_rad,
        ring_recall,
        chance_frac,
    }
}

/// Select strong calibrant rings (sorted by 2θ) for the 1D radial distance
/// scan. When relative intensities are available, drops very weak reflections
/// (`< 3%` of max) so dense 100–600 ring calibrants don't create false aliases,
/// while still honoring `max_ring_index` for high-order-only geometries.
pub(super) fn select_initial_tth_rings(
    calibrant: &Calibrant,
    wavelength_m: f64,
    max_ring_index: usize,
) -> Vec<f64> {
    let raw = calibrant.two_theta_rad(wavelength_m);
    let intensities = &calibrant.intensities;
    let has_intensities = intensities.iter().any(|v| v.is_some());
    let pairs: Vec<(f64, f64)> = raw
        .into_iter()
        .take(max_ring_index)
        .enumerate()
        .filter_map(|(k, opt_t)| {
            let t = opt_t.filter(|v| v.is_finite() && *v > 1e-4 && *v < PI * 0.49)?;
            let w = intensities.get(k).copied().flatten().unwrap_or(100.0);
            Some((t, w))
        })
        .collect();
    if pairs.is_empty() {
        return Vec::new();
    }
    let max_i = pairs.iter().map(|p| p.1).fold(0.0_f64, f64::max);
    if has_intensities && max_i > 0.0 {
        let strong: Vec<f64> = pairs
            .iter()
            .filter(|&&(_, w)| w >= 0.03 * max_i)
            .map(|&(t, _)| t)
            .collect();
        if strong.len() >= 6 {
            return strong;
        }
    }
    pairs.into_iter().map(|(t, _)| t).collect()
}

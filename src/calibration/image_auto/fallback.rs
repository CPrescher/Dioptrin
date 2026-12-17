//! Step 5b & 6: Fast radial-profile calibration and coarse 5D / extreme-tilt
//! grid-search fallbacks.

use std::borrow::Cow;
use std::sync::Arc;

use rayon::prelude::*;

use crate::detector::{Detector, DetectorTransform, inverse_delta, inverse_grid_point, swaps_axes};
use crate::poni::Poni;

use super::super::auto::{AutoCalibrateDiagnostics, AutoCalibrateError};
use super::super::calibrant::Calibrant;
use super::super::center::{RingCenterOptions, estimate_ring_center};
use super::super::grid_search::{
    GridSearchCandidate, GridSearchOptions, grid_search_top_k, grid_search_top_k_beam_centered,
    grid_search_top_k_extreme_tilt,
};
use super::super::refinement::{
    CalibrationOptions, CalibrationPoints, CalibrationResult, Loss, refine,
};
use super::preprocess::LocalNoiseGrid;
use super::radial_profile::{
    build_peak_radial_profile_1d, build_radial_profile_1d, refine_center_sharpness,
    scan_distances_1d,
};
use super::ring_extract::{
    estimate_profile_fwhm_px, iterative_2d_refine, refine_on_detected_peaks,
};
use super::{
    AutoCalibrateImageOptions, AutoCalibrateProgress, AutoCalibrateStage, count_supported_rings,
    evaluate_peak_match, is_verified_calibration, make_geometry,
};

#[allow(clippy::type_complexity)]
pub(super) fn try_radial_profile_calibration<F>(
    image: &[f64],
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    peaks: &[(f64, f64)],
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    d_min: f64,
    d_max: f64,
    options: &AutoCalibrateImageOptions,
    on_progress: &mut F,
) -> Result<Option<(CalibrationResult, AutoCalibrateDiagnostics, usize)>, AutoCalibrateError>
where
    F: FnMut(AutoCalibrateProgress) -> bool,
{
    // Work in an isotropic metric coordinate frame scaled by p_min so non-square
    // pixels (pixel1 != pixel2) still form circles for center estimation and 1D profiles.
    let p_min = pixel1.min(pixel2);
    let scale1 = pixel1 / p_min;
    let scale2 = pixel2 / p_min;
    let iso_peaks: Vec<(f64, f64)> = peaks
        .iter()
        .map(|&(d1, d2)| (d1 * scale1, d2 * scale2))
        .collect();

    let diag_iso = (dim1 as f64 * scale1).hypot(dim2 as f64 * scale2);
    let max_radius = (2.5 * diag_iso).max(2000.0);

    let ransac_peaks: Vec<(f64, f64)> = if iso_peaks.len() > 600 {
        let step = iso_peaks.len().div_ceil(600);
        iso_peaks.iter().step_by(step).copied().collect()
    } else {
        iso_peaks.clone()
    };
    let center_opts = RingCenterOptions {
        max_trials: 2500,
        radial_bin_width_px: 4.0,
        top_k_bins: 12,
        max_radius_px: max_radius,
        ..RingCenterOptions::default()
    };
    let Some(coarse_center) = estimate_ring_center(&ransac_peaks, &center_opts) else {
        return Ok(None);
    };
    let center_iso =
        refine_center_sharpness(&iso_peaks, (coarse_center.d1, coarse_center.d2), max_radius);
    let center_px = (center_iso.0 / scale1, center_iso.1 / scale2);
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::EstimatingCenter,
        message: format!(
            "Estimated ring center ({:.1}, {:.1}) px",
            center_px.0, center_px.1
        ),
        progress: 0.30,
        peaks: None,
        ring_center_px: Some(center_px),
        candidate_poni: None,
        candidate_rms_rad: None,
        n_rings: None,
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    // If distance is fixed and a starting_distance was supplied, use it directly.
    let mut dist_candidates: Vec<(f64, f64)> = Vec::new();
    let mut n_detected_1d = 0usize;
    let mut est_fwhm_px: Option<f64> = None;
    if !options.refine_mask.distance
        && let Some(d0) = options.starting_distance
    {
        dist_candidates.push((d0, 1.0));
    } else {
        let mut r_min_valid_hint: Option<usize> = None;
        if let Some(profile) =
            build_radial_profile_1d(image, valid, dim1, dim2, center_iso, scale1, scale2)
        {
            r_min_valid_hint = Some(profile.r_min_obs);
            est_fwhm_px = estimate_profile_fwhm_px(&profile);
            n_detected_1d = n_detected_1d.max(profile.peaks_r.len());
            dist_candidates.extend(scan_distances_1d(
                &profile,
                calibrant,
                wavelength_m,
                p_min,
                d_min,
                d_max,
                options.starting_distance,
                options.max_ring_index,
                6,
            ));
        }
        if let Some(peak_profile) = build_peak_radial_profile_1d(
            &iso_peaks,
            dim1,
            dim2,
            center_iso,
            scale1,
            scale2,
            r_min_valid_hint,
        ) {
            n_detected_1d = n_detected_1d.max(peak_profile.peaks_r.len());
            for (d, sc) in scan_distances_1d(
                &peak_profile,
                calibrant,
                wavelength_m,
                p_min,
                d_min,
                d_max,
                options.starting_distance,
                options.max_ring_index,
                6,
            ) {
                if dist_candidates
                    .iter()
                    .all(|&(cd, _)| (d / cd - 1.0).abs() > 0.05)
                {
                    dist_candidates.push((d, sc));
                }
            }
        }
    }
    if dist_candidates.is_empty() {
        return Ok(None);
    }

    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::ScanningDistances,
        message: format!(
            "Found {} distance candidates (top {:.1} mm)",
            dist_candidates.len(),
            dist_candidates[0].0 * 1e3
        ),
        progress: 0.42,
        peaks: None,
        ring_center_px: Some(center_px),
        candidate_poni: None,
        candidate_rms_rad: None,
        n_rings: None,
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    // Convert logical ring center to base physical detector metres (pyFAI
    // pixel-center +0.5 convention). Anchor at the nearest point on the
    // detector via `det.position` so non-uniform module/ASIC gaps and spline
    // offsets are preserved even when the ring center lies off-detector, then
    // extrapolate any off-detector overshoot linearly along the base axes.
    let (bootstrap_p1, bootstrap_p2) = match options.detector.as_ref() {
        Some(det) => {
            let r_grid = center_px.0 + 0.5;
            let c_grid = center_px.1 + 0.5;
            let r_clamped = r_grid.clamp(0.0, dim1 as f64);
            let c_clamped = c_grid.clamp(0.0, dim2 as f64);
            let pos = det.position([dim1, dim2], r_clamped, c_clamped);
            let dr = r_grid - r_clamped;
            let dc = c_grid - c_clamped;
            if dr == 0.0 && dc == 0.0 {
                (pos[1], pos[2])
            } else {
                let op = det.position_transform();
                let [bp1, bp2] = det.base_effective_pixels([dim1, dim2]);
                let (dr_b, dc_b) = inverse_delta(op, dr, dc);
                (pos[1] + dr_b * bp1, pos[2] + dc_b * bp2)
            }
        }
        None => (
            center_iso.0 * p_min + 0.5 * pixel1,
            center_iso.1 * p_min + 0.5 * pixel2,
        ),
    };
    let fine_w = options
        .search_half_width_px
        .map(|w| w.clamp(3, 24))
        .unwrap_or_else(|| {
            est_fwhm_px
                .map(|w| (w * 1.1).round().clamp(4.0, 12.0) as usize)
                .unwrap_or(4)
        });
    let mid_w = (fine_w * 2).clamp(7, 20);
    let coarse_w = (fine_w * 3).clamp(14, 28);
    // Progressive coarse-to-fine ring expansion: lock the coarse geometry on
    // the innermost 6 rings first (preventing outer ring-jumping when initial
    // tilt/distance is approximate), then expand to 12 and finally up to
    // `max_ring_index.min(28)` rings for final polish.
    let final_max_rings = options.max_ring_index.clamp(8, 28);
    let mid_max_rings = final_max_rings.min(12);
    let coarse_max_rings = final_max_rings.min(6);
    let passes = [
        (coarse_w, 3.0e-3, 96usize, coarse_max_rings),
        (mid_w, 1.5e-3, 128, mid_max_rings),
        (fine_w, 8.0e-4, 128, final_max_rings),
    ];

    let has_hint = options.starting_distance.is_some();
    let mut best: Option<(
        CalibrationResult,
        AutoCalibrateDiagnostics,
        usize,
        f64,
        bool,
    )> = None;
    let n_cands = dist_candidates.len().max(1);
    for (cand_idx, &(d_cand, d_score)) in dist_candidates.iter().enumerate() {
        let mut init = Poni::new();
        init.pixel1 = pixel1;
        init.pixel2 = pixel2;
        init.distance = d_cand;
        init.poni1 = bootstrap_p1;
        init.poni2 = bootstrap_p2;
        init.rot1 = 0.0;
        init.rot2 = 0.0;
        init.rot3 = 0.0;
        init.wavelength = wavelength_m;

        let smooth_res = iterative_2d_refine(
            residual,
            noise,
            sigma_r,
            valid,
            dim1,
            dim2,
            init.clone(),
            calibrant,
            options,
            options.max_ring_index,
            &passes,
        );
        // Only fall back to peak-only refinement when 2D ring extraction did
        // not already achieve a tight multi-ring fit (e.g. spotty rings where
        // continuous azimuthal profiles are sparse).
        let need_peak_fallback = match &smooth_res {
            Some((r, nr)) => *nr < 6 || r.rms_rad >= 1.5e-3,
            None => true,
        };
        let peak_res = if need_peak_fallback {
            refine_on_detected_peaks(peaks, dim1, dim2, init, calibrant, options)
        } else {
            None
        };

        let mut slam_dunk = false;
        for (res, n_rings) in [smooth_res, peak_res].into_iter().flatten() {
            let m = evaluate_peak_match(
                peaks,
                valid,
                dim1,
                dim2,
                &res.poni,
                calibrant,
                2.0e-3,
                options.max_ring_index,
                options.detector.as_ref(),
            );
            let cur_ok =
                is_verified_calibration(&res, n_rings, &m, peaks.len(), d_min, d_max, has_hint);
            let clear_top1 = n_cands == 1 || dist_candidates[0].1 > 1.35 * dist_candidates[1].1;
            if (cand_idx >= 1 || clear_top1)
                && cur_ok
                && res.rms_rad < 3.5e-4
                && n_rings >= 6
                && m.inlier_frac >= 0.70
                && m.ring_recall >= 0.75
                && m.inlier_rms_rad < 5.0e-4
            {
                slam_dunk = true;
            }
            let eff_rms = res.rms_rad + 0.35 * m.inlier_rms_rad;
            let quality = (m.inlier_frac.max(0.05)
                * m.ring_recall.max(0.05).powi(2)
                * (n_rings as f64).sqrt()
                * d_score.max(0.1))
                / (eff_rms + 5.0e-5);
            let is_better = match &best {
                None => true,
                Some((_, _, _, b_qual, best_ok)) => {
                    if cur_ok != *best_ok {
                        cur_ok
                    } else {
                        quality > *b_qual
                    }
                }
            };
            if is_better {
                let diag = AutoCalibrateDiagnostics {
                    n_detected_ellipses: n_detected_1d,
                    n_identified_ellipses: n_rings,
                    bootstrap_distance: d_cand,
                    bootstrap_ring_center_d1: bootstrap_p1,
                    bootstrap_ring_center_d2: bootstrap_p2,
                };
                best = Some((res, diag, n_rings, quality, cur_ok));
            }
        }

        let frac = 0.45 + 0.30 * ((cand_idx + 1) as f64 / n_cands as f64);
        let (cand_poni, cand_rms, cand_rings, detail) = match &best {
            Some((r, _, nr, _, _)) => (
                Some(r.poni.clone()),
                Some(r.rms_rad),
                Some(*nr),
                format!(
                    "Refining candidate {}/{} (best {:.1} mm, {} rings, RMS {:.4}°)",
                    cand_idx + 1,
                    n_cands,
                    r.poni.distance * 1e3,
                    nr,
                    r.rms_rad.to_degrees()
                ),
            ),
            None => (
                None,
                None,
                None,
                format!(
                    "Refining candidate {}/{} ({:.1} mm)",
                    cand_idx + 1,
                    n_cands,
                    d_cand * 1e3
                ),
            ),
        };
        if !on_progress(AutoCalibrateProgress {
            stage: AutoCalibrateStage::RefiningCandidate,
            message: detail,
            progress: frac,
            peaks: None,
            ring_center_px: Some(center_px),
            candidate_poni: cand_poni,
            candidate_rms_rad: cand_rms,
            n_rings: cand_rings,
        }) {
            return Err(AutoCalibrateError::Cancelled);
        }
        if slam_dunk {
            break;
        }
    }

    Ok(best.map(|(res, diag, n_rings, _, _)| (res, diag, n_rings)))
}

// ---------- Step 6: Tilt / strip-detector fallback ----------

struct GridPeaks<'a> {
    op: DetectorTransform,
    pitches: [f64; 2],
    peaks: Cow<'a, [(f64, f64)]>,
}

/// Transform logical-frame peaks and pixel pitches into the detector's base
/// physical grid frame for 5D/extreme-tilt grid search, borrowing the input
/// slice directly when no transform is active.
fn prepare_grid_peaks<'a>(
    strong_peaks: &'a [(f64, f64)],
    dim1: usize,
    dim2: usize,
    pixel1: f64,
    pixel2: f64,
    detector: Option<&Arc<Detector>>,
) -> GridPeaks<'a> {
    let (op, pitches) = match detector {
        Some(det) => (
            det.position_transform(),
            det.base_effective_pixels([dim1, dim2]),
        ),
        None => (DetectorTransform::Identity, [pixel1, pixel2]),
    };
    let peaks = if op == DetectorTransform::Identity {
        Cow::Borrowed(strong_peaks)
    } else {
        Cow::Owned(
            strong_peaks
                .iter()
                .map(|&(d1, d2)| {
                    let (_, rb, cb) = inverse_grid_point(op, [dim1, dim2], d1 + 0.5, d2 + 0.5);
                    (rb - 0.5, cb - 0.5)
                })
                .collect(),
        )
    };
    GridPeaks { op, pitches, peaks }
}

fn grid_distance_schedule(
    d_min: f64,
    d_max: f64,
    options: &AutoCalibrateImageOptions,
) -> (f64, f64, usize) {
    match options.starting_distance {
        Some(d0) if d0.is_finite() && d0 > 0.0 => {
            if !options.refine_mask.distance {
                (d0, d0, 1)
            } else {
                let factor = options.distance_tolerance_factor.clamp(1.1, 1.6);
                ((d0 / factor).max(0.01), d0 * factor, 16)
            }
        }
        _ => {
            let hi = d_max.min(0.8).max(d_min * 1.5);
            (d_min, hi, 24)
        }
    }
}

struct GridFallbackContext<'a> {
    residual: &'a [f64],
    noise: &'a LocalNoiseGrid,
    sigma_r: f64,
    valid: &'a [bool],
    dim1: usize,
    dim2: usize,
    strong_peaks: &'a [(f64, f64)],
    calibrant: &'a Calibrant,
    options: &'a AutoCalibrateImageOptions,
}

impl<'a> GridFallbackContext<'a> {
    fn score(&self, res: &CalibrationResult) -> f64 {
        let m = evaluate_peak_match(
            self.strong_peaks,
            self.valid,
            self.dim1,
            self.dim2,
            &res.poni,
            self.calibrant,
            2.0e-3,
            self.options.max_ring_index,
            self.options.detector.as_ref(),
        );
        let eff_rms = res.rms_rad + 0.35 * m.inlier_rms_rad;
        (m.inlier_frac * m.ring_recall.max(0.05).powi(2)) / (eff_rms + 2.0e-4)
    }

    fn refine_and_score(
        &self,
        start_poni: &Poni,
        pts: &CalibrationPoints,
        refine_opts_coarse: &CalibrationOptions,
        refine_opts_fine: &CalibrationOptions,
        valid_poni: &(impl Fn(&Poni) -> bool + Sync),
        require_min_rings: bool,
    ) -> Option<(CalibrationResult, f64)> {
        let detector = self.options.detector.as_ref();
        let geom = make_geometry(self.dim1, self.dim2, start_poni.clone(), detector);
        let res_coarse = refine(&geom, pts, self.calibrant, refine_opts_coarse).ok()?;
        if !valid_poni(&res_coarse.poni) {
            return None;
        }
        let geom_fine = make_geometry(self.dim1, self.dim2, res_coarse.poni.clone(), detector);
        let res = match refine(&geom_fine, pts, self.calibrant, refine_opts_fine) {
            Ok(r) if valid_poni(&r.poni) && count_supported_rings(&r.assignments, 5) >= 3 => r,
            _ => {
                if require_min_rings && count_supported_rings(&res_coarse.assignments, 5) < 3 {
                    return None;
                }
                res_coarse
            }
        };
        let score = self.score(&res);
        Some((res, score))
    }

    fn polish(&self, start_poni: Poni, n_az: usize) -> Option<(CalibrationResult, usize, f64)> {
        let polish_ring_cap = self.options.max_ring_index;
        let polish_fine = self
            .options
            .search_half_width_px
            .map(|w| w.clamp(3, 16))
            .unwrap_or(4);
        let polish_coarse = (polish_fine * 2).clamp(8, 20);
        let final_polish_rings = self.options.max_ring_index.clamp(8, 28);
        let polish_passes = [
            (polish_coarse, 2.0e-3, n_az, final_polish_rings.min(8)),
            (polish_fine, 1.0e-3, n_az, final_polish_rings.min(16)),
            (polish_fine, 8.0e-4, n_az, final_polish_rings),
        ];
        let (polished, n_rings) = iterative_2d_refine(
            self.residual,
            self.noise,
            self.sigma_r,
            self.valid,
            self.dim1,
            self.dim2,
            start_poni,
            self.calibrant,
            self.options,
            polish_ring_cap,
            &polish_passes,
        )?;
        let pol_score = self.score(&polished);
        Some((polished, n_rings, pol_score))
    }
}

fn select_best_grid_candidate<'a>(
    candidates: &'a [GridSearchCandidate],
    refine_and_score: &(impl Fn(&Poni) -> Option<(CalibrationResult, f64)> + Sync),
) -> Option<(CalibrationResult, &'a GridSearchCandidate, f64)> {
    candidates
        .par_iter()
        .enumerate()
        .filter_map(|(idx, cand)| {
            refine_and_score(&cand.poni).map(|(res, score)| (res, cand, score, idx))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.3.cmp(&a.3)))
        .map(|(res, cand, score, _)| (res, cand, score))
}

fn grid_diagnostics(
    n_candidates: usize,
    n_rings: usize,
    winning: &GridSearchCandidate,
) -> AutoCalibrateDiagnostics {
    AutoCalibrateDiagnostics {
        n_detected_ellipses: n_candidates,
        n_identified_ellipses: n_rings,
        bootstrap_distance: winning.poni.distance,
        bootstrap_ring_center_d1: winning.poni.poni1,
        bootstrap_ring_center_d2: winning.poni.poni2,
    }
}

fn points_from_peaks(peaks: &[(f64, f64)]) -> CalibrationPoints {
    let mut pts = CalibrationPoints::new();
    for &(d1, d2) in peaks {
        pts.push(d1, d2, None);
    }
    pts
}

#[allow(clippy::type_complexity)]
pub(super) fn try_grid_fallback<F>(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    peaks: &[(f64, f64)],
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    d_min: f64,
    d_max: f64,
    is_strip_detector: bool,
    options: &AutoCalibrateImageOptions,
    on_progress: &mut F,
) -> Result<Option<(CalibrationResult, AutoCalibrateDiagnostics, usize)>, AutoCalibrateError>
where
    F: FnMut(AutoCalibrateProgress) -> bool,
{
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::GridSearch,
        message: "Running 5D tilted/strip grid search…".into(),
        progress: 0.78,
        peaks: None,
        ring_center_px: None,
        candidate_poni: None,
        candidate_rms_rad: None,
        n_rings: None,
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    let strong_peaks: &[(f64, f64)] = &peaks[..peaks.len().min(800)];
    let grid = prepare_grid_peaks(
        strong_peaks,
        dim1,
        dim2,
        pixel1,
        pixel2,
        options.detector.as_ref(),
    );
    let [grid_p1, grid_p2] = grid.pitches;
    let grid_peaks: &[(f64, f64)] = &grid.peaks;
    let cx = grid_peaks.iter().map(|p| p.0).sum::<f64>() / grid_peaks.len() as f64;
    let cy = grid_peaks.iter().map(|p| p.1).sum::<f64>() / grid_peaks.len() as f64;

    let (grid_d_min, grid_d_max, grid_d_steps) = grid_distance_schedule(d_min, d_max, options);
    let grid_opts = GridSearchOptions {
        distance_min: grid_d_min,
        distance_max: grid_d_max,
        distance_steps: grid_d_steps,
        rot_max: 45.0_f64.to_radians(),
        rot_steps: 15,
        poni_search_radius_px: (0.30 * dim1.max(dim2) as f64).clamp(150.0, 450.0),
        poni_grid_steps: if is_strip_detector { 17 } else { 13 },
        tolerance_rad: 8.0e-3,
        max_peaks_for_grid: 400,
        max_ring_index: options.max_ring_index.min(36),
        top_k: 40,
    };

    // Search both regimes:
    // 1. PONI near peak centroid (side/off-axis tilted detectors where the detector
    //    faces the sample at high 2θ and the direct beam is far off-detector).
    // 2. Direct beam near peak centroid (tilted detectors where the beam stays
    //    near/on the detector and PONI shifts off-detector by D·tan(tilt)).
    let (mut candidates, beam_candidates) = rayon::join(
        || {
            grid_search_top_k(
                grid_peaks,
                cx,
                cy,
                calibrant,
                wavelength_m,
                grid_p1,
                grid_p2,
                &grid_opts,
            )
        },
        || {
            if is_strip_detector {
                Vec::new()
            } else {
                let mut beam_opts = grid_opts.clone();
                beam_opts.poni_grid_steps = 9;
                grid_search_top_k_beam_centered(
                    grid_peaks,
                    cx,
                    cy,
                    calibrant,
                    wavelength_m,
                    grid_p1,
                    grid_p2,
                    &beam_opts,
                )
            }
        },
    );
    candidates.extend(beam_candidates);
    for cand in &mut candidates {
        cand.poni.pixel1 = pixel1;
        cand.poni.pixel2 = pixel2;
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let pts = points_from_peaks(strong_peaks);
    let refine_opts_coarse = CalibrationOptions {
        mask: options.refine_mask,
        loss: Loss::Huber { c: 2.0e-3 },
        auto_assign_rings: true,
        assign_tolerance_rad: grid_opts.tolerance_rad.max(5.0e-3),
        max_iter: options.max_iter,
        tol: options.tol,
    };
    let refine_opts_fine = CalibrationOptions {
        mask: options.refine_mask,
        loss: Loss::Huber { c: 1.0e-3 },
        auto_assign_rings: true,
        assign_tolerance_rad: 3.0e-3,
        max_iter: options.max_iter,
        tol: options.tol,
    };

    let ctx = GridFallbackContext {
        residual,
        noise,
        sigma_r,
        valid,
        dim1,
        dim2,
        strong_peaks,
        calibrant,
        options,
    };
    let max_rot_rad = 60.0_f64.to_radians();
    let valid_tilt = |p: &Poni| {
        p.distance.is_finite()
            && p.distance > 0.005
            && p.rot1.abs() <= max_rot_rad
            && p.rot2.abs() <= max_rot_rad
    };
    let refine_and_score = |start_poni: &Poni| {
        ctx.refine_and_score(
            start_poni,
            &pts,
            &refine_opts_coarse,
            &refine_opts_fine,
            &valid_tilt,
            false,
        )
    };

    let Some((mut grid_res, winning, mut grid_score)) =
        select_best_grid_candidate(&candidates, &refine_and_score)
    else {
        return Ok(None);
    };

    // Check the mirror-tilt twin around the direct-beam intersection: for a
    // tilted detector where the beam is near the detector, `(rot1, rot2)` and
    // `(-rot1, -rot2)` produce nearly identical ellipse axis ratios and differ
    // only in the small sign of the center shift. Testing the twin takes ~1 ms
    // and breaks any mirror-tilt local minimum.
    let p = &grid_res.poni;
    if p.rot1.abs().max(p.rot2.abs()) > 5.0_f64.to_radians() && p.rot1.cos().abs() > 0.2 {
        let b1 = p.poni1 + p.distance * p.rot2.tan() / p.rot1.cos();
        let b2 = p.poni2 - p.distance * p.rot1.tan();
        let mut twin = p.clone();
        twin.rot1 = -p.rot1;
        twin.rot2 = -p.rot2;
        twin.poni1 = b1 - twin.distance * twin.rot2.tan() / twin.rot1.cos();
        twin.poni2 = b2 + twin.distance * twin.rot1.tan();
        if let Some((twin_res, twin_score)) = refine_and_score(&twin)
            && twin_score > grid_score
        {
            grid_res = twin_res;
            grid_score = twin_score;
        }
    }

    let grid_n_rings = count_supported_rings(&grid_res.assignments, 5);
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::PolishingGrid,
        message: format!(
            "Polishing tilted geometry ({:.1} mm, {} rings, RMS {:.4}°)",
            grid_res.poni.distance * 1e3,
            grid_n_rings,
            grid_res.rms_rad.to_degrees()
        ),
        progress: 0.90,
        peaks: None,
        ring_center_px: None,
        candidate_poni: Some(grid_res.poni.clone()),
        candidate_rms_rad: Some(grid_res.rms_rad),
        n_rings: Some(grid_n_rings),
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    let n_az = if is_strip_detector { 360 } else { 128 };
    if let Some((polished, n_rings, pol_score)) = ctx.polish(grid_res.poni.clone(), n_az)
        && n_rings >= 3
        && pol_score >= grid_score * 0.9
    {
        return Ok(Some((
            polished,
            grid_diagnostics(candidates.len(), n_rings, winning),
            n_rings,
        )));
    }

    Ok(Some((
        grid_res,
        grid_diagnostics(candidates.len(), grid_n_rings, winning),
        grid_n_rings,
    )))
}

#[allow(clippy::type_complexity)]
pub(super) fn try_extreme_tilt_fallback<F>(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    peaks: &[(f64, f64)],
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    d_min: f64,
    d_max: f64,
    is_strip_detector: bool,
    options: &AutoCalibrateImageOptions,
    on_progress: &mut F,
) -> Result<Option<(CalibrationResult, AutoCalibrateDiagnostics, usize)>, AutoCalibrateError>
where
    F: FnMut(AutoCalibrateProgress) -> bool,
{
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::GridSearch,
        message: "Running extreme-tilt symmetry-guided search…".into(),
        progress: 0.91,
        peaks: None,
        ring_center_px: None,
        candidate_poni: None,
        candidate_rms_rad: None,
        n_rings: None,
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    let strong_peaks: &[(f64, f64)] = &peaks[..peaks.len().min(800)];
    let grid = prepare_grid_peaks(
        strong_peaks,
        dim1,
        dim2,
        pixel1,
        pixel2,
        options.detector.as_ref(),
    );
    let [grid_p1, grid_p2] = grid.pitches;
    let (base_dim1, base_dim2) = if swaps_axes(grid.op) {
        (dim2, dim1)
    } else {
        (dim1, dim2)
    };
    let grid_peaks: &[(f64, f64)] = &grid.peaks;

    let (grid_d_min, grid_d_max, grid_d_steps) = grid_distance_schedule(d_min, d_max, options);
    let grid_opts = GridSearchOptions {
        distance_min: grid_d_min,
        distance_max: grid_d_max,
        distance_steps: grid_d_steps,
        rot_max: 84.0_f64.to_radians(),
        rot_steps: 17,
        poni_search_radius_px: 0.0,
        poni_grid_steps: 65,
        tolerance_rad: 8.0e-3,
        max_peaks_for_grid: 200,
        max_ring_index: options.max_ring_index.min(24),
        top_k: 60,
    };

    let mut candidates = grid_search_top_k_extreme_tilt(
        grid_peaks,
        base_dim1,
        base_dim2,
        calibrant,
        wavelength_m,
        grid_p1,
        grid_p2,
        &grid_opts,
    );
    for cand in &mut candidates {
        cand.poni.pixel1 = pixel1;
        cand.poni.pixel2 = pixel2;
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let pts = points_from_peaks(strong_peaks);
    let refine_opts_coarse = CalibrationOptions {
        mask: options.refine_mask,
        loss: Loss::Huber { c: 3.0e-3 },
        auto_assign_rings: true,
        assign_tolerance_rad: 1.5e-2,
        max_iter: options.max_iter,
        tol: options.tol,
    };
    let refine_opts_fine = CalibrationOptions {
        mask: options.refine_mask,
        loss: Loss::Huber { c: 1.0e-3 },
        auto_assign_rings: true,
        assign_tolerance_rad: 3.0e-3,
        max_iter: options.max_iter,
        tol: options.tol,
    };

    let ctx = GridFallbackContext {
        residual,
        noise,
        sigma_r,
        valid,
        dim1,
        dim2,
        strong_peaks,
        calibrant,
        options,
    };
    let max_rot_rad = 86.0_f64.to_radians();
    let valid_tilt = |p: &Poni| {
        p.distance.is_finite()
            && p.distance > 0.005
            && p.rot1.abs() <= max_rot_rad
            && p.rot2.abs() <= max_rot_rad
            && (p.rot1.cos() * p.rot2.cos()).abs() > 0.05
    };
    let refine_and_score = |start_poni: &Poni| {
        ctx.refine_and_score(
            start_poni,
            &pts,
            &refine_opts_coarse,
            &refine_opts_fine,
            &valid_tilt,
            true,
        )
    };

    let Some((grid_res, winning, grid_score)) =
        select_best_grid_candidate(&candidates, &refine_and_score)
    else {
        return Ok(None);
    };

    let grid_n_rings = count_supported_rings(&grid_res.assignments, 5);
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::PolishingGrid,
        message: format!(
            "Polishing extreme-tilt geometry ({:.1} mm, {} rings, RMS {:.4}°)",
            grid_res.poni.distance * 1e3,
            grid_n_rings,
            grid_res.rms_rad.to_degrees()
        ),
        progress: 0.94,
        peaks: None,
        ring_center_px: None,
        candidate_poni: Some(grid_res.poni.clone()),
        candidate_rms_rad: Some(grid_res.rms_rad),
        n_rings: Some(grid_n_rings),
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    let n_az = if is_strip_detector { 360 } else { 180 };
    if let Some((polished, n_rings, pol_score)) = ctx.polish(grid_res.poni.clone(), n_az) {
        if n_rings >= 4 && pol_score >= grid_score * 0.9 {
            return Ok(Some((
                polished,
                grid_diagnostics(candidates.len(), n_rings, winning),
                n_rings,
            )));
        }
        if n_rings >= 4 && polished.rms_rad < 1.5e-3 && grid_n_rings >= 4 {
            return Ok(Some((
                grid_res,
                grid_diagnostics(candidates.len(), grid_n_rings, winning),
                grid_n_rings,
            )));
        }
    }

    Ok(None)
}

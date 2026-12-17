//! Known-geometry 2D ring-peak extraction and iterative image refinement.

use std::sync::Arc;

use crate::detector::Detector;
use crate::poni::Poni;

use super::super::auto::AutoCalibrateError;
use super::super::calibrant::Calibrant;
use super::super::refinement::{
    CalibrationOptions, CalibrationPoints, CalibrationResult, Loss, ParamMask, refine,
};
use super::preprocess::{
    LocalNoiseGrid, build_valid_mask, compute_residual_and_noise, scan_robust_peaks,
};
use super::ring_extract::{extract_ring_peaks_2d, extract_ring_peaks_2d_with_tangent};
use super::{
    PixelWarp, count_supported_rings, detector_visible_ring_limit, evaluate_peak_match,
    extend_to_all_detector_rings, make_geometry, pixel_p123, validate_detector,
};

/// Configuration for [`extract_ring_peaks`] and [`refine_image`].
#[derive(Debug, Clone)]
pub struct RefineImageOptions {
    /// Parameter mask for Levenberg–Marquardt refinement.
    /// Defaults to wavelength and `rot3` fixed, `(distance, poni1, poni2, rot1, rot2)` free.
    /// Note: `rot3` is always kept fixed during `2θ` refinement (since `2θ` is
    /// invariant to `rot3`); pass `polarization_factor` to calibrate `rot3`.
    pub refine_mask: ParamMask,
    /// Maximum calibrant ring index searched (default `100`).
    pub max_ring_index: usize,
    /// Optional cap on the number of visible calibrant rings included.
    /// Initial wide-window passes lock onto up to `min(k, 16)` inner rings,
    /// then the tangent-averaged outer-ring extension polishes up to `k`
    /// rings (or every geometrically visible resolved ring up to
    /// `max_ring_index` when `None`, the default).
    pub max_rings: Option<usize>,
    /// Number of azimuthal sectors sampled around each ring (default `72`).
    pub n_azimuth: usize,
    /// Optional upper intensity limit (`None` auto-detects flat-topped
    /// saturation plateaus `>= 65_000`).
    pub intensity_limit: Option<f64>,
    /// Optional base radial search half-width in pixels (`>= 3`). When `None`
    /// (default), auto-selects from detector size and shrinks across refinement
    /// passes, skipping unresolved `< 5 px` doublets and clamping each ring to
    /// `<= 0.45 × local_ring_spacing`.
    pub search_half_width_px: Option<usize>,
    /// Number of iterative re-extraction + L-M polish passes in [`refine_image`]
    /// (default `3`, clamped to `1..=6`).
    pub n_passes: usize,
    /// Optional linear X-ray polarization factor in `[-1, 1]` (e.g. `Some(0.99)`).
    /// Values with `|P| >= 0.05` run [`super::super::calibrate_rot3_polarization`]
    /// after refinement and update `poni.rot3` if `reliable` is true. Values
    /// with `|P| < 0.05` skip `rot3` calibration; non-finite or `|P| > 1`
    /// return `InvalidInput`.
    pub polarization_factor: Option<f64>,
    /// Optional physical [`Detector`] model (e.g. from a Fit2D `.spline` or
    /// NeXus `.h5` pixel-corners map). When set, ring peak extraction, L-M
    /// refinement, peak verification, outer-ring extension, and polarization
    /// `rot3` calibration all use the distorted detector geometry.
    pub detector: Option<Arc<Detector>>,
    /// Maximum L-M iterations per pass (default `200`).
    pub max_iter: usize,
    /// L-M convergence tolerance (default `1e-9`).
    pub tol: f64,
}

impl Default for RefineImageOptions {
    fn default() -> Self {
        let mut refine_mask = ParamMask::fix_wavelength();
        refine_mask.rot3 = false;
        Self {
            refine_mask,
            max_ring_index: 100,
            max_rings: None,
            n_azimuth: 72,
            intensity_limit: None,
            search_half_width_px: None,
            n_passes: 3,
            polarization_factor: None,
            detector: None,
            max_iter: 200,
            tol: 1e-9,
        }
    }
}

/// Output of [`refine_image`].
#[derive(Debug, Clone)]
pub struct RefineImageResult {
    /// Final Levenberg–Marquardt calibration result (with `poni.rot3` updated
    /// when `rot3_calibration` is present and `reliable`).
    pub calibration: CalibrationResult,
    /// Sub-pixel ring control points `(d1, d2, Some(ring_k))` extracted in the
    /// final pass (suitable for plotting or further inspection).
    pub points: CalibrationPoints,
    /// Number of calibrant rings with `>= 5` matched control points.
    pub n_rings: usize,
    /// RMS `2θ` residual (radians) of `start_poni` evaluated on `points`, for
    /// verifying that refinement improved upon the starting geometry.
    pub start_rms_rad: Option<f64>,
    /// Result of post-refinement polarization `rot3` calibration, when
    /// `options.polarization_factor` was set with `|P| >= 0.05` and sufficient
    /// signal existed.
    pub rot3_calibration: Option<super::super::polarization::PolarizationRot3Result>,
}

/// Extract sub-pixel control points uniformly around all visible calibrant
/// rings predicted by `poni`, using the mask-aware DoG residual and `8×8`
/// local-MAD noise model (`2.5 × sigma_loc` prominence).
pub fn extract_ring_peaks(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    poni: &Poni,
    calibrant: &Calibrant,
    options: &RefineImageOptions,
) -> Result<CalibrationPoints, AutoCalibrateError> {
    validate_image_and_poni(image, dim1, dim2, mask, poni, options)?;
    let explicit_upper = options
        .intensity_limit
        .filter(|v| v.is_finite() && *v > 0.0);
    let (valid, _, _) = build_valid_mask(image, mask, dim1, dim2, explicit_upper);
    let (_smooth, residual, noise, sigma_r) = compute_residual_and_noise(image, &valid, dim1, dim2);
    if sigma_r < 1e-12 {
        return Ok(CalibrationPoints::new());
    }
    let hw = options
        .search_half_width_px
        .unwrap_or_else(|| ((dim1.max(dim2) as f64 / 70.0).round() as usize).clamp(10, 24));
    let n_az = options.n_azimuth.clamp(12, 360);
    let max_ring_index = options.max_ring_index.max(1);
    let detector = options.detector.as_ref();
    let max_rings = match options.max_rings {
        Some(k) => k.max(1),
        None => detector_visible_ring_limit(poni, dim1, dim2, calibrant, detector)
            .min(max_ring_index)
            .max(1),
    };
    let (pts, _) = extract_ring_peaks_2d_with_tangent(
        &residual,
        &noise,
        sigma_r,
        &valid,
        dim1,
        dim2,
        poni,
        calibrant,
        hw,
        n_az,
        max_rings,
        max_ring_index,
        0,
        detector.map(|d| PixelWarp::Detector(d.as_ref())),
    );
    Ok(pts)
}

/// Precomputed mask, DoG residual, and local noise grid for repeated ring-peak
/// extraction across iterative distortion-correction passes without recomputing
/// image filters on each pass.
pub(crate) struct PreparedRingImage {
    dim1: usize,
    dim2: usize,
    valid: Vec<bool>,
    residual: Vec<f64>,
    noise: LocalNoiseGrid,
    sigma_r: f64,
}

impl PreparedRingImage {
    pub(crate) fn prepare(
        image: &[f64],
        mask: Option<&[bool]>,
        dim1: usize,
        dim2: usize,
        explicit_upper: Option<f64>,
    ) -> Option<Self> {
        let (valid, _, _) = build_valid_mask(image, mask, dim1, dim2, explicit_upper);
        let (_smooth, residual, noise, sigma_r) =
            compute_residual_and_noise(image, &valid, dim1, dim2);
        if sigma_r < 1e-12 {
            return None;
        }
        Some(Self {
            dim1,
            dim2,
            valid,
            residual,
            noise,
            sigma_r,
        })
    }

    pub(crate) fn extract_with_distortion(
        &self,
        poni: &Poni,
        calibrant: &Calibrant,
        half_width_px: usize,
        n_az: usize,
        max_rings: Option<usize>,
        max_ring_index: usize,
        tangent_half_px: usize,
        distortion: Option<&super::super::distortion::DistortionField>,
    ) -> (CalibrationPoints, usize) {
        let max_idx = max_ring_index.max(1);
        let eff_max_rings = match max_rings {
            Some(k) => k.max(1),
            None => detector_visible_ring_limit(poni, self.dim1, self.dim2, calibrant, None)
                .min(max_idx)
                .max(1),
        };
        extract_ring_peaks_2d_with_tangent(
            &self.residual,
            &self.noise,
            self.sigma_r,
            &self.valid,
            self.dim1,
            self.dim2,
            poni,
            calibrant,
            half_width_px,
            n_az,
            eff_max_rings,
            max_idx,
            tangent_half_px,
            distortion.map(PixelWarp::Distortion),
        )
    }
}

/// Evaluate RMS `2θ` residual (radians) of `poni` against already-assigned
/// `points`, returning `None` if no valid ring points exist.
pub(super) fn eval_points_rms_rad(
    poni: &Poni,
    dim1: usize,
    dim2: usize,
    points: &CalibrationPoints,
    calibrant: &Calibrant,
    detector: Option<&Arc<Detector>>,
) -> Option<f64> {
    let tths = calibrant.two_theta_rad(poni.wavelength);
    let tc = crate::geometry::math::TrigonometricConstants::new(poni);
    let mut sum2 = 0.0;
    let mut cnt = 0usize;
    for i in 0..points.len() {
        let Some(rk) = points.ring[i] else {
            continue;
        };
        let Some(Some(target)) = tths.get(rk) else {
            continue;
        };
        let (p1, p2, p3) = pixel_p123(
            detector.map(Arc::as_ref),
            dim1,
            dim2,
            poni,
            points.d1[i],
            points.d2[i],
        );
        let x1 = crate::geometry::math::f_x1(&p1, &p2, &p3, &tc);
        let x2 = crate::geometry::math::f_x2(&p1, &p2, &p3, &tc);
        let x3 = crate::geometry::math::f_x3(&p1, &p2, &p3, &tc);
        let pred = crate::geometry::math::f_tth(&x1, &x2, &x3);
        let r = pred - target;
        sum2 += r * r;
        cnt += 1;
    }
    (cnt > 0).then(|| (sum2 / cnt as f64).sqrt())
}

/// Refine an existing `start_poni` directly against a 2D diffraction image
/// using iterative local-MAD 2D ring-profile peak extraction + Huber-weighted
/// Levenberg–Marquardt, with optional post-refinement polarization `rot3`
/// calibration.
///
/// Designed for interactive "Refine" workflows (after initial manual or
/// automatic calibration, or when refining a loaded `.poni` against a new
/// calibrant image) with zero `intensity_min_factor` tuning.
pub fn refine_image(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    start_poni: &Poni,
    calibrant: &Calibrant,
    options: &RefineImageOptions,
) -> Result<RefineImageResult, AutoCalibrateError> {
    validate_image_and_poni(image, dim1, dim2, mask, start_poni, options)?;
    let explicit_upper = options
        .intensity_limit
        .filter(|v| v.is_finite() && *v > 0.0);
    let (valid, _, _) = build_valid_mask(image, mask, dim1, dim2, explicit_upper);
    let (smooth, residual, noise, sigma_r) = compute_residual_and_noise(image, &valid, dim1, dim2);
    if sigma_r < 1e-12 {
        return Err(AutoCalibrateError::InvalidInput(
            "image has no valid non-constant pixels".into(),
        ));
    }

    let mut refine_mask = options.refine_mask;
    // 2θ is invariant to rot3; keep rot3 locked during L-M so finite-difference
    // noise cannot drift it (rot3 is calibrated via `polarization_factor`).
    refine_mask.rot3 = false;

    let n_passes = options.n_passes.clamp(1, 6);
    let n_az = options.n_azimuth.clamp(12, 360);
    let max_ring_index = options.max_ring_index.max(1);
    let base_max_rings = options.max_rings.map(|k| k.clamp(1, 16)).unwrap_or(16);
    let detector = options.detector.as_ref();
    let base_hw = options
        .search_half_width_px
        .unwrap_or_else(|| ((dim1.max(dim2) as f64 / 70.0).round() as usize).clamp(10, 24));

    let run_2d_passes = |init: Poni,
                         hw0: usize,
                         passes_cnt: usize|
     -> Option<(CalibrationResult, CalibrationPoints, usize)> {
        let mut p = init;
        let mut best: Option<(CalibrationResult, CalibrationPoints, usize)> = None;
        let hw_floor = hw0.min(6);
        for pass in 0..passes_cnt {
            let hw = if passes_cnt == 1 {
                hw0
            } else {
                let frac = 1.0 - 0.55 * (pass as f64 / (passes_cnt - 1) as f64);
                ((hw0 as f64 * frac).round() as usize).clamp(hw_floor, hw0)
            };
            let pass_rings = if passes_cnt >= 3 && pass == 0 {
                base_max_rings.min(8)
            } else if passes_cnt >= 3 && pass == 1 {
                base_max_rings.min(12)
            } else {
                base_max_rings
            };
            let (pts, _) = extract_ring_peaks_2d(
                &residual,
                &noise,
                sigma_r,
                &valid,
                dim1,
                dim2,
                &p,
                calibrant,
                hw,
                n_az,
                pass_rings,
                max_ring_index,
                detector,
            );
            if pts.len() < 15 {
                break;
            }
            let huber_c = if pass == 0 { 2.5e-3 } else { 1.0e-3 };
            let cal_opts = CalibrationOptions {
                mask: refine_mask,
                loss: Loss::Huber { c: huber_c },
                auto_assign_rings: false,
                assign_tolerance_rad: 0.05,
                max_iter: options.max_iter,
                tol: options.tol,
            };
            let geom = make_geometry(dim1, dim2, p.clone(), detector);
            match refine(&geom, &pts, calibrant, &cal_opts) {
                Ok(res) if res.poni.distance.is_finite() && res.poni.distance > 0.005 => {
                    let nr = count_supported_rings(&res.assignments, 5);
                    if nr < 2 {
                        break;
                    }
                    let replace = match &best {
                        None => true,
                        Some((prev, _, prev_rings)) => {
                            if nr > *prev_rings {
                                res.rms_rad <= (prev.rms_rad * 1.6).max(5.0e-4)
                            } else {
                                nr >= (*prev_rings).min(3) && res.rms_rad <= prev.rms_rad * 1.25
                            }
                        }
                    };
                    if replace {
                        p = res.poni.clone();
                        best = Some((res, pts, nr));
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        best
    };

    let max_px_shift = (0.12 * dim1.max(dim2) as f64).max(40.0);
    let verify_fit = |cal: &CalibrationResult,
                      pts: &CalibrationPoints,
                      nr: usize,
                      v_peaks: &[(f64, f64)]|
     -> bool {
        if nr < 2 || cal.rms_rad > 3.5e-3 {
            return false;
        }
        let rel_d_shift = (cal.poni.distance / start_poni.distance - 1.0).abs();
        let [ref_p1, ref_p2] = detector
            .map(|d| d.base_effective_pixels([dim1, dim2]))
            .unwrap_or([start_poni.pixel1, start_poni.pixel2]);
        let dp1_shift = (cal.poni.poni1 - start_poni.poni1).abs() / ref_p1;
        let dp2_shift = (cal.poni.poni2 - start_poni.poni2).abs() / ref_p2;
        if rel_d_shift > 0.15 || dp1_shift.max(dp2_shift) > max_px_shift {
            return false;
        }
        if let Some(s_rms) = eval_points_rms_rad(start_poni, dim1, dim2, pts, calibrant, detector)
            && s_rms < 1.5e-3
            && cal.rms_rad > s_rms * 1.5 + 2.0e-4
        {
            return false;
        }
        if v_peaks.len() >= 15 {
            let m = evaluate_peak_match(
                v_peaks,
                &valid,
                dim1,
                dim2,
                &cal.poni,
                calibrant,
                2.0e-3,
                max_ring_index,
                detector,
            );
            if m.inlier_frac < 0.40 || m.ring_recall < 0.55 || m.inlier_rms_rad > 1.2e-3 {
                return false;
            }
        }
        true
    };

    let mut best_fit = run_2d_passes(start_poni.clone(), base_hw, n_passes);
    let (verify_peaks, _) = scan_robust_peaks(
        image, &smooth, &residual, &noise, sigma_r, &valid, dim1, dim2, 5000, None,
    );

    // If 2D azimuthal ring profiling alone didn't lock tightly or failed
    // verification (e.g. a spotty pattern, dense calibrant, or larger initial
    // offset), pull in using the already-computed peaks + auto ring assignment,
    // then polish with 2D ring profiles.
    let need_peak_pull = match &best_fit {
        Some((res, pts, nr)) => {
            *nr < 6 || res.rms_rad >= 1.5e-3 || !verify_fit(res, pts, *nr, &verify_peaks)
        }
        None => true,
    };
    if need_peak_pull && verify_peaks.len() >= 15 {
        let mut pk_pts = CalibrationPoints::new();
        for &(d1, d2) in &verify_peaks {
            pk_pts.push(d1, d2, None);
        }
        let mut pk_poni = start_poni.clone();
        let mut pk_ok = false;
        for &(assign_tol, huber_c) in &[(1.2e-2, 3.0e-3), (4.5e-3, 1.5e-3), (2.5e-3, 8.0e-4)] {
            let geom = make_geometry(dim1, dim2, pk_poni.clone(), detector);
            let opts_pk = CalibrationOptions {
                mask: refine_mask,
                loss: Loss::Huber { c: huber_c },
                auto_assign_rings: true,
                assign_tolerance_rad: assign_tol,
                max_iter: options.max_iter,
                tol: options.tol,
            };
            if let Ok(res) = refine(&geom, &pk_pts, calibrant, &opts_pk)
                && res.poni.distance.is_finite()
                && res.poni.distance > 0.005
            {
                pk_poni = res.poni;
                pk_ok = true;
            }
        }
        if pk_ok && let Some((res2, pts2, nr2)) = run_2d_passes(pk_poni, base_hw.min(10), 2) {
            let score = |nr: usize, rms: f64| (nr.min(16) as f64).sqrt() / (rms + 1.0e-4);
            let better = match &best_fit {
                None => true,
                Some((prev, prev_pts, prev_nr)) => {
                    let prev_ok = verify_fit(prev, prev_pts, *prev_nr, &verify_peaks);
                    let new_ok = verify_fit(&res2, &pts2, nr2, &verify_peaks);
                    (new_ok && !prev_ok)
                        || (new_ok == prev_ok
                            && score(nr2, res2.rms_rad) > score(*prev_nr, prev.rms_rad))
                }
            };
            if better {
                best_fit = Some((res2, pts2, nr2));
            }
        }
    }

    let (mut calibration, mut points, mut n_rings) =
        best_fit.ok_or(AutoCalibrateError::NoConfidentIdentity)?;

    if !verify_fit(&calibration, &points, n_rings, &verify_peaks) {
        return Err(AutoCalibrateError::NoConfidentIdentity);
    }

    // Automatically extend to every geometrically visible resolved ring on the
    // detector (up to `options.max_rings` if set, otherwise `max_ring_index`),
    // checking both `verify_fit` and relative peak-match non-regression.
    if let Some((ext_cal, ext_pts, ext_rings)) = extend_to_all_detector_rings(
        &calibration,
        Some(&points),
        n_rings,
        options.max_rings,
        max_ring_index,
        &residual,
        &noise,
        sigma_r,
        &valid,
        dim1,
        dim2,
        calibrant,
        refine_mask,
        n_az,
        options.max_iter,
        options.tol,
        detector,
    ) && verify_fit(&ext_cal, &ext_pts, ext_rings, &verify_peaks)
    {
        let non_regression = if verify_peaks.len() >= 15 {
            let prev_m = evaluate_peak_match(
                &verify_peaks,
                &valid,
                dim1,
                dim2,
                &calibration.poni,
                calibrant,
                2.0e-3,
                max_ring_index,
                detector,
            );
            let ext_m = evaluate_peak_match(
                &verify_peaks,
                &valid,
                dim1,
                dim2,
                &ext_cal.poni,
                calibrant,
                2.0e-3,
                max_ring_index,
                detector,
            );
            ext_m.inlier_rms_rad
                <= (prev_m.inlier_rms_rad * 1.15).max(prev_m.inlier_rms_rad + 5.0e-5)
                && ext_m.ring_recall + 0.02 >= prev_m.ring_recall
                && ext_m.inlier_frac + 0.02 >= prev_m.inlier_frac
        } else {
            true
        };
        if non_regression {
            calibration = ext_cal;
            points = ext_pts;
            n_rings = ext_rings;
        }
    }

    // Compute `start_rms_rad` on the final returned `points` so it is directly
    // comparable to `calibration.rms_rad`.
    let start_rms_rad = eval_points_rms_rad(start_poni, dim1, dim2, &points, calibrant, detector);

    let mut rot3_calibration = None;
    if let Some(pf) = options.polarization_factor
        && pf.abs() >= 0.05
    {
        let inv_mask: Vec<bool> = valid.iter().map(|&v| !v).collect();
        let pol_opts = super::super::polarization::PolarizationRot3Options {
            detector: options.detector.clone(),
            ..Default::default()
        };
        if let Ok(pol) = super::super::polarization::calibrate_rot3_polarization(
            image,
            dim1,
            dim2,
            Some(&inv_mask),
            &calibration.poni,
            calibrant,
            pf,
            &pol_opts,
        ) {
            if pol.reliable {
                calibration.poni.rot3 = pol.rot3_rad;
            }
            rot3_calibration = Some(pol);
        }
    }

    Ok(RefineImageResult {
        calibration,
        points,
        n_rings,
        start_rms_rad,
        rot3_calibration,
    })
}

fn validate_image_and_poni(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    poni: &Poni,
    options: &RefineImageOptions,
) -> Result<(), AutoCalibrateError> {
    let expected_len = dim1
        .checked_mul(dim2)
        .ok_or_else(|| AutoCalibrateError::InvalidInput("image dimensions overflow".into()))?;
    if image.len() != expected_len {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "image length {} does not match {}x{}",
            image.len(),
            dim1,
            dim2
        )));
    }
    if dim1 < 16 || dim2 < 16 {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "image too small ({dim1}x{dim2}; need at least 16x16)"
        )));
    }
    if let Some(m) = mask
        && m.len() != expected_len
    {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "mask length {} does not match image length {}",
            m.len(),
            expected_len
        )));
    }
    if let Some(hw) = options.search_half_width_px
        && hw < 3
    {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "search_half_width_px must be >= 3, got {hw}"
        )));
    }
    if let Some(pf) = options.polarization_factor
        && (!pf.is_finite() || pf.abs() > 1.0)
    {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "polarization_factor must be finite and in [-1, 1], got {pf}"
        )));
    }
    if !poni.distance.is_finite()
        || poni.distance <= 0.0
        || !poni.wavelength.is_finite()
        || poni.wavelength <= 0.0
        || !poni.pixel1.is_finite()
        || poni.pixel1 <= 0.0
        || !poni.pixel2.is_finite()
        || poni.pixel2 <= 0.0
    {
        return Err(AutoCalibrateError::InvalidInput(
            "poni has non-finite or non-positive distance, wavelength, or pixel size".into(),
        ));
    }
    validate_detector(options.detector.as_ref(), dim1, dim2)?;
    Ok(())
}

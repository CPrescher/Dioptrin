//! End-to-end image auto-calibration: raw 2D image → refined PONI with zero user clicks.
//!
//! Given a 2D powder diffraction image of a known calibrant (e.g. LaB6, CeO2),
//! the beam wavelength, and the detector pixel pitch (plus an optional rough
//! starting distance and optional pixel mask), recover the full detector
//! geometry `(distance, poni1, poni2, rot1, rot2)` automatically.
//!
//! ## Pipeline
//!
//! 1. **Automatic valid-pixel masking**: combines any caller-provided mask
//!    (`true` = excluded) with automatic exclusion of NaN/Inf, uint32 dead
//!    sentinels, negative sentinel gaps (`-1`/`-2`), and border-connected zero
//!    regions (e.g. MarCCD circular active-area corners, dilated by 1 px).
//!    Dark-subtracted images whose background noise fluctuates around 0 are
//!    preserved cleanly.
//! 2. **Robust peak extraction**: fills invalid pixels with the valid-pixel
//!    median, applies light pre-smoothing and local background subtraction,
//!    thresholds with MAD-based noise estimation, rejects peaks near mask
//!    edges, and keeps the strongest peaks across the full detector.
//! 3. **Isotropic ring-center estimation + radial-sharpness refinement**: works
//!    in an isotropic metric coordinate frame `(d1·pixel1, d2·pixel2) / p_min`
//!    so non-square pixels (`pixel1 != pixel2`) stay circular, using 3-point
//!    circle RANSAC followed by multi-scale radial-sharpness refinement.
//! 4. **1D radial-profile distance matching**: computes both the pixel-mean 1D
//!    profile (ideal for smooth continuous rings) and the peak-count 1D profile
//!    (ideal for spotty patterns with single-crystal outliers), and scans
//!    candidate distances with a symmetric F1 matched-filter score.
//! 5. **Iterative 2D sub-pixel refinement**: for each top distance candidate,
//!    runs both exact ray-plane ring-guided 2D profile refinement and
//!    detected-peak refinement with Huber-weighted Levenberg–Marquardt.
//! 6. **Verification & tilt/strip-detector fallback**: verifies every candidate
//!    with consistent ring support, RMS, and 2D peak inlier coverage. If the
//!    fast radial-profile path fails verification (or on narrow strip detectors
//!    with aspect ratio > 2.5), falls back to coarse 5D grid search + 2D polish.
//!    Returns `Err(NoConfidentIdentity)` if no candidate passes verification.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::f64::consts::PI;
use std::sync::Arc;

use crate::detector::Detector;
use crate::geometry::Geometry;
use crate::poni::Poni;

use super::auto::{AutoCalibrateDiagnostics, AutoCalibrateError};
use super::calibrant::Calibrant;
use super::refinement::{
    CalibrationOptions, CalibrationPoints, CalibrationResult, Loss, ParamMask, refine,
};

mod fallback;
mod preprocess;
mod radial_profile;
mod ring_extract;
#[cfg(test)]
mod tests;

use fallback::{try_extreme_tilt_fallback, try_grid_fallback, try_radial_profile_calibration};
use preprocess::{
    LocalNoiseGrid, build_valid_mask, compute_residual_and_noise, extract_robust_peaks,
    scan_robust_peaks,
};
use ring_extract::{extract_ring_peaks_2d, extract_ring_peaks_2d_with_tangent, project_ring_pixel};

/// Configuration for [`auto_calibrate_image`] and [`auto_calibrate_image_with_mask`].
#[derive(Debug, Clone)]
pub struct AutoCalibrateImageOptions {
    /// Optional rough detector distance in metres (e.g. `Some(0.20)`).
    /// When `None`, a blind search over `[distance_min, distance_max]` is used.
    /// When `refine_mask.distance` is `false` and `starting_distance` is `Some(d0)`,
    /// `d0` is used directly as the fixed distance.
    pub starting_distance: Option<f64>,
    /// Multiplicative search margin around `starting_distance`:
    /// searches `[d0 / factor, d0 * factor]`. Default: `2.0`.
    pub distance_tolerance_factor: f64,
    /// Lower distance bound (metres) when `starting_distance` is `None`.
    pub distance_min: f64,
    /// Upper distance bound (metres) when `starting_distance` is `None`.
    pub distance_max: f64,
    /// Parameter mask for the Levenberg–Marquardt refinement.
    /// Defaults to wavelength and `rot3` fixed, `(distance, poni1, poni2, rot1, rot2)` free.
    pub refine_mask: ParamMask,
    /// Fall back to coarse 5D grid search if the fast radial-profile path does
    /// not achieve a verified low-RMS fit (handles heavily tilted / strip detectors).
    pub enable_tilt_fallback: bool,
    /// Maximum calibrant ring index considered when scanning 1D profiles and
    /// extracting 2D ring peaks (default `100`; raise if even higher-order
    /// rings are visible on the detector).
    pub max_ring_index: usize,
    /// Optional upper intensity limit (same units as `image`). Pixels with
    /// values `>= limit` are excluded during masking (useful for rejecting
    /// saturated pixels or bright single-crystal spots, e.g. `Some(55_000.0)`).
    /// When `None` (default), non-finite values, uint32 dead-pixel sentinels
    /// (`>= 4e9`), and auto-detected flat-topped saturation plateaus
    /// (`>= 65_000`) are excluded automatically.
    pub intensity_limit: Option<f64>,
    /// Optional starting MAD-based peak detection threshold multiplier
    /// (`med + factor * sigma`). When `None` (default), starts at `3.5σ`.
    /// Either way, `extract_robust_peaks` uses locally normalized SNR on large
    /// detectors and adapts the threshold automatically if coverage is sparse
    /// or flooded into background noise.
    pub peak_threshold_sigma: Option<f64>,
    /// Optional base half-width (pixels) for the 2D ring-profile peak search.
    /// When `None` (default), the search width adapts automatically to the
    /// measured 1D ring width and is clamped per-ring to `< 0.45` of the local
    /// inter-ring spacing so adjacent dense/overlapping rings cannot steal peaks.
    pub search_half_width_px: Option<usize>,
    /// Optional linear X-ray polarization factor in `[-1, 1]` (e.g. `Some(0.99)`
    /// for horizontal synchrotron polarization). When set with `|P| >= 0.05`,
    /// `rot3` is calibrated post-refinement from the azimuthal ring intensity
    /// distribution via [`super::calibrate_rot3_polarization`].
    pub polarization_factor: Option<f64>,
    /// Optional physical [`Detector`] model (e.g. from a Fit2D `.spline` or
    /// NeXus `.h5` pixel-corners map). When set, the initial blind center /
    /// distance / grid search runs on nominal `(pixel1, pixel2)`, and all 2D
    /// ring extraction, L-M refinement, peak verification, outer-ring
    /// extension, and polarization `rot3` calibration use the distorted
    /// detector geometry.
    pub detector: Option<Arc<Detector>>,
    /// Maximum L-M iterations per refinement pass.
    pub max_iter: usize,
    /// L-M convergence tolerance.
    pub tol: f64,
}

impl Default for AutoCalibrateImageOptions {
    fn default() -> Self {
        let mut refine_mask = ParamMask::fix_wavelength();
        refine_mask.rot3 = false;
        Self {
            starting_distance: None,
            distance_tolerance_factor: 2.0,
            distance_min: 0.04,
            distance_max: 1.5,
            refine_mask,
            enable_tilt_fallback: true,
            max_ring_index: 100,
            intensity_limit: None,
            peak_threshold_sigma: None,
            search_half_width_px: None,
            polarization_factor: None,
            detector: None,
            max_iter: 200,
            tol: 1e-9,
        }
    }
}

/// Stage of the end-to-end image auto-calibration pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoCalibrateStage {
    /// Building valid-pixel mask and detecting image-wide peaks.
    DetectingPeaks,
    /// Estimating isotropic ring center via 3-point circle RANSAC + sharpness refinement.
    EstimatingCenter,
    /// Scanning 1D radial profiles for candidate sample-to-detector distances.
    ScanningDistances,
    /// Refining candidate geometries against 2D ring profiles and detected peaks.
    RefiningCandidate,
    /// Running coarse 5D grid search fallback (tilted / strip detector).
    GridSearch,
    /// Polishing the best grid-search geometry against 2D ring profiles.
    PolishingGrid,
    /// Calibration verified and complete.
    Done,
}

/// Live progress and intermediate plottable diagnostics emitted during
/// [`auto_calibrate_image_with_progress`].
#[derive(Debug, Clone)]
pub struct AutoCalibrateProgress {
    pub stage: AutoCalibrateStage,
    /// Human-readable status message describing the current step.
    pub message: String,
    /// Fractional progress in `[0.0, 1.0]`.
    pub progress: f64,
    /// Subsampled detected peaks `(d1, d2)` in pixel coordinates so a UI can
    /// plot the points the algorithm is using.
    pub peaks: Option<Vec<(f64, f64)>>,
    /// Estimated ring center `(d1, d2)` in pixel coordinates once found.
    pub ring_center_px: Option<(f64, f64)>,
    /// Best candidate `Poni` found so far (for live ring overlay previews).
    pub candidate_poni: Option<Poni>,
    /// RMS 2θ residual (radians) of `candidate_poni`, if available.
    pub candidate_rms_rad: Option<f64>,
    /// Number of supported calibrant rings for `candidate_poni`, if available.
    pub n_rings: Option<usize>,
}

fn subsample_preview_peaks(peaks: &[(f64, f64)], max_count: usize) -> Vec<(f64, f64)> {
    if peaks.len() <= max_count {
        peaks.to_vec()
    } else {
        let step = peaks.len().div_ceil(max_count);
        peaks.iter().step_by(step).copied().collect()
    }
}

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
    /// Values with `|P| >= 0.05` run [`super::calibrate_rot3_polarization`]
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
    pub rot3_calibration: Option<super::polarization::PolarizationRot3Result>,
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
        distortion: Option<&super::distortion::DistortionField>,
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

/// Optional pixel-to-physical distortion mapping used to invert ideal flat
/// ring projections into actual image pixel coordinates during 2D peak
/// extraction.
#[derive(Clone, Copy)]
enum PixelWarp<'a> {
    Distortion(&'a super::distortion::DistortionField),
    Detector(&'a Detector),
}

fn validate_detector(
    detector: Option<&Arc<Detector>>,
    dim1: usize,
    dim2: usize,
) -> Result<(), AutoCalibrateError> {
    if let Some(det) = detector {
        Geometry::new(dim1, dim2, Poni::new())
            .with_detector(Arc::clone(det))
            .map_err(AutoCalibrateError::InvalidInput)?;
    }
    Ok(())
}

fn make_geometry(
    dim1: usize,
    dim2: usize,
    poni: Poni,
    detector: Option<&Arc<Detector>>,
) -> Geometry {
    let geom = Geometry::new(dim1, dim2, poni);
    match detector {
        Some(det) => geom
            .with_detector(Arc::clone(det))
            .expect("detector already validated against image dimensions"),
        None => geom,
    }
}

/// Compute detector-frame coordinates `(p1, p2, p3)` in metres for pixel
/// `(d1, d2)` (0-based pixel center at `(d1 + 0.5, d2 + 0.5)`), accounting for
/// an optional physical `Detector` model.
#[inline]
pub(super) fn pixel_p123(
    detector: Option<&Detector>,
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    d1: f64,
    d2: f64,
) -> (f64, f64, f64) {
    match detector {
        Some(det) => {
            let pos = det.position([dim1, dim2], d1 + 0.5, d2 + 0.5);
            (
                pos[1] - poni.poni1,
                pos[2] - poni.poni2,
                poni.distance + pos[0],
            )
        }
        None => (
            (d1 + 0.5) * poni.pixel1 - poni.poni1,
            (d2 + 0.5) * poni.pixel2 - poni.poni2,
            poni.distance,
        ),
    }
}

/// Evaluate RMS `2θ` residual (radians) of `poni` against already-assigned
/// `points`, returning `None` if no valid ring points exist.
fn eval_points_rms_rad(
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
        let pol_opts = super::polarization::PolarizationRot3Options {
            detector: options.detector.clone(),
            ..Default::default()
        };
        if let Ok(pol) = super::polarization::calibrate_rot3_polarization(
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

/// Automatically calibrate a 2D powder diffraction image without any manual clicks.
///
/// Convenience wrapper around [`auto_calibrate_image_with_mask`] with `mask = None`.
pub fn auto_calibrate_image(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &AutoCalibrateImageOptions,
) -> Result<(CalibrationResult, AutoCalibrateDiagnostics), AutoCalibrateError> {
    auto_calibrate_image_with_mask(
        image,
        dim1,
        dim2,
        None,
        calibrant,
        wavelength_m,
        pixel1,
        pixel2,
        options,
    )
}

/// Automatically calibrate a 2D powder diffraction image with an optional pixel mask.
///
/// Convenience wrapper around [`auto_calibrate_image_with_progress`] without a
/// progress callback.
pub fn auto_calibrate_image_with_mask(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &AutoCalibrateImageOptions,
) -> Result<(CalibrationResult, AutoCalibrateDiagnostics), AutoCalibrateError> {
    auto_calibrate_image_with_progress(
        image,
        dim1,
        dim2,
        mask,
        calibrant,
        wavelength_m,
        pixel1,
        pixel2,
        options,
        |_| true,
    )
}

/// Automatically calibrate a 2D powder diffraction image with an optional pixel
/// mask and a live progress / cancellation callback.
///
/// `on_progress` is invoked at major pipeline stages with an
/// [`AutoCalibrateProgress`] snapshot containing human-readable status text,
/// detected peaks, estimated ring center, and intermediate candidate `Poni`
/// geometries suitable for live plotting. Returning `false` from `on_progress`
/// cancels calibration early with [`AutoCalibrateError::Cancelled`].
pub fn auto_calibrate_image_with_progress<F>(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &AutoCalibrateImageOptions,
    mut on_progress: F,
) -> Result<(CalibrationResult, AutoCalibrateDiagnostics), AutoCalibrateError>
where
    F: FnMut(AutoCalibrateProgress) -> bool,
{
    // 2θ residuals are invariant under rot3 (rotation around the incident
    // beam), so leaving rot3 free in L-M introduces a zero Jacobian column
    // that drifts rot3 randomly from finite-difference noise. Always keep
    // rot3 locked during 2θ refinement; post-refinement polarization
    // calibration (`polarization_factor`) updates rot3 when reliable.
    let mut locked_options = options.clone();
    locked_options.refine_mask.rot3 = false;
    auto_calibrate_image_impl(
        image,
        dim1,
        dim2,
        mask,
        calibrant,
        wavelength_m,
        pixel1,
        pixel2,
        &locked_options,
        &mut on_progress,
        true,
    )
}

fn auto_calibrate_image_impl(
    image: &[f64],
    dim1: usize,
    dim2: usize,
    mask: Option<&[bool]>,
    calibrant: &Calibrant,
    wavelength_m: f64,
    pixel1: f64,
    pixel2: f64,
    options: &AutoCalibrateImageOptions,
    mut on_progress: &mut dyn FnMut(AutoCalibrateProgress) -> bool,
    allow_retry: bool,
) -> Result<(CalibrationResult, AutoCalibrateDiagnostics), AutoCalibrateError> {
    let expected_len = dim1
        .checked_mul(dim2)
        .ok_or_else(|| AutoCalibrateError::InvalidInput("image dimensions overflow".into()))?;
    if image.len() != expected_len {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "image length {} does not match dim1*dim2 ({}x{} = {})",
            image.len(),
            dim1,
            dim2,
            expected_len
        )));
    }
    if dim1 < 16 || dim2 < 16 {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "image too small for auto-calibration ({dim1}x{dim2}; need at least 16x16)"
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
    if !wavelength_m.is_finite() || wavelength_m <= 0.0 {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "wavelength_m must be finite and positive, got {wavelength_m}"
        )));
    }
    if !pixel1.is_finite() || pixel1 <= 0.0 || !pixel2.is_finite() || pixel2 <= 0.0 {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "pixel sizes must be finite and positive, got ({pixel1}, {pixel2})"
        )));
    }
    if let Some(d0) = options.starting_distance
        && (!d0.is_finite() || d0 <= 0.0)
    {
        return Err(AutoCalibrateError::InvalidInput(format!(
            "starting_distance must be finite and positive, got {d0}"
        )));
    }
    validate_detector(options.detector.as_ref(), dim1, dim2)?;

    let (d_min, d_max) = distance_bounds(options);

    // 1. Automatic valid-pixel mask (combined with optional user mask and
    //    explicit or auto-detected upper saturation limit).
    let explicit_upper = options
        .intensity_limit
        .filter(|v| v.is_finite() && *v > 0.0);
    let (valid, valid_median, effective_upper) =
        build_valid_mask(image, mask, dim1, dim2, explicit_upper);

    // 2. Robust image-wide peak extraction with local noise normalization &
    //    uniformity-guided adaptive threshold.
    let (peaks, residual, noise, sigma_r, used_sigma) = extract_robust_peaks(
        image,
        &valid,
        valid_median,
        dim1,
        dim2,
        5000,
        options.peak_threshold_sigma,
    );
    if peaks.len() < 15 {
        return Err(AutoCalibrateError::NoEllipses);
    }

    let sat_note = if effective_upper < 3.9e9 {
        format!(", upper limit {:.0}", effective_upper)
    } else {
        String::new()
    };
    let sigma_note = match options.peak_threshold_sigma.filter(|s| s.is_finite()) {
        Some(s0) if (used_sigma - s0).abs() > 0.05 => {
            format!("adapted {:.1}σ → {:.1}σ", s0, used_sigma)
        }
        _ => format!("{:.1}σ", used_sigma),
    };
    if !on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::DetectingPeaks,
        message: format!(
            "Detected {} peaks ({}{})",
            peaks.len(),
            sigma_note,
            sat_note
        ),
        progress: 0.15,
        peaks: Some(subsample_preview_peaks(&peaks, 600)),
        ring_center_px: None,
        candidate_poni: None,
        candidate_rms_rad: None,
        n_rings: None,
    }) {
        return Err(AutoCalibrateError::Cancelled);
    }

    let is_strip_detector = (dim1.max(dim2) as f64) / (dim1.min(dim2) as f64).max(1.0) > 2.5;
    const VERIFY_TOL_RAD: f64 = 2.0e-3;

    // 3. Fast radial-profile path (handles centered, off-center, non-square, and moderately tilted detectors).
    // Skip for narrow strip detectors when tilt fallback is enabled, since circular ring-center
    // assumptions are under-constrained on short arcs.
    let radial_attempt = if is_strip_detector && options.enable_tilt_fallback {
        None
    } else {
        try_radial_profile_calibration(
            image,
            &residual,
            &noise,
            sigma_r,
            &valid,
            dim1,
            dim2,
            &peaks,
            calibrant,
            wavelength_m,
            pixel1,
            pixel2,
            d_min,
            d_max,
            options,
            &mut on_progress,
        )?
    };

    let radial_metrics = radial_attempt
        .as_ref()
        .map(|(res, _, _)| {
            evaluate_peak_match(
                &peaks,
                &valid,
                dim1,
                dim2,
                &res.poni,
                calibrant,
                VERIFY_TOL_RAD,
                options.max_ring_index,
                options.detector.as_ref(),
            )
        })
        .unwrap_or_default();

    let radial_verified = radial_attempt.as_ref().is_some_and(|(res, _, n_rings)| {
        is_verified_calibration(
            res,
            *n_rings,
            &radial_metrics,
            peaks.len(),
            d_min,
            d_max,
            options.starting_distance.is_some(),
        )
    });

    let radial_tight = radial_attempt
        .as_ref()
        .is_some_and(|(res, _, n_rings)| res.rms_rad < 4.5e-4 && *n_rings >= 4);

    if !is_strip_detector
        && radial_verified
        && radial_tight
        && radial_metrics.inlier_frac >= 0.55
        && radial_metrics.ring_recall >= 0.65
        && radial_metrics.inlier_rms_rad < 6.5e-4
        && let Some((res, diag, n_rings)) = radial_attempt
    {
        return Ok(finalize_auto_calibration(
            res,
            diag,
            n_rings,
            "Verified",
            image,
            &peaks,
            &radial_metrics,
            &residual,
            &noise,
            sigma_r,
            &valid,
            dim1,
            dim2,
            calibrant,
            options,
            on_progress,
        ));
    }

    // 4. Tilt / strip-detector fallback via coarse 5D grid search + 2D image polish.
    if options.enable_tilt_fallback
        && let Some((grid_res, grid_diag, grid_rings)) = try_grid_fallback(
            &residual,
            &noise,
            sigma_r,
            &valid,
            dim1,
            dim2,
            &peaks,
            calibrant,
            wavelength_m,
            pixel1,
            pixel2,
            d_min,
            d_max,
            is_strip_detector,
            options,
            &mut on_progress,
        )?
    {
        let grid_metrics = evaluate_peak_match(
            &peaks,
            &valid,
            dim1,
            dim2,
            &grid_res.poni,
            calibrant,
            VERIFY_TOL_RAD,
            options.max_ring_index,
            options.detector.as_ref(),
        );
        let grid_verified = is_verified_calibration(
            &grid_res,
            grid_rings,
            &grid_metrics,
            peaks.len(),
            d_min,
            d_max,
            options.starting_distance.is_some(),
        );
        if grid_verified {
            let use_grid = match &radial_attempt {
                None => true,
                Some((r_res, _, r_rings)) => {
                    if !radial_verified {
                        true
                    } else {
                        let g_rms = grid_res.rms_rad + 0.35 * grid_metrics.inlier_rms_rad;
                        let r_rms = r_res.rms_rad + 0.35 * radial_metrics.inlier_rms_rad;
                        let g_score = (grid_metrics.inlier_frac.max(0.05)
                            * grid_metrics.ring_recall.max(0.05)
                            * (grid_rings as f64).min(24.0).sqrt())
                            / (g_rms + 5.0e-5);
                        let r_score = (radial_metrics.inlier_frac.max(0.05)
                            * radial_metrics.ring_recall.max(0.05)
                            * (*r_rings as f64).min(24.0).sqrt())
                            / (r_rms + 5.0e-5);
                        g_score > r_score
                    }
                }
            };
            if use_grid {
                return Ok(finalize_auto_calibration(
                    grid_res,
                    grid_diag,
                    grid_rings,
                    "Verified tilted fit",
                    image,
                    &peaks,
                    &grid_metrics,
                    &residual,
                    &noise,
                    sigma_r,
                    &valid,
                    dim1,
                    dim2,
                    calibrant,
                    options,
                    on_progress,
                ));
            }
        }
    }

    // Return the radial result only if it actually passed verification.
    if radial_verified && let Some((res, diag, n_rings)) = radial_attempt {
        return Ok(finalize_auto_calibration(
            res,
            diag,
            n_rings,
            "Verified",
            image,
            &peaks,
            &radial_metrics,
            &residual,
            &noise,
            sigma_r,
            &valid,
            dim1,
            dim2,
            calibrant,
            options,
            on_progress,
        ));
    }

    // 4b. Extreme-tilt fallback (38°–84° detector tilt): symmetry-axis-guided
    //     search for hyperbolic/parabolic ring geometries where the PONI can
    //     lie far from the peak centroid. Only runs once (on the primary pass)
    //     when both radial and ±45° grid paths failed verification.
    if options.enable_tilt_fallback
        && allow_retry
        && let Some((ext_res, ext_diag, ext_rings)) = try_extreme_tilt_fallback(
            &residual,
            &noise,
            sigma_r,
            &valid,
            dim1,
            dim2,
            &peaks,
            calibrant,
            wavelength_m,
            pixel1,
            pixel2,
            d_min,
            d_max,
            is_strip_detector,
            options,
            &mut on_progress,
        )?
    {
        let ext_metrics = evaluate_peak_match(
            &peaks,
            &valid,
            dim1,
            dim2,
            &ext_res.poni,
            calibrant,
            VERIFY_TOL_RAD,
            options.max_ring_index,
            options.detector.as_ref(),
        );
        let kappa = if ext_metrics.chance_frac < 0.85 {
            (ext_metrics.inlier_frac - ext_metrics.chance_frac) / (1.0 - ext_metrics.chance_frac)
        } else {
            0.0
        };
        if kappa >= 0.35
            && ext_rings >= 4
            && ext_res.rms_rad < 1.0e-3
            && ext_metrics.inlier_rms_rad < 1.0e-3
            && is_verified_calibration(
                &ext_res,
                ext_rings,
                &ext_metrics,
                peaks.len(),
                d_min,
                d_max,
                options.starting_distance.is_some(),
            )
        {
            return Ok(finalize_auto_calibration(
                ext_res,
                ext_diag,
                ext_rings,
                "Verified extreme-tilt fit",
                image,
                &peaks,
                &ext_metrics,
                &residual,
                &noise,
                sigma_r,
                &valid,
                dim1,
                dim2,
                calibrant,
                options,
                on_progress,
            ));
        }
    }

    // 5. Automatic parameter restart when primary calibration fails
    //    verification (e.g. faint rings missed at 3.5σ, bright rings clipped
    //    by auto-saturation, or too many outer rings confusing initial search).
    let can_retry =
        allow_retry && (used_sigma > 2.1 || (explicit_upper.is_none() && effective_upper < 3.9e9));
    if can_retry {
        let mut retry_opts = options.clone();
        retry_opts.peak_threshold_sigma = Some(2.0);
        retry_opts.max_ring_index = options.max_ring_index.min(12);
        if explicit_upper.is_none() && effective_upper < 3.9e9 {
            retry_opts.intensity_limit = Some(4.0e9);
        }
        if !on_progress(AutoCalibrateProgress {
            stage: AutoCalibrateStage::DetectingPeaks,
            message:
                "Primary fit failed verification — retrying with relaxed threshold and inner rings…"
                    .into(),
            progress: 0.15,
            peaks: None,
            ring_center_px: None,
            candidate_poni: None,
            candidate_rms_rad: None,
            n_rings: None,
        }) {
            return Err(AutoCalibrateError::Cancelled);
        }
        match auto_calibrate_image_impl(
            image,
            dim1,
            dim2,
            mask,
            calibrant,
            wavelength_m,
            pixel1,
            pixel2,
            &retry_opts,
            on_progress,
            false,
        ) {
            Ok((res, diag)) => return Ok((res, diag)),
            Err(AutoCalibrateError::Cancelled) => return Err(AutoCalibrateError::Cancelled),
            Err(_) => {}
        }
    }

    Err(AutoCalibrateError::NoConfidentIdentity)
}

/// Compute how many calibrant rings geometrically intersect the detector
/// (all rings with `2θ <= tth_max_det`, where `tth_max_det` is the maximum `2θ`
/// across the detector's corners and edge midpoints).
fn detector_visible_ring_limit(
    poni: &Poni,
    dim1: usize,
    dim2: usize,
    calibrant: &Calibrant,
    detector: Option<&Arc<Detector>>,
) -> usize {
    let tc = crate::geometry::math::TrigonometricConstants::new(poni);
    let r_hi = dim1.saturating_sub(1) as f64;
    let c_hi = dim2.saturating_sub(1) as f64;
    let r_mid = 0.5 * r_hi;
    let c_mid = 0.5 * c_hi;
    let probes = [
        (0.0, 0.0),
        (0.0, c_mid),
        (0.0, c_hi),
        (r_mid, 0.0),
        (r_mid, c_hi),
        (r_hi, 0.0),
        (r_hi, c_mid),
        (r_hi, c_hi),
    ];
    let mut tth_max = 0.0_f64;
    for &(r, c) in &probes {
        let (p1, p2, p3) = pixel_p123(detector.map(Arc::as_ref), dim1, dim2, poni, r, c);
        let x1 = crate::geometry::math::f_x1(&p1, &p2, &p3, &tc);
        let x2 = crate::geometry::math::f_x2(&p1, &p2, &p3, &tc);
        let x3 = crate::geometry::math::f_x3(&p1, &p2, &p3, &tc);
        let t = crate::geometry::math::f_tth(&x1, &x2, &x3);
        if t.is_finite() && t > tth_max {
            tth_max = t;
        }
    }
    let tths = calibrant.two_theta_rad(poni.wavelength);
    let mut last_idx = 0usize;
    for (k, opt_t) in tths.iter().enumerate() {
        if let Some(t) = opt_t
            && t.is_finite()
            && *t > 1e-4
            && *t <= tth_max
        {
            last_idx = k + 1;
        }
    }
    last_idx
}

/// After calibration converges, automatically determine how many calibrant
/// rings geometrically fall on the detector (up to `max_rings` if set,
/// otherwise `max_ring_index`) and extend the 2D ring-profile polish across
/// all resolved visible rings using 2 shrinking passes with azimuthal tangent
/// averaging (`√7×` SNR boost on faint outer arcs), guarding against drift
/// from the verified inner geometry.
fn extend_to_all_detector_rings(
    prev: &CalibrationResult,
    prev_points: Option<&CalibrationPoints>,
    prev_n_rings: usize,
    max_rings: Option<usize>,
    max_ring_index: usize,
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    calibrant: &Calibrant,
    mut refine_mask: ParamMask,
    n_az: usize,
    max_iter: usize,
    tol: f64,
    detector: Option<&Arc<Detector>>,
) -> Option<(CalibrationResult, CalibrationPoints, usize)> {
    // 2θ is invariant to rot3; never let rot3 drift during ring extension.
    refine_mask.rot3 = false;

    let n_det = detector_visible_ring_limit(&prev.poni, dim1, dim2, calibrant, detector)
        .min(max_ring_index);
    let target_rings = max_rings.map_or(n_det, |cap| cap.max(1).min(n_det));
    if target_rings <= prev_n_rings {
        return None;
    }

    let mut cur_poni = prev.poni.clone();
    let mut final_res: Option<(CalibrationResult, CalibrationPoints, usize)> = None;
    for &(hw, huber_c) in &[(6usize, 1.0e-3), (4usize, 7.0e-4)] {
        let (pts, _) = extract_ring_peaks_2d_with_tangent(
            residual,
            noise,
            sigma_r,
            valid,
            dim1,
            dim2,
            &cur_poni,
            calibrant,
            hw,
            n_az,
            target_rings,
            n_det,
            3,
            detector.map(|d| PixelWarp::Detector(d.as_ref())),
        );
        if pts.len() < 15 {
            break;
        }
        let geom = make_geometry(dim1, dim2, cur_poni.clone(), detector);
        let cal_opts = CalibrationOptions {
            mask: refine_mask,
            loss: Loss::Huber { c: huber_c },
            auto_assign_rings: false,
            assign_tolerance_rad: 0.05,
            max_iter,
            tol,
        };
        let Ok(ext) = refine(&geom, &pts, calibrant, &cal_opts) else {
            break;
        };
        if !ext.poni.distance.is_finite() || ext.poni.distance <= 0.005 {
            break;
        }
        let ext_rings = count_supported_rings(&ext.assignments, 5);
        cur_poni = ext.poni.clone();
        final_res = Some((ext, pts, ext_rings));
    }

    let (ext, pts, ext_rings) = final_res?;
    let rel_d = (ext.poni.distance / prev.poni.distance - 1.0).abs();
    let [ref_p1, ref_p2] = detector
        .map(|d| d.base_effective_pixels([dim1, dim2]))
        .unwrap_or([prev.poni.pixel1, prev.poni.pixel2]);
    let dp1 = (ext.poni.poni1 - prev.poni.poni1).abs() / ref_p1;
    let dp2 = (ext.poni.poni2 - prev.poni.poni2).abs() / ref_p2;
    let inner_ok = match prev_points {
        Some(pp) => {
            match (
                eval_points_rms_rad(&prev.poni, dim1, dim2, pp, calibrant, detector),
                eval_points_rms_rad(&ext.poni, dim1, dim2, pp, calibrant, detector),
            ) {
                (Some(r_prev), Some(r_ext)) => r_ext <= (r_prev * 2.0).max(r_prev + 2.5e-4),
                _ => true,
            }
        }
        None => true,
    };
    let rms_ok = ext.rms_rad <= (prev.rms_rad * 2.2).max(1.2e-3);
    let rel_wl = (ext.poni.wavelength / prev.poni.wavelength - 1.0).abs();
    let (max_rel_d, max_dp, wl_ok) = if refine_mask.wavelength {
        (0.02, 20.0, rel_wl < 0.02)
    } else {
        (0.015, 15.0, true)
    };
    if ext_rings > prev_n_rings
        && inner_ok
        && rms_ok
        && rel_d < max_rel_d
        && dp1.max(dp2) < max_dp
        && wl_ok
    {
        Some((ext, pts, ext_rings))
    } else {
        None
    }
}

fn finalize_auto_calibration(
    mut res: CalibrationResult,
    mut diag: AutoCalibrateDiagnostics,
    mut n_rings: usize,
    label: &str,
    image: &[f64],
    peaks: &[(f64, f64)],
    prev_metrics: &PeakMatchMetrics,
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    calibrant: &Calibrant,
    options: &AutoCalibrateImageOptions,
    on_progress: &mut dyn FnMut(AutoCalibrateProgress) -> bool,
) -> (CalibrationResult, AutoCalibrateDiagnostics) {
    let detector = options.detector.as_ref();
    if let Some((ext_res, _ext_pts, ext_rings)) = extend_to_all_detector_rings(
        &res,
        None,
        n_rings,
        None,
        options.max_ring_index,
        residual,
        noise,
        sigma_r,
        valid,
        dim1,
        dim2,
        calibrant,
        options.refine_mask,
        72,
        options.max_iter,
        options.tol,
        detector,
    ) {
        // Re-verify against the detected peaks so outer-ring extension can
        // never degrade the already-verified inner calibration.
        let ext_metrics = evaluate_peak_match(
            peaks,
            valid,
            dim1,
            dim2,
            &ext_res.poni,
            calibrant,
            2.0e-3,
            options.max_ring_index,
            detector,
        );
        let non_regression = ext_metrics.inlier_rms_rad
            <= (prev_metrics.inlier_rms_rad * 1.15).max(prev_metrics.inlier_rms_rad + 5.0e-5)
            && ext_metrics.ring_recall >= prev_metrics.ring_recall - 0.02
            && ext_metrics.inlier_frac >= prev_metrics.inlier_frac - 0.02;
        if non_regression {
            res = ext_res;
            n_rings = ext_rings;
            diag.n_identified_ellipses = ext_rings;
        }
    }

    let mut rot3_note = String::new();
    if let Some(pf) = options.polarization_factor
        && pf.is_finite()
        && pf.abs() >= 0.05
        && pf.abs() <= 1.0
    {
        let inv_mask: Vec<bool> = valid.iter().map(|&v| !v).collect();
        let pol_opts = super::polarization::PolarizationRot3Options {
            detector: options.detector.clone(),
            ..Default::default()
        };
        if let Ok(pol) = super::polarization::calibrate_rot3_polarization(
            image,
            dim1,
            dim2,
            Some(&inv_mask),
            &res.poni,
            calibrant,
            pf,
            &pol_opts,
        ) && pol.reliable
        {
            res.poni.rot3 = pol.rot3_rad;
            rot3_note = format!(", rot3 {:.2}°", pol.rot3_rad.to_degrees());
        }
    }
    let _ = on_progress(AutoCalibrateProgress {
        stage: AutoCalibrateStage::Done,
        message: format!(
            "{label} ({n_rings} rings, RMS {:.4}°{rot3_note})",
            res.rms_rad.to_degrees()
        ),
        progress: 1.0,
        peaks: None,
        ring_center_px: None,
        candidate_poni: Some(res.poni.clone()),
        candidate_rms_rad: Some(res.rms_rad),
        n_rings: Some(n_rings),
    });
    (res, diag)
}

fn distance_bounds(options: &AutoCalibrateImageOptions) -> (f64, f64) {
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
fn count_supported_rings(assignments: &[Option<usize>], min_pts_per_ring: usize) -> usize {
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for r in assignments.iter().flatten() {
        *counts.entry(*r).or_insert(0) += 1;
    }
    counts.values().filter(|&&c| c >= min_pts_per_ring).count()
}

#[derive(Debug, Clone, Copy)]
struct PeakMatchMetrics {
    inlier_frac: f64,
    inlier_rms_rad: f64,
    ring_recall: f64,
    chance_frac: f64,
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

fn is_verified_calibration(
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
fn rotation_matrix(poni: &Poni) -> [[f64; 3]; 3] {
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
fn evaluate_peak_match(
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
            (Some(det), Some(tc)) => super::distortion::invert_detector_pixel(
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
fn select_initial_tth_rings(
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

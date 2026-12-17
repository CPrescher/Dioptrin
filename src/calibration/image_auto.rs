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
mod refine;
mod ring_extract;
#[cfg(test)]
mod tests;
mod verify;

pub(crate) use refine::PreparedRingImage;
pub use refine::{RefineImageOptions, RefineImageResult, extract_ring_peaks, refine_image};

use fallback::{try_extreme_tilt_fallback, try_grid_fallback, try_radial_profile_calibration};
use preprocess::{LocalNoiseGrid, build_valid_mask, extract_robust_peaks};
use refine::eval_points_rms_rad;
use ring_extract::extract_ring_peaks_2d_with_tangent;
use verify::{
    PeakMatchMetrics, count_supported_rings, distance_bounds, evaluate_peak_match,
    is_verified_calibration, rotation_matrix, select_initial_tth_rings,
};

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

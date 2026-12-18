//! Python bindings for end-to-end auto-calibration, ring-center estimation,
//! and image-based ring peak extraction / refinement.

use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::calibration::{
    AutoCalibrateDiagnostics, AutoCalibrateImageOptions, AutoCalibrateOptions, AutoMethod,
    CalibrationResult, GridSearchOptions, Loss, RansacOptions, RefineImageOptions,
    RefineImageResult, RingCenterOptions, RingIdOptions, auto_calibrate,
    auto_calibrate_image_with_mask, estimate_ring_center, extract_ring_peaks, refine_image,
};

use super::polarization::PyPolarizationRot3Result;
use super::{
    PyCalibrant, PyCalibrationPoints, array2_to_row_major, extract_optional_mask,
    extract_poni_and_detector, parse_mask, poni_to_py_dict, to_value_err,
};

// ---------- end-to-end auto calibration ----------

#[pyclass(name = "AutoCalibrateResult")]
pub struct PyAutoCalibrateResult {
    refined: CalibrationResult,
    n_detected_ellipses: usize,
    n_identified_ellipses: usize,
    bootstrap_distance: f64,
    bootstrap_ring_center_d1: f64,
    bootstrap_ring_center_d2: f64,
}

impl PyAutoCalibrateResult {
    fn from_core(refined: CalibrationResult, diag: AutoCalibrateDiagnostics) -> Self {
        Self {
            refined,
            n_detected_ellipses: diag.n_detected_ellipses,
            n_identified_ellipses: diag.n_identified_ellipses,
            bootstrap_distance: diag.bootstrap_distance,
            bootstrap_ring_center_d1: diag.bootstrap_ring_center_d1,
            bootstrap_ring_center_d2: diag.bootstrap_ring_center_d2,
        }
    }
}

#[pymethods]
impl PyAutoCalibrateResult {
    #[getter]
    fn n_iter(&self) -> usize {
        self.refined.n_iter
    }
    #[getter]
    fn chi2(&self) -> f64 {
        self.refined.chi2
    }
    #[getter]
    fn rms_rad(&self) -> f64 {
        self.refined.rms_rad
    }
    #[getter]
    fn n_detected_ellipses(&self) -> usize {
        self.n_detected_ellipses
    }
    #[getter]
    fn n_identified_ellipses(&self) -> usize {
        self.n_identified_ellipses
    }
    #[getter]
    fn bootstrap_distance(&self) -> f64 {
        self.bootstrap_distance
    }
    /// Mean ring-center (d1, meters) used to initialise the bootstrap PONI.
    /// **Caveat: equals PONI only for near-perpendicular detectors.** For
    /// tilted detectors PONI and ring-center are distinct (see
    /// `dioptrin.estimate_ring_center` docstring).
    #[getter]
    fn bootstrap_ring_center_d1(&self) -> f64 {
        self.bootstrap_ring_center_d1
    }
    #[getter]
    fn bootstrap_ring_center_d2(&self) -> f64 {
        self.bootstrap_ring_center_d2
    }
    #[getter]
    fn poni<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        poni_to_py_dict(py, &self.refined.poni)
    }
    fn __repr__(&self) -> String {
        format!(
            "AutoCalibrateResult(n_iter={}, rms_rad={:.3e}, detected={}, identified={})",
            self.refined.n_iter,
            self.refined.rms_rad,
            self.n_detected_ellipses,
            self.n_identified_ellipses
        )
    }
}

/// End-to-end automatic calibration: peaks → ellipses → ring identity →
/// bootstrap PONI → L-M refine. No manual seeds, no geometry hint.
///
/// # Arguments
///
/// * `peaks`            — list of `(d1, d2)` peak coordinates (e.g. from
///                        `find_peaks_image`)
/// * `method`           — `radial` (default), `ransac`, `grid`, or experimental `auto`
/// * `calibrant`        — reference powder
/// * `wavelength`       — beam wavelength in metres
/// * `pixel1`, `pixel2` — detector pixel pitch in metres
///
/// RANSAC / ring-id / refine sub-options can be tuned via the optional
/// keyword arguments; defaults are sensible for typical lab/synchrotron
/// data (near-perpendicular detector, Huber loss for the bootstrap).
#[pyfunction]
#[pyo3(name = "auto_calibrate")]
#[pyo3(signature = (
    peaks, calibrant, wavelength, pixel1, pixel2,
    method="radial",
    ransac_inlier_threshold=1.5, ransac_min_inliers=10, ransac_max_iterations=2000,
    ransac_max_ellipses=12, ransac_max_axis_ratio=1.2,
    ransac_dedupe_center_dist=5.0, ransac_dedupe_size_rel=0.02,
    ratio_tolerance=0.03, min_matches=3,
    center_consistency_px=30.0,
    grid_distance_min=0.05, grid_distance_max=0.6, grid_distance_steps=18,
    grid_rot_max_deg=45.0, grid_rot_steps=15,
    grid_poni_search_radius_px=400.0, grid_poni_steps=13,
    grid_tolerance_rad=8.0e-3, grid_max_peaks=400, grid_max_ring_index=12,
    grid_top_k=50,
    fix=None, huber_c=2.0e-3, max_iter=200, tol=1e-9,
    rng_seed=0xC0FF_EEC0_DE12_3456_u64,
))]
#[allow(clippy::too_many_arguments)]
pub fn auto_calibrate_py(
    peaks: Vec<(f64, f64)>,
    calibrant: &PyCalibrant,
    wavelength: f64,
    pixel1: f64,
    pixel2: f64,
    method: &str,
    ransac_inlier_threshold: f64,
    ransac_min_inliers: usize,
    ransac_max_iterations: usize,
    ransac_max_ellipses: usize,
    ransac_max_axis_ratio: f64,
    ransac_dedupe_center_dist: f64,
    ransac_dedupe_size_rel: f64,
    ratio_tolerance: f64,
    min_matches: usize,
    center_consistency_px: f64,
    grid_distance_min: f64,
    grid_distance_max: f64,
    grid_distance_steps: usize,
    grid_rot_max_deg: f64,
    grid_rot_steps: usize,
    grid_poni_search_radius_px: f64,
    grid_poni_steps: usize,
    grid_tolerance_rad: f64,
    grid_max_peaks: usize,
    grid_max_ring_index: usize,
    grid_top_k: usize,
    fix: Option<&Bound<'_, PyList>>,
    huber_c: f64,
    max_iter: usize,
    tol: f64,
    rng_seed: u64,
) -> PyResult<PyAutoCalibrateResult> {
    let auto_method = match method.to_lowercase().as_str() {
        "auto" => AutoMethod::Auto,
        "radial" => AutoMethod::Radial,
        "ransac" => AutoMethod::Ransac,
        "grid" => AutoMethod::Grid,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method '{}'; valid: 'radial' (default), 'ransac', 'grid', or 'auto'",
                other
            )));
        }
    };
    let opts = AutoCalibrateOptions {
        method: auto_method,
        center: Default::default(),
        radial: Default::default(),
        ransac: RansacOptions {
            inlier_threshold: ransac_inlier_threshold,
            min_inliers: ransac_min_inliers,
            max_iterations: ransac_max_iterations,
            max_ellipses: ransac_max_ellipses,
            max_axis_ratio: Some(ransac_max_axis_ratio),
            dedupe_center_dist: ransac_dedupe_center_dist,
            dedupe_size_rel: ransac_dedupe_size_rel,
            rng_seed,
        },
        ring_id: RingIdOptions {
            ratio_tolerance,
            max_anchor_ring: 8,
            min_matches,
        },
        grid: GridSearchOptions {
            distance_min: grid_distance_min,
            distance_max: grid_distance_max,
            distance_steps: grid_distance_steps,
            rot_max: grid_rot_max_deg.to_radians(),
            rot_steps: grid_rot_steps,
            poni_search_radius_px: grid_poni_search_radius_px,
            poni_grid_steps: grid_poni_steps,
            tolerance_rad: grid_tolerance_rad,
            max_peaks_for_grid: grid_max_peaks,
            max_ring_index: grid_max_ring_index,
            top_k: grid_top_k,
        },
        refine_mask: parse_mask(fix)?,
        refine_loss: Loss::Huber { c: huber_c },
        max_iter,
        tol,
        center_consistency_px,
    };

    let (refined, diag) =
        auto_calibrate(&peaks, &calibrant.inner, wavelength, pixel1, pixel2, &opts)
            .map_err(to_value_err)?;

    Ok(PyAutoCalibrateResult::from_core(refined, diag))
}

/// End-to-end automatic calibration directly from a 2D diffraction image with
/// zero manual clicks.
///
/// # Arguments
///
/// * `image`             — 2D `float64` numpy array (same orientation as
///                         `Frame::from_tiff`, i.e. row 0 at bottom / `data[::-1]`
///                         from fabio)
/// * `calibrant`         — reference powder (`Calibrant`)
/// * `wavelength`        — X-ray wavelength in metres
/// * `pixel1`            — pixel pitch along axis 0 (rows) in metres
/// * `pixel2`            — pixel pitch along axis 1 (cols) in metres (defaults to `pixel1`)
/// * `starting_distance` — optional rough detector distance in metres (speeds up
///                         and focuses search; `None` performs a blind search)
/// * `distance_tolerance_factor` — search margin `[d0 / factor, d0 * factor]` when
///                         `starting_distance` is given (default `2.0`)
/// * `distance_min`      — lower blind-search distance bound in metres (default `0.04`)
/// * `distance_max`      — upper blind-search distance bound in metres (default `1.5`)
/// * `fix`               — optional list of parameter names to hold fixed (defaults to
///                         `["wavelength", "rot3"]`)
/// * `enable_tilt_fallback` — fall back to 5D grid search for heavily tilted or strip
///                         detectors (default `True`)
/// * `max_iter`          — maximum L-M iterations per refinement pass (default `200`)
/// * `tol`               — L-M convergence tolerance (default `1e-9`)
/// * `intensity_limit`   — optional upper intensity cutoff; when `None` (default), auto-detects
///                         flat-topped saturation plateaus (`>= 4_000`)
/// * `peak_threshold_sigma` — optional MAD peak threshold multiplier; when `None` (default),
///                         starts at `3.5σ` and adapts automatically to local SNR and coverage
/// * `search_half_width_px` — optional 2D ring-profile search half-width (pixels); when `None`
///                         (default), adapts to the 1D ring width and local inter-ring spacing
/// * `polarization_factor` — optional linear X-ray polarization factor in `[-1, 1]`; when
///                         `|P| >= 0.05`, calibrates `rot3` post-refinement if reliable
#[pyfunction]
#[pyo3(name = "auto_calibrate_image")]
#[pyo3(signature = (
    image, calibrant, wavelength, pixel1, pixel2=None,
    starting_distance=None,
    mask=None,
    distance_tolerance_factor=2.0,
    distance_min=0.04,
    distance_max=1.5,
    fix=None,
    enable_tilt_fallback=true,
    max_ring_index=100,
    max_iter=200,
    tol=1e-9,
    intensity_limit=None,
    peak_threshold_sigma=None,
    search_half_width_px=None,
    polarization_factor=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn auto_calibrate_image_py(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    calibrant: &PyCalibrant,
    wavelength: f64,
    pixel1: f64,
    pixel2: Option<f64>,
    starting_distance: Option<f64>,
    mask: Option<PyReadonlyArray2<'_, bool>>,
    distance_tolerance_factor: f64,
    distance_min: f64,
    distance_max: f64,
    fix: Option<&Bound<'_, PyList>>,
    enable_tilt_fallback: bool,
    max_ring_index: usize,
    max_iter: usize,
    tol: f64,
    intensity_limit: Option<f64>,
    peak_threshold_sigma: Option<f64>,
    search_half_width_px: Option<usize>,
    polarization_factor: Option<f64>,
) -> PyResult<PyAutoCalibrateResult> {
    let pixel2 = pixel2.unwrap_or(pixel1);

    let refine_mask = match fix {
        Some(list) => parse_mask(Some(list))?,
        None => AutoCalibrateImageOptions::default().refine_mask,
    };

    let opts = AutoCalibrateImageOptions {
        starting_distance,
        distance_tolerance_factor,
        distance_min,
        distance_max,
        refine_mask,
        enable_tilt_fallback,
        max_ring_index,
        intensity_limit,
        peak_threshold_sigma,
        search_half_width_px,
        polarization_factor,
        detector: None,
        max_iter,
        tol,
    };

    let (img_buf, dim1, dim2) = array2_to_row_major(&image);
    let mask_buf = extract_optional_mask(mask, (dim1, dim2))?;

    let cal = calibrant.inner.clone();
    let (refined, diag) = py
        .detach(|| {
            auto_calibrate_image_with_mask(
                &img_buf,
                dim1,
                dim2,
                mask_buf.as_deref(),
                &cal,
                wavelength,
                pixel1,
                pixel2,
                &opts,
            )
        })
        .map_err(to_value_err)?;

    Ok(PyAutoCalibrateResult::from_core(refined, diag))
}

// ---------- ring-center estimation ----------

/// Estimate the **ring center** from a list of peak coordinates via 3-point
/// circle RANSAC + radial-band consistency scoring.
///
/// IMPORTANT: "ring center" is *not* the same as **PONI** (point of normal
/// incidence) or **beam center** on a tilted detector. The three coincide
/// only for a perpendicular detector. For tilted detectors each ring's
/// projected ellipse has its own geometric center (depending on the ring's
/// 2θ); this function returns a consensus from circle fits that's a useful
/// starting guess only when rings are approximately circular (rot1, rot2
/// at most a few degrees).
///
/// Robust to partial arcs and off-detector beams as long as the
/// near-circular assumption holds. For heavily tilted detectors a
/// tilt-aware ellipse-based center estimator is required (planned).
///
/// Returns `(d1, d2)` or `None` if too few peaks / no consensus.
///
/// # Arguments
///
/// * `peaks`           — list of `(d1, d2)` peak coordinates
/// * `max_trials`      — number of 3-point RANSAC samples (default 500)
/// * `radial_bin_width`— width (px) of radial histogram bins for scoring
/// * `top_k_bins`      — score = sum of the top-K bin counts
/// * `max_radius_px`   — radii beyond this are ignored
/// * `rng_seed`        — for reproducibility
#[pyfunction]
#[pyo3(name = "estimate_ring_center")]
#[pyo3(signature = (peaks, max_trials=500, radial_bin_width=4.0, top_k_bins=10, max_radius_px=5000.0, rng_seed=0xBEAC_0CEF_F00D_F00D_u64))]
pub fn estimate_ring_center_py(
    peaks: Vec<(f64, f64)>,
    max_trials: usize,
    radial_bin_width: f64,
    top_k_bins: usize,
    max_radius_px: f64,
    rng_seed: u64,
) -> Option<(f64, f64)> {
    let opts = RingCenterOptions {
        max_trials,
        radial_bin_width_px: radial_bin_width,
        top_k_bins,
        max_radius_px,
        rng_seed,
    };
    estimate_ring_center(&peaks, &opts).map(|c| (c.d1, c.d2))
}

// ---------- image-based ring peak extraction & refinement ----------

#[pyclass(name = "RefineImageResult")]
pub struct PyRefineImageResult {
    inner: RefineImageResult,
}

#[pymethods]
impl PyRefineImageResult {
    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.calibration.n_iter
    }
    #[getter]
    fn chi2(&self) -> f64 {
        self.inner.calibration.chi2
    }
    #[getter]
    fn rms_rad(&self) -> f64 {
        self.inner.calibration.rms_rad
    }
    #[getter]
    fn n_rings(&self) -> usize {
        self.inner.n_rings
    }
    #[getter]
    fn start_rms_rad(&self) -> Option<f64> {
        self.inner.start_rms_rad
    }
    #[getter]
    fn assignments(&self) -> Vec<Option<usize>> {
        self.inner.calibration.assignments.clone()
    }
    #[getter]
    fn inliers(&self) -> Vec<bool> {
        self.inner.calibration.inliers.clone()
    }
    #[getter]
    fn points(&self) -> PyCalibrationPoints {
        PyCalibrationPoints {
            inner: self.inner.points.clone(),
        }
    }
    #[getter]
    fn rot3_calibration(&self) -> Option<PyPolarizationRot3Result> {
        self.inner
            .rot3_calibration
            .clone()
            .map(|r| PyPolarizationRot3Result { inner: r })
    }
    #[getter]
    fn poni<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        poni_to_py_dict(py, &self.inner.calibration.poni)
    }
    fn __repr__(&self) -> String {
        format!(
            "RefineImageResult(n_rings={}, n_points={}, rms_rad={:e})",
            self.inner.n_rings,
            self.inner.points.len(),
            self.inner.calibration.rms_rad
        )
    }
}

/// Extract sub-pixel ring control points uniformly around all visible calibrant
/// rings predicted by `poni`, using the mask-aware DoG residual and `8×8`
/// local-MAD noise model (zero `intensity_min_factor` tuning).
#[pyfunction]
#[pyo3(name = "extract_ring_peaks")]
#[pyo3(signature = (
    image,
    poni,
    calibrant,
    mask=None,
    max_ring_index=100,
    max_rings=None,
    n_azimuth=72,
    intensity_limit=None,
    search_half_width_px=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn extract_ring_peaks_py(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    poni: &Bound<'_, PyAny>,
    calibrant: &PyCalibrant,
    mask: Option<PyReadonlyArray2<'_, bool>>,
    max_ring_index: usize,
    max_rings: Option<usize>,
    n_azimuth: usize,
    intensity_limit: Option<f64>,
    search_half_width_px: Option<usize>,
) -> PyResult<PyCalibrationPoints> {
    let (img_buf, dim1, dim2) = array2_to_row_major(&image);
    let (poni_val, detector) = extract_poni_and_detector(poni, (dim1, dim2), "poni")?;
    let mask_buf = extract_optional_mask(mask, (dim1, dim2))?;

    let opts = RefineImageOptions {
        max_ring_index,
        max_rings,
        n_azimuth,
        intensity_limit,
        search_half_width_px,
        detector,
        ..RefineImageOptions::default()
    };
    let cal = calibrant.inner.clone();
    let pts = py
        .detach(|| {
            extract_ring_peaks(
                &img_buf,
                dim1,
                dim2,
                mask_buf.as_deref(),
                &poni_val,
                &cal,
                &opts,
            )
        })
        .map_err(to_value_err)?;

    Ok(PyCalibrationPoints { inner: pts })
}

/// Refine an existing `start` PONI directly against a 2D diffraction image
/// using iterative local-MAD 2D ring-profile extraction + Huber L-M + optional
/// polarization-based `rot3` calibration.
#[pyfunction]
#[pyo3(name = "refine_image")]
#[pyo3(signature = (
    image,
    start,
    calibrant,
    mask=None,
    fix=None,
    max_ring_index=100,
    max_rings=None,
    n_azimuth=72,
    n_passes=3,
    intensity_limit=None,
    search_half_width_px=None,
    polarization_factor=None,
    max_iter=200,
    tol=1e-9,
))]
#[allow(clippy::too_many_arguments)]
pub fn refine_image_py(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    start: &Bound<'_, PyAny>,
    calibrant: &PyCalibrant,
    mask: Option<PyReadonlyArray2<'_, bool>>,
    fix: Option<&Bound<'_, PyList>>,
    max_ring_index: usize,
    max_rings: Option<usize>,
    n_azimuth: usize,
    n_passes: usize,
    intensity_limit: Option<f64>,
    search_half_width_px: Option<usize>,
    polarization_factor: Option<f64>,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyRefineImageResult> {
    let refine_mask = match fix {
        Some(list) => parse_mask(Some(list))?,
        None => RefineImageOptions::default().refine_mask,
    };

    let (img_buf, dim1, dim2) = array2_to_row_major(&image);
    let (poni_val, detector) = extract_poni_and_detector(start, (dim1, dim2), "start")?;
    let mask_buf = extract_optional_mask(mask, (dim1, dim2))?;

    let opts = RefineImageOptions {
        refine_mask,
        max_ring_index,
        max_rings,
        n_azimuth,
        intensity_limit,
        search_half_width_px,
        n_passes,
        polarization_factor,
        detector,
        max_iter,
        tol,
    };
    let cal = calibrant.inner.clone();
    let res = py
        .detach(|| {
            refine_image(
                &img_buf,
                dim1,
                dim2,
                mask_buf.as_deref(),
                &poni_val,
                &cal,
                &opts,
            )
        })
        .map_err(to_value_err)?;

    Ok(PyRefineImageResult { inner: res })
}

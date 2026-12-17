//! Python bindings for spatial detector distortion estimation.

use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::calibration::{
    Calibrant, CalibrationPoints, DistortionImageObservation, DistortionImageOptions,
    DistortionImageResult, DistortionModel, DistortionObservation, DistortionOptions,
    DistortionResult, ParamMask, estimate_distortion, estimate_distortion_image,
    estimate_distortion_image_multi, estimate_distortion_multi,
};
use crate::poni::Poni;

use super::{
    PyCalibrant, PyCalibrationPoints, array2_to_row_major, extract_optional_mask, extract_poni,
    parse_mask, poni_to_py_dict, to_value_err,
};

// ---------- Spatial distortion estimation ----------

#[pyclass(name = "DistortionResult")]
pub struct PyDistortionResult {
    inner: DistortionResult,
    dim1: usize,
    dim2: usize,
}

#[pymethods]
impl PyDistortionResult {
    #[getter]
    fn poni<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        poni_to_py_dict(py, &self.inner.poni)
    }
    #[getter]
    fn ponis<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for p in &self.inner.ponis {
            list.append(poni_to_py_dict(py, p)?)?;
        }
        Ok(list)
    }
    #[getter]
    fn rms_before_rad(&self) -> f64 {
        self.inner.rms_before_rad
    }
    #[getter]
    fn rms_after_rad(&self) -> f64 {
        self.inner.rms_after_rad
    }
    #[getter]
    fn rms_before_px(&self) -> f64 {
        self.inner.rms_before_px
    }
    #[getter]
    fn rms_after_px(&self) -> f64 {
        self.inner.rms_after_px
    }
    #[getter]
    fn cv_rms_px(&self) -> f64 {
        self.inner.cv_rms_px
    }
    #[getter]
    fn significant(&self) -> bool {
        self.inner.significant
    }
    #[getter]
    fn max_displacement_px(&self) -> f64 {
        self.inner.max_displacement_px
    }
    #[getter]
    fn n_points_used(&self) -> usize {
        self.inner.n_points_used
    }
    #[getter]
    fn point_residuals_before_px(&self) -> Vec<f64> {
        self.inner.point_residuals_before_px.clone()
    }
    #[getter]
    fn point_residuals_after_px(&self) -> Vec<f64> {
        self.inner.point_residuals_after_px.clone()
    }
    #[getter]
    fn module_offsets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for m in &self.inner.module_offsets {
            let d = PyDict::new(py);
            d.set_item("row_index", m.row_index)?;
            d.set_item("col_index", m.col_index)?;
            d.set_item("dd1_px", m.dd1_px)?;
            d.set_item("dd2_px", m.dd2_px)?;
            d.set_item("rot_rad", m.rot_rad)?;
            d.set_item("dz_m", m.dz_m)?;
            d.set_item("n_points", m.n_points)?;
            list.append(d)?;
        }
        Ok(list)
    }
    /// Evaluate in-plane pixel displacement `(dd1_px, dd2_px)` at `(d1, d2)`.
    fn displacement_px(&self, d1: f64, d2: f64) -> (f64, f64) {
        self.inner.field.displacement_px(d1, d2)
    }
    /// Evaluate out-of-plane displacement `dz` in metres at `(d1, d2)`.
    fn dz_m(&self, d1: f64, d2: f64) -> f64 {
        self.inner.field.dz_m(d1, d2)
    }
    /// Export the fitted smooth in-plane distortion as a Fit2D / pyFAI `.spline` string.
    fn to_fit2d_spline(&self) -> PyResult<String> {
        let sp = self
            .inner
            .field
            .to_spline(
                self.dim1,
                self.dim2,
                self.inner.poni.pixel1,
                self.inner.poni.pixel2,
            )
            .map_err(PyValueError::new_err)?;
        Ok(sp.content)
    }
    /// Evaluate `(dd1_px, dd2_px)` on the full `(dim1, dim2)` pixel grid.
    fn displacement_grid<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, numpy::PyArray2<f64>>,
        Bound<'py, numpy::PyArray2<f64>>,
    ) {
        let mut d1_arr = numpy::ndarray::Array2::<f64>::zeros((self.dim1, self.dim2));
        let mut d2_arr = numpy::ndarray::Array2::<f64>::zeros((self.dim1, self.dim2));
        for r in 0..self.dim1 {
            for c in 0..self.dim2 {
                let (a, b) = self.inner.field.displacement_px(r as f64, c as f64);
                d1_arr[[r, c]] = a;
                d2_arr[[r, c]] = b;
            }
        }
        (
            numpy::PyArray2::from_owned_array(py, d1_arr),
            numpy::PyArray2::from_owned_array(py, d2_arr),
        )
    }
    /// Evaluate out-of-plane `dz` (metres) on the full `(dim1, dim2)` pixel grid.
    fn dz_grid<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        let mut dz_arr = numpy::ndarray::Array2::<f64>::zeros((self.dim1, self.dim2));
        for r in 0..self.dim1 {
            for c in 0..self.dim2 {
                dz_arr[[r, c]] = self.inner.field.dz_m(r as f64, c as f64);
            }
        }
        numpy::PyArray2::from_owned_array(py, dz_arr)
    }
    fn __repr__(&self) -> String {
        format!(
            "DistortionResult(rms_px={:.3}->{:.3}, cv_rms_px={:.3}, max_disp={:.2}px, significant={}, n_pts={})",
            self.inner.rms_before_px,
            self.inner.rms_after_px,
            self.inner.cv_rms_px,
            self.inner.max_displacement_px,
            self.inner.significant,
            self.inner.n_points_used
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_distortion_model(
    model: &str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
) -> PyResult<DistortionModel> {
    match model.to_ascii_lowercase().as_str() {
        "radial_optical" => Ok(DistortionModel::RadialOptical { max_order }),
        "smooth_spline" => Ok(DistortionModel::SmoothSpline {
            grid_nx,
            grid_ny,
            smoothness: smoothness.unwrap_or(1.0),
        }),
        "bow_z" => Ok(DistortionModel::BowZ {
            max_degree,
            smoothness: smoothness.unwrap_or(1e-3),
        }),
        "per_module" => {
            let mh = module_height
                .ok_or_else(|| PyValueError::new_err("per_module model requires module_height"))?;
            let mw = module_width
                .ok_or_else(|| PyValueError::new_err("per_module model requires module_width"))?;
            Ok(DistortionModel::PerModule {
                module_height: mh,
                module_width: mw,
                gap_height,
                gap_width,
                fit_z,
                fit_rotation,
                regularization,
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "invalid model {model:?}; expected 'smooth_spline', 'radial_optical', 'bow_z', or 'per_module'"
        ))),
    }
}

fn parse_distortion_mask(fix: Option<&Bound<'_, PyList>>) -> PyResult<ParamMask> {
    let mut mask = DistortionOptions::default().refine_mask;
    if let Some(list) = fix {
        let user = parse_mask(Some(list))?;
        mask.distance &= user.distance;
        mask.poni1 &= user.poni1;
        mask.poni2 &= user.poni2;
        mask.rot1 &= user.rot1;
        mask.rot2 &= user.rot2;
        mask.rot3 = false;
        mask.wavelength &= user.wavelength;
    }
    Ok(mask)
}

struct DistortionArgs<'a, 'py> {
    model: &'a str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
    huber_c_px: f64,
    refine_poni: bool,
    fix: Option<&'a Bound<'py, PyList>>,
    cv_folds: usize,
}

impl DistortionArgs<'_, '_> {
    fn into_options(self) -> PyResult<DistortionOptions> {
        let model = parse_distortion_model(
            self.model,
            self.max_order,
            self.grid_nx,
            self.grid_ny,
            self.smoothness,
            self.max_degree,
            self.module_height,
            self.module_width,
            self.gap_height,
            self.gap_width,
            self.fit_z,
            self.fit_rotation,
            self.regularization,
        )?;
        let refine_mask = parse_distortion_mask(self.fix)?;
        Ok(DistortionOptions {
            model,
            huber_c_px: self.huber_c_px,
            refine_poni: self.refine_poni,
            refine_mask,
            cv_folds: self.cv_folds,
        })
    }
}

/// Estimate spatial detector distortion from calibration control points and a
/// converged PONI.
#[pyfunction]
#[pyo3(name = "estimate_distortion")]
#[pyo3(signature = (
    points,
    shape,
    poni,
    calibrant,
    model="smooth_spline",
    max_order=5,
    grid_nx=8,
    grid_ny=8,
    smoothness=None,
    max_degree=3,
    module_height=None,
    module_width=None,
    gap_height=0,
    gap_width=0,
    fit_z=false,
    fit_rotation=false,
    regularization=1e-2,
    huber_c_px=1.5,
    refine_poni=true,
    fix=None,
    cv_folds=5,
))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_distortion_py(
    py: Python<'_>,
    points: &PyCalibrationPoints,
    shape: (usize, usize),
    poni: &Bound<'_, PyAny>,
    calibrant: &PyCalibrant,
    model: &str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
    huber_c_px: f64,
    refine_poni: bool,
    fix: Option<&Bound<'_, PyList>>,
    cv_folds: usize,
) -> PyResult<PyDistortionResult> {
    let (dim1, dim2) = shape;
    let poni_val = extract_poni(poni, "poni")?;
    let opts = DistortionArgs {
        model,
        max_order,
        grid_nx,
        grid_ny,
        smoothness,
        max_degree,
        module_height,
        module_width,
        gap_height,
        gap_width,
        fit_z,
        fit_rotation,
        regularization,
        huber_c_px,
        refine_poni,
        fix,
        cv_folds,
    }
    .into_options()?;
    let pts = points.inner.clone();
    let cal = calibrant.inner.clone();
    let res = py
        .detach(|| estimate_distortion(&pts, dim1, dim2, &poni_val, &cal, &opts))
        .map_err(to_value_err)?;

    Ok(PyDistortionResult {
        inner: res,
        dim1,
        dim2,
    })
}

/// Jointly estimate a shared spatial detector distortion field from multiple
/// calibration exposures `(points, poni, calibrant)` measured at different
/// detector positions, distances, tilts, or wavelengths.
#[pyfunction]
#[pyo3(name = "estimate_distortion_multi")]
#[pyo3(signature = (
    observations,
    shape,
    model="smooth_spline",
    max_order=5,
    grid_nx=8,
    grid_ny=8,
    smoothness=None,
    max_degree=3,
    module_height=None,
    module_width=None,
    gap_height=0,
    gap_width=0,
    fit_z=false,
    fit_rotation=false,
    regularization=1e-2,
    huber_c_px=1.5,
    refine_poni=true,
    fix=None,
    cv_folds=5,
))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_distortion_multi_py(
    py: Python<'_>,
    observations: &Bound<'_, PyList>,
    shape: (usize, usize),
    model: &str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
    huber_c_px: f64,
    refine_poni: bool,
    fix: Option<&Bound<'_, PyList>>,
    cv_folds: usize,
) -> PyResult<PyDistortionResult> {
    let (dim1, dim2) = shape;
    let mut owned: Vec<(CalibrationPoints, Poni, Calibrant)> =
        Vec::with_capacity(observations.len());
    for item in observations.iter() {
        let tuple = item.cast::<pyo3::types::PyTuple>().map_err(|_| {
            PyValueError::new_err("each observation must be a (points, poni, calibrant) 3-tuple")
        })?;
        if tuple.len() != 3 {
            return Err(PyValueError::new_err(
                "each observation must be a (points, poni, calibrant) 3-tuple",
            ));
        }
        let pts_ref: PyRef<PyCalibrationPoints> = tuple.get_item(0)?.extract()?;
        let poni_val = extract_poni(&tuple.get_item(1)?, "poni")?;
        let cal_ref: PyRef<PyCalibrant> = tuple.get_item(2)?.extract()?;
        owned.push((pts_ref.inner.clone(), poni_val, cal_ref.inner.clone()));
    }

    let opts = DistortionArgs {
        model,
        max_order,
        grid_nx,
        grid_ny,
        smoothness,
        max_degree,
        module_height,
        module_width,
        gap_height,
        gap_width,
        fit_z,
        fit_rotation,
        regularization,
        huber_c_px,
        refine_poni,
        fix,
        cv_folds,
    }
    .into_options()?;
    let res = py
        .detach(|| {
            let refs: Vec<DistortionObservation<'_>> = owned
                .iter()
                .map(|(pts, p, cal)| DistortionObservation {
                    points: pts,
                    poni: p,
                    calibrant: cal,
                })
                .collect();
            estimate_distortion_multi(&refs, dim1, dim2, &opts)
        })
        .map_err(to_value_err)?;

    Ok(PyDistortionResult {
        inner: res,
        dim1,
        dim2,
    })
}

#[pyclass(name = "DistortionImageResult")]
pub struct PyDistortionImageResult {
    inner: DistortionImageResult,
    dim1: usize,
    dim2: usize,
}

#[pymethods]
impl PyDistortionImageResult {
    #[getter]
    fn distortion(&self) -> PyDistortionResult {
        PyDistortionResult {
            inner: self.inner.distortion.clone(),
            dim1: self.dim1,
            dim2: self.dim2,
        }
    }
    #[getter]
    fn points(&self) -> Vec<PyCalibrationPoints> {
        self.inner
            .points
            .iter()
            .cloned()
            .map(|p| PyCalibrationPoints { inner: p })
            .collect()
    }
    #[getter]
    fn n_rings(&self) -> Vec<usize> {
        self.inner.n_rings.clone()
    }
    #[getter]
    fn initial_rms_px(&self) -> f64 {
        self.inner.initial_rms_px
    }
    #[getter]
    fn n_passes_completed(&self) -> usize {
        self.inner.n_passes_completed
    }
    fn __repr__(&self) -> String {
        format!(
            "DistortionImageResult(passes={}, rings={:?}, rms_px={:.3}->{:.3}, cv_rms_px={:.3}, significant={})",
            self.inner.n_passes_completed,
            self.inner.n_rings,
            self.inner.initial_rms_px,
            self.inner.distortion.rms_after_px,
            self.inner.distortion.cv_rms_px,
            self.inner.distortion.significant,
        )
    }
}

/// Iteratively extract ring peaks from a 2D image along distorted trajectories
/// and estimate spatial detector distortion.
#[pyfunction]
#[pyo3(name = "estimate_distortion_image")]
#[pyo3(signature = (
    image,
    poni,
    calibrant,
    mask=None,
    model="smooth_spline",
    max_order=5,
    grid_nx=8,
    grid_ny=8,
    smoothness=None,
    max_degree=3,
    module_height=None,
    module_width=None,
    gap_height=0,
    gap_width=0,
    fit_z=false,
    fit_rotation=false,
    regularization=1e-2,
    huber_c_px=1.5,
    refine_poni=true,
    fix=None,
    cv_folds=5,
    n_passes=3,
    max_ring_index=100,
    max_rings=None,
    n_azimuth=72,
    intensity_limit=None,
    search_half_width_px=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_distortion_image_py(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    poni: &Bound<'_, PyAny>,
    calibrant: &PyCalibrant,
    mask: Option<PyReadonlyArray2<'_, bool>>,
    model: &str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
    huber_c_px: f64,
    refine_poni: bool,
    fix: Option<&Bound<'_, PyList>>,
    cv_folds: usize,
    n_passes: usize,
    max_ring_index: usize,
    max_rings: Option<usize>,
    n_azimuth: usize,
    intensity_limit: Option<f64>,
    search_half_width_px: Option<usize>,
) -> PyResult<PyDistortionImageResult> {
    let (img_buf, dim1, dim2) = array2_to_row_major(&image);
    let poni_val = extract_poni(poni, "poni")?;
    let mask_buf = extract_optional_mask(mask, (dim1, dim2))?;
    let distortion = DistortionArgs {
        model,
        max_order,
        grid_nx,
        grid_ny,
        smoothness,
        max_degree,
        module_height,
        module_width,
        gap_height,
        gap_width,
        fit_z,
        fit_rotation,
        regularization,
        huber_c_px,
        refine_poni,
        fix,
        cv_folds,
    }
    .into_options()?;
    let opts = DistortionImageOptions {
        distortion,
        n_passes,
        max_ring_index,
        max_rings,
        n_azimuth,
        intensity_limit,
        search_half_width_px,
    };
    let cal = calibrant.inner.clone();
    let res = py
        .detach(|| {
            estimate_distortion_image(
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

    Ok(PyDistortionImageResult {
        inner: res,
        dim1,
        dim2,
    })
}

/// Multi-exposure iterative image-based distortion estimation. Each entry in
/// `observations` is a `(image, poni, calibrant)` or `(image, poni, calibrant, mask)` tuple.
#[pyfunction]
#[pyo3(name = "estimate_distortion_image_multi")]
#[pyo3(signature = (
    observations,
    model="smooth_spline",
    max_order=5,
    grid_nx=8,
    grid_ny=8,
    smoothness=None,
    max_degree=3,
    module_height=None,
    module_width=None,
    gap_height=0,
    gap_width=0,
    fit_z=false,
    fit_rotation=false,
    regularization=1e-2,
    huber_c_px=1.5,
    refine_poni=true,
    fix=None,
    cv_folds=5,
    n_passes=3,
    max_ring_index=100,
    max_rings=None,
    n_azimuth=72,
    intensity_limit=None,
    search_half_width_px=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_distortion_image_multi_py(
    py: Python<'_>,
    observations: &Bound<'_, PyList>,
    model: &str,
    max_order: usize,
    grid_nx: usize,
    grid_ny: usize,
    smoothness: Option<f64>,
    max_degree: usize,
    module_height: Option<usize>,
    module_width: Option<usize>,
    gap_height: usize,
    gap_width: usize,
    fit_z: bool,
    fit_rotation: bool,
    regularization: f64,
    huber_c_px: f64,
    refine_poni: bool,
    fix: Option<&Bound<'_, PyList>>,
    cv_folds: usize,
    n_passes: usize,
    max_ring_index: usize,
    max_rings: Option<usize>,
    n_azimuth: usize,
    intensity_limit: Option<f64>,
    search_half_width_px: Option<usize>,
) -> PyResult<PyDistortionImageResult> {
    if observations.is_empty() {
        return Err(PyValueError::new_err("no image observations provided"));
    }
    struct OwnedImageObs {
        image: Vec<f64>,
        dim1: usize,
        dim2: usize,
        mask: Option<Vec<bool>>,
        poni: Poni,
        calibrant: Calibrant,
    }
    let mut owned: Vec<OwnedImageObs> = Vec::with_capacity(observations.len());
    for item in observations.iter() {
        let tuple = item.cast::<pyo3::types::PyTuple>().map_err(|_| {
            PyValueError::new_err(
                "each observation must be (image, poni, calibrant) or (image, poni, calibrant, mask)",
            )
        })?;
        if tuple.len() != 3 && tuple.len() != 4 {
            return Err(PyValueError::new_err(
                "each observation must be (image, poni, calibrant) or (image, poni, calibrant, mask)",
            ));
        }
        let img_ro: PyReadonlyArray2<'_, f64> = tuple.get_item(0)?.extract()?;
        let (img_buf, d1, d2) = array2_to_row_major(&img_ro);
        let poni_val = extract_poni(&tuple.get_item(1)?, "poni")?;
        let cal_ref: PyRef<PyCalibrant> = tuple.get_item(2)?.extract()?;
        let mask_opt = if tuple.len() == 4 {
            tuple
                .get_item(3)?
                .extract::<Option<PyReadonlyArray2<'_, bool>>>()?
        } else {
            None
        };
        let mask_buf = extract_optional_mask(mask_opt, (d1, d2))?;
        owned.push(OwnedImageObs {
            image: img_buf,
            dim1: d1,
            dim2: d2,
            mask: mask_buf,
            poni: poni_val,
            calibrant: cal_ref.inner.clone(),
        });
    }
    let (dim1, dim2) = (owned[0].dim1, owned[0].dim2);
    let distortion = DistortionArgs {
        model,
        max_order,
        grid_nx,
        grid_ny,
        smoothness,
        max_degree,
        module_height,
        module_width,
        gap_height,
        gap_width,
        fit_z,
        fit_rotation,
        regularization,
        huber_c_px,
        refine_poni,
        fix,
        cv_folds,
    }
    .into_options()?;
    let opts = DistortionImageOptions {
        distortion,
        n_passes,
        max_ring_index,
        max_rings,
        n_azimuth,
        intensity_limit,
        search_half_width_px,
    };
    let res = py
        .detach(|| {
            let refs: Vec<DistortionImageObservation<'_>> = owned
                .iter()
                .map(|o| DistortionImageObservation {
                    image: &o.image,
                    dim1: o.dim1,
                    dim2: o.dim2,
                    mask: o.mask.as_deref(),
                    poni: &o.poni,
                    calibrant: &o.calibrant,
                })
                .collect();
            estimate_distortion_image_multi(&refs, &opts)
        })
        .map_err(to_value_err)?;

    Ok(PyDistortionImageResult {
        inner: res,
        dim1,
        dim2,
    })
}

//! Python bindings for polarization-based `rot3` calibration.

use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::calibration::{
    PolarizationRot3Options, PolarizationRot3Result, PolarizationRot3Source,
    calibrate_rot3_polarization,
};

use super::{
    PyCalibrant, array2_to_row_major, extract_optional_mask, extract_poni_and_detector,
    poni_to_py_dict, to_value_err,
};

// ---------- polarization-based rot3 calibration ----------

#[pyclass(name = "PolarizationRot3Result")]
pub struct PyPolarizationRot3Result {
    pub(super) inner: PolarizationRot3Result,
}

#[pymethods]
impl PyPolarizationRot3Result {
    #[getter]
    fn rot3(&self) -> f64 {
        self.inner.rot3_rad
    }
    #[getter]
    fn uncertainty_rad(&self) -> f64 {
        self.inner.uncertainty_rad
    }
    #[getter]
    fn n_rings_used(&self) -> usize {
        self.inner.n_rings_used
    }
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples
    }
    #[getter]
    fn modulation_snr(&self) -> f64 {
        self.inner.modulation_snr
    }
    #[getter]
    fn fitted_polarization_ratio(&self) -> f64 {
        self.inner.fitted_polarization_ratio
    }
    #[getter]
    fn reliable(&self) -> bool {
        self.inner.reliable
    }
    #[getter]
    fn source_used(&self) -> &'static str {
        match self.inner.source_used {
            PolarizationRot3Source::Rings => "rings",
            PolarizationRot3Source::Diffuse => "diffuse",
            PolarizationRot3Source::Auto => unreachable!("source_used is always resolved"),
        }
    }
    #[getter]
    fn poni<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        poni_to_py_dict(py, &self.inner.poni)
    }
    fn __repr__(&self) -> String {
        format!(
            "PolarizationRot3Result(rot3={:.4} rad [{:.2}°], uncertainty={:.2}°, snr={:.1}, rings={}, source={:?})",
            self.inner.rot3_rad,
            self.inner.rot3_rad.to_degrees(),
            self.inner.uncertainty_rad.to_degrees(),
            self.inner.modulation_snr,
            self.inner.n_rings_used,
            self.source_used()
        )
    }
}

/// Calibrate `rot3` from the azimuthal intensity modulation of powder rings
/// and/or between-rings diffuse scattering under a known linear X-ray
/// polarization factor `polarization_factor`.
///
/// Works after **any** calibration workflow — manual peak picking + `refine`,
/// `auto_calibrate`, `auto_calibrate_image`, or a loaded `.poni` file.
#[pyfunction]
#[pyo3(name = "calibrate_rot3_polarization")]
#[pyo3(signature = (
    image,
    poni,
    calibrant,
    polarization_factor=0.99,
    mask=None,
    n_az_bins=72,
    min_tth_deg=5.0,
    max_rings=32,
    ring_half_width_rad=None,
    min_samples_per_ring=12,
    min_total_samples=24,
    source="auto",
))]
#[allow(clippy::too_many_arguments)]
pub fn calibrate_rot3_polarization_py(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    poni: &Bound<'_, PyAny>,
    calibrant: &PyCalibrant,
    polarization_factor: f64,
    mask: Option<PyReadonlyArray2<'_, bool>>,
    n_az_bins: usize,
    min_tth_deg: f64,
    max_rings: usize,
    ring_half_width_rad: Option<f64>,
    min_samples_per_ring: usize,
    min_total_samples: usize,
    source: &str,
) -> PyResult<PyPolarizationRot3Result> {
    let (img_buf, dim1, dim2) = array2_to_row_major(&image);
    let (poni_val, detector) = extract_poni_and_detector(poni, (dim1, dim2), "poni")?;
    let mask_buf = extract_optional_mask(mask, (dim1, dim2))?;

    let source_enum = match source.to_ascii_lowercase().as_str() {
        "auto" => PolarizationRot3Source::Auto,
        "rings" => PolarizationRot3Source::Rings,
        "diffuse" => PolarizationRot3Source::Diffuse,
        _ => {
            return Err(PyValueError::new_err(format!(
                "invalid source {source:?}; expected 'auto', 'rings', or 'diffuse'"
            )));
        }
    };
    let opts = PolarizationRot3Options {
        source: source_enum,
        n_az_bins,
        min_tth_rad: min_tth_deg.to_radians(),
        max_rings,
        ring_half_width_rad,
        min_samples_per_ring,
        min_total_samples,
        detector,
    };
    let cal = calibrant.inner.clone();
    let res = py
        .detach(|| {
            calibrate_rot3_polarization(
                &img_buf,
                dim1,
                dim2,
                mask_buf.as_deref(),
                &poni_val,
                &cal,
                polarization_factor,
                &opts,
            )
        })
        .map_err(to_value_err)?;

    Ok(PyPolarizationRot3Result { inner: res })
}

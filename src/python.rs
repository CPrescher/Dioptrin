use pyo3::prelude::*;

pub mod calibration;
pub mod cuda;
pub mod dynamic;
mod gpu;
pub mod integrator;
pub mod metal;
pub mod multi_integrator;
pub mod results;
pub mod simulation;
mod streaming;
pub mod utils;

use calibration::{
    PyAutoCalibrateResult, PyCalibrant, PyCalibrationPoints, PyCalibrationResult,
    PyDistortionImageResult, PyDistortionResult, PyEllipseFit, PyPolarizationRot3Result,
    PyRansacEllipseResult, PyRefineImageResult, PyRingIdResult, auto_calibrate_image_py,
    auto_calibrate_py, calibrate_rot3_polarization_py, estimate_distortion_image_multi_py,
    estimate_distortion_image_py, estimate_distortion_multi_py, estimate_distortion_py,
    estimate_ring_center_py, extract_ring_peaks_py, find_peaks_image_py, find_peaks_massif_py,
    identify_rings_py, ransac_ellipses_py, refine_image_py, refine_py,
};
use integrator::PyIntegrator;
use multi_integrator::PyMultiIntegrator;
use results::{PyBatchIterator, PyBatchResult, PyIntegrationResult};
use simulation::simulate_diffraction_py;
use utils::{rayon_num_threads, set_rayon_threads};

/// Fast 1D and 2D X-ray powder diffraction integration, automatic calibration,
/// polarization `rot3` calibration, spatial distortion fitting, and synthetic
/// diffraction simulation powered by Rust (with optional CUDA and macOS Metal
/// GPU plans).
///
/// Full manual: <https://dioptrin.readthedocs.io/en/latest/>
#[pymodule]
fn dioptrin(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rayon_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_rayon_threads, m)?)?;
    m.add_function(wrap_pyfunction!(refine_py, m)?)?;
    m.add_function(wrap_pyfunction!(find_peaks_massif_py, m)?)?;
    m.add_function(wrap_pyfunction!(ransac_ellipses_py, m)?)?;
    m.add_function(wrap_pyfunction!(identify_rings_py, m)?)?;
    m.add_function(wrap_pyfunction!(find_peaks_image_py, m)?)?;
    m.add_function(wrap_pyfunction!(auto_calibrate_py, m)?)?;
    m.add_function(wrap_pyfunction!(auto_calibrate_image_py, m)?)?;
    m.add_function(wrap_pyfunction!(extract_ring_peaks_py, m)?)?;
    m.add_function(wrap_pyfunction!(refine_image_py, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_rot3_polarization_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_distortion_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_distortion_multi_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_distortion_image_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_distortion_image_multi_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_ring_center_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_diffraction_py, m)?)?;
    m.add_function(wrap_pyfunction!(cuda::cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(cuda::cuda_info_py, m)?)?;
    // Private test hook: set as an attribute so it stays out of `__all__`.
    m.setattr(
        "_cuda_check_input",
        wrap_pyfunction!(cuda::cuda_check_input, m)?,
    )?;
    m.add(
        "CudaUnavailableError",
        m.py().get_type::<cuda::CudaUnavailableError>(),
    )?;
    m.add_function(wrap_pyfunction!(metal::metal_available, m)?)?;
    m.add_function(wrap_pyfunction!(metal::metal_info_py, m)?)?;
    m.add(
        "MetalUnavailableError",
        m.py().get_type::<metal::MetalUnavailableError>(),
    )?;
    m.add_class::<PyIntegrator>()?;
    m.add_class::<dynamic::PyDynamic1dPlan>()?;
    m.add_class::<dynamic::PyDynamic1dWorker>()?;
    m.add_class::<cuda::PyCuda1dPlan>()?;
    m.add_class::<cuda::PyCuda2dPlan>()?;
    m.add_class::<metal::PyMetal1dPlan>()?;
    m.add_class::<metal::PyMetal2dPlan>()?;
    m.add_class::<PyMultiIntegrator>()?;
    m.add_class::<PyIntegrationResult>()?;
    m.add_class::<PyBatchResult>()?;
    m.add_class::<PyBatchIterator>()?;
    m.add_class::<PyCalibrant>()?;
    m.add_class::<PyCalibrationPoints>()?;
    m.add_class::<PyCalibrationResult>()?;
    m.add_class::<PyEllipseFit>()?;
    m.add_class::<PyRansacEllipseResult>()?;
    m.add_class::<PyRingIdResult>()?;
    m.add_class::<PyAutoCalibrateResult>()?;
    m.add_class::<PyPolarizationRot3Result>()?;
    m.add_class::<PyRefineImageResult>()?;
    m.add_class::<PyDistortionResult>()?;
    m.add_class::<PyDistortionImageResult>()?;
    Ok(())
}

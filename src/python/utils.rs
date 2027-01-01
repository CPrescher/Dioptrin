use numpy::{PyArray3, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyString, PyTuple};
use rayon::ThreadPoolBuilder;
use std::thread;

use crate::frame::Frame;
use crate::integration::{IntegrationMethod, Integrator, RadialUnit};
use crate::poni::Poni;

#[derive(FromPyObject)]
pub enum ImageInput<'p> {
    Path(String),
    Array(PyReadonlyArray2<'p, f64>),
    ArrayF32(PyReadonlyArray2<'p, f32>),
    ArrayU16(PyReadonlyArray2<'p, u16>),
    ArrayU32(PyReadonlyArray2<'p, u32>),
    ArrayI32(PyReadonlyArray2<'p, i32>),
}

#[derive(FromPyObject)]
pub enum BatchImageInput<'p> {
    Paths(Vec<String>),
    Arrays(Vec<PyReadonlyArray2<'p, f64>>),
    ArraysF32(Vec<PyReadonlyArray2<'p, f32>>),
    ArraysU16(Vec<PyReadonlyArray2<'p, u16>>),
    ArraysU32(Vec<PyReadonlyArray2<'p, u32>>),
    ArraysI32(Vec<PyReadonlyArray2<'p, i32>>),
}

/// Array-only batch input for `batch2d_stack`: accepts either a 3D `(N, H, W)`
/// C-contiguous stack or a list of 2D `(H, W)` C-contiguous arrays in any
/// supported numeric dtype (`float64`, `float32`, `uint16`, `uint32`, `int32`).
#[derive(FromPyObject)]
pub enum StackImageInput<'p> {
    StackF64(numpy::PyReadonlyArray3<'p, f64>),
    StackF32(numpy::PyReadonlyArray3<'p, f32>),
    StackU16(numpy::PyReadonlyArray3<'p, u16>),
    StackU32(numpy::PyReadonlyArray3<'p, u32>),
    StackI32(numpy::PyReadonlyArray3<'p, i32>),
    ListF64(Vec<PyReadonlyArray2<'p, f64>>),
    ListF32(Vec<PyReadonlyArray2<'p, f32>>),
    ListU16(Vec<PyReadonlyArray2<'p, u16>>),
    ListU32(Vec<PyReadonlyArray2<'p, u32>>),
    ListI32(Vec<PyReadonlyArray2<'p, i32>>),
}

/// Points per pixel edge of the supersampled method when `n_ss` is not given.
const DEFAULT_N_SS: usize = 10;

pub fn parse_method(method: Option<&str>, n_ss: Option<usize>) -> Result<IntegrationMethod, PyErr> {
    match method.unwrap_or("pixel_split").to_lowercase().as_str() {
        "pixel_split" | "pixelsplit" | "ps" | "pixelsplitting" => Ok(IntegrationMethod::PixelSplit),
        "pyfai_full" | "pyfai" => Ok(IntegrationMethod::PyfaiFull),
        "counting" | "count" => Ok(IntegrationMethod::Counting),
        "supersampled" | "supersample" | "ss" => {
            let n_ss = n_ss.unwrap_or(DEFAULT_N_SS);
            if n_ss == 0 {
                return Err(PyValueError::new_err("n_ss must be positive"));
            }
            Ok(IntegrationMethod::Supersampled { n_ss })
        }
        other => Err(PyValueError::new_err(format!(
            "Unknown integration method: {}",
            other
        ))),
    }
}

pub fn parse_unit(unit: Option<&str>) -> Result<RadialUnit, PyErr> {
    match unit.unwrap_or("2th_rad").to_lowercase().as_str() {
        "2th_rad" | "tth_rad" | "2theta_rad" => Ok(RadialUnit::TthRad),
        "2th_deg" | "tth_deg" | "2theta_deg" => Ok(RadialUnit::TthDeg),
        "q_a^-1" | "q_angstrom" | "q_a" => Ok(RadialUnit::QAngstrom),
        "q_nm^-1" | "q_nm" => Ok(RadialUnit::QNm),
        other => Err(PyValueError::new_err(format!(
            "Unknown radial unit: {}. Valid options: 2th_rad, 2th_deg, q_A^-1, q_nm^-1",
            other
        ))),
    }
}

pub fn resolve_workers_threads(
    num_workers: Option<usize>,
    num_threads: Option<usize>,
) -> PyResult<(usize, usize)> {
    let num_threads = num_threads.unwrap_or(2);
    if num_threads == 0 {
        return Err(PyValueError::new_err("num_threads must be > 0"));
    }

    let num_workers = match num_workers {
        Some(workers) => {
            if workers == 0 {
                return Err(PyValueError::new_err("num_workers must be > 0"));
            }
            workers
        }
        None => {
            let cores = thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1);
            let max_workers = cores / num_threads;
            let computed = max_workers.saturating_sub(1);
            if computed < 1 { 1 } else { computed }
        }
    };

    Ok((num_workers, num_threads))
}

pub fn extract_array_dims<T>(
    array: &PyReadonlyArray2<T>,
    type_name: &str,
) -> PyResult<(usize, usize)>
where
    T: numpy::Element,
{
    let view = array.as_array();
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(format!(
            "Array must be C-contiguous (row-major) and {}",
            type_name
        )));
    }
    let shape = view.shape();
    let dim1 = shape[0];
    let dim2 = shape[1];
    if dim1 == 0 || dim2 == 0 {
        return Err(PyValueError::new_err(format!(
            "Array must be non-empty, got shape ({dim1}, {dim2})"
        )));
    }
    Ok((dim1, dim2))
}

/// Raise ValueError unless a bin count is positive (e.g. "n_points must be positive").
pub fn check_positive(name: &str, value: usize) -> PyResult<()> {
    if value == 0 {
        return Err(PyValueError::new_err(format!("{name} must be positive")));
    }
    Ok(())
}

/// Shape of the integrator's mask, if one is set.
pub fn mask_shape(integrator: &Integrator) -> Option<(usize, usize)> {
    integrator.mask().map(|mask| (mask.dim1, mask.dim2))
}

/// Raise ValueError when an image does not match the mask shape; core
/// integration asserts on it. `label` names the image, e.g. `"images[2]"`.
pub fn check_mask_shape(
    mask: Option<(usize, usize)>,
    image: (usize, usize),
    label: &str,
) -> PyResult<()> {
    match mask {
        Some(mask) if mask != image => Err(PyValueError::new_err(format!(
            "{label} shape {image:?} does not match mask shape {mask:?}"
        ))),
        _ => Ok(()),
    }
}

/// Validate Integrator options that core accepts unchecked (and would later
/// panic on or silently misuse).
pub fn validate_integrator_options(
    poni: &Poni,
    unit: RadialUnit,
    polarization_factor: Option<f64>,
    radial_range: Option<(f64, f64)>,
) -> PyResult<()> {
    check_unit_wavelength(unit, poni.wavelength)?;
    check_polarization_factor(polarization_factor)?;
    if let Some((min, max)) = radial_range
        && !(min.is_finite() && max.is_finite() && min < max)
    {
        return Err(PyValueError::new_err(format!(
            "radial_range must be finite with min < max, got ({min}, {max})"
        )));
    }
    Ok(())
}

/// q units convert with the PONI wavelength, which must be positive.
pub fn check_unit_wavelength(unit: RadialUnit, wavelength: f64) -> PyResult<()> {
    if unit.requires_wavelength() && !(wavelength.is_finite() && wavelength > 0.0) {
        return Err(PyValueError::new_err(format!(
            "q units require a positive wavelength in the PONI calibration, got {wavelength}"
        )));
    }
    Ok(())
}

/// The polarization factor must be finite and within [-1, 1].
pub fn check_polarization_factor(factor: Option<f64>) -> PyResult<()> {
    if let Some(factor) = factor
        && !(factor.is_finite() && (-1.0..=1.0).contains(&factor))
    {
        return Err(PyValueError::new_err(format!(
            "polarization_factor must be finite and in [-1, 1], got {factor}"
        )));
    }
    Ok(())
}

/// [`extract_array_dims`] for float64 batch item `index`, naming it in errors.
pub fn extract_item_dims<T: numpy::Element>(
    array: &PyReadonlyArray2<T>,
    index: usize,
) -> PyResult<(usize, usize)> {
    let dtype_name = match std::any::type_name::<T>() {
        "f64" => "float64",
        "f32" => "float32",
        "u16" => "uint16",
        "u32" => "uint32",
        "i32" => "int32",
        other => other,
    };
    extract_array_dims(array, dtype_name)
        .map_err(|err| PyValueError::new_err(format!("images[{index}]: {}", err.value(array.py()))))
}

pub fn poni_from_dict(poni_dict: &Bound<'_, PyDict>) -> PyResult<Poni> {
    let mut poni = Poni::new();

    if let Some(val) = poni_dict.get_item("pixel1")? {
        poni.pixel1 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("pixel2")? {
        poni.pixel2 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("distance")? {
        poni.distance = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("poni1")? {
        poni.poni1 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("poni2")? {
        poni.poni2 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("rot1")? {
        poni.rot1 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("rot2")? {
        poni.rot2 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("rot3")? {
        poni.rot3 = val.extract()?;
    }
    if let Some(val) = poni_dict.get_item("wavelength")? {
        poni.wavelength = val.extract()?;
    }

    Ok(poni)
}

/// `#[pyo3(from_py_with)]` extractors for the batch arguments that must be
/// lists. They run during argument extraction, in parameter order, so a bad
/// value raises before the later arguments are converted, and PyO3 adds its
/// "while processing 'name'" note as for a typed parameter.
pub fn batch_images<'py>(obj: &Bound<'py, PyAny>) -> PyResult<BatchImageInput<'py>> {
    reject_single_path(
        obj,
        "images",
        "a list of file paths or a list of 2D float64 numpy arrays",
    )?;
    obj.extract()
}

/// See [`batch_images`]; for `Integrator.batch2d`, whose first parameter is
/// still named `tiff_paths` although it also takes arrays.
pub fn batch2d_images<'py>(obj: &Bound<'py, PyAny>) -> PyResult<BatchImageInput<'py>> {
    reject_single_path(
        obj,
        "tiff_paths",
        "a list of file paths or a list of 2D float64 numpy arrays",
    )?;
    obj.extract()
}

/// See [`batch_images`]; one image per detector (`MultiIntegrator`).
pub fn detector_images<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<ImageInput<'py>>> {
    reject_single_path(obj, "images", "a list with one image per detector")?;
    obj.extract()
}

/// See [`batch_images`]; frame sets of one image per detector
/// (`MultiIntegrator.batch1d`). Each frame set is checked for a single path too.
pub fn detector_image_sets<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Vec<Vec<ImageInput<'py>>>> {
    reject_single_path(
        obj,
        "images",
        "a list of frame sets, each a list with one image per detector",
    )?;
    let sets: Vec<Bound<'py, PyAny>> = obj.extract()?;
    sets.iter()
        .enumerate()
        .map(|(i, set)| {
            reject_single_path(
                set,
                &format!("images[{i}]"),
                "a list with one image per detector",
            )?;
            set.extract()
        })
        .collect()
}

/// Raise TypeError when `obj` is a single path (`str`, `bytes`, `bytearray`
/// or `os.PathLike`) where a list of images is expected. Python would iterate
/// a `str` character by character and treat each one as a file path. Any
/// object whose type defines `__fspath__` counts as a path, even a list
/// subclass. `name`
/// is the argument, `expected` what it must be, e.g. "a list of file paths".
pub fn reject_single_path(obj: &Bound<'_, PyAny>, name: &str, expected: &str) -> PyResult<()> {
    let single = obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
        // Looked up on the type, as os.fspath does: an instance __getattr__
        // (a proxy, or one that raises) does not make an object a path.
        || obj.get_type().hasattr("__fspath__")?;
    if !single {
        return Ok(());
    }
    let type_name = obj
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "path".to_owned());
    // Only str paths are accepted inside the list too.
    let hint = if obj.is_instance_of::<PyString>() {
        ""
    } else {
        " (file paths must be str, e.g. os.fsdecode(path))"
    };
    Err(PyTypeError::new_err(format!(
        "{name} must be {expected}, not a single {type_name}{hint}"
    )))
}

/// Classified input for batch operations.
///
/// Tries extraction in order: `Vec<String>` (paths), `Vec<Array>` (numpy),
/// then falls back to Python iterator.
pub enum ClassifiedInput<'py> {
    Paths(Vec<String>),
    Arrays(Vec<PyReadonlyArray2<'py, f64>>),
    Iterator(Bound<'py, PyAny>),
}

/// Classify a Python object as paths, arrays, or an iterator.
///
/// Preserves backward compatibility: lists of strings or arrays match first.
/// Other lists/tuples (e.g. mixing paths and arrays) are checked item by item
/// here, so an invalid item raises before any work starts instead of ending
/// the stream; generators/iterators fall through to the Iterator variant and
/// are checked as they are consumed.
pub fn classify_batch_input<'py>(obj: &Bound<'py, PyAny>) -> PyResult<ClassifiedInput<'py>> {
    reject_single_path(
        obj,
        "images",
        "a list or iterable of file paths or 2D float64 numpy arrays",
    )?;
    // Try Vec<String> first
    if let Ok(paths) = obj.extract::<Vec<String>>() {
        return Ok(ClassifiedInput::Paths(paths));
    }
    // Try Vec<PyReadonlyArray2<f64>>
    if let Ok(arrays) = obj.extract::<Vec<PyReadonlyArray2<'py, f64>>>() {
        return Ok(ClassifiedInput::Arrays(arrays));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        for (index, item) in obj.try_iter()?.enumerate() {
            check_batch_item(&item?, index)?;
        }
    }
    // Fall back to iterator protocol
    let iter = obj.call_method0("__iter__").map_err(|_| {
        PyValueError::new_err(
            "images must be a list of file paths, a list of numpy arrays, or an iterable/generator",
        )
    })?;
    Ok(ClassifiedInput::Iterator(iter))
}

/// Describe a rejected batch item, e.g. "numpy array with dtype int32 and shape (4, 4)".
fn describe_item(obj: &Bound<'_, PyAny>) -> String {
    let type_name = obj
        .get_type()
        .name()
        .map(|name| name.to_string())
        .unwrap_or_else(|_| "object".to_owned());
    match (obj.getattr("dtype"), obj.getattr("shape")) {
        (Ok(dtype), Ok(shape)) => format!("{type_name} with dtype {dtype} and shape {shape}"),
        _ => type_name,
    }
}

fn item_type_error(obj: &Bound<'_, PyAny>, index: usize) -> PyErr {
    PyTypeError::new_err(format!(
        "images[{}] must be a file path (str) or a 2D float64 numpy array, got {}",
        index,
        describe_item(obj)
    ))
}

fn check_array_item<T: numpy::Element>(
    array: &PyReadonlyArray2<'_, T>,
    index: usize,
) -> PyResult<()> {
    let view = array.as_array();
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(format!(
            "images[{}] must be C-contiguous (row-major)",
            index
        )));
    }
    if view.is_empty() {
        return Err(PyValueError::new_err(format!(
            "images[{}] must be non-empty, got shape {:?}",
            index,
            view.shape()
        )));
    }
    Ok(())
}

/// Check that a batch item is a path or a 2D C-contiguous numeric array
/// (`float64`, `float32`, `uint16`, `uint32`, or `int32`).
fn check_batch_item(obj: &Bound<'_, PyAny>, index: usize) -> PyResult<()> {
    if obj.extract::<String>().is_ok() {
        return Ok(());
    }
    macro_rules! try_check {
        ($($ty:ty),+) => {
            $(if let Ok(a) = obj.extract::<PyReadonlyArray2<'_, $ty>>() {
                return check_array_item(&a, index);
            })+
        };
    }
    try_check!(f64, f32, u16, u32, i32);
    Err(item_type_error(obj, index))
}

fn extract_frame_from_array<T: crate::frame::Pixel + numpy::Element>(
    array: &PyReadonlyArray2<'_, T>,
    index: usize,
) -> PyResult<FrameOrPath> {
    let (dim1, dim2) = extract_item_dims(array, index)?;
    let slice = array.as_slice().map_err(|err| {
        PyValueError::new_err(format!("images[{}] must be contiguous: {}", index, err))
    })?;
    Ok(FrameOrPath::Frame(Frame {
        name: format!("iter[{}]", index),
        data: slice.iter().map(|&x| x.to_f64()).collect(),
        dim1,
        dim2,
    }))
}

/// Extract a Frame from a Python object (str path or 2D C-contiguous
/// `float64`/`float32`/`uint16`/`uint32`/`int32` numpy array).
pub fn extract_frame_from_pyany(obj: &Bound<'_, PyAny>, index: usize) -> PyResult<FrameOrPath> {
    // Try string first (file path)
    if let Ok(path) = obj.extract::<String>() {
        return Ok(FrameOrPath::Path(path));
    }
    // Try supported numeric numpy arrays (`f64` avoids per-element conversion via `to_vec`)
    if let Ok(array) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let (dim1, dim2) = extract_item_dims(&array, index)?;
        let slice = array.as_slice().map_err(|err| {
            PyValueError::new_err(format!("images[{}] must be contiguous: {}", index, err))
        })?;
        return Ok(FrameOrPath::Frame(Frame {
            name: format!("iter[{}]", index),
            data: slice.to_vec(),
            dim1,
            dim2,
        }));
    }
    macro_rules! try_extract {
        ($($ty:ty),+) => {
            $(if let Ok(array) = obj.extract::<PyReadonlyArray2<'_, $ty>>() {
                return extract_frame_from_array(&array, index);
            })+
        };
    }
    try_extract!(f32, u16, u32, i32);
    Err(item_type_error(obj, index))
}

/// Allocates zero-initialized `(n_frames, n_az, n_rad)` float64 NumPy output
/// array(s), invokes `fill` with contiguous mutable slices, and returns either
/// `intensity` or `(intensity, errors)` as a Python object.
pub(super) fn alloc_2d_stack_output(
    py: Python<'_>,
    n_frames: usize,
    n_az: usize,
    n_rad: usize,
    errors: bool,
    fill: impl FnOnce(&mut [f64], Option<&mut [f64]>) -> PyResult<()>,
) -> PyResult<Py<PyAny>> {
    let total_bytes = n_frames
        .checked_mul(n_az)
        .and_then(|n| n.checked_mul(n_rad))
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .ok_or_else(|| PyValueError::new_err("2D stack output size overflows usize"))?;
    if n_frames > isize::MAX as usize
        || n_az > isize::MAX as usize
        || n_rad > isize::MAX as usize
        || total_bytes > isize::MAX as usize
    {
        return Err(PyValueError::new_err(
            "2D stack output size exceeds maximum allocatable array size",
        ));
    }
    let intensity = PyArray3::<f64>::zeros(py, [n_frames, n_az, n_rad], false);
    if errors {
        let err_arr = PyArray3::<f64>::zeros(py, [n_frames, n_az, n_rad], false);
        {
            let mut i_rw = intensity.readwrite();
            let mut e_rw = err_arr.readwrite();
            let i_slice = i_rw.as_slice_mut().map_err(|e| {
                PyRuntimeError::new_err(format!("intensity output not contiguous: {e}"))
            })?;
            let e_slice = e_rw.as_slice_mut().map_err(|e| {
                PyRuntimeError::new_err(format!("errors output not contiguous: {e}"))
            })?;
            fill(i_slice, Some(e_slice))?;
        }
        Ok((intensity.unbind(), err_arr.unbind())
            .into_pyobject(py)?
            .into_any()
            .unbind())
    } else {
        {
            let mut i_rw = intensity.readwrite();
            let i_slice = i_rw.as_slice_mut().map_err(|e| {
                PyRuntimeError::new_err(format!("intensity output not contiguous: {e}"))
            })?;
            fill(i_slice, None)?;
        }
        Ok(intensity.unbind().into_any())
    }
}

/// Result of extracting a frame from a Python object.
pub enum FrameOrPath {
    Path(String),
    Frame(Frame),
}

/// Get the current number of threads used by Rayon for parallel processing.
///
/// # Returns
///
/// Number of threads currently configured for parallel operations
///
/// # Example
///
/// ```python
/// import dioptrin
/// threads = dioptrin.rayon_num_threads()
/// print(f"Using {threads} threads")
/// ```
#[pyfunction]
pub fn rayon_num_threads() -> usize {
    rayon::current_num_threads()
}

/// Set the number of threads for Rayon parallel processing.
///
/// This affects all parallel operations in the library, including geometry
/// calculations and integration.
///
/// # Arguments
///
/// * `threads` - Number of threads to use (must be > 0)
///
/// # Raises
///
/// ValueError if thread count is invalid or cannot be set
///
/// # Example
///
/// ```python
/// import dioptrin
/// dioptrin.set_rayon_threads(8)  # Use 8 threads
/// ```
#[pyfunction]
#[pyo3(text_signature = "(threads)")]
pub fn set_rayon_threads(threads: usize) -> PyResult<()> {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .map_err(|err| PyValueError::new_err(format!("Failed to set Rayon threads: {}", err)))
}

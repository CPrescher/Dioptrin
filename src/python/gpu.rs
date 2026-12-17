//! Shared Python helpers for the CUDA and Metal plan bindings.
use numpy::{PyArray3, PyArrayMethods};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use crate::integration::Bslz4Dtype;

/// Backend-specific Python exception contract for BSLZ4 chunk parsing.
pub(super) enum Bslz4ErrorPolicy {
    Cuda(fn(&Bound<'_, PyAny>) -> String),
    Metal,
}

/// Parses a Bitshuffle+LZ4 pixel dtype string according to the backend's
/// Python exception contract (CUDA: `TypeError`, Metal: `ValueError`).
pub(super) fn parse_bslz4_dtype(dtype: &str, policy: Bslz4ErrorPolicy) -> PyResult<Bslz4Dtype> {
    match dtype {
        "uint16" | "u16" => Ok(Bslz4Dtype::U16),
        "uint32" | "u32" => Ok(Bslz4Dtype::U32),
        "int32" | "i32" => Ok(Bslz4Dtype::I32),
        _ => match policy {
            Bslz4ErrorPolicy::Cuda(_) => Err(PyTypeError::new_err(format!(
                "dtype must be 'uint16', 'uint32' or 'int32', got {dtype:?}"
            ))),
            Bslz4ErrorPolicy::Metal => Err(PyValueError::new_err(format!(
                "unsupported bslz4 dtype {dtype:?}; expected \"uint16\", \"uint32\" or \"int32\""
            ))),
        },
    }
}

/// A sound, immutable byte view of one BSLZ4 chunk safe to read across
/// `py.detach`: immutable Python `bytes` are borrowed zero-copy; any other
/// buffer exporter (which may have writable aliases) is snapshotted while
/// attached to Python.
pub(super) enum Bslz4Chunk<'py> {
    BorrowedBytes(Bound<'py, PyBytes>),
    Owned(Vec<u8>),
}

impl Bslz4Chunk<'_> {
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::BorrowedBytes(b) => b.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Extracts C-contiguous BSLZ4 byte chunks from a Python sequence/iterable.
pub(super) fn collect_bslz4_chunks<'py>(
    py: Python<'py>,
    chunks: &Bound<'py, PyAny>,
    policy: Bslz4ErrorPolicy,
) -> PyResult<Vec<Bslz4Chunk<'py>>> {
    if let Bslz4ErrorPolicy::Cuda(received_type) = policy
        && !(chunks.is_instance_of::<PyList>() || chunks.is_instance_of::<PyTuple>())
    {
        return Err(PyTypeError::new_err(format!(
            "chunks must be a list or tuple of byte buffers, got {}",
            received_type(chunks)
        )));
    }
    let mut out = Vec::new();
    for item in chunks.try_iter()? {
        let item = item?;
        if let Ok(bytes) = item.cast::<PyBytes>() {
            out.push(Bslz4Chunk::BorrowedBytes(bytes.clone()));
            continue;
        }
        let buf = match policy {
            Bslz4ErrorPolicy::Cuda(_) => PyBuffer::<u8>::get(&item).map_err(|e| {
                PyTypeError::new_err(format!("chunk must support the byte buffer protocol: {e}"))
            })?,
            Bslz4ErrorPolicy::Metal => PyBuffer::<u8>::get(&item)?,
        };
        if !buf.is_c_contiguous() {
            let msg = match policy {
                Bslz4ErrorPolicy::Cuda(_) => "chunk buffer must be C contiguous",
                Bslz4ErrorPolicy::Metal => "bslz4 chunk must be contiguous bytes",
            };
            return Err(PyValueError::new_err(msg));
        }
        let mut owned = vec![0u8; buf.len_bytes()];
        buf.copy_to_slice(py, &mut owned)?;
        out.push(Bslz4Chunk::Owned(owned));
    }
    Ok(out)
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

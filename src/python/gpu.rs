//! Shared Python helpers for the CUDA and Metal plan bindings.
use numpy::{PyArrayDescr, PyArrayDescrMethods};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyTuple};

use super::results::PyIntegrationResult;
pub(super) use super::utils::alloc_2d_stack_output;
use crate::integration::Bslz4Dtype;

/// Pixel element type accepted by GPU fixed-mask plans (`u16`, `u32`, `i32`, `f32`, `f64`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GpuPixelDtype {
    U16,
    U32,
    I32,
    F32,
    F64,
}

impl GpuPixelDtype {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::U16 => "uint16",
            Self::U32 => "uint32",
            Self::I32 => "int32",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    pub(super) fn itemsize(self) -> usize {
        match self {
            Self::U16 => size_of::<u16>(),
            Self::U32 => size_of::<u32>(),
            Self::I32 => size_of::<i32>(),
            Self::F32 => size_of::<f32>(),
            Self::F64 => size_of::<f64>(),
        }
    }

    pub(super) fn from_descr(py: Python<'_>, descr: &Bound<'_, PyArrayDescr>) -> Option<Self> {
        if descr.is_equiv_to(&numpy::dtype::<f64>(py)) {
            Some(Self::F64)
        } else if descr.is_equiv_to(&numpy::dtype::<f32>(py)) {
            Some(Self::F32)
        } else if descr.is_equiv_to(&numpy::dtype::<u16>(py)) {
            Some(Self::U16)
        } else if descr.is_equiv_to(&numpy::dtype::<u32>(py)) {
            Some(Self::U32)
        } else if descr.is_equiv_to(&numpy::dtype::<i32>(py)) {
            Some(Self::I32)
        } else {
            None
        }
    }

    pub(super) fn from_str_name(dtype: &str) -> Option<Self> {
        match dtype {
            "float32" | "f32" => Some(Self::F32),
            "uint16" | "u16" => Some(Self::U16),
            "uint32" | "u32" => Some(Self::U32),
            "int32" | "i32" => Some(Self::I32),
            "float64" | "f64" => Some(Self::F64),
            _ => None,
        }
    }
}

/// Computes `(bytes, len_isize)` for a 3D GPU staging batch `(n_frames, dim1, dim2)`
/// with checked `usize` and `isize` overflow guards for CPython's buffer protocol.
pub(super) fn checked_batch_bytes(
    n_frames: usize,
    shape: (usize, usize),
    itemsize: usize,
    label: &str,
) -> PyResult<(usize, isize)> {
    let elems = n_frames
        .checked_mul(shape.0)
        .and_then(|n| n.checked_mul(shape.1))
        .ok_or_else(|| PyValueError::new_err(format!("{label} shape overflows usize")))?;
    let bytes = elems
        .checked_mul(itemsize)
        .ok_or_else(|| PyValueError::new_err(format!("{label} byte size overflows usize")))?;
    let len = isize::try_from(bytes)
        .map_err(|_| PyValueError::new_err(format!("{label} byte size overflows isize")))?;
    Ok((bytes, len))
}

/// Backend-specific Python exception contract for BSLZ4 chunk parsing.
#[derive(Clone, Copy)]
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

/// Shared BSLZ4 batch entry point for 1D and 2D CUDA and Metal Python plans.
pub(super) fn run_bslz4_batch<T, E>(
    py: Python<'_>,
    chunks: &Bound<'_, PyAny>,
    dtype: &str,
    policy: Bslz4ErrorPolicy,
    run: impl FnOnce(&[&[u8]], Bslz4Dtype) -> Result<Vec<T>, E> + Send,
    map_err: fn(E) -> PyErr,
) -> PyResult<Vec<PyIntegrationResult>>
where
    T: Into<PyIntegrationResult> + Send,
    E: Send,
{
    let bslz4_dtype = parse_bslz4_dtype(dtype, policy)?;
    let buffers = collect_bslz4_chunks(py, chunks, policy)?;
    if buffers.is_empty() {
        return Ok(Vec::new());
    }
    let slices: Vec<&[u8]> = buffers.iter().map(Bslz4Chunk::as_slice).collect();
    let results = py.detach(|| run(&slices, bslz4_dtype)).map_err(map_err)?;
    Ok(results.into_iter().map(Into::into).collect())
}

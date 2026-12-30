//! Internal slice, batch, streaming, and option helpers for [`PyIntegrator`].

use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::any::Any;
use std::mem::MaybeUninit;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};

use crate::batch::{IntegrationTask, map_in_pools, process_queue_with_pool};
use crate::geometry::Geometry;
use crate::integration::{IntegrationGrid2d, Integrator, MaskMode, SparseLayout};
use crate::poni::Poni;

use super::super::results::{BatchEntry, BatchReceiver, PyBatchIterator, PyIntegrationResult};
use super::super::streaming::QueueStream;
use super::super::utils::{
    ClassifiedInput, alloc_2d_stack_output, check_mask_shape, classify_batch_input,
    extract_array_dims, extract_item_dims, mask_shape, parse_method, parse_unit,
    validate_integrator_options,
};
use super::PyIntegrator;

/// Raise ValueError for an invalid `azimuthal_range=(min, max)` before a batch
/// starts, instead of one error per frame.
pub(super) fn validate_azimuthal_range(
    azimuthal_range: Option<(f64, f64)>,
    n_azimuthal: usize,
) -> PyResult<()> {
    if let Some(range) = azimuthal_range {
        IntegrationGrid2d::new(1, n_azimuthal, (0.0, 1.0), range).map_err(PyValueError::new_err)?;
    }
    Ok(())
}

/// Resolve the azimuthal rows of a 2D call: either `n_azimuthal` (with
/// `azimuthal_range` as outer edges, as before) or `azimuthal_bracket` (rows of
/// centre ± bracket, first centre at the start of `azimuthal_range`, default
/// 0 to 2*pi). Returns the bin count and the range to integrate on.
pub(in crate::python) fn resolve_azimuthal_bins(
    n_azimuthal: Option<usize>,
    azimuthal_range: Option<(f64, f64)>,
    azimuthal_bracket: Option<f64>,
) -> PyResult<(usize, Option<(f64, f64)>)> {
    match (n_azimuthal, azimuthal_bracket) {
        (Some(n), None) => Ok((n, azimuthal_range)),
        (None, Some(bracket)) => {
            let centres = azimuthal_range.unwrap_or((0.0, std::f64::consts::TAU));
            let (n, edges) = crate::integration::azimuthal_bracket_bins(centres, bracket)
                .map_err(PyValueError::new_err)?;
            Ok((n, Some(edges)))
        }
        (Some(_), Some(_)) => Err(PyValueError::new_err(
            "give either n_azimuthal or azimuthal_bracket, not both",
        )),
        (None, None) => Err(PyValueError::new_err(
            "give either n_azimuthal or azimuthal_bracket",
        )),
    }
}

/// Integrate one image to 1D as `Integrator.integrate1d` does, without
/// touching Python: callers run it detached from the interpreter.
///
/// `batch1d`'s array branch deliberately keeps its own closure instead of
/// calling this. Merging the two, or adding any new call site into the 1D
/// `integrate1d*_from_slice` entry points, changed fat-LTO inlining when tried
/// and slowed the 1D pixel_split/pyfai_full kernels by up to ~20% on every 1D
/// path, default ones included. Re-benchmark any such refactor against
/// v0.14.0 on the release wheel build.
pub(super) fn integrate1d_slice(
    integrator: &Integrator,
    data: &[f64],
    dim1: usize,
    dim2: usize,
    n_points: usize,
    errors: bool,
    azimuthal_std: bool,
) -> PyIntegrationResult {
    if azimuthal_std {
        PyIntegrationResult::from_azimuthal(
            integrator
                .integrate1d_with_azimuthal_std_from_slice(data, dim1, dim2, n_points, errors),
        )
    } else if errors {
        let (radial, intensity, errs) =
            integrator.integrate1d_with_errors_from_slice(data, dim1, dim2, n_points);
        PyIntegrationResult::from_1d_with_errors(radial, intensity, errs)
    } else {
        let (radial, intensity) = integrator.integrate1d_from_slice(data, dim1, dim2, n_points);
        PyIntegrationResult::from_1d(radial, intensity)
    }
}

/// Binning of one Python 2D call, after its arguments were resolved.
#[derive(Clone, Copy)]
pub(super) struct Bins2d {
    pub(super) n_radial: usize,
    pub(super) n_azimuthal: usize,
    pub(super) errors: bool,
    pub(super) azimuthal_range: Option<(f64, f64)>,
}

/// Integrate one image to 2D as `Integrator.integrate2d` does, without
/// touching Python: callers run it detached from the interpreter. `radial`
/// is the radial axis to report for an explicit radial range. Invalid input
/// on an azimuthal range is returned as `Err`.
pub(super) fn integrate2d_slice(
    integrator: &Integrator,
    data: &[f64],
    dim1: usize,
    dim2: usize,
    bins: Bins2d,
    radial: Option<Vec<f64>>,
) -> Result<PyIntegrationResult, String> {
    let Bins2d {
        n_radial,
        n_azimuthal,
        errors,
        azimuthal_range,
    } = bins;
    Ok(match (errors, azimuthal_range) {
        (false, None) => PyIntegrationResult::from_2d(
            integrator.integrate2d_from_slice(data, dim1, dim2, n_radial, n_azimuthal),
            n_radial,
            n_azimuthal,
        )
        .with_radial(radial),
        (true, None) => {
            let (intensity, errs) = integrator.integrate2d_with_errors_from_slice(
                data,
                dim1,
                dim2,
                n_radial,
                n_azimuthal,
            );
            PyIntegrationResult::from_2d_with_errors(intensity, errs, n_radial, n_azimuthal)
                .with_radial(radial)
        }
        (errors, Some(range)) => PyIntegrationResult::from_azimuthal_range_2d(
            integrator.integrate2d_on_azimuthal_range_from_slice(
                data,
                dim1,
                dim2,
                n_radial,
                n_azimuthal,
                range,
                errors,
            )?,
            n_radial,
            n_azimuthal,
        ),
    })
}

pub(super) fn parse_mask_mode(value: &str) -> PyResult<MaskMode> {
    match value {
        "fixed" => Ok(MaskMode::Fixed),
        "dynamic" => Ok(MaskMode::Dynamic),
        _ => Err(PyValueError::new_err(
            "mask_mode must be 'fixed' or 'dynamic'",
        )),
    }
}

pub(super) fn parse_sparse_layout(value: &str) -> PyResult<SparseLayout> {
    match value {
        "csc" => Ok(SparseLayout::Csc),
        "csr" => Ok(SparseLayout::Csr),
        _ => Err(PyValueError::new_err(
            "sparse_layout must be 'csc' or 'csr'",
        )),
    }
}

/// Splits a `4 * stride` mutable slice into four equal `stride`-element sub-slices.
fn split4_mut(chunk: &mut [f64], stride: usize) -> [&mut [f64]; 4] {
    debug_assert_eq!(chunk.len(), 4 * stride);
    let (s0, rest) = chunk.split_at_mut(stride);
    let (s1, rest) = rest.split_at_mut(stride);
    let (s2, s3) = rest.split_at_mut(stride);
    [s0, s1, s2, s3]
}

/// One write-only output slice per frame of `stride` elements.
fn uninit_frames(out: &mut [f64], stride: usize) -> Vec<&mut [MaybeUninit<f64>]> {
    out.chunks_exact_mut(stride)
        .map(|frame| {
            // SAFETY: same layout, and the integration kernels only ever store
            // initialised values through these slices.
            unsafe { &mut *(frame as *mut [f64] as *mut [MaybeUninit<f64>]) }
        })
        .collect()
}

/// Returns `Some((dim1, dim2))` when `frames` is non-empty and all share the same shape.
pub(super) fn uniform_shape<P>(frames: &[(&[P], usize, usize)]) -> Option<(usize, usize)> {
    let &(_, dim1, dim2) = frames.first()?;
    frames
        .iter()
        .all(|&(_, h, w)| (h, w) == (dim1, dim2))
        .then_some((dim1, dim2))
}

/// Unwraps `map_in_pools` outcomes, resuming the first worker panic in input order.
pub(super) fn unwrap_pool_outcomes<T>(outcomes: Vec<Result<T, Box<dyn Any + Send>>>) -> Vec<T> {
    outcomes
        .into_iter()
        .map(|outcome| outcome.unwrap_or_else(|payload| std::panic::resume_unwind(payload)))
        .collect()
}

/// Extracts a non-`f64` 2D C-contiguous NumPy array as an owned `Vec<f64>` and its shape.
pub(super) fn extract_f64_vec<P: crate::frame::Pixel + numpy::Element>(
    array: &PyReadonlyArray2<'_, P>,
    type_name: &str,
) -> PyResult<(Vec<f64>, usize, usize)> {
    let (dim1, dim2) = extract_array_dims(array, type_name)?;
    let data = array.as_slice()?.iter().map(|&v| v.to_f64()).collect();
    Ok((data, dim1, dim2))
}

/// Streaming input target resolved before launching a 1D or 2D streaming task.
pub(super) enum StreamTarget {
    Files(Vec<String>),
    Queue { queue: QueueStream, total: usize },
}

impl PyIntegrator {
    pub fn inner(&self) -> &Arc<Integrator> {
        &self.integrator
    }

    /// Shared constructor body: validates options core would accept unchecked.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        poni: Poni,
        method: Option<&str>,
        polarization_factor: Option<f64>,
        n_ss: Option<usize>,
        unit: Option<&str>,
        radial_range: Option<(f64, f64)>,
        fast_math: bool,
        mask_mode: &str,
        sparse_layout: &str,
    ) -> PyResult<Self> {
        let unit = parse_unit(unit)?;
        validate_integrator_options(&poni, unit, polarization_factor, radial_range)?;
        let method = parse_method(method, n_ss)?;
        let geometry = Geometry::new(0, 0, poni);
        let mut integrator = Integrator::new(geometry)
            .with_method(method)
            .with_radial_unit(unit)
            .with_fast_math(fast_math)
            .with_mask_mode(parse_mask_mode(mask_mode)?)
            .with_sparse_layout(parse_sparse_layout(sparse_layout)?);
        if let Some(polarization_factor) = polarization_factor {
            integrator = integrator.with_polarization_factor(polarization_factor);
        }
        if let Some((min, max)) = radial_range {
            integrator = integrator.with_radial_range(min, max);
        }

        Ok(Self {
            integrator: Arc::new(integrator),
            file_workers: Mutex::new(None),
            iterator_workers: Mutex::new(None),
        })
    }

    /// Radial bin centres of a 2D call with an explicit radial range (None
    /// without one, where 2D results keep `radial = None`). Raises ValueError
    /// when the range cannot serve as 2D radial edges (e.g. a negative
    /// minimum), before any work starts.
    pub(super) fn radial_axis_2d(&self, n_radial: usize) -> PyResult<Option<Vec<f64>>> {
        if self.integrator.radial_range().is_none() {
            return Ok(None);
        }
        self.integrator
            .radial_centers_2d(0, 0, n_radial)
            .map(Some)
            .map_err(PyValueError::new_err)
    }

    /// Raise ValueError when an image does not match the stored mask.
    pub(in crate::python) fn check_mask(&self, image: (usize, usize), label: &str) -> PyResult<()> {
        check_mask_shape(mask_shape(&self.integrator), image, label)
    }

    pub(super) fn integrator_mut(&mut self) -> PyResult<&mut Integrator> {
        Arc::get_mut(&mut self.integrator)
            .ok_or_else(|| PyValueError::new_err("Integrator is in use by a batch operation"))
    }

    pub(super) fn extract_batch_frames<'a, P: numpy::Element>(
        &self,
        arrays: &'a [PyReadonlyArray2<'_, P>],
    ) -> PyResult<Vec<(&'a [P], usize, usize)>> {
        arrays
            .iter()
            .enumerate()
            .map(|(i, array)| {
                let (dim1, dim2) = extract_item_dims(array, i)?;
                let slice = array.as_slice().map_err(|err| {
                    PyValueError::new_err(format!("Array {} must be contiguous: {}", i, err))
                })?;
                self.check_mask((dim1, dim2), &format!("images[{i}]"))?;
                Ok((slice, dim1, dim2))
            })
            .collect()
    }

    pub(super) fn run_file_batch<T, F>(
        &self,
        py: Python<'_>,
        paths: &[String],
        task: T,
        num_workers: usize,
        num_threads: usize,
        mut map_ok: F,
    ) -> Vec<BatchEntry>
    where
        T: IntegrationTask + Clone + 'static,
        T::Output: 'static,
        F: FnMut(T::Output) -> PyIntegrationResult,
    {
        self.process_files(
            py,
            paths,
            Arc::clone(&self.integrator),
            task,
            num_workers,
            num_threads,
        )
        .into_iter()
        .map(|(filename, result)| BatchEntry::from_result(filename, result.map(&mut map_ok)))
        .collect()
    }

    pub(super) fn open_stream_target(
        &self,
        images: &Bound<'_, PyAny>,
        num_workers: usize,
        num_threads: usize,
    ) -> PyResult<StreamTarget> {
        match classify_batch_input(images)? {
            ClassifiedInput::Paths(paths) => Ok(StreamTarget::Files(paths)),
            classified => {
                let (input, total) = self.stream_input(classified)?;
                let queue = self.open_queue_stream(input, num_workers, num_threads)?;
                Ok(StreamTarget::Queue { queue, total })
            }
        }
    }

    /// Starts a streaming batch on `target`, wrapping the result channel in a
    /// [`PyBatchIterator`]. `num_workers` and `num_threads` configure the file
    /// worker pool for [`StreamTarget::Files`] (queue targets already bound
    /// their pool in [`Self::open_stream_target`]).
    pub(super) fn launch_stream<T, W>(
        &self,
        target: StreamTarget,
        task: T,
        num_workers: usize,
        num_threads: usize,
        wrap: W,
    ) -> PyResult<PyBatchIterator>
    where
        T: IntegrationTask + Clone + 'static,
        T::Output: 'static,
        W: FnOnce(Mutex<Receiver<(usize, String, Result<T::Output, String>)>>) -> BatchReceiver,
    {
        let integrator = Arc::clone(&self.integrator);
        match target {
            StreamTarget::Files(tiff_paths) => {
                let total = tiff_paths.len();
                let batch = self.process_files_streaming(
                    &tiff_paths,
                    integrator,
                    task,
                    num_workers,
                    num_threads,
                )?;
                Ok(PyBatchIterator::new(
                    wrap(Mutex::new(batch.into_receiver())),
                    total,
                ))
            }
            StreamTarget::Queue { queue, total } => {
                let QueueStream {
                    work_rx,
                    pool,
                    stream_error,
                    control,
                } = queue;
                let batch =
                    process_queue_with_pool(work_rx, integrator, task, pool, Arc::clone(&control));
                Ok(PyBatchIterator::with_control(
                    wrap(Mutex::new(batch.into_receiver())),
                    total,
                    stream_error,
                    control,
                ))
            }
        }
    }

    /// Single-frame native-pixel (`f32`/`u16`/`u32`/`i32`) 1D integration.
    pub(super) fn integrate1d_array_pixels<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        array: &PyReadonlyArray2<'_, P>,
        type_name: &str,
        n_points: usize,
        errors: bool,
        azimuthal_std: bool,
    ) -> PyResult<PyIntegrationResult> {
        let (dim1, dim2) = extract_array_dims(array, type_name)?;
        let slice = array
            .as_slice()
            .map_err(|err| PyValueError::new_err(format!("Array must be contiguous: {}", err)))?;
        self.check_mask((dim1, dim2), "image")?;
        let integrator = &*self.integrator;
        Ok(py.detach(|| {
            if azimuthal_std {
                let converted: Vec<f64> = slice.iter().map(|&x| x.to_f64()).collect();
                PyIntegrationResult::from_azimuthal(
                    integrator.integrate1d_with_azimuthal_std_from_slice(
                        &converted, dim1, dim2, n_points, errors,
                    ),
                )
            } else {
                let (radial, intensity, errs) =
                    integrator.integrate1d_pixels_from_slice(slice, dim1, dim2, n_points, errors);
                PyIntegrationResult::from_1d_opt_errors(radial, intensity, errs)
            }
        }))
    }

    /// Single-frame native-pixel (`f32`/`u16`/`u32`/`i32`) 2D integration.
    pub(super) fn integrate2d_array_pixels<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        array: &PyReadonlyArray2<'_, P>,
        type_name: &str,
        bins: Bins2d,
        radial: Option<Vec<f64>>,
    ) -> PyResult<PyIntegrationResult> {
        let (dim1, dim2) = extract_array_dims(array, type_name)?;
        let slice = array
            .as_slice()
            .map_err(|err| PyValueError::new_err(format!("Array must be contiguous: {}", err)))?;
        self.check_mask((dim1, dim2), "image")?;
        let integrator = &*self.integrator;
        py.detach(|| -> Result<PyIntegrationResult, String> {
            let (intensity, errs, axes) = integrator.integrate2d_pixels_from_slice(
                slice,
                dim1,
                dim2,
                bins.n_radial,
                bins.n_azimuthal,
                bins.azimuthal_range,
                bins.errors,
            )?;
            Ok(PyIntegrationResult::from_2d_pixels_output(
                intensity,
                errs,
                axes,
                bins.n_radial,
                bins.n_azimuthal,
                radial.as_deref(),
            ))
        })
        .map_err(PyValueError::new_err)
    }

    /// Zero-intermediate-copy 2D batch integration directly into a contiguous
    /// `(n_frames, n_azimuthal, n_radial)` NumPy array (and optional errors array).
    fn batch2d_stack_slices<P: crate::frame::Pixel>(
        &self,
        py: Python<'_>,
        frames: &[&[P]],
        dim1: usize,
        dim2: usize,
        bins: Bins2d,
    ) -> PyResult<Py<PyAny>> {
        let n_frames = frames.len();
        let total_bins = bins
            .n_radial
            .checked_mul(bins.n_azimuthal)
            .ok_or_else(|| PyValueError::new_err("n_radial * n_azimuthal overflows usize"))?;

        use rayon::prelude::*;
        let integrator = &*self.integrator;

        let fill_single = |slice_frames: &[&[P]],
                           i_dst: &mut [f64],
                           e_dst: Option<&mut [f64]>|
         -> Result<(), String> {
            let run_one =
                |data: &[P], dst_i: &mut [f64], dst_e: Option<&mut [f64]>| -> Result<(), String> {
                    let (y, e, _) = integrator.integrate2d_pixels_from_slice(
                        data,
                        dim1,
                        dim2,
                        bins.n_radial,
                        bins.n_azimuthal,
                        bins.azimuthal_range,
                        dst_e.is_some(),
                    )?;
                    dst_i.copy_from_slice(&y);
                    if let Some(dst_e) = dst_e {
                        dst_e.copy_from_slice(e.as_ref().expect("errors requested"));
                    }
                    Ok(())
                };
            if let Some(e_dst) = e_dst {
                slice_frames
                    .par_iter()
                    .zip(i_dst.par_chunks_exact_mut(total_bins))
                    .zip(e_dst.par_chunks_exact_mut(total_bins))
                    .try_for_each(|((&data, dst_i), dst_e)| run_one(data, dst_i, Some(dst_e)))
            } else {
                slice_frames
                    .par_iter()
                    .zip(i_dst.par_chunks_exact_mut(total_bins))
                    .try_for_each(|(&data, dst_i)| run_one(data, dst_i, None))
            }
        };

        let run_fill = |i_slice: &mut [f64], e_slice: Option<&mut [f64]>| -> Result<(), String> {
            integrator.prepare2d(
                dim1,
                dim2,
                bins.n_radial,
                bins.n_azimuthal,
                bins.azimuthal_range,
            );
            let parallel_within = (frames.len() / 4) < rayon::current_num_threads().max(1);
            let use_tiled = frames.len() >= 4
                && integrator.can_integrate2d_batch4(
                    dim1,
                    dim2,
                    bins.n_radial,
                    bins.n_azimuthal,
                    bins.azimuthal_range,
                    bins.errors,
                );
            let n_tiled = if use_tiled { (frames.len() / 4) * 4 } else { 0 };
            if n_tiled == 0 {
                return fill_single(frames, i_slice, e_slice);
            }
            let run_tile4 = |f_chunk: &[&[P]],
                             i_chunk: &mut [f64],
                             e_chunk: Option<&mut [f64]>|
             -> Result<(), String> {
                let ok = integrator.try_integrate2d_batch4_into(
                    [f_chunk[0], f_chunk[1], f_chunk[2], f_chunk[3]],
                    dim1,
                    dim2,
                    bins.n_radial,
                    bins.n_azimuthal,
                    bins.azimuthal_range,
                    split4_mut(i_chunk, total_bins),
                    e_chunk.map(|c| split4_mut(c, total_bins)),
                    parallel_within,
                );
                if !ok {
                    return Err("2D batch4 tiled kernel unexpectedly declined chunk".into());
                }
                Ok(())
            };
            let (i_tiled, i_tail) = i_slice.split_at_mut(n_tiled * total_bins);
            let mut e_slice = e_slice;
            if integrator.try_integrate2d_gathered(
                &frames[..n_tiled],
                dim1,
                dim2,
                bins.n_radial,
                bins.n_azimuthal,
                bins.azimuthal_range,
                uninit_frames(i_tiled, total_bins),
                e_slice
                    .as_deref_mut()
                    .map(|e| uninit_frames(&mut e[..n_tiled * total_bins], total_bins)),
            ) {
                if n_tiled < frames.len() {
                    let e_tail = e_slice.map(|e| &mut e[n_tiled * total_bins..]);
                    fill_single(&frames[n_tiled..], i_tail, e_tail)?;
                }
                return Ok(());
            }
            if let Some(e_all) = e_slice {
                let (e_tiled, e_tail) = e_all.split_at_mut(n_tiled * total_bins);
                frames[..n_tiled]
                    .par_chunks_exact(4)
                    .zip(i_tiled.par_chunks_exact_mut(4 * total_bins))
                    .zip(e_tiled.par_chunks_exact_mut(4 * total_bins))
                    .try_for_each(|((f_chunk, i_chunk), e_chunk)| {
                        run_tile4(f_chunk, i_chunk, Some(e_chunk))
                    })?;
                if n_tiled < frames.len() {
                    fill_single(&frames[n_tiled..], i_tail, Some(e_tail))?;
                }
            } else {
                frames[..n_tiled]
                    .par_chunks_exact(4)
                    .zip(i_tiled.par_chunks_exact_mut(4 * total_bins))
                    .try_for_each(|(f_chunk, i_chunk)| run_tile4(f_chunk, i_chunk, None))?;
                if n_tiled < frames.len() {
                    fill_single(&frames[n_tiled..], i_tail, None)?;
                }
            }
            Ok(())
        };

        alloc_2d_stack_output(
            py,
            n_frames,
            bins.n_azimuthal,
            bins.n_radial,
            bins.errors,
            |i_slice, e_slice| {
                if n_frames == 0 {
                    return Ok(());
                }
                py.detach(|| run_fill(i_slice, e_slice))
                    .map_err(PyValueError::new_err)
            },
        )
    }

    pub(super) fn batch2d_stack_3d<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        stack: &PyReadonlyArray3<'_, P>,
        bins: Bins2d,
    ) -> PyResult<Py<PyAny>> {
        let view = stack.as_array();
        if !view.is_standard_layout() {
            return Err(PyValueError::new_err(
                "3D image stack must be C-contiguous (row-major)",
            ));
        }
        let shape = view.shape();
        let (n_frames, dim1, dim2) = (shape[0], shape[1], shape[2]);
        if dim1 == 0 || dim2 == 0 {
            return Err(PyValueError::new_err(format!(
                "Image frames must be non-empty, got shape ({dim1}, {dim2})"
            )));
        }
        self.check_mask((dim1, dim2), "images")?;
        let raw = stack
            .as_slice()
            .map_err(|err| PyValueError::new_err(format!("Stack must be contiguous: {err}")))?;
        let frame_len = dim1 * dim2;
        let frames: Vec<&[P]> = (0..n_frames)
            .map(|i| &raw[i * frame_len..(i + 1) * frame_len])
            .collect();
        self.batch2d_stack_slices(py, &frames, dim1, dim2, bins)
    }

    pub(super) fn batch2d_stack_list<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        arrays: &[PyReadonlyArray2<'_, P>],
        bins: Bins2d,
    ) -> PyResult<Py<PyAny>> {
        if arrays.is_empty() {
            return self.batch2d_stack_slices::<P>(py, &[], 0, 0, bins);
        }
        let mut frames = Vec::with_capacity(arrays.len());
        let mut first_shape: Option<(usize, usize)> = None;
        for (i, array) in arrays.iter().enumerate() {
            let (dim1, dim2) = extract_item_dims(array, i)?;
            let slice = array.as_slice().map_err(|err| {
                PyValueError::new_err(format!("Array {} must be contiguous: {}", i, err))
            })?;
            self.check_mask((dim1, dim2), &format!("images[{i}]"))?;
            if let Some((h, w)) = first_shape {
                if (dim1, dim2) != (h, w) {
                    return Err(PyValueError::new_err(format!(
                        "images[{i}] has shape ({dim1}, {dim2}), expected uniform shape ({h}, {w})"
                    )));
                }
            } else {
                first_shape = Some((dim1, dim2));
            }
            frames.push(slice);
        }
        let (dim1, dim2) = first_shape.unwrap();
        self.batch2d_stack_slices(py, &frames, dim1, dim2, bins)
    }

    /// Native-pixel (`f32`/`u16`/`u32`/`i32`) 1D array batch path.
    ///
    /// Kept separate from `batch1d`'s `f64` arm to preserve fat-LTO inlining on
    /// the hot `f64` 1D entry points.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batch1d_arrays_pixels<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        arrays: &[PyReadonlyArray2<'_, P>],
        n_points: usize,
        errors: bool,
        azimuthal_std: bool,
        split: Option<(usize, usize)>,
    ) -> PyResult<Vec<BatchEntry>> {
        let frames = self.extract_batch_frames(arrays)?;

        use rayon::prelude::*;
        let integrator = &*self.integrator;
        let integrate = |(i, &(data, dim1, dim2)): (usize, &(&[P], usize, usize))| {
            let integration_result = if azimuthal_std {
                let converted: Vec<f64> = data.iter().map(|&x| x.to_f64()).collect();
                PyIntegrationResult::from_azimuthal(
                    integrator.integrate1d_with_azimuthal_std_from_slice(
                        &converted, dim1, dim2, n_points, errors,
                    ),
                )
            } else {
                let (radial, intensity, errs) =
                    integrator.integrate1d_pixels_from_slice(data, dim1, dim2, n_points, errors);
                PyIntegrationResult::from_1d_opt_errors(radial, intensity, errs)
            };
            BatchEntry::ok(format!("array[{}]", i), integration_result)
        };

        if let Some((num_workers, num_threads)) = split {
            let prepare = || {
                if let Some((dim1, dim2)) = uniform_shape(&frames) {
                    integrator.prepare1d(dim1, dim2, n_points);
                }
            };
            let outcomes = py
                .detach(|| {
                    map_in_pools(frames.len(), num_workers, num_threads, prepare, |i| {
                        let mut one: Vec<BatchEntry> = frames[i..=i]
                            .par_iter()
                            .enumerate()
                            .map(integrate)
                            .collect();
                        let mut result = one.pop().expect("one frame, one result");
                        result.filename = format!("array[{}]", i);
                        result
                    })
                })
                .map_err(PyValueError::new_err)?;
            return Ok(unwrap_pool_outcomes(outcomes));
        }

        let results = py.detach(|| {
            if let Some((dim1, dim2)) = uniform_shape(&frames) {
                integrator.prepare1d(dim1, dim2, n_points);
                if !azimuthal_std
                    && frames.len() >= 4
                    && integrator.can_integrate1d_batch4(dim1, dim2, n_points, errors)
                {
                    let parallel_within = (frames.len() / 4) < rayon::current_num_threads().max(1);
                    let n_tiled = (frames.len() / 4) * 4;
                    let mut out: Vec<BatchEntry> = frames[..n_tiled]
                        .par_chunks_exact(4)
                        .enumerate()
                        .flat_map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * 4;
                            let batch = integrator
                                .try_integrate1d_batch4(
                                    [chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0],
                                    dim1,
                                    dim2,
                                    n_points,
                                    errors,
                                    parallel_within,
                                )
                                .expect("can_integrate1d_batch4 pre-checked eligibility");
                            batch
                                .into_iter()
                                .enumerate()
                                .map(|(j, (radial, intensity, errs))| {
                                    BatchEntry::ok(
                                        format!("array[{}]", base + j),
                                        PyIntegrationResult::from_1d_opt_errors(
                                            radial, intensity, errs,
                                        ),
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    if n_tiled < frames.len() {
                        out.par_extend(
                            frames[n_tiled..]
                                .par_iter()
                                .enumerate()
                                .map(|(j, item)| integrate((n_tiled + j, item))),
                        );
                    }
                    return out;
                }
            }
            frames.par_iter().enumerate().map(integrate).collect()
        });

        Ok(results)
    }

    /// `batch2d` over a list of arrays: every array is checked first (dtype,
    /// shape, contiguity, mask), then the frames are integrated without
    /// copying and with the GIL released. The read-only borrow guards in
    /// `arrays` outlive the workers; only plain slices cross into them. An
    /// invalid azimuthal range never gets here: the caller
    /// (`validate_azimuthal_range`) raises ValueError up front, as for TIFF
    /// paths.
    ///
    /// `split` is `None` when the caller gave neither `num_workers` nor
    /// `num_threads`: the frames then run as in `batch1d`'s array branch, a
    /// `par_iter` on the global Rayon pool. Otherwise `Some((workers,
    /// threads))`: at most `workers` frames at a time, each in its own Rayon
    /// pool of `threads` threads ([`map_in_pools`]); a panic in one frame is
    /// raised after all frames finished. Only the per-frame closure is 2D
    /// specific, so 1D could use the same structure.
    pub(super) fn batch2d_arrays<P: crate::frame::Pixel + numpy::Element>(
        &self,
        py: Python<'_>,
        arrays: &[PyReadonlyArray2<'_, P>],
        bins: Bins2d,
        radial: Option<Vec<f64>>,
        split: Option<(usize, usize)>,
    ) -> PyResult<Vec<BatchEntry>> {
        let frames = self.extract_batch_frames(arrays)?;

        use rayon::prelude::*;
        let integrator = &*self.integrator;
        let integrate = |i: usize| {
            let (data, dim1, dim2) = frames[i];
            let res = integrator
                .integrate2d_pixels_from_slice(
                    data,
                    dim1,
                    dim2,
                    bins.n_radial,
                    bins.n_azimuthal,
                    bins.azimuthal_range,
                    bins.errors,
                )
                .map(|(intensity, errs, axes)| {
                    PyIntegrationResult::from_2d_pixels_output(
                        intensity,
                        errs,
                        axes,
                        bins.n_radial,
                        bins.n_azimuthal,
                        radial.as_deref(),
                    )
                });
            BatchEntry::from_result(format!("array[{}]", i), res)
        };
        // Build the table once before the frames run, when they share a shape.
        let prepare = || {
            if let Some((dim1, dim2)) = uniform_shape(&frames) {
                integrator.prepare2d(
                    dim1,
                    dim2,
                    bins.n_radial,
                    bins.n_azimuthal,
                    bins.azimuthal_range,
                );
            }
        };
        let Some((workers, threads)) = split else {
            return Ok(py.detach(|| {
                prepare();
                if let Some((dim1, dim2)) = uniform_shape(&frames)
                    && frames.len() >= 4
                    && integrator.can_integrate2d_batch4(
                        dim1,
                        dim2,
                        bins.n_radial,
                        bins.n_azimuthal,
                        bins.azimuthal_range,
                        bins.errors,
                    )
                {
                    let parallel_within = (frames.len() / 4) < rayon::current_num_threads().max(1);
                    let az_axes = bins.azimuthal_range.and_then(|range| {
                        integrator.azimuthal_range_axes_2d(
                            dim1,
                            dim2,
                            bins.n_radial,
                            bins.n_azimuthal,
                            range,
                        )
                    });
                    let n_tiled = (frames.len() / 4) * 4;
                    let signals: Vec<&[P]> = frames[..n_tiled].iter().map(|f| f.0).collect();
                    if let Some(batch) = integrator.try_integrate2d_gathered_vecs(
                        &signals,
                        dim1,
                        dim2,
                        bins.n_radial,
                        bins.n_azimuthal,
                        bins.azimuthal_range,
                        bins.errors,
                    ) {
                        let mut out: Vec<BatchEntry> = batch
                            .into_iter()
                            .enumerate()
                            .map(|(i, (intensity, errs))| {
                                BatchEntry::ok(
                                    format!("array[{i}]"),
                                    PyIntegrationResult::from_2d_pixels_output(
                                        intensity,
                                        errs,
                                        az_axes.clone(),
                                        bins.n_radial,
                                        bins.n_azimuthal,
                                        radial.as_deref(),
                                    ),
                                )
                            })
                            .collect();
                        out.par_extend((n_tiled..frames.len()).into_par_iter().map(integrate));
                        return out;
                    }
                    let mut out: Vec<BatchEntry> = frames[..n_tiled]
                        .par_chunks_exact(4)
                        .enumerate()
                        .flat_map(|(chunk_idx, chunk)| {
                            let base = chunk_idx * 4;
                            let batch = integrator
                                .try_integrate2d_batch4(
                                    [chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0],
                                    dim1,
                                    dim2,
                                    bins.n_radial,
                                    bins.n_azimuthal,
                                    bins.azimuthal_range,
                                    bins.errors,
                                    parallel_within,
                                )
                                .expect("can_integrate2d_batch4 pre-checked eligibility");
                            batch
                                .into_iter()
                                .enumerate()
                                .map(|(j, (intensity, errs))| {
                                    BatchEntry::ok(
                                        format!("array[{}]", base + j),
                                        PyIntegrationResult::from_2d_pixels_output(
                                            intensity,
                                            errs,
                                            az_axes.clone(),
                                            bins.n_radial,
                                            bins.n_azimuthal,
                                            radial.as_deref(),
                                        ),
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    if n_tiled < frames.len() {
                        out.par_extend((n_tiled..frames.len()).into_par_iter().map(integrate));
                    }
                    return out;
                }
                (0..frames.len()).into_par_iter().map(integrate).collect()
            }));
        };
        let outcomes = py
            .detach(|| map_in_pools(frames.len(), workers, threads, prepare, integrate))
            .map_err(PyValueError::new_err)?;
        // Re-raise the first panic in input order, as the default path would.
        Ok(unwrap_pool_outcomes(outcomes))
    }
}

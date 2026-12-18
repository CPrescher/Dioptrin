//! Shared host-side configuration, CSR table, staging, BSLZ4, and frame-dispatch
//! helpers for the CUDA and Metal backends.

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
use std::borrow::Cow;

#[cfg(feature = "cuda")]
use rayon::prelude::*;

use super::{IntegrationMethod, Integrator, MaskMode};
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
use crate::integration::InputOrder;
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
use crate::lut::prepared::{Columns, PreparedCsr};

/// Default chunk budget cap (1 GiB).
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const DEFAULT_BATCH_BYTES: usize = 1 << 30;
/// Frames per kernel launch / dispatch.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const FRAMES_PER_LAUNCH: u32 = 256;
/// Minimum element count before staging into host/shared memory uses Rayon.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const PARALLEL_STAGE_THRESHOLD: usize = 65_536;
/// Target staging size per pipeline slot (192 MiB: holds 4 Eiger 9M f32 frames).
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const SLOT_BYTES: usize = 192 << 20;
/// Maximum average entries per bin that prefer `Layout::SubWarp` (8 threads/bin).
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const SUBWARP_MAX_ENTRIES_PER_BIN: usize = 256;
/// Maximum average entries per bin that still prefer `Layout::Warp` over `Layout::Block`.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) const WARP_MAX_ENTRIES_PER_BIN: usize = 5000;

/// GPU workgroup / threadblock mapping for CSR row reduction.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Layout {
    Block,
    Warp,
    SubWarp,
    Thread,
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
impl Layout {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) const ALL: [Self; 4] = [Self::Block, Self::Warp, Self::SubWarp, Self::Thread];

    #[cfg(feature = "cuda")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Warp => "warp",
            Self::SubWarp => "subwarp",
            Self::Thread => "thread",
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "block" => Some(Self::Block),
            "warp" => Some(Self::Warp),
            "subwarp" => Some(Self::SubWarp),
            "thread" => Some(Self::Thread),
            _ => None,
        }
    }

    pub(crate) fn bins_per_group(self) -> u32 {
        match self {
            Self::Block => 1,
            Self::Warp => 4,
            Self::SubWarp => 16,
            Self::Thread => 128,
        }
    }
}

/// How `choose_layout` compares entry density against per-bin thresholds.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
#[derive(Clone, Copy)]
pub(crate) enum LayoutRounding {
    /// Exact product check: `entries <= bins * limit` (CUDA convention).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    ExactProduct,
    /// Integer floor average: `entries / bins.max(1) <= limit` (Metal convention).
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    FloorAverage,
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) fn choose_layout(
    entries: u32,
    bins: u32,
    allow_subwarp: bool,
    thread_max_entries_per_bin: usize,
    rounding: LayoutRounding,
) -> Layout {
    let within = |limit: usize| match rounding {
        LayoutRounding::ExactProduct => (entries as usize) <= (bins as usize).saturating_mul(limit),
        LayoutRounding::FloorAverage => (entries as usize) / (bins as usize).max(1) <= limit,
    };
    if allow_subwarp && within(thread_max_entries_per_bin) {
        Layout::Thread
    } else if allow_subwarp && within(SUBWARP_MAX_ENTRIES_PER_BIN) {
        Layout::SubWarp
    } else if within(WARP_MAX_ENTRIES_PER_BIN) {
        Layout::Warp
    } else {
        Layout::Block
    }
}

/// Configuration validation error shared by `prepare_cuda*` and `prepare_metal*`.
pub(crate) enum ConfigError {
    InvalidInput(String),
    Unsupported(String),
}

/// Validates shape, bin count, mask mode, integration method, and budget before
/// touching any GPU driver. Returns the number of pixels per frame.
pub(crate) fn check_configuration(
    integrator: &Integrator,
    shape: (usize, usize),
    n_points: usize,
    max_batch_bytes: Option<usize>,
    backend_label: &str,
) -> Result<usize, ConfigError> {
    if n_points == 0 || n_points > i32::MAX as usize {
        return Err(ConfigError::InvalidInput(format!(
            "n_points must be between 1 and {}, got {n_points}",
            i32::MAX
        )));
    }
    if shape.0 == 0 || shape.1 == 0 {
        return Err(ConfigError::InvalidInput(format!(
            "image shape ({}, {}) has a zero side",
            shape.0, shape.1
        )));
    }
    let pixels = shape
        .0
        .checked_mul(shape.1)
        .filter(|&pixels| pixels <= u32::MAX as usize)
        .ok_or_else(|| {
            ConfigError::InvalidInput(format!(
                "image shape ({}, {}) exceeds {} pixels",
                shape.0,
                shape.1,
                u32::MAX
            ))
        })?;
    if max_batch_bytes == Some(0) {
        return Err(ConfigError::InvalidInput(
            "max_batch_bytes must be positive".into(),
        ));
    }
    if integrator.mask_mode != MaskMode::Fixed {
        return Err(ConfigError::Unsupported(format!(
            "{backend_label} requires mask_mode fixed"
        )));
    }
    if !matches!(
        integrator.method,
        IntegrationMethod::Counting
            | IntegrationMethod::PixelSplit
            | IntegrationMethod::PyfaiFull
            | IntegrationMethod::Supersampled { .. }
    ) {
        return Err(ConfigError::Unsupported(format!(
            "{backend_label} supports the counting, pixel_split, pyfai_full and supersampled methods, not {:?}",
            integrator.method
        )));
    }
    integrator
        .check_frame_shape(shape.0, shape.1)
        .map_err(ConfigError::InvalidInput)?;
    Ok(pixels)
}

/// Validates 2D bin dimensions, configuration, radial range, and optional
/// azimuthal range before touching any GPU driver. Returns pixels per frame.
pub(crate) fn check_configuration_2d(
    integrator: &Integrator,
    shape: (usize, usize),
    n_radial: usize,
    n_azimuthal: usize,
    azimuthal_range: Option<(f64, f64)>,
    max_batch_bytes: Option<usize>,
    backend_label: &str,
) -> Result<usize, ConfigError> {
    let total_bins = n_radial
        .checked_mul(n_azimuthal)
        .filter(|&b| b > 0 && b <= i32::MAX as usize)
        .ok_or_else(|| {
            ConfigError::InvalidInput(format!(
                "2D bin count ({n_radial} x {n_azimuthal}) must be in 1..={}",
                i32::MAX
            ))
        })?;
    let pixels = check_configuration(
        integrator,
        shape,
        total_bins,
        max_batch_bytes,
        backend_label,
    )?;
    if let Some((min, _)) = integrator.radial_range()
        && (!min.is_finite() || min < 0.0)
    {
        return Err(ConfigError::InvalidInput(
            "2D integration requires radial_range min >= 0".into(),
        ));
    }
    if let Some(range) = azimuthal_range {
        super::grid::IntegrationGrid2d::new(n_radial, n_azimuthal, (0.0, 1.0), range)
            .map_err(ConfigError::InvalidInput)?;
    }
    Ok(pixels)
}

/// Validates that every frame slice has `shape.0 * shape.1` pixels.
pub(crate) fn validate_frames_len<P>(
    frames: &[&[P]],
    shape: (usize, usize),
    backend: &str,
) -> Result<(), String> {
    let pixels = shape.0 * shape.1;
    if let Some((index, frame)) = frames
        .iter()
        .enumerate()
        .find(|(_, frame)| frame.len() != pixels)
    {
        return Err(format!(
            "frame {index} has {} pixels, but the {backend} plan expects {pixels} ({} x {})",
            frame.len(),
            shape.0,
            shape.1
        ));
    }
    Ok(())
}

/// Validates that a contiguous stack slice has a whole number of `pixels`-element
/// frames, returning the frame count.
pub(crate) fn validate_stack_len(len: usize, pixels: usize) -> Result<usize, String> {
    if pixels == 0 {
        return Err("plan pixel count must be positive".into());
    }
    if !len.is_multiple_of(pixels) {
        return Err(format!(
            "stack of {len} values is not a whole number of {pixels}-pixel frames"
        ));
    }
    Ok(len / pixels)
}

/// Validates that output buffers have length `n_frames * bins` (checked for overflow).
pub(crate) fn validate_output_len(
    out_intensity: &[f64],
    out_errors: Option<&[f64]>,
    n_frames: usize,
    bins: usize,
    desc: &str,
) -> Result<(), String> {
    let expected = n_frames
        .checked_mul(bins)
        .ok_or_else(|| format!("output buffer length overflow for {desc}"))?;
    if out_intensity.len() != expected || out_errors.is_some_and(|e| e.len() != expected) {
        return Err(format!("output buffer length does not match {desc}"));
    }
    Ok(())
}

/// Wraps raw per-frame `(intensity, errors)` outputs into [`Fixed2dResult`] values.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) fn wrap_2d_results(
    raw: Vec<(Vec<f64>, Option<Vec<f64>>)>,
    radial: &Option<Vec<f64>>,
    azimuthal: &Option<Vec<f64>>,
    n_radial: usize,
    n_azimuthal: usize,
) -> Vec<super::Fixed2dResult> {
    raw.into_iter()
        .map(|(intensity, errors)| super::Fixed2dResult {
            radial: radial.clone(),
            azimuthal: azimuthal.clone(),
            intensity,
            errors,
            n_radial,
            n_azimuthal,
        })
        .collect()
}

/// Host CSR table in 32-bit device index types, borrowed from the integrator's
/// cached lookup table where possible.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) struct HostTable<'a> {
    pub(crate) pixels: u32,
    pub(crate) bins: u32,
    pub(crate) entries: u32,
    pub(crate) rows: Vec<u32>,
    pub(crate) columns: Cow<'a, [u32]>,
    pub(crate) weights: Option<&'a [f64]>,
    pub(crate) denominator: &'a [f64],
    pub(crate) radial: Vec<f64>,
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) enum HostTableError {
    Unsupported(String),
    InvalidInput(String),
    Device(String),
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
fn remap_columns_for_order<'a>(
    columns: Cow<'a, [u32]>,
    shape: (usize, usize),
    order: InputOrder,
) -> Cow<'a, [u32]> {
    match order {
        InputOrder::Detector => columns,
        InputOrder::FlipVertical => {
            let rows = shape.0 as u32;
            let cols = shape.1 as u32;
            Cow::Owned(
                columns
                    .iter()
                    .map(|&idx| {
                        let r = idx / cols;
                        let c = idx % cols;
                        (rows - 1 - r) * cols + c
                    })
                    .collect(),
            )
        }
    }
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
fn build_host_table<'a>(
    table: &'a PreparedCsr,
    denominator: &'a [f64],
    radial: Vec<f64>,
    shape: (usize, usize),
    pixels: u32,
    expected_bins: usize,
    n_bins: u32,
    order: InputOrder,
    backend_name: &str,
    bins_label: &str,
) -> Result<HostTable<'a>, HostTableError> {
    let too_large =
        || HostTableError::Unsupported(format!("the {backend_name} table exceeds 32-bit indices"));
    let rows = table
        .row_ptr
        .iter()
        .map(|&row| u32::try_from(row))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| too_large())?;
    let entries = rows
        .last()
        .copied()
        .ok_or_else(|| HostTableError::Device(format!("the {backend_name} table has no rows")))?;
    if entries > u32::MAX - 128 {
        return Err(HostTableError::Unsupported(format!(
            "the {backend_name} table has {entries} entries; at most {} are supported",
            u32::MAX - 128
        )));
    }
    if rows.len() != expected_bins + 1 || denominator.len() != expected_bins {
        return Err(HostTableError::Device(format!(
            "the {backend_name} table does not match the requested {bins_label}"
        )));
    }
    let columns = remap_columns_for_order(
        match &table.col_idx {
            Columns::Compact(columns) => Cow::Borrowed(columns.as_slice()),
            Columns::Wide(columns) => Cow::Owned(
                columns
                    .iter()
                    .map(|&column| u32::try_from(column))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| too_large())?,
            ),
        },
        shape,
        order,
    );
    Ok(HostTable {
        pixels,
        bins: n_bins,
        entries,
        rows,
        columns,
        weights: table.values.as_deref(),
        denominator,
        radial,
    })
}

/// Builds (or reuses) the integrator's masked 1D CSR table and strict `f64`
/// denominators in 32-bit GPU index types, passing them to `use_table`.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) fn with_table_1d<R, E>(
    integrator: &Integrator,
    shape: (usize, usize),
    bins: usize,
    order: InputOrder,
    backend_name: &str,
    map_err: impl Fn(HostTableError) -> E,
    use_table: impl FnOnce(&HostTable<'_>) -> Result<R, E>,
) -> Result<R, E> {
    let too_large = || {
        map_err(HostTableError::Unsupported(format!(
            "the {backend_name} table exceeds 32-bit indices"
        )))
    };
    let pixels = shape
        .0
        .checked_mul(shape.1)
        .and_then(|p| u32::try_from(p).ok())
        .ok_or_else(too_large)?;
    let n_bins = u32::try_from(bins).map_err(|_| too_large())?;
    let view = integrator.for_shape(shape.0, shape.1);
    let norm = view.normalization();
    let key = integrator.one_d_key(bins);
    let lut = view.ensure_lut1d(key);
    let mask = integrator.mask.as_ref().map(|mask| mask.data.as_slice());
    let (table, denominator) = lut.fixed_csr_parts(mask, &norm);
    let host_table = build_host_table(
        table,
        denominator,
        lut.bins(),
        shape,
        pixels,
        bins,
        n_bins,
        order,
        backend_name,
        "bins",
    )
    .map_err(&map_err)?;
    use_table(&host_table)
}

/// Builds (or reuses) the integrator's masked 2D CSR table and strict `f64`
/// denominators in 32-bit GPU index types, passing them to `use_table`.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_table_2d<R, E>(
    integrator: &Integrator,
    shape: (usize, usize),
    n_radial: usize,
    n_azimuthal: usize,
    azimuthal_range: Option<(f64, f64)>,
    order: InputOrder,
    backend_name: &str,
    map_err: impl Fn(HostTableError) -> E,
    use_table: impl FnOnce(&HostTable<'_>, Option<Vec<f64>>, Option<Vec<f64>>) -> Result<R, E>,
) -> Result<R, E> {
    let too_large = || {
        map_err(HostTableError::Unsupported(format!(
            "the {backend_name} table exceeds 32-bit indices"
        )))
    };
    let pixels = shape
        .0
        .checked_mul(shape.1)
        .and_then(|p| u32::try_from(p).ok())
        .ok_or_else(too_large)?;
    let total_bins = n_radial.checked_mul(n_azimuthal).ok_or_else(too_large)?;
    let n_bins = u32::try_from(total_bins).map_err(|_| too_large())?;
    let view = integrator.for_shape(shape.0, shape.1);
    let norm = view.normalization();
    let (key, radial_axis, azimuthal_axis) = match azimuthal_range {
        None => {
            let key = integrator
                .try_lut2d_key(&view, n_radial, n_azimuthal)
                .map_err(|e| map_err(HostTableError::InvalidInput(e)))?;
            let radial = integrator.radial_range().map(|(lo, hi)| {
                crate::math::histogram::bins(n_radial, lo, (hi - lo) / n_radial as f64)
            });
            (key, radial, None)
        }
        Some(range) => {
            let grid = integrator
                .azimuthal_range_grid(&view, n_radial, n_azimuthal, range)
                .map_err(|e| map_err(HostTableError::InvalidInput(e)))?;
            let rad = grid.radial_centers();
            let az = grid.azimuthal_centers();
            (integrator.shared_grid_key(grid), Some(rad), Some(az))
        }
    };
    let lut = view.ensure_lut2d(key);
    let mask = integrator.mask.as_ref().map(|mask| mask.data.as_slice());
    let (table, denominator) = lut.fixed_csr_parts(mask, &norm);
    let host_table = build_host_table(
        table,
        denominator,
        Vec::new(),
        shape,
        pixels,
        total_bins,
        n_bins,
        order,
        backend_name,
        "2D bins",
    )
    .map_err(&map_err)?;
    use_table(&host_table, radial_axis, azimuthal_axis)
}

/// Pre-scanned Bitshuffle+LZ4 block descriptors for a tile of compressed frames.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) struct Bslz4Tile {
    pub(crate) descs: Vec<u32>,
    pub(crate) total_comp: usize,
    pub(crate) max_block_bytes: u32,
}

/// Validates and parses Bitshuffle+LZ4 headers for a tile of chunks into GPU
/// block descriptors `(src_off, comp_len_or_raw_flag, dst_off, block_bytes)`.
#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
pub(crate) fn parse_bslz4_tile(
    chunks: &[&[u8]],
    pixels: usize,
    elem_bytes: usize,
    max_block_bytes_cap: usize,
) -> Result<Bslz4Tile, String> {
    let expected_uncomp = pixels
        .checked_mul(elem_bytes)
        .ok_or_else(|| "Bitshuffle/LZ4 frame size overflows usize".to_owned())?;
    let total_comp = chunks
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.len()))
        .ok_or_else(|| "compressed tile exceeds usize range".to_owned())?;
    if total_comp > u32::MAX as usize {
        return Err("compressed tile exceeds 4 GiB".into());
    }
    let est_descs = chunks
        .len()
        .saturating_mul(expected_uncomp / 8192 + 2)
        .saturating_mul(4);
    let mut descs: Vec<u32> = Vec::with_capacity(est_descs.min(1 << 20));
    let mut max_block_bytes: u32 = 0;
    let mut base_off: u32 = 0;
    let u32_overflow = || "Bitshuffle/LZ4 offset exceeds 32-bit range".to_owned();

    for (frame_idx, chunk) in chunks.iter().enumerate() {
        if chunk.len() < 12 {
            return Err("Bitshuffle/LZ4 chunk shorter than 12-byte header".into());
        }
        let uncomp_bytes = u64::from_be_bytes(chunk[0..8].try_into().unwrap());
        if uncomp_bytes != expected_uncomp as u64 {
            return Err(format!(
                "Bitshuffle/LZ4 chunk uncompressed size {uncomp_bytes} does not match \
                 plan frame size {expected_uncomp} bytes"
            ));
        }
        let raw_block = u32::from_be_bytes(chunk[8..12].try_into().unwrap()) as usize;
        let block_bytes = if raw_block == 0 { 8192 } else { raw_block };
        if block_bytes > max_block_bytes_cap || !block_bytes.is_multiple_of(8 * elem_bytes) {
            return Err(format!(
                "unsupported Bitshuffle/LZ4 block size {block_bytes} bytes (max {max_block_bytes_cap})"
            ));
        }
        let block_bytes_u32 = u32::try_from(block_bytes).map_err(|_| u32_overflow())?;
        max_block_bytes = max_block_bytes.max(block_bytes_u32);
        let max_full_comp = block_bytes + block_bytes / 255 + 16;
        let block_elems = block_bytes / elem_bytes;
        let n_full = pixels / block_elems;
        let rem_elems = pixels % block_elems;
        let rem_comp_elems = (rem_elems / 8) * 8;
        let tail_raw_elems = rem_elems % 8;
        let frame_dst = frame_idx * pixels;

        let mut off = 12usize;
        for b in 0..n_full {
            if off.checked_add(4).is_none_or(|end| end > chunk.len()) {
                return Err("truncated Bitshuffle/LZ4 block header".into());
            }
            let comp_len = u32::from_be_bytes(chunk[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            if comp_len > max_full_comp {
                return Err(format!(
                    "Bitshuffle/LZ4 compressed block length {comp_len} exceeds LZ4 bound {max_full_comp}"
                ));
            }
            if off
                .checked_add(comp_len)
                .is_none_or(|end| end > chunk.len())
            {
                return Err("truncated Bitshuffle/LZ4 block payload".into());
            }
            let src_off = base_off
                .checked_add(u32::try_from(off).map_err(|_| u32_overflow())?)
                .ok_or_else(u32_overflow)?;
            let comp_len_u32 = u32::try_from(comp_len).map_err(|_| u32_overflow())?;
            let dst_off = u32::try_from(frame_dst + b * block_elems).map_err(|_| u32_overflow())?;
            descs.push(src_off);
            descs.push(comp_len_u32);
            descs.push(dst_off);
            descs.push(block_bytes_u32);
            off += comp_len;
        }
        if rem_comp_elems > 0 {
            if off.checked_add(4).is_none_or(|end| end > chunk.len()) {
                return Err("truncated Bitshuffle/LZ4 partial block header".into());
            }
            let comp_len = u32::from_be_bytes(chunk[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            let rem_bytes = rem_comp_elems * elem_bytes;
            let max_rem_comp = rem_bytes + rem_bytes / 255 + 16;
            if comp_len > max_rem_comp {
                return Err(format!(
                    "Bitshuffle/LZ4 partial compressed block length {comp_len} exceeds LZ4 bound {max_rem_comp}"
                ));
            }
            if off
                .checked_add(comp_len)
                .is_none_or(|end| end > chunk.len())
            {
                return Err("truncated Bitshuffle/LZ4 partial block payload".into());
            }
            let src_off = base_off
                .checked_add(u32::try_from(off).map_err(|_| u32_overflow())?)
                .ok_or_else(u32_overflow)?;
            let comp_len_u32 = u32::try_from(comp_len).map_err(|_| u32_overflow())?;
            let dst_off =
                u32::try_from(frame_dst + n_full * block_elems).map_err(|_| u32_overflow())?;
            let rem_bytes_u32 = u32::try_from(rem_bytes).map_err(|_| u32_overflow())?;
            descs.push(src_off);
            descs.push(comp_len_u32);
            descs.push(dst_off);
            descs.push(rem_bytes_u32);
            off += comp_len;
        }
        if tail_raw_elems > 0 {
            let raw_bytes = tail_raw_elems * elem_bytes;
            if off
                .checked_add(raw_bytes)
                .is_none_or(|end| end > chunk.len())
            {
                return Err("truncated Bitshuffle/LZ4 tail bytes".into());
            }
            let src_off = base_off
                .checked_add(u32::try_from(off).map_err(|_| u32_overflow())?)
                .ok_or_else(u32_overflow)?;
            let raw_bytes_u32 = u32::try_from(raw_bytes).map_err(|_| u32_overflow())?;
            let dst_off = u32::try_from(frame_dst + n_full * block_elems + rem_comp_elems)
                .map_err(|_| u32_overflow())?;
            descs.push(src_off);
            descs.push(0x8000_0000 | raw_bytes_u32);
            descs.push(dst_off);
            descs.push(raw_bytes_u32);
        }
        base_off = base_off
            .checked_add(u32::try_from(chunk.len()).map_err(|_| u32_overflow())?)
            .ok_or_else(u32_overflow)?;
    }
    Ok(Bslz4Tile {
        descs,
        total_comp,
        max_block_bytes,
    })
}

/// Copies or transforms `slices` (one contiguous stack slice or per-frame
/// slices) into `dst`, using Rayon above [`PARALLEL_STAGE_THRESHOLD`].
#[cfg(feature = "cuda")]
pub(crate) fn stage_slices<S: Copy + Send + Sync, D: Send>(
    slices: &[&[S]],
    dst: &mut [D],
    pixels: usize,
    write: impl Fn(&mut [D], &[S]) + Sync,
) {
    if slices.len() == 1 {
        let src = slices[0];
        if dst.len() >= PARALLEL_STAGE_THRESHOLD {
            let chunk = dst
                .len()
                .div_ceil(rayon::current_num_threads().max(1))
                .max(PARALLEL_STAGE_THRESHOLD);
            dst.par_chunks_mut(chunk)
                .zip(src.par_chunks(chunk))
                .for_each(|(d, s)| write(d, s));
        } else {
            write(dst, src);
        }
    } else if dst.len() >= PARALLEL_STAGE_THRESHOLD {
        dst.par_chunks_exact_mut(pixels)
            .zip(slices.par_iter())
            .for_each(|(d, s)| write(d, s));
    } else {
        for (d, s) in dst.chunks_exact_mut(pixels).zip(slices.iter()) {
            write(d, s);
        }
    }
}

/// Borrowed frames of one GPU-supported pixel type (`u16`, `u32`, `i32`, `f32`, `f64`).
#[cfg_attr(
    not(any(feature = "cuda", all(feature = "metal", target_os = "macos"))),
    allow(dead_code)
)]
#[derive(Clone, Copy)]
pub enum Frames<'a, 'b> {
    U16(&'a [&'b [u16]]),
    U32(&'a [&'b [u32]]),
    I32(&'a [&'b [i32]]),
    F32(&'a [&'b [f32]]),
    F64(&'a [&'b [f64]]),
}

#[cfg(any(feature = "cuda", all(feature = "metal", target_os = "macos")))]
impl Frames<'_, '_> {
    #[cfg(feature = "cuda")]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::U16(s) => s.len(),
            Self::U32(s) => s.len(),
            Self::I32(s) => s.len(),
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn whole_frame_count(self, pixels: usize) -> Result<usize, String> {
        fn check<T>(slices: &[&[T]], pixels: usize) -> Result<usize, String> {
            slices.iter().try_fold(0, |count, slice| {
                if slice.is_empty() || !slice.len().is_multiple_of(pixels) {
                    return Err(format!(
                        "CUDA input of {} values is not a whole number of {pixels}-pixel frames",
                        slice.len()
                    ));
                }
                Ok(count + slice.len() / pixels)
            })
        }
        match self {
            Self::U16(s) => check(s, pixels),
            Self::U32(s) => check(s, pixels),
            Self::I32(s) => check(s, pixels),
            Self::F32(s) => check(s, pixels),
            Self::F64(s) => check(s, pixels),
        }
    }

    /// Calls `f` with a sub-slice view covering frames `first..end` (handling
    /// both stacked and per-frame layouts).
    #[cfg(feature = "cuda")]
    pub(crate) fn with_tile<R>(
        self,
        stacked: bool,
        first: usize,
        end: usize,
        pixels: usize,
        f: impl FnOnce(Frames<'_, '_>) -> R,
    ) -> R {
        let range = first * pixels..end * pixels;
        macro_rules! dispatch {
            ($variant:ident, $slices:expr) => {
                if stacked {
                    let chunk = &$slices[0][range];
                    f(Frames::$variant(std::slice::from_ref(&chunk)))
                } else {
                    f(Frames::$variant(&$slices[first..end]))
                }
            };
        }
        match self {
            Self::U16(s) => dispatch!(U16, s),
            Self::U32(s) => dispatch!(U32, s),
            Self::I32(s) => dispatch!(I32, s),
            Self::F32(s) => dispatch!(F32, s),
            Self::F64(s) => dispatch!(F64, s),
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn count(self, pixels: usize, stacked: bool) -> Result<usize, String> {
        fn check<T>(slices: &[&[T]], pixels: usize, stacked: bool) -> Result<usize, String> {
            if stacked {
                let len = slices[0].len();
                if !len.is_multiple_of(pixels) {
                    return Err(format!(
                        "stacked frame length {len} is not a multiple of plan pixel count {pixels}"
                    ));
                }
                Ok(len / pixels)
            } else {
                for (idx, frame) in slices.iter().enumerate() {
                    if frame.len() != pixels {
                        return Err(format!(
                            "frame {idx} has {} pixels, expected {pixels}",
                            frame.len()
                        ));
                    }
                }
                Ok(slices.len())
            }
        }
        match self {
            Self::U16(s) => check(s, pixels, stacked),
            Self::U32(s) => check(s, pixels, stacked),
            Self::I32(s) => check(s, pixels, stacked),
            Self::F32(s) => check(s, pixels, stacked),
            Self::F64(s) => check(s, pixels, stacked),
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn contiguous_bytes(
        self,
        offset_frames: usize,
        count_frames: usize,
        pixels: usize,
        stacked: bool,
    ) -> Option<(*const u8, usize)> {
        fn contiguous_ptr_len<T>(
            slices: &[&[T]],
            offset_frames: usize,
            count_frames: usize,
            pixels: usize,
            stacked: bool,
        ) -> Option<(*const u8, usize)> {
            let elem_bytes = size_of::<T>();
            if stacked {
                let start = offset_frames * pixels;
                let len = count_frames * pixels;
                return Some((
                    slices[0][start..start + len].as_ptr().cast::<u8>(),
                    len * elem_bytes,
                ));
            }
            let base = slices[offset_frames].as_ptr();
            for i in 1..count_frames {
                if slices[offset_frames + i].as_ptr() != base.wrapping_add(i * pixels) {
                    return None;
                }
            }
            Some((base.cast::<u8>(), count_frames * pixels * elem_bytes))
        }
        match self {
            Self::U16(s) => contiguous_ptr_len(s, offset_frames, count_frames, pixels, stacked),
            Self::U32(s) => contiguous_ptr_len(s, offset_frames, count_frames, pixels, stacked),
            Self::I32(s) => contiguous_ptr_len(s, offset_frames, count_frames, pixels, stacked),
            Self::F32(s) => contiguous_ptr_len(s, offset_frames, count_frames, pixels, stacked),
            Self::F64(s) => contiguous_ptr_len(s, offset_frames, count_frames, pixels, stacked),
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn frame_byte_spans(
        self,
        offset_frames: usize,
        count_frames: usize,
        pixels: usize,
    ) -> Vec<(*const u8, usize)> {
        fn spans<T>(
            slices: &[&[T]],
            offset_frames: usize,
            count_frames: usize,
            pixels: usize,
        ) -> Vec<(*const u8, usize)> {
            let frame_bytes = pixels * size_of::<T>();
            slices[offset_frames..offset_frames + count_frames]
                .iter()
                .map(|s| (s.as_ptr().cast::<u8>(), frame_bytes))
                .collect()
        }
        match self {
            Self::U16(s) => spans(s, offset_frames, count_frames, pixels),
            Self::U32(s) => spans(s, offset_frames, count_frames, pixels),
            Self::I32(s) => spans(s, offset_frames, count_frames, pixels),
            Self::F32(s) => spans(s, offset_frames, count_frames, pixels),
            Self::F64(s) => spans(s, offset_frames, count_frames, pixels),
        }
    }
}

pub trait Sealed {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b>
    where
        Self: Sized;
}

impl Sealed for u16 {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b> {
        Frames::U16(frames)
    }
}

impl Sealed for u32 {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b> {
        Frames::U32(frames)
    }
}

impl Sealed for i32 {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b> {
        Frames::I32(frames)
    }
}

impl Sealed for f32 {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b> {
        Frames::F32(frames)
    }
}

impl Sealed for f64 {
    fn frames<'a, 'b>(frames: &'a [&'b [Self]]) -> Frames<'a, 'b> {
        Frames::F64(frames)
    }
}

#[cfg(all(
    test,
    any(feature = "cuda", all(feature = "metal", target_os = "macos"))
))]
mod tests {
    use super::*;

    #[test]
    fn choose_layout_preserves_cuda_and_metal_boundary_semantics() {
        // 4,500 entries over 1,000 bins = 4.5 entries/bin.
        assert_eq!(
            choose_layout(4_000, 1_000, true, 4, LayoutRounding::ExactProduct),
            Layout::Thread
        );
        assert_eq!(
            choose_layout(4_001, 1_000, true, 4, LayoutRounding::ExactProduct),
            Layout::SubWarp
        );
        assert_eq!(
            choose_layout(4_500, 1_000, true, 4, LayoutRounding::ExactProduct),
            Layout::SubWarp
        );
        assert_eq!(
            choose_layout(4_500, 1_000, true, 4, LayoutRounding::FloorAverage),
            Layout::Thread
        );
        assert_eq!(
            choose_layout(5_000, 1_000, true, 4, LayoutRounding::FloorAverage),
            Layout::SubWarp
        );
        assert_eq!(
            choose_layout(256_001, 1_000, true, 4, LayoutRounding::ExactProduct),
            Layout::Warp
        );
        assert_eq!(
            choose_layout(5_000_001, 1_000, false, 4, LayoutRounding::ExactProduct),
            Layout::Block
        );
    }
}

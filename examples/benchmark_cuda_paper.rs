//! Paper-fixture native CUDA benchmark runner invoked by
//! `benchmarks/comparison/gpu_compare.py`.
//!
//! Build with:
//! `cargo build --release --features cuda --example benchmark_cuda_paper`
//!
//! Reads its JSON case configuration from the `DIOPTRIN_PAPER_CUDA_CASE`
//! environment variable and writes the timing and numerical validation JSON
//! to `case.result`.

use std::{
    env,
    error::Error,
    fs::{self, File},
    io::BufWriter,
    path::PathBuf,
    process::Command,
    time::Instant,
};

use dioptrin::{
    geometry::Geometry,
    integration::{
        IntegrationMethod, Integrator, RadialUnit,
        cuda::{PaperBatchTimings, PaperCudaHarness},
    },
    mask::Mask,
    poni::Poni,
};
use serde_json::json;

const HOST_LIMIT: usize = 15_000_000_000;
const GPU_RESERVE: usize = 128 * 1024 * 1024;

#[derive(serde::Deserialize)]
struct PaperCase {
    shape: (usize, usize),
    radial_range: (f64, f64),
    pixels: PathBuf,
    mask: PathBuf,
    poni: String,
    frames: u32,
    bins: u32,
    errors: bool,
    repeats: usize,
    layout: String,
    result: PathBuf,
}

fn free_dedicated_bytes(device_uuid: &str) -> Option<usize> {
    // On WDDM, CUDA's allocation budget can exceed free dedicated VRAM.
    // Match the visible GPU by UUID so this also works with CUDA_VISIBLE_DEVICES.
    let output = Command::new("nvidia-smi")
        .args([
            "--id",
            device_uuid,
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let mib: usize = std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()?;
    mib.checked_mul(1024 * 1024)
}

fn main() -> Result<(), Box<dyn Error>> {
    let config = env::var_os("DIOPTRIN_PAPER_CUDA_CASE").ok_or("missing benchmark fixture")?;
    let case: PaperCase = serde_json::from_reader(File::open(config)?)?;
    if case.frames == 0 || case.bins == 0 || case.repeats < 3 {
        return Err("expected positive frames and bins and at least three repeats".into());
    }
    let (rows, columns) = case.shape;
    let count = rows
        .checked_mul(columns)
        .ok_or("invalid frame dimensions")?;
    let input_bytes = fs::read(&case.pixels)?;
    if count.checked_mul(4) != Some(input_bytes.len()) {
        return Err("wrong uint32 pixel buffer length".into());
    }
    let pixels: Vec<u32> = input_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    drop(input_bytes);

    let setup = Instant::now();
    let mask = Mask::from_vec(fs::read(&case.mask)?, rows, columns)?;
    let poni = Poni::load(&case.poni)?;
    let integrator = Integrator::new(Geometry::new(rows, columns, poni))
        .with_radial_unit(RadialUnit::TthDeg)
        .with_radial_range(case.radial_range.0, case.radial_range.1)
        .with_method(IntegrationMethod::PyfaiFull)
        .with_polarization_factor(0.965)
        .with_fast_math(false)
        .with_mask(mask);
    let mut harness = PaperCudaHarness::prepare(
        &integrator,
        case.shape,
        case.bins,
        &case.layout,
        case.errors,
    )?;
    let stride = 1 + usize::from(case.errors);
    let pattern = case.bins as usize * stride;
    let first_output = harness.run_first_frame(&pixels)?;
    let first_s = setup.elapsed().as_secs_f64();

    let device = harness.device_name()?;
    let free = harness.free_memory_bytes()?;
    let pixels_total = count
        .checked_mul(case.frames as usize)
        .ok_or("batch size overflow")?;
    let output_len = pattern
        .checked_mul(case.frames as usize)
        .ok_or("output length overflow")?;
    let output_bytes = output_len
        .checked_mul(size_of::<f64>())
        .ok_or("output bytes overflow")?;
    let bytes = pixels_total
        .checked_mul(size_of::<u32>())
        .and_then(|b| b.checked_add(output_bytes))
        .ok_or("device bytes overflow")?;
    let free = harness
        .device_uuid_string()
        .as_deref()
        .and_then(free_dedicated_bytes)
        .map_or(free, |dedicated| dedicated.min(free));
    if bytes > free.saturating_sub(GPU_RESERVE) || bytes > HOST_LIMIT / 2 {
        return Err("paper batch exceeds host or device memory budget".into());
    }

    let layout = harness.layout_name();
    let PaperBatchTimings {
        pinned_s,
        pageable_s,
        kernel_s,
    } = harness.time_batch(&pixels, case.frames, &first_output, case.repeats)?;
    let single_s = harness.time_single_frame(&pixels, case.frames, &first_output, case.repeats)?;

    let records = vec![
        json!({
            "backend": "dioptrin-cuda", "host_memory": "pinned", "layout": layout,
            "device": device, "batch_seconds": pinned_s,
        }),
        json!({
            "backend": "dioptrin-cuda-pageable", "host_memory": "pageable", "layout": layout,
            "device": device, "batch_seconds": pageable_s,
        }),
        json!({
            "backend": "dioptrin-cuda-kernels", "layout": layout,
            "device": device, "batch_seconds": kernel_s,
        }),
        json!({
            "backend": "dioptrin-cuda-single", "host_memory": "pageable", "layout": layout,
            "device": device, "setup_first_s": first_s, "batch_seconds": single_s,
        }),
    ];

    // Check both the measurement frame and a distinct frame with the same
    // mask. A multi-frame launch verifies that output slots stay ordered.
    let distinct: Vec<u32> = pixels
        .iter()
        .enumerate()
        .map(|(i, &value)| value.saturating_add((i % 7) as u32))
        .collect();
    let checked = harness.run_u32_frames(&[&pixels, &distinct])?;
    assert_eq!(checked[..pattern], first_output);

    let mut cpu_patterns = Vec::new();
    for (image, actual) in [&pixels, &distinct]
        .into_iter()
        .zip(checked.chunks_exact(pattern))
    {
        let wide: Vec<f64> = image.iter().copied().map(f64::from).collect();
        let (radial, intensity, sigma) = if case.errors {
            integrator.integrate1d_with_errors_from_slice(&wide, rows, columns, case.bins as usize)
        } else {
            let (radial, intensity) =
                integrator.integrate1d_from_slice(&wide, rows, columns, case.bins as usize);
            (radial, intensity, Vec::new())
        };
        let (actual_i, actual_e) = if case.errors {
            actual.split_at(case.bins as usize)
        } else {
            (actual, &[][..])
        };
        for bin in 0..case.bins as usize {
            for (value, reference) in [(actual_i[bin], intensity[bin])]
                .into_iter()
                .chain(case.errors.then(|| (actual_e[bin], sigma[bin])))
            {
                assert!(
                    value.is_finite()
                        && (value - reference).abs() <= 1e-12 * reference.abs().max(1.0)
                        && (reference != 0.0 || value == 0.0),
                    "{layout} CUDA vs CPU bin {bin}: {value} vs {reference}",
                );
            }
        }
        cpu_patterns.push(json!({"radial": radial, "intensity": intensity, "sigma": sigma}));
    }

    let radial = harness.radial();
    let gpu_patterns: Vec<_> = checked
        .chunks_exact(pattern)
        .map(|frame| {
            let (frame_i, frame_e) = if case.errors {
                frame.split_at(case.bins as usize)
            } else {
                (frame, &[][..])
            };
            json!({
                "radial": radial, "intensity": frame_i,
                "sigma": frame_e,
            })
        })
        .collect();
    let row =
        json!({"gpu_patterns": gpu_patterns, "cpu_patterns": cpu_patterns, "records": records});
    serde_json::to_writer(BufWriter::new(File::create(case.result)?), &row)?;
    Ok(())
}

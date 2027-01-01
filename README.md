# Dioptrin — Fast 1D/2D diffraction integration, calibration & simulation

Dioptrin is a compiled Rust library with Python bindings for high-throughput
1D/2D X-ray powder diffraction integration, automatic detector calibration,
spatial distortion fitting, and diffraction image simulation.

## Key capabilities

- **1D & 2D CPU integration:** sparse CSR/CSC lookup tables supporting
  `counting`, `pixel_split`, pyFAI-compatible full splitting (`pyfai_full`),
  and `supersampled` methods across `2th_rad`, `2th_deg`, `q_A^-1`, and
  `q_nm^-1` with solid-angle/polarization corrections, fixed and dynamic masks,
  Poisson uncertainties, azimuthal intensity spread (`azimuthal_std`),
  4-frame SIMD-tiled batching, and streaming workers.
- **Multi-detector integration:** merge images from multiple calibrated
  detectors into a shared 1D pattern or 2D cake with `MultiIntegrator`
  ([multi-detector guide](docs/MULTI_DETECTOR.md)).
- **Physical detector geometry:** frozen 109-detector catalogue, orientations,
  binning, nonuniform/curved quadrilateral pixel maps, Fit2D `.spline`
  evaluation/serialization, and Fit2D ↔ PONI conversion
  ([detectors guide](docs/detectors.md)).
- **Optional GPU acceleration (experimental):** fixed-mask 1D and 2D plans on
  **NVIDIA CUDA** (embedded forward-compatible `compute_70` PTX in Linux and
  Windows x64 wheels; Windows ARM64 is CPU-only; [CUDA guide](docs/cuda.md))
  and **macOS Metal** (Unified Memory zero-copy on Apple Silicon in macOS
  wheels; [Metal guide](docs/metal.md)), both with native integer/float dtypes
  and on-GPU Bitshuffle+LZ4 decompression.
- **Automatic calibration, polarization `rot3`, and spatial distortion:**
  zero-click 2D calibration (`auto_calibrate_image`) and iterative image
  refinement (`refine_image`) ([auto-calibration guide](docs/auto-calibration.md)),
  `rot3` calibration from linear X-ray polarization modulation
  ([polarization `rot3` guide](docs/polarization-rot3.md)), and single/multi-exposure
  spatial distortion fitting (`smooth_spline`, `radial_optical`, `bow_z`,
  `per_module` with shifts/rotations/*z*, Fit2D `.spline` export;
  [distortion guide](docs/distortion.md)).
- **Diffraction image simulation:** physically consistent synthetic 2D frames
  with Gaussian/Lorentzian/pseudo-Voigt rings, spotty crystallites, detector
  masks, and deterministic noise ([simulation guide](docs/simulation.md)).

## User manual

The [user manual](https://dioptrin.readthedocs.io/en/latest/) collects the guides
and API examples. Its [Markdown source](docs/index.md) is kept in this repository.
See [integration performance](https://dioptrin.readthedocs.io/en/latest/PERFORMANCE.html)
for masks, float64 arithmetic and shared plans. File-reading comparisons and SIMD
decoder measurements belong in the [dioptrin-io manual](https://dioptrin-io.readthedocs.io/en/latest/PERFORMANCE.html).

## Reproducible integration benchmarks

The [comparison suite](benchmarks/comparison/README.md) builds Dioptrin, azint,
and pyFAI in an isolated environment and runs on bundled/generated inputs.
No private data or manual dataset copying is required:

```bash
python3 benchmarks/comparison/setup.py
.venv-benchmark/bin/python benchmarks/comparison/compare.py
```

Use `--suite quick` for a small verification run. The standard suite compares
the bundled Pilatus1M image and generated 4M/9M series, with separate repeated
and distinct-frame workloads. A [Maxwell Slurm wrapper](benchmarks/comparison/maxwell.sbatch)
invokes the same setup and runner on an allocated compute node.

<!-- manual-rust-start -->

## Supersampling setup

Supersampling counts a pixel's repeated contributions to each output bin while
generating its subpixels, then assembles the unique contributions into an exactly
sized CSR table. It avoids a detector-wide list of all `pixels × n_ss²` events
and the associated global sort. The same float64 geometry arithmetic, bin-edge
rules and sorted pixel order are preserved in 1D and 2D. 1D weights are
fractions of each pixel; 2D weights are normalized per bin.
Geometry and the completed table remain shared by native batch workers.

## 1D integration example

```rust
use dioptrin::frame::Frame;
use dioptrin::geometry::Geometry;
use dioptrin::integration::{IntegrationMethod, Integrator};
use dioptrin::poni::Poni;

fn main() {
    let poni = Poni::load("test_data/v1.poni").expect("load poni");
    let frame = Frame::from_tiff(String::from("test_data/CeO2_Pilatus1M.tif")).expect("load frame");
    let geometry = Geometry::new(frame.dim1, frame.dim2, poni);

    let mut integrator = Integrator::new(geometry)
        .with_method(IntegrationMethod::PixelSplit)
        .with_polarization_factor(0.99);

    let n_points = 1250;
    let (tth, intensity) = integrator.integrate1d(&frame, n_points);

    println!("1D bins: {}", tth.len());
    println!("1D intensity values: {}", intensity.len());
}
```

## 1D integration with errors

```rust
use dioptrin::frame::Frame;
use dioptrin::geometry::Geometry;
use dioptrin::integration::{IntegrationMethod, Integrator};
use dioptrin::poni::Poni;

fn main() {
    let poni = Poni::load("test_data/v1.poni").expect("load poni");
    let frame = Frame::from_tiff(String::from("test_data/CeO2_Pilatus1M.tif")).expect("load frame");
    let geometry = Geometry::new(frame.dim1, frame.dim2, poni);

    let mut integrator = Integrator::new(geometry)
        .with_method(IntegrationMethod::PixelSplit)
        .with_polarization_factor(0.99);

    let n_points = 1250;
    let (tth, intensity, sigma) = integrator.integrate1d_with_errors(&frame, n_points);

    println!("1D bins: {}", tth.len());
    println!("1D intensity values: {}", intensity.len());
    println!("1D sigma values: {}", sigma.len());
}
```

## Azimuthal standard deviation (spottiness)

For single-detector 1D integration, request the spread of corrected pixel
intensities within each radial bin independently of Poisson uncertainties:

```python
result = integrator.integrate1d(image, 1000, errors=True, azimuthal_std=True)
mean = result.intensity
spread = result.azimuthal_std
poisson_uncertainty = result.errors

# Also available for TIFF paths, array batches, and streaming generators:
results = integrator.batch1d(images, 1000, azimuthal_std=True)
for item in integrator.batch1d_iter(frame_generator(), 1000, azimuthal_std=True):
    if item.is_ok():
        process(item.result.azimuthal_std)
```

In Rust, use `Integrator::integrate1d_with_azimuthal_std(&frame, n_points, errors)`
or `integrate1d_with_azimuthal_std_from_slice`. These return
`dioptrin::lut::AzimuthalIntegrationResult`. The batch task is
`dioptrin::batch::Integration1DWithAzimuthalStd`.

For raw signal `s`, solid-angle/polarization normalization `n`, and pixel fraction
`c`, the corrected intensity is `x = s/n` and its weight is `w = c*n`:

```text
mean     = sum(w*x) / sum(w) = sum(c*s) / sum(c*n)
variance = sum(w*(x-mean)^2) / sum(w)
azimuthal_std = sqrt(variance)
```

This is a **population standard deviation**, not RMS or an error bar on the
mean. It uses the same weighting as the integrated intensity, and reuses the
cached CSR lookup table. The spread uses a shifted two-pass calculation to
avoid cancellation for large backgrounds with small variations. Poisson errors
continue to use squared pixel fractions and are calculated independently.

Masked or nonfinite signals, nonpositive/nonfinite normalizations and zero-weight
contributions are excluded. Empty bins have **NaN spread** (intensity and errors
remain zero); one contributing pixel has zero spread. Without the option,
`result.azimuthal_std` is `None` and the existing integration path is unchanged.
This option is not currently exposed by `MultiIntegrator` or 2D integration.

The statistic is pixel-weighted, not an equal-angle average of a cake image.
Noise, radial gradients and artifacts can contribute alongside texture; changing
binning or masks can change the result. pyFAI's `error_model="azimuthal"` agrees
for equal weights, but its variance propagation uses squared normalization and
pixel-fraction weights. Its `std` is **not a drop-in equivalent** under unequal
weights. Backends must use the formula above for a consistent spottiness measure.

Validation: `python -m unittest discover -s python_examples -p test_azimuthal_std.py`.
The optional pyFAI comparison requires the `test` extras. Benchmark the enabled
and disabled paths with `python python_examples/bench_azimuthal_std.py`.

## 2D integration example (azimuthal range)

2D integration supports all integration methods (`counting`, `pixel_split`,
`pyfai_full`, and `supersampled`). Legacy unweighted 1D histogramming is
available via `Integrator::integrate1d_histogram*` (Python:
`integrator.integrate1d_histogram(...)`).

```rust
use std::f64::consts::PI;

use dioptrin::frame::Frame;
use dioptrin::geometry::Geometry;
use dioptrin::integration::{IntegrationMethod, Integrator};
use dioptrin::poni::Poni;

fn main() {
    let poni = Poni::load("test_data/v1.poni").expect("load poni");
    let frame = Frame::from_tiff(String::from("test_data/CeO2_Pilatus1M.tif")).expect("load frame");
    let geometry = Geometry::new(frame.dim1, frame.dim2, poni);

    let mut integrator = Integrator::new(geometry)
        .with_method(IntegrationMethod::PixelSplit)
        .with_polarization_factor(0.99);

    let n_tth = 1250;
    let n_azimuthal = 360;

    let cake = integrator.integrate2d(&frame, n_tth, n_azimuthal);

    println!("2D bins: {}", cake.len());
}
```

To integrate a specific `(min, max)` azimuthal range, such as a sector, use
`Integrator::integrate2d_on_azimuthal_range`. The range edges are in radians and
split into `n_azimuthal` equal bins; pixels outside the range are left out, and
the radial bins are those of `integrate2d` (the default path's, or the
integrator's explicit radial range):

```rust
// Same integrator and frame as above: a 90° sector in 90 one-degree bins.
let result = integrator
    .integrate2d_on_azimuthal_range(&frame, 1250, 90, (0.0, PI / 2.0), true)
    .expect("valid azimuthal range");
// AzimuthalRange2dResult: intensity is row-major (n_azimuthal, n_radial);
// errors is Some(..) when requested; radial and azimuthal hold bin centres.
println!("{} x {} bins", result.azimuthal.len(), result.radial.len());
```

## Batch processing multiple files

The `batch` module provides efficient parallel processing of multiple files with a shared integrator.
This minimizes memory usage by sharing geometry arrays and LUT cache across workers.

```rust
use std::sync::Arc;
use dioptrin::batch::{process_files, Integration1D, Integration1DWithErrors};
use dioptrin::frame::Frame;
use dioptrin::geometry::Geometry;
use dioptrin::integration::{IntegrationMethod, Integrator, RadialUnit};
use dioptrin::poni::Poni;

fn main() {
    // Create shared integrator (geometry + LUT cache shared across all workers)
    let poni = Poni::load("test_data/v1.poni").expect("load poni");
    let geometry = Geometry::new(1043, 981, poni);
    let integrator = Arc::new(
        Integrator::new(geometry)
            .with_method(IntegrationMethod::PixelSplit)
            .with_radial_unit(RadialUnit::TthDeg)
    );

    // List of files to process
    let files = vec![
        "image1.tif".to_string(),
        "image2.tif".to_string(),
        "image3.tif".to_string(),
    ];

    // Process with 4 workers, 2 threads per worker (8 total threads)
    let task = Integration1D { n_bins: 3000 };
    let results = process_files(&files, integrator, task, 4, 2);

    // Handle results
    for (filename, result) in results {
        match result {
            Ok((radial, intensity)) => {
                println!("{}: {} bins integrated", filename, radial.len());
            }
            Err(e) => eprintln!("{}: error - {}", filename, e),
        }
    }
}
```

**Available integration tasks:**
- `Integration1D { n_bins }` - 1D integration → `(radial, intensity)`
- `Integration1DWithErrors { n_bins }` - 1D with errors → `(radial, intensity, errors)`
- `Integration2D { n_radial, n_azimuthal }` - 2D integration → `intensity_flat`
- `Integration2DWithErrors { n_radial, n_azimuthal }` - 2D with errors → `(intensity_flat, errors_flat)`
- `Integration1DWithAzimuthalStd { n_bins, errors }` - 1D with azimuthal spread → `AzimuthalIntegrationResult`
- `Integration2DOnAzimuthalRange { n_radial, n_azimuthal, azimuthal_min, azimuthal_max, errors }` - 2D on a true `(min, max)` azimuthal range in radians, sectors included → `Result<AzimuthalRange2dResult, String>`

For custom processing logic, implement the `IntegrationTask` trait on your own struct.

To handle results as they come, for example from a detector that keeps
producing frames, stream them with `process_streaming`. It takes any iterator
of paths or in-memory frames, reads it lazily, and runs at most a few items
ahead of the consumer (by default 4 per worker; set with
`StreamOptions::read_ahead`). Results come in input order; dropping the stream
stops the workers and releases the integrator.

```rust
use dioptrin::batch::{process_streaming, Integration1D, StreamOptions};

// `integrator` as above, before it is moved into `process_files`; `frames` is
// any iterator of `Frame`s (or of path `String`s) and may be endless.
let options = StreamOptions::new(4, 2).read_ahead(8);
let task = Integration1D { n_bins: 3000 };
let results = process_streaming(frames, Arc::clone(&integrator), task, options)
    .expect("start worker threads");
for (index, name, result) in results {
    match result {
        Ok((_radial, intensity)) => println!("{index} {name}: {} bins", intensity.len()),
        Err(e) => eprintln!("{index} {name}: error - {e}"),
    }
}
```

## Raw LUT integration example

If you want direct control over LUT building and integration, you can use the LUT APIs directly.
This is useful when you want to reuse a LUT across multiple frames or manage caching yourself.

```rust
use dioptrin::frame::Frame;
use dioptrin::geometry::Geometry;
use dioptrin::integration::RadialUnit;
use dioptrin::lut::{build_lut2d_ps_csr, integrate2d};
use dioptrin::poni::Poni;

fn main() {
    let poni = Poni::load("test_data/v1.poni").expect("load poni");
    let frame = Frame::from_tiff(String::from("test_data/CeO2_Pilatus1M.tif")).expect("load frame");
    let geometry = Geometry::new(frame.dim1, frame.dim2, poni);

    let tth = geometry.calc_tth_all();
    let azimuthal = geometry.calc_azimuth_all();
    let lut2d = build_lut2d_ps_csr(&geometry, &tth, &azimuthal, 1250, 360, RadialUnit::TthRad);

    let intensity = frame.data.clone();
    let norm = vec![1.0; intensity.len()];
    let cake = integrate2d(&intensity, &lut2d, None, &norm);

    println!("2D bins: {}", cake.len());
}
```

## Examples

Runnable examples are provided in the `examples/` directory:

### 1D Integration
```
cargo run --example integrate1d [image.tif] [calibration.poni]
```
Loads a PONI file and TIFF image, performs 1D azimuthal integration, and prints the results.

### 2D Integration
```
cargo run --example integrate2d [image.tif] [calibration.poni]
```
Performs 2D integration with radial and azimuthal binning.

### Timing Benchmark
```
cargo run --release --example timing1d [image.tif] [calibration.poni]
```
Measures 1D integration performance with a warm-up phase and 100 iterations.

### Thread Scaling Benchmark
```
cargo run --release --example benchmark_threads [image.tif] [calibration.poni]
```
Benchmarks 1D and 2D integration performance across different thread counts (1 to system maximum), showing timing and speedup for each configuration.

### Pipeline Throughput Benchmark
```
cargo run --release --example benchmark_pipeline [image.tif] [calibration.poni]
```
Measures real throughput of the full pipeline (load file + integrate) with different combinations of parallel workers and threads per worker. Helps find the optimal configuration for batch processing.

### Batch Processing API
```
cargo run --release --example batch_api [image.tif] [calibration.poni]
```
Demonstrates the `batch` module API for processing multiple files in parallel. Shows different integration methods (1D, 2D, with/without errors) and compares sequential vs. parallel performance with various worker/thread configurations.

### Metal GPU Benchmark (macOS)
```
cargo run --release --features metal --example benchmark_metal
```
Benchmarks CPU vs. Metal 1D/2D integration, native integer inputs, zero-copy shared buffers, and on-GPU Bitshuffle+LZ4 decoding on macOS.

All CPU examples default to `test_data/CeO2_Pilatus1M.tif` and `test_data/v1.poni` if no arguments are provided.

<!-- manual-rust-end -->

## Python Bindings

Dioptrin provides Python bindings via PyO3. Build with `maturin develop` (or `maturin develop --release` for optimized builds).

### Basic Usage

```python
import dioptrin

# Create an integrator from a PONI calibration file
integrator = dioptrin.Integrator(
    "calibration.poni",
    method="pixel_split",      # "counting", "pixel_split", "pyfai_full", or "supersampled"
    polarization_factor=0.99,  # optional
    unit="2th_deg"             # "2th_rad", "2th_deg", "q_A^-1", or "q_nm^-1"
)
# "supersampled" takes n_ss x n_ss points per pixel (n_ss=10 by default)

# 1D integration from TIFF file
result = integrator.integrate1d("pattern.tif", n_points=1000)
radial, intensity = result.radial, result.intensity

# 1D integration with error estimates
result = integrator.integrate1d("pattern.tif", n_points=1000, errors=True)
errors = result.errors

# 1D integration from NumPy array
import numpy as np
data = np.array(image_data, dtype=np.float64)
result = integrator.integrate1d(data, n_points=1000)

# 2D integration from TIFF file
result = integrator.integrate2d("pattern.tif", n_radial=100, n_azimuthal=360)
cake = result.intensity_array  # read-only (n_azimuthal, n_radial) NumPy view, no copy

# 2D integration from NumPy array
result = integrator.integrate2d(data, n_radial=100, n_azimuthal=360)
```

`integrate1d` and `integrate2d` release the GIL while they load a TIFF and while they integrate,
so other Python threads keep running; a NumPy input is borrowed for the call and
must not be mutated concurrently. An `Integrator` cannot be shared between
threads: give each thread its own.

TIFF images and masks must be single-channel (grayscale), with 8- to 64-bit
integer or float32/float64 samples; only the first page of a multi-page TIFF
is read. Colour TIFFs (RGB, RGBA, CMYK, palette) and files with extra samples
are rejected with an error that says only single-channel TIFFs are supported
and, where the decoder can read the header, names the photometric
interpretation, samples per pixel and image shape (`ValueError` in Python, a
per-file error in batches; planar colour files fail with the decoder's
"Inconsistent sizes encountered"):
detectors do not write colour images, so such a file is most likely the wrong
one. To integrate one channel of a colour image, read it with `tifffile` and
pass it as an array, e.g. `np.ascontiguousarray(rgb[::-1, :, 0], dtype=np.float64)`
(the `[::-1]` matches the up-down flip applied to TIFF paths; `tifffile`
returns planar files as `(3, rows, cols)`, so use `rgb[0, ::-1]` there).

An optional `radial_range=(min, max)` (Rust: `with_radial_range`) fixes the radial bin grid and drops values outside it, in 1D and in 2D: every 2D method uses the unified per-pixel fractional-weight `shared_grid` builder, binning onto `n_radial` equal bins between `min` and `max` (2D needs `min >= 0`), and 2D results report the bin centres in `result.radial` (Rust: `Integrator::radial_centers_2d`). 2D bins are half-open, `[min, max)`, so a value exactly at `max` is dropped, while 1D includes both limits (its step is computed from `max + 10 eps`); 1D and 2D bin centres for the same range are therefore not bit-equal. Legacy `integrate1d_histogram` always uses the automatic radial range and ignores `radial_range`.

### Fast accumulation (default)

```python
integrator = dioptrin.Integrator(
    "calibration.poni", method="supersampled", n_ss=10  # fast_math=True by default
)
result = integrator.integrate1d(data, 2000, errors=True)
integrator.set_fast_math(False)  # select strict accumulation
```

`fast_math` is enabled by default starting in 0.6.0. Set `fast_math=False`
when constructing an integrator to retain strict accumulation. Fast accumulation
uses four partial float64 sums and fused multiply-add where hardware support
is available. This changes summation order
and rounding, so results need not be bit-identical. Geometry, subpixel sampling,
CSR weights, correction formulas and Poisson propagation are unchanged. No
finite-only assumptions or global compiler fast-math flags are enabled.

The option applies to LUT-based 1D/2D integration, batches and intermediate sums used
by `MultiIntegrator`. Histogram and `azimuthal_std` retain their existing
algorithms. `fast_math` is readable as a property and can be changed with
`set_fast_math`; changing it is rejected while an asynchronous batch holds the
integrator. Calibration caches are reused when switching modes.

### Fixed and dynamic masks

Both modes retain float64 pixel-splitting weights, corrections and accumulators:

```python
integrator = dioptrin.Integrator("calibration.poni", mask_mode="fixed")
integrator.set_mask(detector_mask)

# For masks that depend on each image:
integrator.set_mask_mode("dynamic")
for image in images:
    integrator.set_mask(make_mask(image))
    result = integrator.integrate1d(image, 2000, errors=True)
```

`fixed` is the default. Fast 1D CSC execution caches active pixels and bin
normalization. The CSR path removes masked entries from a cached execution
table. Editing or clearing the mask refreshes the dependent caches; detector
geometry and original pixel weights remain available, so previously masked
pixels can be restored correctly.

`dynamic` retains a geometry-only CSC table and accumulates signal,
normalization and Poisson variance together for each image. Four private
histograms reduce dependent updates to nearby bins. Batches parallelize across
frames; direct single-image calls can parallelize over pixel ranges. With
`fast_math=False`, dynamic mode uses fused CSR to preserve strict summation
order. Sparse tables too large for compact CSC also use fused CSR.

Both policies apply to 1D/2D LUT integration and typed TIFF inputs. Histogram
and azimuthal-std algorithms retain their existing behavior. Fast arithmetic
can differ slightly with mask policy and thread count because of summation
order. Switching policy is rejected while an asynchronous batch owns the
integrator. A batch still uses one mask; dynamic mode lets callers replace it
between frame integrations and does not generate masks itself.

Compacted CSR or transposed CSC requires additional storage alongside the
original geometry table. Policy and layout switches retain valid tables and
normalization caches; mask, correction or geometry changes invalidate dependent
state. The `mask_mode` property reports the current choice. Applications
can select a policy from their enabled masking tools; Dioptrin does not infer
whether a supplied mask will change on the next image.

### Batch Processing

For processing multiple files, use the batch methods which efficiently share geometry and LUT cache:

For synchronous `batch1d` and `batch2d` calls with C-contiguous float64 NumPy arrays, image
pixels are borrowed directly until all native workers finish. This avoids an
additional full copy of the input batch. Inputs must remain unchanged during the
call and must not be mutated concurrently. Without `num_workers` and
`num_threads`, array batches run on the global Rayon pool, all frames in
parallel; configure the pool before the first integration with
`set_rayon_threads` or `RAYON_NUM_THREADS`. With either argument,
`num_workers` frames run at a time, each on its own pool of `num_threads`
Rayon threads, as for TIFF paths (the missing one resolved the same way). For
`batch2d` over large arrays, leaving both out is usually faster: only then are
frames integrated four at a time. File and asynchronous streaming paths retain ownership of
their frame buffers. Standard CSR integrations compute Poisson variance directly
from each pixel, without a full variance-image temporary. Output arrays are
allocated for each result. Histogram and azimuthal-spread paths keep their
existing temporary-buffer behavior.

Internal CSR execution tables use checked 32-bit pixel indices when possible,
with a full-width fallback for larger indices. Float64 weights and public Rust
LUT types are unchanged. Per-bin normalization is cached separately for strict
and fast accumulation, preserving each mode's reduction order. Mask and
polarization changes invalidate these denominators; geometry and grid changes
rebuild the execution table.

```python
files = ["image1.tif", "image2.tif", "image3.tif"]

# Batch 1D integration - returns list of BatchResult
results = integrator.batch1d(files, n_points=1000)
for r in results:
    if r.is_ok():
        print(f"{r.filename}: {len(r.result.intensity)} bins")
        # r.result.radial, r.result.intensity available
    else:
        print(f"{r.filename}: error - {r.error}")

# Batch 1D with error estimates
results = integrator.batch1d(files, n_points=1000, errors=True)
for r in results:
    if r.is_ok():
        # r.result.errors is now populated
        print(f"{r.filename}: {r.result.errors[:5]}")

# Batch 2D integration (a list of TIFF paths or of float64 NumPy arrays)
results = integrator.batch2d(files, n_radial=100, n_azimuthal=360)
for r in results:
    if r.is_ok():
        # r.result.intensity is a flat list [n_azimuthal * n_radial];
        # intensity_array is the same data as an (n_azimuthal, n_radial) view
        cake = r.result.intensity_array

# Batch 2D on an azimuthal sector: (min, max) edges in radians, split into
# n_azimuthal equal bins; pixels outside are left out and r.result.azimuthal
# holds the bin centres. Radial bins are the same as without an azimuthal range.
results = integrator.batch2d(
    files,
    n_radial=100,
    n_azimuthal=90,
    azimuthal_range=(0, 1.57)  # radians
)
```

### Azimuthal Brackets (Texture Analysis)

To get rows centred on chosen directions, give the half-width of a row instead
of the number of rows. The first row is centred on the start of
`azimuthal_range` (default `(0, 2*pi)`), and rows are contiguous:

```python
# 72 rows of +-2.5 degrees, centred on 0, 5, ..., 355 degrees
result = integrator.integrate2d(
    "pattern.tif", n_radial=1000, azimuthal_bracket=np.radians(2.5)
)
cake = np.array(result.intensity).reshape(result.n_azimuthal, result.n_radial)
centres = np.degrees(result.azimuthal)   # row 0 -> 0 deg, row 18 -> 90 deg
```

Give either `n_azimuthal` or `azimuthal_bracket`, not both. The span must be a
whole number of rows (`+-3.5` degrees over a full turn raises `ValueError`).
With a bracket, `azimuthal_range` is `(first centre, end)` and the end is
exclusive: `(0, np.pi/2)` with a 5 degree bracket gives centres 0, 10, ..., 80
degrees, covering -5 to 85 degrees. `batch2d`, `batch2d_iter` and
`MultiIntegrator.integrate2d` accept the same keyword.

### Streaming Batch Processing

For large batches, use streaming iterators to process results as they complete:

```python
# Stream results as they complete
for r in integrator.batch1d_iter(files, n_points=1000):
    if r.is_ok():
        process(r.result)
    # Progress tracking available on the iterator
    # (note: progress is per-result, not real-time)

# 2D streaming with all options
for r in integrator.batch2d_iter(
    files,
    n_radial=100,
    n_azimuthal=360,
    errors=True,
    azimuthal_range=(0, 3.14),
    num_workers=4,
    num_threads=2
):
    if r.is_ok():
        process(r.result)
```

### Result Types

- **`IntegrationResult`**: Unified result with optional fields
  - `radial`: Radial bin centers (1D, `MultiIntegrator` 2D, and `Integrator` 2D
    with a `radial_range` or an `azimuthal_range`; otherwise `None`)
  - `azimuthal`: Azimuthal bin centers in radians (`MultiIntegrator` 2D, and
    `Integrator` 2D with `azimuthal_range`)
  - `intensity`: Integrated intensities
  - `errors`: Error estimates (if `errors=True`)
  - `azimuthal_std`: Weighted population spread (1D, if `azimuthal_std=True`)
  - `n_radial`, `n_azimuthal`: Dimensions for reshaping 2D results
  - `radial_array`, `azimuthal_array`, `intensity_array`, `errors_array`,
    `azimuthal_std_array`: the same data as read-only float64 NumPy arrays
    (`None` when the list attribute is `None`). They are views of the
    result's own memory, so reading them copies nothing; each view keeps the
    result alive, so any one view keeps all of that result's arrays in
    memory. For 2D results `intensity_array` and `errors_array` have
    shape `(n_azimuthal, n_radial)`; the axis arrays are 1D. The list
    attributes build a new Python list on every read (milliseconds for a
    large cake), so prefer the `*_array` properties in loops; use
    `np.array(result.intensity_array)` for a writable copy.

- **`BatchResult`**: Wrapper for batch results
  - `filename`: Path of processed file
  - `result`: `IntegrationResult` or `None` if failed (the same object on
    every read)
  - `error`: Error message or `None` if successful
  - `is_ok()`, `is_err()`: Convenience methods

- **`BatchIterator`**: Streaming iterator with progress tracking
  - `total`: Total number of files
  - `completed`: Files processed so far
  - `progress`: Fraction complete (0.0 to 1.0)

### Multi-Detector Integration

Merge results from multiple detectors into a single diffraction pattern or 2D cake using `MultiIntegrator`:

```python
import dioptrin

# Create one integrator per detector with a shared radial range and unit
int1 = dioptrin.Integrator(
    "detector1.poni",
    method="pixel_split",
    unit="q_A^-1",
    radial_range=(0.5, 25.0),
)
int2 = dioptrin.Integrator(
    "detector2.poni",
    method="pixel_split",
    unit="q_A^-1",
    radial_range=(0.5, 25.0),
)

# Create multi-detector integrator
multi = dioptrin.MultiIntegrator(integrators=[int1, int2])

# Integrate — one image per detector
result = multi.integrate1d(images=[img1, img2], n_points=2000)
print(result.radial, result.intensity)

# With error estimates
result = multi.integrate1d(images=[img1, img2], n_points=2000, errors=True)

# Shared-grid 2D cake: fractional polygon splitting is the default.
result2d = multi.integrate2d(
    images=[img1, img2], n_radial=2000, n_azimuthal=360,
    errors=True, normalization="absolute",
)
# Flattened output uses azimuthal_index * n_radial + radial_index.
# Absolute scaling includes each detector's pixel area / distance squared.

# Batch processing multiple frame sets
image_sets = [[img1_a, img2_a], [img1_b, img2_b]]
results = multi.batch1d(images=image_sets, n_points=2000)
```

All integrators must share the same `unit` and `radial_range`.
See `docs/MULTI_DETECTOR.md` for full details including Rust API and pyFAI comparison.

### Thread Configuration

```python
# Configure the global Rayon pool before the first integration
dioptrin.set_rayon_threads(8)
threads = dioptrin.rayon_num_threads()

# Batch methods accept worker/thread configuration
results = integrator.batch1d(
    files,
    n_points=1000,
    num_workers=4,    # Parallel workers
    num_threads=2     # Threads per worker (for Rayon)
)
# Total threads used: num_workers * num_threads
```

### Experimental CUDA 1D and 2D integration

Fixed-mask 1D and 2D integration with all integration methods (`counting`,
`pixel_split`, `pyfai_full`, and `supersampled`) can run on an NVIDIA GPU
through explicit plans. It is experimental (excluded from semver guarantees).
Starting with `0.15.2`, prebuilt Linux (x86-64/ARM64) and Windows x64 wheels
include the `cuda` feature with embedded forward-compatible `compute_70` PTX
(Windows ARM64 wheels are CPU-only), so Volta+ GPUs with a compatible NVIDIA
display driver need no CUDA toolkit or NVRTC (NVRTC is used only as a
fallback). To build from source, run
`maturin build --release --features python,cuda`.

```python
if dioptrin.cuda_available():        # dioptrin.cuda_info() explains why not
    plan1d = integrator.prepare_cuda1d(image.shape, 2000)  # precision="f32_compensated"
    result = plan1d.integrate1d(image, errors=True)        # IntegrationResult
    results = plan1d.batch1d(frames)                       # list or 3D array

    plan2d = integrator.prepare_cuda2d(image.shape, n_radial=1000, n_azimuthal=360)
    stack_i, stack_e = plan2d.batch2d_stack(frames, errors=True)
```

Plans accept `float64`, `float32`, `uint16`, `uint32`, and `int32` frames,
page-locked buffers from `alloc_pinned_batch`, and raw HDF5 Bitshuffle+LZ4
chunks via `batch1d_bslz4` / `batch2d_bslz4` / `batch2d_bslz4_stack`. Results
agree with CPU integration within the tolerance of the chosen precision, not
bit for bit; `fast_math` and `sparse_layout` are ignored. CUDA is not fork-safe
once initialised. Without CUDA support or a usable device, `prepare_cuda*`
raises `dioptrin.CudaUnavailableError`. See the
[CUDA guide](https://dioptrin.readthedocs.io/en/latest/cuda.html) for full
details.

### Experimental Metal 1D and 2D integration (macOS)

On macOS, prebuilt wheels (Apple Silicon and Intel) include the `metal` feature
starting with `0.15.2` (build from source with
`maturin build --release --features python,metal`). Metal plans follow the same
plan pattern with `"f32_compensated"` (default) and `"f32"` precisions, Unified
Memory zero-copy on Apple Silicon (including `alloc_shared_batch`), and on-GPU
Bitshuffle+LZ4 decoding (`batch1d_bslz4`, `batch2d_bslz4`):

```python
if dioptrin.metal_available():       # dioptrin.metal_info() describes the GPU
    plan1d = integrator.prepare_metal1d(image.shape, 2000)
    results = plan1d.batch1d(frames, errors=True)

    plan2d = integrator.prepare_metal2d(image.shape, n_radial=1000, n_azimuthal=360)
    stack_i = plan2d.batch2d_stack(np.stack(frames))  # batch2d_stack takes a 3D array
```

See the [Metal guide](https://dioptrin.readthedocs.io/en/latest/metal.html) for
requirements, precision, and zero-copy details.

### Calibration, distortion fitting, and simulation

Beyond integration, Dioptrin exposes automatic 2D geometry calibration,
iterative refinement, `rot3` polarization calibration, spatial distortion
estimation, and synthetic diffraction image generation (calibration routines
take a 2D `float64` image with row 0 at the bottom):

```python
cal = dioptrin.Calibrant.builtin("CeO2")
image_f64 = np.asarray(image, dtype=np.float64)

# Zero-click 2D auto-calibration (no starting distance required)
auto = dioptrin.auto_calibrate_image(
    image_f64, cal, wavelength=0.4066e-10, pixel1=172e-6, polarization_factor=0.99
)

# Refine an existing PONI directly on an image
refined = dioptrin.refine_image(image_f64, auto.poni, cal, polarization_factor=0.99)

# Or run standalone rot3 calibration from linear X-ray polarization modulation
pol = dioptrin.calibrate_rot3_polarization(image_f64, refined.poni, cal, polarization_factor=0.99)
poni = pol.poni if pol.reliable else refined.poni

# Estimate spatial detector distortion and export a Fit2D .spline file
dist_res = dioptrin.estimate_distortion_image(image_f64, poni, cal, model="smooth_spline")
if dist_res.distortion.significant:
    spline_text = dist_res.distortion.to_fit2d_spline()

# Simulate a synthetic 2D powder diffraction frame
sim = dioptrin.simulate_diffraction(poni, cal, shape=image_f64.shape, poisson_noise=True)
```

See the [auto-calibration](https://dioptrin.readthedocs.io/en/latest/auto-calibration.html),
[polarization `rot3`](https://dioptrin.readthedocs.io/en/latest/polarization-rot3.html),
[distortion](https://dioptrin.readthedocs.io/en/latest/distortion.html), and
[simulation](https://dioptrin.readthedocs.io/en/latest/simulation.html) guides
for full Python and Rust documentation.

<!-- manual-python-end -->

## License

Dioptrin is open-source software released under the [MIT license](LICENSE).
Both the Rust library and Python wheels can be used without activation,
license keys, or expiration checks.

Install a pre-built wheel with `python -m pip install dioptrin`, or build the
Python extension from this repository with `maturin develop --release`.
Source archives are also included in new releases.

## Benchmarks

Run integration benchmarks:
```
cargo bench --bench integrate
```

Run LUT build benchmarks:
```
cargo bench --bench build
```

Further targets time the four methods side by side (`methods`), azimuthal
ranges (`azimuthal`), physical detectors (`detectors`), prepared plans and
sparse layouts (`plans`), `MultiIntegrator` (`multi`), the batch helpers
(`batch`) and the Massif peak search (`massif`). Filter by benchmark ID, e.g.
`cargo bench --bench methods -- 'methods/build1d/'`, and compare two revisions
with `python3 scripts/bench_compare.py A B`; see
[docs/benchmarks/README.md](https://github.com/CPrescher/Dioptrin/blob/main/docs/benchmarks/README.md).

## pyFAI-compatible full pixel splitting

Select `method="pyfai_full"` in Python or `IntegrationMethod::PyfaiFull`
in Rust to use approximate pyFAI full-histogram splitting for **both 1D and
2D**. The default `pixel_split` convention is unchanged. Legacy unweighted 1D
histogramming is available via `integrate1d_histogram` (`method="histogram"`
was removed in 0.16.0).

```python
ai = dioptrin.Integrator("calibration.poni", method="pyfai_full", unit="2th_deg")
pattern = ai.integrate1d(image, 2000, errors=True)
cake = ai.integrate2d(image, 2000, 360, errors=True)
```

The 1D path follows signed radial line-area integration and renormalizes
range-clipped pixels. Optional sector-aware Rust tables are available through
`lut::build_lut1d_pyfai_csr`; azimuthal bounds are radians. The 2D path reuses
the shared-grid compatibility rasterizer. Singular beam pixels use nonnegative
detector-plane fractions; negative numerical weights are discarded. This is
approximate compatibility, not bitwise reproduction of every pyFAI boundary
case. Corrections, variance propagation, CSR/CSC plans and typed-frame input
reuse the existing native execution paths.

# Experimental CUDA 1D and 2D integration

```{warning}
This feature is experimental. Its Python and Rust APIs are excluded from
semantic-versioning guarantees and may change or be removed in any release.
```

Dioptrin can integrate fixed-mask 1D patterns and 2D cakes on an NVIDIA GPU
through explicit prepared plans. Nothing else changes: `integrate1d`,
`integrate2d`, `batch1d`, `batch2d`, and every other method keep running on the
CPU, and no setting moves them to the GPU.

## Scope

- 1D and 2D fixed-mask integration (`mask_mode="fixed"`) with all integration
  methods (`counting`, `pixel_split`, `pyfai_full`, and `supersampled`),
  including `radial_range` and 2D `azimuthal_range` / `azimuthal_bracket`.
  Dynamic masks, `azimuthal_std`, and `MultiIntegrator` are not supported.
- Opt-in through `Integrator.prepare_cuda1d` (`Cuda1dPlan`) and
  `Integrator.prepare_cuda2d` (`Cuda2dPlan`).
- Prebuilt PyPI wheels for Linux (x86-64, ARM64) and Windows x64 include the
  `cuda` feature starting with `0.15.2`. Wheels without the feature (such as
  macOS or Windows ARM64) still expose every name below; `prepare_cuda1d` and
  `prepare_cuda2d` then raise `CudaUnavailableError`.

## Building from source

The `cuda` cargo feature needs only the Rust toolchain at build time: no CUDA
toolkit, `nvcc`, or GPU. The CUDA driver library is loaded at run time, and
forward-compatible `compute_70` PTX is embedded in the crate.

```sh
maturin build --release --features python,cuda   # wheel in target/wheels/
maturin develop --release --features python,cuda # into the active environment
```

Rust users enable the feature in `Cargo.toml`:

```toml
dioptrin = { version = "...", features = ["cuda"] }
```

Do not set `CUDARC_CUDA_VERSION` while building: the bindings are generated
for the CUDA 13.4 API, and that variable overrides the choice.

## Run-time requirements

- An NVIDIA display driver (`libcuda`).
- **Volta+ GPUs (compute capability 7.0 and newer):** Dioptrin ships compressed,
  forward-compatible `compute_70` PTX (`.version 8.7`, CUDA 12.8) inside the
  binary, which a compatible NVIDIA driver JIT-compiles directly on first use.
  **No CUDA toolkit or NVRTC installation is required** when the driver accepts
  the embedded PTX.
- **NVRTC fallback:** If the GPU is older than compute capability 7.0, or if
  loading the embedded PTX fails (for example on an older display driver),
  Dioptrin falls back to compiling `kernels.cu` at run time with NVRTC
  (`libnvrtc` and `libnvrtc-builtins` on `LD_LIBRARY_PATH`, or `nvrtc64_*.dll`
  on `PATH` on Windows). When NVRTC is used, the driver's CUDA version (shown
  by `nvidia-smi`) must be at least the NVRTC version, and the GPU's compute
  capability must be supported by that NVRTC (CUDA 13 requires 7.5 or newer).
  The pip wheel `nvidia-cuda-nvrtc` installs these libraries inside the Python
  environment, where the system loader does not look: add its library directory
  to `LD_LIBRARY_PATH` (`PATH` on Windows) explicitly if fallback compilation
  is needed.

The bindings target the CUDA 13.4 driver API. Kernels are loaded or compiled
the first time a device is used in a process and cached for the rest of it. A
CUDA-enabled build runs cleanly on machines without an NVIDIA GPU:
`cuda_available()` returns `False` and `prepare_cuda1d` / `prepare_cuda2d`
raise `CudaUnavailableError`.

## Python usage

### 1D integration

```python
import dioptrin
import numpy as np

print(dioptrin.cuda_info())          # build and device description, never raises
if dioptrin.cuda_available():
    ai = dioptrin.Integrator("calibration.poni", method="pyfai_full",
                             unit="2th_deg", radial_range=(1.0, 30.0))
    ai.set_mask(mask)
    plan = ai.prepare_cuda1d(image.shape, 2000)   # precision="f32_compensated"

    result = plan.integrate1d(image, errors=True)        # one frame
    results = plan.batch1d(frames)                       # list of 2D arrays
    results = plan.batch1d(np.stack(frames))             # or one 3D array
```

### 2D cake integration

```python
if dioptrin.cuda_available():
    plan2d = ai.prepare_cuda2d(
        image.shape, n_radial=1000, n_azimuthal=360,
        # optional: azimuthal_range=(-np.pi, np.pi); or replace n_azimuthal with azimuthal_bracket=...
        precision="f32_compensated",
    )
    cake = plan2d.integrate2d(image, errors=True)         # IntegrationResult
    cakes = plan2d.batch2d(frames, errors=True)           # list[IntegrationResult]

    # Direct contiguous 3D NumPy stack (n_frames, n_azimuthal, n_radial):
    stack_i, stack_e = plan2d.batch2d_stack(frames, errors=True)
```

### Pinned DMA and on-GPU Bitshuffle+LZ4 decompression

- `plan.alloc_pinned_batch(n_frames, dtype="float32")` (on both `Cuda1dPlan`
  and `Cuda2dPlan`) allocates a writable 3D NumPy array `(n_frames, dim1, dim2)`
  backed by CUDA page-locked (pinned) host memory. External readers such as
  `dioptrin-io` or `h5py` (`dataset.read_direct(buf)`) can decode directly into
  it; `batch1d` / `batch2d` / `batch2d_stack` detect pinned memory automatically
  and perform zero-copy async PCIe DMA (except for `float64` inputs on `"f32"`
  / `"f32_compensated"` plans, which still stage through a CPU `float64` →
  `float32` cast).
- `Cuda1dPlan.batch1d_bslz4(chunks, dtype="uint32", *, errors=False)`,
  `Cuda2dPlan.batch2d_bslz4(...)`, and `Cuda2dPlan.batch2d_bslz4_stack(...)`
  accept a `list` or `tuple` of raw HDF5 Bitshuffle+LZ4 compressed frame chunks
  with `dtype` in `{"uint16", "uint32", "int32"}` (for example from
  `h5py.Dataset.id.read_direct_chunk` or `dioptrin-io`), decompress them on the
  GPU, and integrate the resulting frames directly in VRAM without transferring
  uncompressed pixels over PCIe.

### Plan API and behaviour

- `cuda_available(device=0)` and `cuda_info(device=0)` report whether the build
  has CUDA support and whether the device can be used. `cuda_info` returns a
  dict with keys `compiled`, `available`, `reason`, `device`, `device_name`,
  `compute_capability`, `total_memory_bytes`, `driver_version`,
  `nvrtc_version`, and `bindings_version`.
- `Integrator.prepare_cuda1d(shape, n_points, *, precision="f32_compensated", device=0, max_batch_bytes=None)`
  and `Integrator.prepare_cuda2d(shape, n_radial, n_azimuthal=None, *, azimuthal_range=None, azimuthal_bracket=None, precision="f32_compensated", device=0, max_batch_bytes=None)`
  build the lookup table on the CPU and upload it.
- Inputs are C-contiguous `float64`, `float32`, `uint16`, `uint32`, or `int32`
  arrays of the plan's shape, a list or tuple of such arrays of one dtype, or
  one C-contiguous 3D array. They are borrowed without copying for the call and
  must not be mutated concurrently; read-only arrays and `np.memmap` views are
  accepted. Integer frames are uploaded natively and converted in-register on
  the device; `float64` frames are rounded to `float32` into pinned staging
  unless the precision is `"f64"`.
- As on the CPU, the mask of an `np.ma.MaskedArray` input is ignored: only its
  data is integrated. Use `set_mask` before preparing the plan instead.
- Batch calls process frames in chunks of at most `plan.max_batch_frames` and
  fail as a whole (no per-frame errors).
- `max_batch_bytes` caps the device memory of one chunk. One frame takes
  `pixels × 4` bytes for float32 storage plus `pixels × 8` for the float64
  staging buffer (`pixels × 8` in all for `"f64"`), plus `bins × 16` for the
  results. The default is `min(1 GiB, half of the free device memory after the
  table upload)`. An explicit value is not checked against free device memory:
  a chunk that does not fit raises `RuntimeError` when a batch runs, and the
  plan stays usable with smaller calls.
- The GIL is released while preparing and integrating. A plan can be shared
  between threads; calls on one plan run one at a time.

Plan properties:

- `Cuda1dPlan`: `shape`, `n_points`, `precision`, `device`, `device_name`,
  `radial`, `max_batch_frames`, `table_entries`.
- `Cuda2dPlan`: `shape`, `n_radial`, `n_azimuthal`, `precision`, `device`,
  `device_name`, `radial` (`None` unless a radial or azimuthal range is set),
  `azimuthal` (`None` unless an azimuthal range/bracket is set),
  `max_batch_frames`, `table_entries`.

Errors:

| Condition | Exception |
| --- | --- |
| Built without the `cuda` feature, or no usable driver, PTX/NVRTC, or device | `CudaUnavailableError` (a `RuntimeError`) |
| Dynamic mask, zero bins/shape, shape not matching the mask or detector, unknown precision, budget too small | `ValueError` |
| Input dtype other than `float64`, `float32`, `uint16`, `uint32`, or `int32`, unknown `dtype` string, or mixed dtypes in one call | `TypeError` |
| Input not C-contiguous, not aligned, or of the wrong shape | `ValueError` |
| CUDA driver error at run time, such as running out of device memory | `RuntimeError` |

## Rust API

The Rust API mirrors Python under `dioptrin::integration::cuda` (re-exported
from `dioptrin::integration`):

- `cuda_info(device) -> CudaInfo`
- `Integrator::prepare_cuda1d(shape, n_points, &Cuda1dOptions) -> Result<Cuda1dPlan, CudaError>`
- `Integrator::prepare_cuda2d(shape, n_radial, n_azimuthal, azimuthal_range, &Cuda2dOptions) -> Result<Cuda2dPlan, CudaError>`
- `Cuda1dOptions` / `Cuda2dOptions`: `.with_precision(...)`, `.with_device(...)`,
  `.with_max_batch_bytes(...)`, and `.with_input_order(InputOrder::FlipVertical)`
  (applied once to CSR column indices at preparation time with zero per-frame
  overhead).
- `Cuda1dPlan`: `integrate_frame`, `integrate_frames`, `integrate_stack`,
  `integrate_bslz4`.
- `Cuda2dPlan`: `integrate_frame`, `integrate_frames`, `integrate_stack`,
  `integrate_bslz4`, plus zero-allocation slice-writing variants
  `integrate_frames_into`, `integrate_stack_into`, and `integrate_bslz4_into`.

## Precision and agreement with the CPU

`precision` selects the storage and accumulation precision on the device:

| Precision | Pixels and weights | Accumulation |
| --- | --- | --- |
| `"f32"` | `float32` | `float32` |
| `"f32_compensated"` (default) | `float32` | double-word compensated `float32` |
| `"f64"` | `float64` | `float64` |

In every mode, signal and Poisson variance sums accumulate in the selected
precision above, while bin denominators (solid angle, polarisation, mask) are
summed on the CPU in `float64` when the plan is prepared and the final
division, square root, and returned outputs are `float64`. 1D plans select warp
or block reductions; 2D plans additionally select sub-warp or 1-thread-per-bin
layouts for sparser tables.

The GPU gathers the table in its own fixed order, so its results agree with CPU
integration within the tolerance of the chosen precision, not bit for bit.
Results are deterministic, and batched calls give bit-identical results to
single-frame calls on each frame. `fast_math` and `sparse_layout` do not affect
the GPU.

## Plans are snapshots

A plan captures the integrator's mask, corrections, method, unit, and radial
range when it is prepared. Later calls such as `set_mask` or
`set_polarization_factor` do not change it; prepare a new plan instead. Device
memory is freed when the plan is dropped or garbage-collected.

## Processes

CUDA is not fork-safe once initialised. Do not fork a process after it has used
CUDA, which includes calling `cuda_info`, `cuda_available`, `prepare_cuda1d`,
or `prepare_cuda2d`. With `multiprocessing`, use the `spawn` or `forkserver`
start method, or initialise CUDA only in the child processes.

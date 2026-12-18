# Experimental Metal 1D and 2D integration (macOS)

```{warning}
This feature is experimental. Its Python and Rust APIs are excluded from
semantic-versioning guarantees and may change or be removed in any release.
```

Dioptrin can integrate fixed-mask 1D patterns and 2D cakes on macOS GPUs
(Apple Silicon and Intel Macs with Metal support) through explicit prepared
plans. Nothing else changes: `integrate1d`, `integrate2d`, `batch1d`, `batch2d`,
and every other CPU method continue to run on the CPU.

## Scope

- 1D and 2D fixed-mask integration (`mask_mode="fixed"`) with all integration
  methods (`counting`, `pixel_split`, `pyfai_full`, and `supersampled`),
  including `radial_range` and 2D `azimuthal_range` / `azimuthal_bracket`.
  Dynamic masks, `azimuthal_std`, and `MultiIntegrator` are not supported.
- Opt-in through `Integrator.prepare_metal1d` (`Metal1dPlan`) and
  `Integrator.prepare_metal2d` (`Metal2dPlan`).
- Prebuilt PyPI wheels for macOS (Apple Silicon and Intel) include the `metal`
  feature starting with `0.15.2`. Wheels on Linux and Windows still expose
  every name below; `prepare_metal1d` and `prepare_metal2d` then raise
  `MetalUnavailableError`.

## Building from source

On macOS, the `metal` cargo feature links against the system `Metal.framework`
and requires no external SDK beyond standard Xcode Command Line Tools:

```sh
maturin build --release --features python,metal   # wheel in target/wheels/
maturin develop --release --features python,metal # into the active environment
```

Rust users enable the feature in `Cargo.toml`:

```toml
dioptrin = { version = "...", features = ["metal"] }
```

On non-macOS targets, the crate still compiles with `--features metal`, and
`metal_info` reports `available: false`.

## Run-time behaviour

- On first use of a Metal device in a process, Dioptrin compiles its embedded
  Metal Shading Language (MSL) kernels at run time with `MTLMathMode::Safe`
  (disabling fast-math reassociation so error-free compensated summation stays
  exact) and caches the compiled library and compute pipelines for the process.
- On Apple Silicon Unified Memory GPUs (`has_unified_memory == True`), writable
  C-contiguous inputs (`float32`, `uint16`, `uint32`, `int32`, and `float64`
  batches), arrays allocated via `alloc_shared_batch` / `alloc_shared_bytes`,
  and non-contiguous lists of writable 2D C-contiguous arrays (using Metal
  Tier-2 argument-buffer pointer tables where supported) can be bound
  **zero-copy** without staging copies. Read-only arrays, `np.memmap` views,
  and Intel Macs without unified memory fall back to staging automatically.

## Python usage

### 1D and 2D integration

```python
import dioptrin
import numpy as np

print(dioptrin.metal_info())          # build and device description, never raises
if dioptrin.metal_available():
    ai = dioptrin.Integrator("calibration.poni", method="pyfai_full",
                             unit="2th_deg", radial_range=(1.0, 30.0))
    ai.set_mask(mask)

    plan1d = ai.prepare_metal1d(image.shape, 2000)   # precision="f32_compensated"
    result = plan1d.integrate1d(image, errors=True)
    results = plan1d.batch1d(frames, errors=True)    # list of 2D arrays or 3D array

    plan2d = ai.prepare_metal2d(image.shape, n_radial=1000, n_azimuthal=360)
    cake = plan2d.integrate2d(image, errors=True)
    frames_3d = np.stack(frames)                     # batch2d_stack requires a 3D array
    stack_i, stack_e = plan2d.batch2d_stack(frames_3d, errors=True)
```

### Zero-copy shared buffers and on-GPU Bitshuffle+LZ4

- `plan.alloc_shared_batch(n_frames, dtype="float32")` (on both `Metal1dPlan`
  and `Metal2dPlan`) allocates a page-aligned writable 3D NumPy array
  `(n_frames, dim1, dim2)` backed by a Metal shared buffer (`StorageModeShared`).
  Readers such as `dioptrin-io` or `h5py` (`dataset.read_direct(buf)`) can
  decode directly into it so the GPU reads the frames directly from unified
  memory with zero copy.
- `Metal1dPlan.batch1d_bslz4(chunks, dtype="uint32", *, errors=False)` and
  `Metal2dPlan.batch2d_bslz4(...)` accept raw HDF5 Bitshuffle+LZ4 compressed
  frame chunks (`"uint16"`, `"uint32"`, or `"int32"`), decompress them on the
  Metal GPU, and integrate them directly in GPU memory.

### Plan API and properties

- `metal_available(device=0)` and `metal_info(device=0)` report whether Metal
  support is compiled and usable (`device=0` selects the system default Metal
  GPU; non-zero ordinals are currently unavailable). `metal_info` returns a
  dict with keys `compiled`, `available`, `reason`, `device`, `device_name`,
  `has_unified_memory`, `recommended_max_working_set_size`, and
  `max_threadgroup_memory_length`.
- Accepted input dtypes: `float64`, `float32`, `uint16`, `uint32`, and `int32`
  (C-contiguous, single dtype per batch call; read-only arrays and `np.memmap`
  views are accepted). `batch1d` and `batch2d` accept a list/tuple of 2D arrays
  or a 3D array; `batch2d_stack` requires a single C-contiguous 3D NumPy array
  `(n_frames, dim1, dim2)`.
- The GIL is released while preparing and integrating. A plan can be shared
  between threads; calls on one plan run one at a time.

Plan properties:

- `Metal1dPlan`: `shape`, `n_points`, `precision`, `device`, `device_name`,
  `radial`, `max_batch_frames`, `table_entries`.
- `Metal2dPlan`: `shape`, `n_radial`, `n_azimuthal`, `precision`, `device`,
  `device_name`, `radial` (`None` unless a radial or azimuthal range is set),
  `azimuthal` (`None` unless an azimuthal range/bracket is set),
  `max_batch_frames`, `table_entries`.

Errors:

| Condition | Exception |
| --- | --- |
| Built without the `metal` feature, non-macOS platform, non-zero `device`, or Metal device/library init failure | `MetalUnavailableError` (a `RuntimeError`) |
| Dynamic mask, zero bins/shape, shape not matching the mask or detector, unknown precision or `dtype` string (`alloc_shared_batch` / `batch*_bslz4`), budget too small | `ValueError` |
| Input dtype other than `float64`, `float32`, `uint16`, `uint32`, or `int32`, mixed dtypes, wrong array dimensionality, or misaligned array | `TypeError` |
| Input not C-contiguous or of the wrong 2D/3D shape | `ValueError` |
| Metal pipeline/shader specialization or runtime execution/allocation error | `RuntimeError` |

## Rust API

The Rust API lives in `dioptrin::integration::metal` (re-exported from
`dioptrin::integration`):

- `metal_info(device) -> MetalInfo`
- `Integrator::prepare_metal1d(shape, n_points, &Metal1dOptions) -> Result<Metal1dPlan, MetalError>`
- `Integrator::prepare_metal2d(shape, n_radial, n_azimuthal, azimuthal_range, &Metal2dOptions) -> Result<Metal2dPlan, MetalError>`
- `Metal1dOptions` / `Metal2dOptions`: `.with_precision(...)`, `.with_device(...)`,
  `.with_max_batch_bytes(...)`, and `.with_input_order(InputOrder::FlipVertical)`.
- `Metal1dPlan` and `Metal2dPlan`: `integrate_frame`, `integrate_frames`,
  `integrate_stack`, `integrate_stack_into`, `integrate_bslz4`,
  `integrate_bslz4_into`, and `alloc_shared_bytes` (`MetalSharedBytes`).

Run the bundled CPU vs Metal benchmark on macOS with:

```sh
cargo run --release --features metal --example benchmark_metal
```

## Precision and agreement with the CPU

Metal Shading Language (MSL) does not support hardware `double` on macOS GPUs,
so Metal offers two storage/accumulation precisions:

| Precision | Pixels and weights | Accumulation |
| --- | --- | --- |
| `"f32"` | `float32` | `float32` |
| `"f32_compensated"` (default) | `float32` | double-word `(hi, lo)` compensated `float32` (Knuth TwoSum + FMA) |

In both modes:

- Signal and Poisson variance sums accumulate in the selected precision above,
  while bin denominators (solid angle, polarisation, mask) are summed on the
  CPU in strict `float64` during preparation, and the final division, square
  root, and returned outputs are `float64`.
- `float64` input frames are rounded to IEEE-754 `float32` (matching
  `__double2float_rn`, including zero-copy bit-exact GPU conversion on Unified
  Memory where supported).
- Results are deterministic and bit-identical between single-frame and batched
  calls. `fast_math` and `sparse_layout` do not affect the GPU.

## Plans are snapshots

A plan captures the integrator's mask, corrections, method, unit, and
radial/azimuthal range when prepared. Later changes to the `Integrator` do not
affect existing plans; prepare a new plan when geometry or mask settings change.

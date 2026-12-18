# Spatial detector distortion calibration

Real area detectors can deviate from an ideal flat, uniform pixel grid due to
fiber-optic tapers, detector bow, or small misalignments between tiles on
multi-module detectors (Pilatus, Eiger, Jungfrau). Dioptrin estimates spatial
distortion directly from calibrant ring residuals—either from extracted
`CalibrationPoints` (`estimate_distortion` / `estimate_distortion_multi`) or
iteratively from raw 2D diffraction images (`estimate_distortion_image` /
`estimate_distortion_image_multi`). Smooth 2D models (`smooth_spline`,
`radial_optical`) export directly to a Fit2D / pyFAI `.spline` file, and in
Rust all four models convert directly into a physical `Detector`
(`DistortionField::to_detector`).

## Distortion models

Select one of four model families with `model` (Python) or `DistortionModel`
(Rust):

| Model (`model=` / `DistortionModel`) | Parameterization | Typical use |
| --- | --- | --- |
| `"smooth_spline"` / `SmoothSpline` *(default)* | Regularized 2D cubic tensor-product B-spline displacement field $(\delta d_1, \delta d_2)$ on a `grid_ny × grid_nx` control grid (default `8 × 8`, bending-energy weight `smoothness`). | General smooth warps (CCD / fiber-optic tapers, image plates); exports directly to Fit2D `.spline`. |
| `"radial_optical"` / `RadialOptical` | Radial pincushion/barrel polynomials ($r^3, r^5, \dots$ up to `max_order` in `3..=7`, default `5`) plus low-order anisotropic harmonic terms. | Optical lens and taper distortions with few parameters. |
| `"bow_z"` / `BowZ` | Smooth out-of-plane detector curvature $\delta z(d_1, d_2)$ in metres (polynomials of total degree `2..=max_degree`, default `3`, excluding piston/tilt which are degenerate with `distance, rot1, rot2`). | Bowed or curved detector panels. |
| `"per_module"` / `PerModule` | Per-tile rigid shifts $(\Delta d_1, \Delta d_2)$ for a regular module grid (`module_height`, `module_width`, `gap_height`, `gap_width`), with optional out-of-plane `fit_z` ($\Delta z$) and in-plane rotation `fit_rotation` ($\Delta\theta_z$ around each module center). | Multi-module hybrid pixel detectors (Pilatus, Eiger, Jungfrau). |

## Fitting strategy and overfitting guard

- **Alternating PONI refinement (`refine_poni=True` default):** alternates
  distortion fitting with rigid PONI re-refinement so `(distance, poni1, poni2,
  rot1, rot2)` absorb all rigid modes (`rot3` is always kept fixed).
  `SmoothSpline` and `PerModule` (`fit_rotation=True`) include global
  rigid-body rotation gauge stabilization so unconstrained rotational drift is
  prevented.
- **Huber IRLS (`huber_c_px=1.5`):** down-weights outlier ring picks robustly.
- **k-fold cross-validation (`cv_folds=5`):** computes out-of-sample `cv_rms_px`
  and sets `significant` (`bool`) only when cross-validation ran and both
  out-of-sample and in-sample RMS improve meaningfully, so an undistorted
  detector is flagged as not significantly distorted rather than overfitted.
- **Iterative image re-picking (`estimate_distortion_image*`):** runs
  `n_passes` (default `3`) alternating distortion-guided ring re-picking and
  fitting, projecting rings through the current `DistortionField` on later
  passes so outer rings with large ($> 4\,\text{px}$) distortion stay centered
  inside the radial search window.
- **Multi-exposure joint fits (`*_multi`):** jointly fit one shared detector
  distortion field across exposures taken at different beam centers, distances,
  tilts, or wavelengths (recommended when fitting `per_module` rotations or
  disentangling tangential distortion modes).

## Python usage

### Iterative image-based distortion estimation

```python
import dioptrin

cal = dioptrin.Calibrant.builtin("CeO2")

# Single exposure (default smooth 8x8 cubic B-spline)
img_res = dioptrin.estimate_distortion_image(
    image,
    poni=poni_dict,
    calibrant=cal,
    mask=mask,
    model="smooth_spline",
    grid_nx=8,
    grid_ny=8,
    n_passes=3,
)

dist = img_res.distortion
print(
    f"RMS: {dist.rms_before_px:.3f} -> {dist.rms_after_px:.3f} px "
    f"(CV {dist.cv_rms_px:.3f} px, significant={dist.significant})"
)

if dist.significant:
    # Export a Fit2D / pyFAI-compatible .spline file
    # (supported for "smooth_spline" and "radial_optical"; raises ValueError
    # for 3D / discontinuous "bow_z" and "per_module" models):
    with open("detector.spline", "w", encoding="utf-8") as f:
        f.write(dist.to_fit2d_spline())

    # Or inspect dense displacement / out-of-plane maps (dim1, dim2):
    dd1, dd2 = dist.displacement_grid()
    dz = dist.dz_grid()
```

### Multi-exposure per-module alignment (shifts, rotations, and $z$)

```python
multi_res = dioptrin.estimate_distortion_image_multi(
    observations=[
        (image_pos1, poni1, cal, mask),
        (image_pos2, poni2, cal, mask),
    ],
    model="per_module",
    module_height=195,
    module_width=487,
    gap_height=17,
    gap_width=7,
    fit_rotation=True,  # per-module in-plane rotation rot_rad
    fit_z=True,         # per-module out-of-plane offset dz_m
)

for mod in multi_res.distortion.module_offsets:
    print(
        f"module ({mod['row_index']}, {mod['col_index']}): "
        f"dd1={mod['dd1_px']:+.3f} px, dd2={mod['dd2_px']:+.3f} px, "
        f"rot={mod['rot_rad']:+.5f} rad, dz={mod['dz_m'] * 1e6:+.1f} um"
    )
```

If you already have `CalibrationPoints` (for instance from `extract_ring_peaks`
or manual peak picking), call `dioptrin.estimate_distortion(points, shape, poni,
calibrant, ...)` or `dioptrin.estimate_distortion_multi(observations, shape,
...)`.

## Rust usage

```rust
use std::sync::Arc;
use dioptrin::calibration::{
    Calibrant, DistortionImageOptions, DistortionModel, DistortionOptions,
    estimate_distortion_image,
};
use dioptrin::geometry::Geometry;

let cal = Calibrant::builtin("CeO2")?;
let opts = DistortionImageOptions {
    distortion: DistortionOptions {
        model: DistortionModel::SmoothSpline {
            grid_nx: 8,
            grid_ny: 8,
            smoothness: 1.0,
        },
        ..Default::default()
    },
    n_passes: 3,
    ..Default::default()
};

let res = estimate_distortion_image(
    &frame.data,
    frame.dim1,
    frame.dim2,
    None,
    &poni,
    &cal,
    &opts,
)?;

if res.distortion.significant {
    // Convert directly into a physical `Detector` for integration & refinement
    // (`SmoothSpline` / `RadialOptical` attach a Fit2D spline; `BowZ` /
    // `PerModule` populate exact 3D `PixelMap::Corners`):
    let detector = res.distortion.field.to_detector(
        frame.dim1,
        frame.dim2,
        res.distortion.poni.pixel1,
        res.distortion.poni.pixel2,
        None,
    )?;
    let geom = Geometry::new(frame.dim1, frame.dim2, res.distortion.poni.clone())
        .with_detector(Arc::new(detector))?;

    // Or serialize `SmoothSpline` / `RadialOptical` as a Fit2D `.spline` file:
    let spline = res.distortion.field.to_spline(
        frame.dim1,
        frame.dim2,
        res.distortion.poni.pixel1,
        res.distortion.poni.pixel2,
    )?;
    let spline_text = spline.to_fit2d_string();
}
```

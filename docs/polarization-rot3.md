# Polarization `rot3` calibration

Standard Bragg-ring $2\theta$ calibration determines `(distance, poni1, poni2,
rot1, rot2)`, but leaves the in-plane detector rotation `rot3` completely
unconstrained because $2\theta$ is invariant under rotations around the incident
beam. On linearly polarized synchrotron beamlines, however, the scattering
intensity varies azimuthally as

$$P(2\theta, \chi_0) = \frac{1}{2}\left(1 + \cos^2 2\theta - f_p \cos(2(\chi_0 - \text{rot}_3))\,\sin^2 2\theta\right),$$

where $\chi_0$ is the detector azimuth evaluated at $\text{rot}_3 = 0$ (Dioptrin's
geometry azimuth already subtracts $\text{rot}_3$) and $f_p \in [-1, 1]$ is the
linear polarization factor (`polarization_factor`, e.g. `0.99` for a horizontal
synchrotron beam). Dioptrin's `calibrate_rot3_polarization` recovers `rot3`
directly from this azimuthal modulation—wrapped into $(-\pi/2, \pi/2]$ because
linear polarization is $\pi$-periodic.

## Signal sources and automatic fallback

`calibrate_rot3_polarization` supports three `source` modes:

- **`"auto"` (default / `PolarizationRot3Source::Auto`)**: fits the azimuthal
  intensity modulation along calibrant powder rings first (fast and immune to
  diffuse dark-pedestal bias when rings are smooth), and **automatically falls
  back to between-rings diffuse scattering** when the ring fit fails quality
  gates (for example on spotty / coarse-grained powder frames).
- **`"rings"` (`PolarizationRot3Source::Rings`)**: uses only calibrant powder
  rings above `min_tth_deg` (default `5°`, where $\sin^2 2\theta$ becomes
  measurable).
- **`"diffuse"` (`PolarizationRot3Source::Diffuse`)**: uses only radial $2\theta$
  bands between calibrant rings, which remain smooth even when Bragg rings are
  heavily spotted.

In every mode, intensities are solid-angle corrected before fitting the
$\cos(2\chi)$ and $\sin(2\chi)$ harmonics, and an explicit quality gate sets
`reliable = True` only when all three checks pass:

- Wald detection significance `modulation_snr >= 5.0`
- Delta-method $1\sigma$ uncertainty `uncertainty_rad <= 3.5°`
- Amplitude consistency `0.5 <= fitted_polarization_ratio <= 1.5`

## Python usage

`calibrate_rot3_polarization` works after any calibration workflow—manual peak
picking + `refine`, `auto_calibrate`, `auto_calibrate_image`, `refine_image`, or
a loaded `.poni` dict:

```python
import numpy as np
import dioptrin

cal = dioptrin.Calibrant.builtin("CeO2")

# Standalone call on a calibrated PONI dict and 2D float64 image
pol = dioptrin.calibrate_rot3_polarization(
    image,                    # 2D float64 NumPy array (row 0 at bottom)
    poni=poni_dict,
    calibrant=cal,
    polarization_factor=0.99, # known linear polarization in [-1, 1]
    mask=mask,                # optional 2D bool mask (True = masked)
    source="auto",            # "auto", "rings", or "diffuse"
)

if pol.reliable:
    print(
        f"rot3 = {np.degrees(pol.rot3):.2f} ± {np.degrees(pol.uncertainty_rad):.2f} deg "
        f"(SNR={pol.modulation_snr:.1f}, source={pol.source_used})"
    )
    calibrated_poni = pol.poni  # copy of input PONI with rot3 updated
```

You can also run `rot3` calibration automatically at the end of
`auto_calibrate_image` or `refine_image` by passing `polarization_factor=0.99`
(active whenever `|polarization_factor| >= 0.05`). Both update `poni["rot3"]`
only when the fit passes the reliability gates; `refine_image` additionally
exposes the full `PolarizationRot3Result` on `refined.rot3_calibration`.

## Rust usage

```rust
use dioptrin::calibration::{
    Calibrant, PolarizationRot3Options, PolarizationRot3Source,
    calibrate_rot3_polarization,
};

let opts = PolarizationRot3Options {
    source: PolarizationRot3Source::Auto,
    // Optional: attach a physical `Arc<Detector>` for distorted/oriented maps.
    detector: None,
    ..Default::default()
};

let pol = calibrate_rot3_polarization(
    &frame.data,
    frame.dim1,
    frame.dim2,
    None, // optional mask: Option<&[bool]>
    &poni,
    &cal,
    0.99,
    &opts,
)?;

if pol.reliable {
    println!(
        "rot3 = {:.2} ± {:.2} deg (SNR {:.1}, {:?})",
        pol.rot3_rad.to_degrees(),
        pol.uncertainty_rad.to_degrees(),
        pol.modulation_snr,
        pol.source_used,
    );
}
```

## Key options

| Option (Python / Rust) | Default | Effect |
| --- | --- | --- |
| `polarization_factor` | `0.99` *(Python)* | Known linear X-ray polarization factor in `[-1, 1]` (`\|P\| >= 0.05` required). |
| `source` | `"auto"` / `Auto` | `"auto"` (rings with diffuse fallback), `"rings"`, or `"diffuse"`. |
| `n_az_bins` | `72` | Azimuthal bins around $[-\pi, \pi]$ per ring or diffuse band ($5^\circ$/bin). |
| `min_tth_deg` / `min_tth_rad` | `5.0°` | Minimum $2\theta$ for `"rings"` (lower angles have negligible $\sin^2 2\theta$ modulation; `"diffuse"` uses an adaptive radial floor). |
| `max_rings` | `32` | Maximum number of calibrant rings above `min_tth` to inspect for `"rings"` (`"diffuse"` uses 48 radial bands). |
| `ring_half_width_rad` | `None` (auto) | Fixed radial band half-width in radians; `None` scales with local pixel angular size. |
| `min_samples_per_ring` | `12` | Minimum unmasked azimuthal bins required per ring/band. |
| `min_total_samples` | `24` | Minimum total `(ring/band, azimuth)` samples across all rings/bands. |
| `detector` *(Rust)* | `None` | Optional `Arc<Detector>` for distorted, oriented, or transformed detectors. |

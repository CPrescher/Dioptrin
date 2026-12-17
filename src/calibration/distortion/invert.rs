//! Fixed-point pixel inversion for [`DistortionField`] and physical [`Detector`] maps.

use crate::detector::{Detector, forward_delta, forward_grid_point};
use crate::geometry::math::TrigonometricConstants;
use crate::poni::Poni;

use super::{DistortionField, tth_sensitivities};

/// Projects an out-of-plane shift `dz` (metres) into an equivalent in-plane
/// pixel shift `(dz_d1, dz_d2)` along the local `∇2θ` gradient.
pub(super) fn dz_pixel_shift(
    poni: &Poni,
    tc: &TrigonometricConstants,
    d1: f64,
    d2: f64,
    dz: f64,
) -> Option<(f64, f64)> {
    if !dz.is_finite() {
        return None;
    }
    let shift = if dz.abs() > 0.0 {
        let (g1, g2, gz) = tth_sensitivities(poni, tc, d1, d2);
        let g2_norm = g1 * g1 + g2 * g2;
        if g2_norm.is_finite() && g2_norm > 1e-24 {
            let s = (gz * dz) / g2_norm;
            (s * g1, s * g2)
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };
    (shift.0.is_finite() && shift.1.is_finite()).then_some(shift)
}

/// Solves a 2D fixed-point pixel inversion via up to 8 damped iterations,
/// verifying final residual (`<= 0.25 px`) and total shift (`<= max_shift_px`).
///
/// `eval` returns `((step1, step2), (res1, res2))`, where `(step1, step2)` is
/// the fixed-point update delta and `(res1, res2)` is the final forward-check
/// residual vector (kept separate so floating-point summation order matches the
/// original evaluators bit-for-bit).
fn solve_damped_fixed_point(
    (d1_init, d2_init): (f64, f64),
    max_shift_px: f64,
    eval: impl Fn(f64, f64) -> Option<((f64, f64), (f64, f64))>,
) -> Option<(f64, f64)> {
    const DAMP: f64 = 0.7;
    let mut d1 = d1_init;
    let mut d2 = d2_init;
    for _ in 0..8 {
        let ((err1, err2), _) = eval(d1, d2)?;
        d1 += DAMP * err1;
        d2 += DAMP * err2;
        if err1.hypot(err2) < 1e-3 {
            break;
        }
    }
    let (_, (res1, res2)) = eval(d1, d2)?;
    let residual = res1.hypot(res2);
    let shift = (d1 - d1_init).hypot(d2 - d2_init);
    if residual > 0.25 || shift > max_shift_px {
        return None;
    }
    Some((d1, d2))
}

/// Invert a [`DistortionField`] at an ideal undistorted pixel coordinate
/// `(d1_ideal, d2_ideal)` via damped fixed-point iterations, returning the
/// observed detector pixel `(d1, d2)` where the distorted ring physically lands.
///
/// Returns `None` if the displacement is non-finite, fails to converge within
/// `0.25 px` (e.g. bouncing across a `PerModule` gap), or exceeds `max_shift_px`
/// (guarding against wild polynomial extrapolation in unobserved corners).
pub(crate) fn invert_distortion_pixel(
    field: &DistortionField,
    poni: &Poni,
    tc: &TrigonometricConstants,
    d1_ideal: f64,
    d2_ideal: f64,
    max_shift_px: f64,
) -> Option<(f64, f64)> {
    solve_damped_fixed_point((d1_ideal, d2_ideal), max_shift_px, |d1, d2| {
        let (dd1, dd2) = field.displacement_px(d1, d2);
        if !dd1.is_finite() || !dd2.is_finite() {
            return None;
        }
        let (dz_d1, dz_d2) = dz_pixel_shift(poni, tc, d1, d2, field.dz_m(d1, d2))?;
        let step = (d1_ideal - dd1 - dz_d1 - d1, d2_ideal - dd2 - dz_d2 - d2);
        let res = (d1 + dd1 + dz_d1 - d1_ideal, d2 + dd2 + dz_d2 - d2_ideal);
        Some((step, res))
    })
}

/// Invert a physical [`Detector`] mapping (`.spline`, `PixelMap::Corners`,
/// `PixelMap::Separable`, `PixelMap::Transformed`, or non-identity orientation)
/// at an ideal flat-detector pixel coordinate `(d1_ideal, d2_ideal)` via damped
/// fixed-point iterations.
///
/// Returns the observed detector pixel `(d1, d2)` whose physical position
/// `det.position([dim1, dim2], d1 + 0.5, d2 + 0.5)` produces the same `2θ` as
/// the ideal flat pixel `(d1_ideal, d2_ideal)`. Returns `None` if the mapping
/// is non-finite, fails to converge within `0.25 px`, or shifts beyond
/// `max_shift_px`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn invert_detector_pixel(
    det: &Detector,
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    tc: &TrigonometricConstants,
    d1_ideal: f64,
    d2_ideal: f64,
    max_shift_px: f64,
) -> Option<(f64, f64)> {
    let op = det.position_transform();
    let [base_p1, base_p2] = det.base_effective_pixels([dim1, dim2]);
    let inv_base_p1 = 1.0 / base_p1;
    let inv_base_p2 = 1.0 / base_p2;
    let slow_ideal = (d1_ideal + 0.5) * poni.pixel1;
    let fast_ideal = (d2_ideal + 0.5) * poni.pixel2;
    let (r_init, c_init) = forward_grid_point(
        op,
        [dim1, dim2],
        slow_ideal * inv_base_p1,
        fast_ideal * inv_base_p2,
    );
    let poni_base = Poni {
        pixel1: base_p1,
        pixel2: base_p2,
        distance: poni.distance,
        poni1: poni.poni1,
        poni2: poni.poni2,
        rot1: poni.rot1,
        rot2: poni.rot2,
        rot3: poni.rot3,
        spline_file: String::new(),
        wavelength: poni.wavelength,
    };

    solve_damped_fixed_point((r_init - 0.5, c_init - 0.5), max_shift_px, |r, c| {
        let pos = det.position([dim1, dim2], r + 0.5, c + 0.5);
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return None;
        }
        let r_eff = pos[1] * inv_base_p1 - 0.5;
        let c_eff = pos[2] * inv_base_p2 - 0.5;
        let (dz_b1, dz_b2) = dz_pixel_shift(&poni_base, tc, r_eff, c_eff, pos[0])?;
        let eb1 = (slow_ideal - pos[1]) * inv_base_p1 - dz_b1;
        let eb2 = (fast_ideal - pos[2]) * inv_base_p2 - dz_b2;
        let err = forward_delta(op, eb1, eb2);
        Some((err, err))
    })
}

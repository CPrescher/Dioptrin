//! Step 5: Exact ray-plane ring projection, 2D ring-profile peak extraction,
//! and iterative 2D sub-pixel refinement.

use std::f64::consts::PI;
use std::sync::Arc;

use crate::detector::{Detector, DetectorTransform, forward_delta};
use crate::poni::Poni;

use super::super::calibrant::Calibrant;
use super::super::distortion;
use super::super::refinement::{
    CalibrationOptions, CalibrationPoints, CalibrationResult, Loss, refine,
};
use super::preprocess::LocalNoiseGrid;
use super::radial_profile::RadialProfile1D;
use super::{
    AutoCalibrateImageOptions, PixelWarp, count_supported_rings, make_geometry, rotation_matrix,
};

// ---------- Step 5: Exact ray-plane ring projection + 2D sub-pixel refinement ----------

/// Exact detector pixel `(d1, d2)` where the Debye-Scherrer cone `(tth, phi)`
/// intersects the detector plane for the given `Poni`.
#[inline]
pub(super) fn project_ring_pixel(poni: &Poni, tth: f64, phi: f64) -> Option<(f64, f64)> {
    let (st, ct) = tth.sin_cos();
    let (sp, cp) = phi.sin_cos();
    let ux = st * cp;
    let uy = st * sp;
    let uz = ct;

    let r = rotation_matrix(poni);

    // Detector-frame ray direction q = R^T * u.
    let q1 = r[0][0] * ux + r[1][0] * uy + r[2][0] * uz;
    let q2 = r[0][1] * ux + r[1][1] * uy + r[2][1] * uz;
    let q3 = r[0][2] * ux + r[1][2] * uy + r[2][2] * uz;

    if q3 <= 1e-6 {
        return None;
    }
    let t = poni.distance / q3;
    let p1 = t * q1;
    let p2 = t * q2;
    let d1 = (p1 + poni.poni1) / poni.pixel1 - 0.5;
    let d2 = (p2 + poni.poni2) / poni.pixel2 - 0.5;
    if d1.is_finite() && d2.is_finite() {
        Some((d1, d2))
    } else {
        None
    }
}

#[inline]
fn sample_bilinear_valid(
    image: &[f64],
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    d1: f64,
    d2: f64,
) -> Option<f64> {
    if d1 < 0.0 || d2 < 0.0 {
        return None;
    }
    let i0 = d1.floor() as usize;
    let j0 = d2.floor() as usize;
    if i0 + 1 >= dim1 || j0 + 1 >= dim2 {
        return None;
    }
    let idx00 = i0 * dim2 + j0;
    let idx01 = idx00 + 1;
    let idx10 = idx00 + dim2;
    let idx11 = idx10 + 1;
    if !(valid[idx00] && valid[idx01] && valid[idx10] && valid[idx11]) {
        return None;
    }
    let fy = d1 - i0 as f64;
    let fx = d2 - j0 as f64;
    let top = image[idx00] * (1.0 - fx) + image[idx01] * fx;
    let bot = image[idx10] * (1.0 - fx) + image[idx11] * fx;
    Some(top * (1.0 - fy) + bot * fy)
}

/// Estimate median ring FWHM (in isotropic pixels) from the strongest peaks of
/// a 1D radial SNR profile, used to auto-adapt the 2D ring search half-width.
pub(super) fn estimate_profile_fwhm_px(profile: &RadialProfile1D) -> Option<f64> {
    let n = profile.snr.len();
    let mut widths: Vec<f64> = Vec::new();
    for &(r_pk, peak_snr) in profile.peaks_r.iter().take(8) {
        let center = r_pk.round() as usize;
        if center == 0 || center + 1 >= n || peak_snr <= 0.0 {
            continue;
        }
        let half = 0.5 * profile.snr[center].max(peak_snr);
        let mut lo = center;
        while lo > 0 && profile.snr[lo] > half && (center - lo) < 30 {
            lo -= 1;
        }
        let mut hi = center;
        while hi + 1 < n && profile.snr[hi] > half && (hi - center) < 30 {
            hi += 1;
        }
        let w = (hi - lo) as f64;
        if (1.0..50.0).contains(&w) {
            widths.push(w);
        }
    }
    if widths.is_empty() {
        return None;
    }
    widths.sort_by(|a, b| a.total_cmp(b));
    Some(widths[widths.len() / 2])
}

/// Sample sub-pixel ring maxima along azimuthal sectors for each visible
/// calibrant ring predicted by `poni`, using the background-subtracted residual.
pub(super) fn extract_ring_peaks_2d(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    calibrant: &Calibrant,
    half_width_px: usize,
    n_az: usize,
    max_rings: usize,
    max_ring_index: usize,
    detector: Option<&Arc<Detector>>,
) -> (CalibrationPoints, usize) {
    extract_ring_peaks_2d_with_tangent(
        residual,
        noise,
        sigma_r,
        valid,
        dim1,
        dim2,
        poni,
        calibrant,
        half_width_px,
        n_az,
        max_rings,
        max_ring_index,
        0,
        detector.map(|d| PixelWarp::Detector(d.as_ref())),
    )
}

/// Scan one azimuthal sector along the ring arc around `(d1, d2)` for a
/// standout unsaturated Bragg spot and, if found, return its 2D sub-pixel
/// center `(d1, d2)`. Uses a fast circular-arc tangent expansion with zero
/// trig calls and stack-only buffers. Returns `None` on smooth continuous
/// rings (so the caller keeps the uniform sector-center ray), on single-pixel
/// zingers, or when a candidate touches masked / saturated pixels.
fn try_lock_sector_spot(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    d1: f64,
    d2: f64,
    u1: f64,
    u2: f64,
    dphi: f64,
    r_ring_px: f64,
    w_eff: usize,
    margin: f64,
) -> Option<(f64, f64)> {
    let arc_px = r_ring_px * dphi;
    if arc_px < 6.0 || w_eff < 2 || r_ring_px < 20.0 {
        return None;
    }
    let n_sub = (((0.86 * arc_px) / 2.0).round().clamp(3.0, 23.0) as usize) | 1;
    let half_arc = 0.43 * arc_px;
    let step_arc = (2.0 * half_arc) / (n_sub - 1) as f64;
    let w_scan = w_eff.min(3) as isize;
    let inv_2r = 0.5 / r_ring_px;
    let t1 = -u2;
    let t2 = u1;

    let mut sub_vals = [0.0_f64; 23];
    let mut n_valid = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut best_cand: Option<(f64, f64, f64, f64, f64)> = None; // (p1, p2, lu1, lu2, s_peak)

    for j in 0..n_sub {
        let td = -half_arc + (j as f64) * step_arc;
        let sag = td * td * inv_2r;
        let p1 = d1 + td * t1 - sag * u1;
        let p2 = d2 + td * t2 - sag * u2;
        if p1 < margin
            || p2 < margin
            || p1 > (dim1 as f64 - 1.0 - margin)
            || p2 > (dim2 as f64 - 1.0 - margin)
        {
            continue;
        }
        // Local unit radial rotated by small angle td / r_ring_px (no trig).
        let ang = td / r_ring_px;
        let lu1_raw = u1 + ang * t1;
        let lu2_raw = u2 + ang * t2;
        let inv_n = 1.0 / lu1_raw.hypot(lu2_raw);
        let lu1 = lu1_raw * inv_n;
        let lu2 = lu2_raw * inv_n;

        // Require all radial taps in [-w_scan, +w_scan] to be valid so
        // saturated spot cores and detector gaps are skipped.
        let mut ray_best_v = f64::NEG_INFINITY;
        let mut ray_best_s = 0.0_f64;
        let mut ray_ok = true;
        for s in -w_scan..=w_scan {
            let sd = s as f64;
            match sample_bilinear_valid(residual, valid, dim1, dim2, p1 + sd * lu1, p2 + sd * lu2) {
                Some(v) => {
                    if v > ray_best_v {
                        ray_best_v = v;
                        ray_best_s = sd;
                    }
                }
                None => {
                    ray_ok = false;
                    break;
                }
            }
        }
        if !ray_ok {
            continue;
        }
        sub_vals[n_valid] = ray_best_v;
        n_valid += 1;
        if ray_best_v > best_v {
            best_v = ray_best_v;
            best_cand = Some((p1, p2, lu1, lu2, ray_best_s));
        }
    }

    if n_valid < 3 {
        return None;
    }
    let (bp1, bp2, lu1, lu2, s_init) = best_cand?;
    let valid_slice = &mut sub_vals[..n_valid];
    let mid = n_valid / 2;
    valid_slice.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let sec_med = valid_slice[mid];
    let (m_loc, s_loc) = noise.at(bp1, bp2);

    // Only lock onto the sector peak when it is a standout Bragg spot
    // (smooth continuous rings stay on the uniform sector-center ray).
    if (best_v - m_loc) < 5.0 * s_loc || (best_v - m_loc) <= 3.0 * (sec_med - m_loc).max(s_loc) {
        return None;
    }

    // Refine tangent position along a 7-tap 1 px strip through the candidate
    // spot; require all 7 taps valid (rejecting halos next to saturated cores)
    // and at least one adjacent tap >= 25% of peak excess (rejecting 1-px zingers).
    let lt1 = -lu2;
    let lt2 = lu1;
    let c1 = bp1 + s_init * lu1;
    let c2 = bp2 + s_init * lu2;
    let mut t_vals = [0.0_f64; 7];
    let mut best_ti = 3usize;
    let mut best_tv = f64::NEG_INFINITY;
    for (ti, slot) in t_vals.iter_mut().enumerate() {
        let td = (ti as isize - 3) as f64;
        let v = sample_bilinear_valid(residual, valid, dim1, dim2, c1 + td * lt1, c2 + td * lt2)?;
        *slot = v;
        if v > best_tv {
            best_tv = v;
            best_ti = ti;
        }
    }
    if best_ti == 0 || best_ti == 6 {
        return None;
    }
    let tm = t_vals[best_ti - 1];
    let t0 = t_vals[best_ti];
    let tp = t_vals[best_ti + 1];
    let peak_excess = t0 - m_loc;
    if peak_excess < 5.0 * s_loc
        || ((tm - m_loc) < 0.25 * peak_excess && (tp - m_loc) < 0.25 * peak_excess)
    {
        return None;
    }
    let tden = tm - 2.0 * t0 + tp;
    let tsub = if tden.abs() > 1e-12 {
        (0.5 * (tm - tp) / tden).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let t_off = (best_ti as isize - 3) as f64 + tsub;

    // Full single-ray radial refinement through the snapped spot center.
    let sc1 = bp1 + t_off * lt1;
    let sc2 = bp2 + t_off * lt2;
    let w = w_eff.min(16) as isize;
    let mut r_line = [0.0_f64; 33];
    let mut r_len = 0usize;
    let mut r_best_idx = 0usize;
    let mut r_best_v = f64::NEG_INFINITY;
    let mut r_min_v = f64::INFINITY;
    for s in -w..=w {
        let sd = s as f64;
        let v = sample_bilinear_valid(residual, valid, dim1, dim2, sc1 + sd * lu1, sc2 + sd * lu2)?;
        if v > r_best_v {
            r_best_v = v;
            r_best_idx = r_len;
        }
        if v < r_min_v {
            r_min_v = v;
        }
        r_line[r_len] = v;
        r_len += 1;
    }
    if r_len < 5
        || r_best_idx == 0
        || r_best_idx + 1 >= r_len
        || (r_best_v - m_loc) < 5.0 * s_loc
        || (r_best_v - r_min_v) < 3.0 * s_loc
    {
        return None;
    }
    let rm = r_line[r_best_idx - 1];
    let r0 = r_line[r_best_idx];
    let rp = r_line[r_best_idx + 1];
    let rden = rm - 2.0 * r0 + rp;
    let rsub = if rden.abs() > 1e-12 {
        (0.5 * (rm - rp) / rden).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let s_final = (r_best_idx as isize - w) as f64 + rsub;
    Some((sc1 + s_final * lu1, sc2 + s_final * lu2))
}

/// Like [`extract_ring_peaks_2d`], with optional azimuthal tangent averaging
/// (`2 * tangent_half_px + 1` parallel rays spaced 1.5 px along the ring
/// tangent) to boost faint outer-ring SNR by `√(n_taps)` without radial blur,
/// and per-sector Bragg-spot locking on spotty rings.
pub(super) fn extract_ring_peaks_2d_with_tangent(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    _sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    poni: &Poni,
    calibrant: &Calibrant,
    half_width_px: usize,
    n_az: usize,
    max_rings: usize,
    max_ring_index: usize,
    tangent_half_px: usize,
    warp: Option<PixelWarp<'_>>,
) -> (CalibrationPoints, usize) {
    let tc_warp = warp.map(|_| crate::geometry::math::TrigonometricConstants::new(poni));
    let (det_op, base_p1, base_p2) = match warp {
        Some(PixelWarp::Detector(det)) => {
            let [bp1, bp2] = det.base_effective_pixels([dim1, dim2]);
            (det.position_transform(), bp1, bp2)
        }
        _ => (DetectorTransform::Identity, poni.pixel1, poni.pixel2),
    };
    let tth_list = calibrant.two_theta_rad(poni.wavelength);
    // Precompute local angular spacing to nearest neighboring calibrant ring so
    // the radial search window never jumps onto an adjacent overlapping ring.
    // Include one ring past `max_ring_index` so the last ring sees its outer neighbor.
    let valid_tths: Vec<f64> = tth_list
        .iter()
        .take(max_ring_index.saturating_add(1))
        .flatten()
        .copied()
        .filter(|t| t.is_finite() && *t > 1e-4 && *t < PI * 0.99)
        .collect();
    let mut pts = CalibrationPoints::new();
    let mut n_rings_with_pts = 0usize;
    let margin = (half_width_px + (tangent_half_px * 2) + 2) as f64;
    let mut line = Vec::with_capacity(2 * half_width_px + 1);

    for (ring_k, opt_tth) in tth_list.iter().enumerate().take(max_ring_index) {
        if n_rings_with_pts >= max_rings {
            break;
        }
        let tth = match opt_tth {
            Some(t) if t.is_finite() && *t > 1e-4 && *t < PI * 0.99 => *t,
            _ => continue,
        };
        let local_spacing_rad = valid_tths
            .iter()
            .filter_map(|&other| {
                let d = (other - tth).abs();
                (d > 1e-6).then_some(d)
            })
            .fold(f64::INFINITY, f64::min);
        let mut ring_pts = 0usize;
        let ring_first_idx = pts.len();
        // Adaptive arc-length sampling: keep roughly constant pixel spacing
        // along outer rings so clipped high-2θ corner arcs receive plenty of
        // points instead of being starved by equal-azimuth sampling.
        let r_ref = (0.25 * dim1.max(dim2) as f64).max(64.0);
        let r_ring_px = (poni.distance / base_p1.min(base_p2)) * tth.min(PI * 0.48).tan();
        let n_az_min = n_az.min(360) as f64;
        let n_az_ring = ((n_az as f64) * (r_ring_px / r_ref).max(1.0))
            .round()
            .clamp(n_az_min, 360.0) as usize;

        let dphi = 2.0 * PI / (n_az_ring as f64);
        for a in 0..n_az_ring {
            let phi = dphi * (a as f64);
            let (d1_ideal, d2_ideal) = match project_ring_pixel(poni, tth, phi) {
                Some(p) => p,
                None => continue,
            };
            let max_shift_px = (0.04 * dim1.max(dim2) as f64).clamp(16.0, 48.0);
            let (d1, d2) = match (warp, tc_warp.as_ref()) {
                (Some(PixelWarp::Distortion(field)), Some(tc)) => {
                    match distortion::invert_distortion_pixel(
                        field,
                        poni,
                        tc,
                        d1_ideal,
                        d2_ideal,
                        max_shift_px,
                    ) {
                        Some(p) => p,
                        None => continue,
                    }
                }
                (Some(PixelWarp::Detector(det)), Some(tc)) => {
                    match distortion::invert_detector_pixel(
                        det,
                        dim1,
                        dim2,
                        poni,
                        tc,
                        d1_ideal,
                        d2_ideal,
                        max_shift_px,
                    ) {
                        Some(p) => p,
                        None => continue,
                    }
                }
                _ => (d1_ideal, d2_ideal),
            };
            if d1 < margin
                || d2 < margin
                || d1 > (dim1 as f64 - 1.0 - margin)
                || d2 > (dim2 as f64 - 1.0 - margin)
            {
                continue;
            }
            let delta = 1e-4;
            let (p_hi, p_lo) = match (
                project_ring_pixel(poni, tth + delta, phi),
                project_ring_pixel(poni, (tth - delta).max(1e-5), phi),
            ) {
                (Some(hi), Some(lo)) => (hi, lo),
                _ => continue,
            };
            let db1 = (p_hi.0 - p_lo.0) * (poni.pixel1 / base_p1);
            let db2 = (p_hi.1 - p_lo.1) * (poni.pixel2 / base_p2);
            let (du1, du2) = forward_delta(det_op, db1, db2);
            let norm = du1.hypot(du2);
            if norm < 1e-9 {
                continue;
            }
            let u1 = du1 / norm;
            let u2 = du2 / norm;
            let t1 = -u2;
            let t2 = u1;

            // Skip unresolved doublets (two calibrant rings closer than 5 px)
            // so a radial search window cannot jump onto an adjacent ring;
            // otherwise clamp half-width to <= 0.45 of local inter-ring spacing.
            let w_eff = if local_spacing_rad.is_finite() {
                let px_per_rad = norm / (2.0 * delta);
                let spacing_px = local_spacing_rad * px_per_rad;
                if spacing_px < 5.0 {
                    continue;
                }
                let max_w = (0.45 * spacing_px).floor() as usize;
                half_width_px.min(max_w)
            } else {
                half_width_px
            };

            // On spotty rings, lock this azimuthal sector onto its strongest
            // unsaturated Bragg spot (preserving ~1 pick per sector); on smooth
            // continuous rings, `try_lock_sector_spot` returns `None` and we
            // fall through to the uniform sector-center ray.
            if let Some((out_d1, out_d2)) = try_lock_sector_spot(
                residual, noise, valid, dim1, dim2, d1, d2, u1, u2, dphi, r_ring_px, w_eff, margin,
            ) {
                let dup_prev = ring_pts > 0
                    && pts
                        .d1
                        .last()
                        .zip(pts.d2.last())
                        .is_some_and(|(&pd1, &pd2)| (out_d1 - pd1).hypot(out_d2 - pd2) < 2.0);
                let dup_first = ring_pts > 1
                    && (out_d1 - pts.d1[ring_first_idx]).hypot(out_d2 - pts.d2[ring_first_idx])
                        < 2.0;
                if dup_prev || dup_first {
                    continue;
                }
                pts.push(out_d1, out_d2, Some(ring_k));
                ring_pts += 1;
                continue;
            }
            let w = w_eff as isize;
            // Only average along the straight tangent on rings with large enough
            // radius that sagittal curvature (td² / (2·r)) stays < 0.04 px.
            let eff_tangent_half = if r_ring_px < 120.0 {
                0
            } else if r_ring_px < 250.0 {
                tangent_half_px.min(1)
            } else {
                tangent_half_px.min(4)
            };
            let th = eff_tangent_half as isize;
            let mut min_cnt = 2 * eff_tangent_half + 1;

            line.clear();
            let mut all_ok = true;
            for s in -w..=w {
                let sd = s as f64;
                let base1 = d1 + sd * u1;
                let base2 = d2 + sd * u2;
                if th == 0 {
                    match sample_bilinear_valid(residual, valid, dim1, dim2, base1, base2) {
                        Some(v) => line.push(v),
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                } else {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for kt in -th..=th {
                        let td = kt as f64 * 1.5;
                        if let Some(v) = sample_bilinear_valid(
                            residual,
                            valid,
                            dim1,
                            dim2,
                            base1 + td * t1,
                            base2 + td * t2,
                        ) {
                            sum += v;
                            cnt += 1;
                        }
                    }
                    if cnt * 2 < (2 * eff_tangent_half + 1) {
                        all_ok = false;
                        break;
                    }
                    min_cnt = min_cnt.min(cnt);
                    line.push(sum / cnt as f64);
                }
            }
            if !all_ok || line.len() < 5 {
                continue;
            }

            let mut best_idx = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            let mut min_val = f64::INFINITY;
            for (idx, &v) in line.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
                if v < min_val {
                    min_val = v;
                }
            }
            if best_idx == 0 || best_idx + 1 == line.len() {
                continue;
            }

            let (m_loc, s_loc) = if eff_tangent_half > 0 {
                noise.at_unclamped(d1, d2)
            } else {
                noise.at(d1, d2)
            };
            // Account for residual σ=0.8 px blur correlation across 1.5 px
            // tangent taps (effective independent taps ≈ 1 + 0.5*(cnt - 1)).
            let n_eff = if eff_tangent_half > 0 {
                1.0 + 0.5 * (min_cnt.saturating_sub(1) as f64)
            } else {
                1.0
            };
            let snr_mult = if eff_tangent_half > 0 { 3.2 } else { 2.5 };
            let min_peak_snr = snr_mult * s_loc / n_eff.sqrt();
            if (best_val - m_loc) < min_peak_snr || (best_val - min_val) < min_peak_snr {
                continue;
            }

            let vm = line[best_idx - 1];
            let v0 = line[best_idx];
            let vp = line[best_idx + 1];
            let denom = vm - 2.0 * v0 + vp;
            let sub = if denom.abs() > 1e-12 {
                (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let s_refined = (best_idx as isize - w) as f64 + sub;

            // When tangent averaging is active, distinguish a continuous ring
            // from an isolated Bragg spot grazing the edge of the tangent strip:
            // - If a single spot dominates the strip, snap onto its interior
            //   tangent peak (skipping edge-grazed spots so dots never land in
            //   dark space 4 px beside a spot).
            // - On a continuous ring, require the center ray itself to carry
            //   genuine ring signal above background.
            let mut s_final = s_refined;
            let mut t_refined = 0.0_f64;
            if th > 0 {
                let b1 = d1 + s_refined * u1;
                let b2 = d2 + s_refined * u2;
                let mut tap_vals = [0.0_f64; 9];
                let mut tap_ok = [false; 9];
                let n_taps_u = (2 * eff_tangent_half + 1).min(9);
                let mut valid_vals = Vec::with_capacity(n_taps_u);
                let mut max_ti = eff_tangent_half;
                let mut max_tv = f64::NEG_INFINITY;
                for ti in 0..n_taps_u {
                    let kt = ti as isize - th;
                    let td = kt as f64 * 1.5;
                    if let Some(v) = sample_bilinear_valid(
                        residual,
                        valid,
                        dim1,
                        dim2,
                        b1 + td * t1,
                        b2 + td * t2,
                    ) {
                        tap_vals[ti] = v;
                        tap_ok[ti] = true;
                        valid_vals.push(v);
                        if v > max_tv {
                            max_tv = v;
                            max_ti = ti;
                        }
                    }
                }
                if valid_vals.is_empty() {
                    continue;
                }
                let mid = valid_vals.len() / 2;
                valid_vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let tap_med = valid_vals[mid];
                let center_v = if tap_ok[eff_tangent_half] {
                    tap_vals[eff_tangent_half]
                } else {
                    tap_med
                };

                let is_spotty_strip = (max_tv - m_loc) >= 5.0 * s_loc
                    && (max_tv - m_loc) > 2.5 * (tap_med - m_loc).max(s_loc);
                if is_spotty_strip {
                    // Isolated Bragg spot: reject if it's on the strip boundary
                    // (would be an off-center graze), otherwise snap onto the
                    // spot's actual 2D center (tangent + radial re-refinement).
                    if max_ti == 0 || max_ti + 1 >= n_taps_u {
                        continue;
                    }
                    if !tap_ok[max_ti - 1] || !tap_ok[max_ti + 1] {
                        continue;
                    }
                    let tm = tap_vals[max_ti - 1];
                    let t0 = tap_vals[max_ti];
                    let tp = tap_vals[max_ti + 1];
                    let tden = tm - 2.0 * t0 + tp;
                    let tsub = if tden.abs() > 1e-12 {
                        (0.5 * (tm - tp) / tden).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    };
                    t_refined = ((max_ti as isize - th) as f64 + tsub) * 1.5;

                    // Re-refine radial position along the single ray through the
                    // snapped spot center so both radial and tangent coords land
                    // dead-center on the Bragg spot; skip if radial check fails.
                    let sc1 = d1 + t_refined * t1;
                    let sc2 = d2 + t_refined * t2;
                    let mut r_best_s = s_refined;
                    let mut r_best_v = f64::NEG_INFINITY;
                    let mut r_line = Vec::with_capacity(2 * w_eff + 1);
                    let mut r_ok = true;
                    for s in -w..=w {
                        let sd = s as f64;
                        match sample_bilinear_valid(
                            residual,
                            valid,
                            dim1,
                            dim2,
                            sc1 + sd * u1,
                            sc2 + sd * u2,
                        ) {
                            Some(v) => {
                                if v > r_best_v {
                                    r_best_v = v;
                                    r_best_s = sd;
                                }
                                r_line.push(v);
                            }
                            None => {
                                r_ok = false;
                                break;
                            }
                        }
                    }
                    if !r_ok || r_line.len() < 5 {
                        continue;
                    }
                    let r_idx = (r_best_s.round() as isize + w) as usize;
                    if r_idx == 0 || r_idx + 1 >= r_line.len() || (r_best_v - m_loc) < 2.5 * s_loc {
                        continue;
                    }
                    let rm = r_line[r_idx - 1];
                    let r0 = r_line[r_idx];
                    let rp = r_line[r_idx + 1];
                    let rden = rm - 2.0 * r0 + rp;
                    let rsub = if rden.abs() > 1e-12 {
                        (0.5 * (rm - rp) / rden).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    };
                    s_final = (r_idx as isize - w) as f64 + rsub;
                } else if (center_v - m_loc) < 0.45 * (best_val - m_loc)
                    || (center_v - min_val) < 1.5 * s_loc / n_eff.sqrt()
                {
                    continue;
                }
            }

            let out_d1 = d1 + s_final * u1 + t_refined * t1;
            let out_d2 = d2 + s_final * u2 + t_refined * t2;
            // Dedupe adjacent overlapping strips that snapped to the same spot.
            if ring_pts > 0
                && let (Some(&prev_d1), Some(&prev_d2)) = (pts.d1.last(), pts.d2.last())
                && (out_d1 - prev_d1).hypot(out_d2 - prev_d2) < 1.5
            {
                continue;
            }
            pts.push(out_d1, out_d2, Some(ring_k));
            ring_pts += 1;
        }

        if ring_pts >= 5 {
            n_rings_with_pts += 1;
        }
    }

    (pts, n_rings_with_pts)
}

pub(super) fn iterative_2d_refine(
    residual: &[f64],
    noise: &LocalNoiseGrid,
    sigma_r: f64,
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    init_poni: Poni,
    calibrant: &Calibrant,
    options: &AutoCalibrateImageOptions,
    max_ring_index: usize,
    passes: &[(usize, f64, usize, usize)],
) -> Option<(CalibrationResult, usize)> {
    let mut current_poni = init_poni;
    let mut best_result: Option<(CalibrationResult, usize)> = None;

    let detector = options.detector.as_ref();
    for &(half_w, huber_c, n_az, max_rings) in passes {
        let (pts, n_rings) = extract_ring_peaks_2d(
            residual,
            noise,
            sigma_r,
            valid,
            dim1,
            dim2,
            &current_poni,
            calibrant,
            half_w,
            n_az,
            max_rings,
            max_ring_index,
            detector,
        );
        if pts.len() < 15 || n_rings < 2 {
            break;
        }
        let geom = make_geometry(dim1, dim2, current_poni.clone(), detector);
        let mut mask = options.refine_mask;
        // 2θ is invariant to rot3; never let rot3 drift from finite-difference
        // noise during L-M refinement (rot3 is calibrated via polarization).
        mask.rot3 = false;
        let refine_opts = CalibrationOptions {
            mask,
            loss: Loss::Huber { c: huber_c },
            auto_assign_rings: false,
            assign_tolerance_rad: 0.05,
            max_iter: options.max_iter,
            tol: options.tol,
        };
        match refine(&geom, &pts, calibrant, &refine_opts) {
            Ok(res) if res.poni.distance.is_finite() && res.poni.distance > 0.005 => {
                current_poni = res.poni.clone();
                let supported = count_supported_rings(&res.assignments, 5);
                let replace = match &best_result {
                    None => true,
                    Some((prev, prev_rings)) => {
                        if supported > *prev_rings {
                            res.rms_rad <= (prev.rms_rad * 1.6).max(5.0e-4)
                        } else {
                            supported >= *prev_rings.min(&3) && res.rms_rad <= prev.rms_rad * 1.25
                        }
                    }
                };
                if replace {
                    best_result = Some((res, supported));
                }
            }
            _ => break,
        }
    }

    best_result
}

pub(super) fn refine_on_detected_peaks(
    peaks: &[(f64, f64)],
    dim1: usize,
    dim2: usize,
    init_poni: Poni,
    calibrant: &Calibrant,
    options: &AutoCalibrateImageOptions,
) -> Option<(CalibrationResult, usize)> {
    let mut pts = CalibrationPoints::new();
    for &(d1, d2) in peaks {
        pts.push(d1, d2, None);
    }
    let mut current = init_poni;
    let mut last: Option<(CalibrationResult, usize)> = None;
    let detector = options.detector.as_ref();
    for &(assign_tol, huber_c) in &[(1.0e-2, 3.0e-3), (4.0e-3, 1.5e-3), (2.5e-3, 8.0e-4)] {
        let geom = make_geometry(dim1, dim2, current.clone(), detector);
        let opts = CalibrationOptions {
            mask: options.refine_mask,
            loss: Loss::Huber { c: huber_c },
            auto_assign_rings: true,
            assign_tolerance_rad: assign_tol,
            max_iter: options.max_iter,
            tol: options.tol,
        };
        match refine(&geom, &pts, calibrant, &opts) {
            Ok(res) if res.poni.distance.is_finite() && res.poni.distance > 0.005 => {
                let supported = count_supported_rings(&res.assignments, 5);
                if supported < 3 {
                    break;
                }
                current = res.poni.clone();
                last = Some((res, supported));
            }
            _ => break,
        }
    }
    last
}

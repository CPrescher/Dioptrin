//! Step 3 & 4: Isotropic ring-center sharpness refinement and 1D radial
//! profile distance scanning.

use rayon::prelude::*;

use super::super::calibrant::Calibrant;
use super::select_initial_tth_rings;

// ---------- Step 3: Isotropic ring-center estimation + sharpness refinement ----------

fn radial_sharpness_score(
    iso_peaks: &[(f64, f64)],
    center_iso: (f64, f64),
    bin_width: f64,
    max_radius: f64,
) -> f64 {
    let n_bins = (max_radius / bin_width).ceil() as usize;
    if n_bins == 0 {
        return 0.0;
    }
    let mut hist = vec![0u32; n_bins];
    for &(y, x) in iso_peaks {
        let r = (y - center_iso.0).hypot(x - center_iso.1);
        if !r.is_finite() || r >= max_radius {
            continue;
        }
        let bin = (r / bin_width) as usize;
        if bin < n_bins {
            hist[bin] += 1;
        }
    }
    hist.iter().map(|&c| (c as f64) * (c as f64)).sum()
}

pub(super) fn refine_center_sharpness(
    iso_peaks: &[(f64, f64)],
    init_iso: (f64, f64),
    max_radius: f64,
) -> (f64, f64) {
    let working: Vec<(f64, f64)> = if iso_peaks.len() > 1500 {
        let step = iso_peaks.len().div_ceil(1500);
        iso_peaks.iter().step_by(step).copied().collect()
    } else {
        iso_peaks.to_vec()
    };

    let mut best = init_iso;
    for &(step_px, bin_w) in &[
        (16.0, 4.0),
        (8.0, 3.0),
        (4.0, 2.0),
        (2.0, 1.5),
        (1.0, 1.0),
        (0.5, 1.0),
    ] {
        let mut best_score = radial_sharpness_score(&working, best, bin_w, max_radius);
        for _ in 0..6 {
            let mut improved = false;
            let origin = best;
            for &(dx, dy) in &[
                (-1.0, 0.0),
                (1.0, 0.0),
                (0.0, -1.0),
                (0.0, 1.0),
                (-1.0, -1.0),
                (-1.0, 1.0),
                (1.0, -1.0),
                (1.0, 1.0),
            ] {
                let cand = (origin.0 + dx * step_px, origin.1 + dy * step_px);
                let s = radial_sharpness_score(&working, cand, bin_w, max_radius);
                if s > best_score {
                    best_score = s;
                    best = cand;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
        }
    }
    best
}

// ---------- Step 4: 1D radial profiles (isotropic) + F1-scored distance scan ----------

pub(super) struct RadialProfile1D {
    pub(super) snr: Vec<f64>,
    pub(super) r_min_obs: usize,
    pub(super) r_max_obs: usize,
    pub(super) peaks_r: Vec<(f64, f64)>, // (radius_iso, snr)
}

pub(super) fn build_radial_profile_1d(
    image: &[f64],
    valid: &[bool],
    dim1: usize,
    dim2: usize,
    center_iso: (f64, f64),
    scale1: f64,
    scale2: f64,
) -> Option<RadialProfile1D> {
    let corners = [
        (0.0, 0.0),
        (0.0, dim2 as f64 * scale2),
        (dim1 as f64 * scale1, 0.0),
        (dim1 as f64 * scale1, dim2 as f64 * scale2),
    ];
    let r_max = corners
        .iter()
        .map(|&(y, x)| (y - center_iso.0).hypot(x - center_iso.1))
        .fold(0.0_f64, f64::max)
        .ceil() as usize
        + 2;
    if !(20..=25_000).contains(&r_max) {
        return None;
    }

    let chunk_rows = (dim1 / rayon::current_num_threads().max(1)).max(32);
    let (sum, count) = (0..dim1)
        .into_par_iter()
        .chunks(chunk_rows)
        .map(|rows| {
            let mut local_sum = vec![0.0_f64; r_max];
            let mut local_cnt = vec![0u32; r_max];
            for i in rows {
                let dy = i as f64 * scale1 - center_iso.0;
                let dy2 = dy * dy;
                let row_off = i * dim2;
                for j in 0..dim2 {
                    let idx = row_off + j;
                    if !valid[idx] {
                        continue;
                    }
                    let dx = j as f64 * scale2 - center_iso.1;
                    let bin = (dy2 + dx * dx).sqrt() as usize;
                    if bin < r_max {
                        local_sum[bin] += image[idx];
                        local_cnt[bin] += 1;
                    }
                }
            }
            (local_sum, local_cnt)
        })
        .reduce(
            || (vec![0.0_f64; r_max], vec![0u32; r_max]),
            |mut a, b| {
                for k in 0..r_max {
                    a.0[k] += b.0[k];
                    a.1[k] += b.1[k];
                }
                a
            },
        );

    let min_cnt = 15u32;
    let r_min_obs = count.iter().position(|&c| c >= min_cnt)?;
    let r_max_obs = count.iter().rposition(|&c| c >= min_cnt)?;
    if r_max_obs <= r_min_obs + 25 {
        return None;
    }

    let mut mean = vec![0.0_f64; r_max];
    for r in 0..r_max {
        if count[r] > 0 {
            mean[r] = sum[r] / count[r] as f64;
        }
    }

    // Rolling 20th-percentile baseline over ±20 bins within valid range.
    let half_w = 20usize;
    let mut bg = vec![0.0_f64; r_max];
    let mut win = Vec::with_capacity(2 * half_w + 1);
    for r in r_min_obs..=r_max_obs {
        win.clear();
        let lo = r.saturating_sub(half_w).max(r_min_obs);
        let hi = (r + half_w).min(r_max_obs);
        for k in lo..=hi {
            if count[k] >= min_cnt {
                win.push(mean[k]);
            }
        }
        if !win.is_empty() {
            let q = win.len() / 5;
            win.select_nth_unstable_by(q, |a, b| a.total_cmp(b));
            bg[r] = win[q];
        }
    }

    let mut bg_smooth = bg.clone();
    for r in r_min_obs..=r_max_obs {
        let lo = r.saturating_sub(2).max(r_min_obs);
        let hi = (r + 2).min(r_max_obs);
        let mut s = 0.0;
        let mut c = 0;
        for k in lo..=hi {
            s += bg[k];
            c += 1;
        }
        bg_smooth[r] = s / c as f64;
    }

    let mut diff_vals = Vec::with_capacity(r_max_obs - r_min_obs + 1);
    let mut signal = vec![0.0_f64; r_max];
    for r in r_min_obs..=r_max_obs {
        if count[r] >= min_cnt {
            let d = mean[r] - bg_smooth[r];
            diff_vals.push(d);
            signal[r] = d.max(0.0);
        }
    }
    if diff_vals.len() < 20 {
        return None;
    }
    let mid = diff_vals.len() / 2;
    diff_vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = diff_vals[mid];
    let mut abs_dev: Vec<f64> = diff_vals.iter().map(|&v| (v - med).abs()).collect();
    abs_dev.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let mut noise = 1.4826 * abs_dev[mid];
    if noise < 1e-12 {
        let max_s = signal.iter().copied().fold(0.0_f64, f64::max);
        noise = (max_s * 1e-3).max(1e-9);
    }

    let snr: Vec<f64> = signal.iter().map(|&s| s / noise).collect();

    let mut snr_s = vec![0.0_f64; r_max];
    for r in (r_min_obs + 1)..r_max_obs {
        snr_s[r] = 0.25 * snr[r - 1] + 0.5 * snr[r] + 0.25 * snr[r + 1];
    }

    let mut raw_peaks: Vec<(usize, f64)> = Vec::new();
    for r in (r_min_obs + 2)..r_max_obs.saturating_sub(2) {
        if snr_s[r] >= 4.0 && snr_s[r] > snr_s[r - 1] && snr_s[r] >= snr_s[r + 1] {
            raw_peaks.push((r, snr_s[r]));
        }
    }
    raw_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut peaks_r: Vec<(f64, f64)> = Vec::new();
    for (r, val) in raw_peaks {
        if peaks_r.iter().all(|&(pr, _)| (pr - r as f64).abs() >= 4.0) {
            let vm = snr_s[r - 1];
            let v0 = snr_s[r];
            let vp = snr_s[r + 1];
            let denom = vm - 2.0 * v0 + vp;
            let off = if denom.abs() > 1e-12 {
                (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            peaks_r.push((r as f64 + off + 0.5, val));
            if peaks_r.len() >= 35 {
                break;
            }
        }
    }

    Some(RadialProfile1D {
        snr,
        r_min_obs,
        r_max_obs,
        peaks_r,
    })
}

/// Build a 1D radial profile from the *count* of detected 2D peaks per isotropic radial bin.
/// Naturally outlier-resistant for spotty / coarse-grain patterns with single-crystal spots.
pub(super) fn build_peak_radial_profile_1d(
    iso_peaks: &[(f64, f64)],
    dim1: usize,
    dim2: usize,
    center_iso: (f64, f64),
    scale1: f64,
    scale2: f64,
    r_min_valid_hint: Option<usize>,
) -> Option<RadialProfile1D> {
    if iso_peaks.len() < 15 {
        return None;
    }
    let corners = [
        (0.0, 0.0),
        (0.0, dim2 as f64 * scale2),
        (dim1 as f64 * scale1, 0.0),
        (dim1 as f64 * scale1, dim2 as f64 * scale2),
    ];
    let r_max = corners
        .iter()
        .map(|&(y, x)| (y - center_iso.0).hypot(x - center_iso.1))
        .fold(0.0_f64, f64::max)
        .ceil() as usize
        + 2;
    if !(20..=25_000).contains(&r_max) {
        return None;
    }

    let mut counts = vec![0.0_f64; r_max];
    let mut r_min_obs = r_max;
    let mut r_max_obs = 0usize;
    for &(y, x) in iso_peaks {
        let r = (y - center_iso.0).hypot(x - center_iso.1);
        if !r.is_finite() {
            continue;
        }
        let bin = r.round() as usize;
        if bin < r_max {
            counts[bin] += 1.0;
            r_min_obs = r_min_obs.min(bin);
            r_max_obs = r_max_obs.max(bin);
        }
    }
    if r_max_obs <= r_min_obs + 20 {
        return None;
    }

    let mut smooth = vec![0.0_f64; r_max];
    for r in 2..(r_max - 2) {
        smooth[r] = (counts[r - 2]
            + 4.0 * counts[r - 1]
            + 6.0 * counts[r]
            + 4.0 * counts[r + 1]
            + counts[r + 2])
            / 16.0;
    }

    // Scale peak-count SNR up gently for sparse spotty patterns (< 200 total
    // peaks) where even a true ring has only ~10–15 discrete spots spread over
    // a few radial bins.
    let sparse_boost = (200.0 / (iso_peaks.len().max(30) as f64))
        .sqrt()
        .clamp(1.0, 2.5);
    let snr: Vec<f64> = smooth.iter().map(|&c| c * 4.0 * sparse_boost).collect();

    let mut raw_peaks: Vec<(usize, f64)> = Vec::new();
    for r in (r_min_obs.max(2))..r_max_obs.min(r_max - 2) {
        if snr[r] >= 3.5 && snr[r] > snr[r - 1] && snr[r] >= snr[r + 1] {
            raw_peaks.push((r, snr[r]));
        }
    }
    raw_peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut peaks_r: Vec<(f64, f64)> = Vec::new();
    for (r, val) in raw_peaks {
        if peaks_r.iter().all(|&(pr, _)| (pr - r as f64).abs() >= 4.0) {
            peaks_r.push((r as f64, val));
            if peaks_r.len() >= 35 {
                break;
            }
        }
    }
    if peaks_r.len() < 3 {
        return None;
    }

    // Use the detector's valid-pixel inner radius (with a small floor to remain
    // robust to central beamstops) so `scan_distances_1d` still penalizes
    // sub-multiple distance aliases (e.g. D/√2) that predict missing inner rings
    // inside the innermost detected peak.
    let r_min_effective = match r_min_valid_hint {
        Some(rv) => rv.max(35).min(r_min_obs),
        None => r_min_obs,
    };

    Some(RadialProfile1D {
        snr,
        r_min_obs: r_min_effective,
        r_max_obs,
        peaks_r,
    })
}

pub(super) fn scan_distances_1d(
    profile: &RadialProfile1D,
    calibrant: &Calibrant,
    wavelength_m: f64,
    iso_pixel_m: f64,
    d_min: f64,
    d_max: f64,
    starting_distance: Option<f64>,
    max_ring_index: usize,
    top_k: usize,
) -> Vec<(f64, f64)> {
    let mut tan_rings: Vec<f64> =
        select_initial_tth_rings(calibrant, wavelength_m, max_ring_index.max(10))
            .into_iter()
            .map(|t| t.tan())
            .filter(|&t| t.is_finite() && t > 0.0)
            .collect();
    tan_rings.sort_by(|a, b| a.total_cmp(b));
    if tan_rings.len() < 3 || profile.peaks_r.is_empty() {
        return Vec::new();
    }

    let r_lo = (profile.r_min_obs as f64).max(20.0);
    let r_hi = (profile.r_max_obs as f64) * 0.98;
    let total_obs_w: f64 = profile
        .peaks_r
        .iter()
        .map(|&(_, snr)| snr / (snr + 6.0))
        .sum();
    if total_obs_w <= 0.0 {
        return Vec::new();
    }

    let n_steps = 800usize;
    let ratio = (d_max / d_min).powf(1.0 / (n_steps - 1) as f64);
    let mut scores: Vec<(f64, f64)> = Vec::with_capacity(n_steps);

    for s in 0..n_steps {
        let d = d_min * ratio.powi(s as i32);
        let scale = d / iso_pixel_m;

        let mut pred_r: Vec<f64> = Vec::with_capacity(32);
        let mut forward_sum = 0.0;
        let mut n_hit = 0usize;

        for &tan_t in &tan_rings {
            let rk = scale * tan_t;
            if rk < r_lo {
                continue;
            }
            if rk > r_hi {
                break;
            }
            pred_r.push(rk);
            let tol = (0.012 * rk).clamp(3.0, 12.0);
            let b_lo = ((rk - tol).floor().max(0.0) as usize).min(profile.snr.len() - 1);
            let b_hi = ((rk + tol).ceil().max(0.0) as usize).min(profile.snr.len() - 1);
            let mut max_snr = 0.0_f64;
            for b in b_lo..=b_hi {
                if profile.snr[b] > max_snr {
                    max_snr = profile.snr[b];
                }
            }
            let q = max_snr / (max_snr + 6.0);
            forward_sum += q;
            if max_snr >= 4.0 {
                n_hit += 1;
            }
        }

        if pred_r.len() < 3 || n_hit < 3 {
            scores.push((d, 0.0));
            continue;
        }

        let forward = forward_sum / pred_r.len() as f64;

        let mut matched_obs_w = 0.0;
        for &(ro, obs_snr) in &profile.peaks_r {
            let tol = (0.012 * ro).clamp(3.0, 12.0);
            let matched = pred_r.iter().any(|&rk| (ro - rk).abs() <= tol);
            if matched {
                matched_obs_w += obs_snr / (obs_snr + 6.0);
            }
        }
        let backward = matched_obs_w / total_obs_w;

        let f1 = if forward + backward > 0.0 {
            2.0 * forward * backward / (forward + backward)
        } else {
            0.0
        };
        let count_weight = (n_hit as f64) / (n_hit as f64 + 1.5);
        let prior = match starting_distance {
            Some(d0) if d0 > 0.0 => {
                let log_err = (d / d0).ln();
                (1.0 - 0.05 * log_err * log_err).max(0.8)
            }
            _ => 1.0,
        };
        scores.push((d, f1 * count_weight * prior));
    }

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 1..(n_steps - 1) {
        let sc = scores[i].1;
        if sc > 0.05 && sc >= scores[i - 1].1 && sc >= scores[i + 1].1 {
            peaks.push(scores[i]);
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen: Vec<(f64, f64)> = Vec::new();
    for (d, sc) in peaks {
        if chosen.iter().all(|&(cd, _)| (d / cd - 1.0).abs() > 0.05) {
            chosen.push((d, sc));
            if chosen.len() >= top_k {
                break;
            }
        }
    }
    chosen
}

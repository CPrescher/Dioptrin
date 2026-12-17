use super::invert::dz_pixel_shift;
use super::*;

fn sample_ring_points_with_distortion(
    poni: &Poni,
    cal: &Calibrant,
    dim1: usize,
    dim2: usize,
    distort: impl Fn(f64, f64) -> (f64, f64, f64), // (true_dd1, true_dd2, true_dz)
) -> CalibrationPoints {
    let tc = TrigonometricConstants::new(poni);
    let tths = cal.two_theta_rad(poni.wavelength);
    let mut pts = CalibrationPoints::new();
    let c1 = poni.poni1 / poni.pixel1 - 0.5;
    let c2 = poni.poni2 / poni.pixel2 - 0.5;
    for (rk, opt_t) in tths.iter().enumerate().take(16) {
        let Some(tth) = opt_t else { continue };
        if !tth.is_finite() || *tth < 0.03 || *tth > 0.7 {
            continue;
        }
        let r_approx = (poni.distance / poni.pixel1) * tth.tan();
        for a in 0..72 {
            let phi = 2.0 * std::f64::consts::PI * (a as f64) / 72.0;
            // Find pixel (d1, d2) whose distorted physical position lands on tth
            let mut r = r_approx;
            let mut ok = false;
            for _ in 0..12 {
                let d1 = c1 + r * phi.sin();
                let d2 = c2 + r * phi.cos();
                let (dd1, dd2, dz) = distort(d1, d2);
                let f = eval_tth_at(poni, &tc, d1 + dd1, d2 + dd2, dz) - *tth;
                if f.abs() < 1e-10 {
                    ok = true;
                    break;
                }
                let eps = 1e-3;
                let d1p = c1 + (r + eps) * phi.sin();
                let d2p = c2 + (r + eps) * phi.cos();
                let (dd1p, dd2p, dzp) = distort(d1p, d2p);
                let fp = eval_tth_at(poni, &tc, d1p + dd1p, d2p + dd2p, dzp) - *tth;
                let df = (fp - f) / eps;
                if df.abs() < 1e-12 {
                    break;
                }
                r -= f / df;
            }
            if !ok {
                continue;
            }
            let d1 = c1 + r * phi.sin();
            let d2 = c2 + r * phi.cos();
            if d1 > 8.0 && d2 > 8.0 && d1 < (dim1 - 8) as f64 && d2 < (dim2 - 8) as f64 {
                pts.push(d1, d2, Some(rk));
            }
        }
    }
    pts
}

fn make_test_poni() -> Poni {
    Poni {
        pixel1: 172e-6,
        pixel2: 172e-6,
        distance: 0.20,
        poni1: 512.0 * 172e-6,
        poni2: 512.0 * 172e-6,
        rot1: 0.04,
        rot2: -0.03,
        rot3: 0.0,
        wavelength: 0.4066e-10,
        ..Poni::new()
    }
}

#[test]
fn radial_optical_recovers_pincushion_and_exports_valid_spline() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let c1 = 511.5;
    let c2 = 511.5;
    let r_scale = 0.5 * (1024.0_f64).hypot(1024.0);

    // Synthetic pincushion + astigmatism distortion (~4 px at edge)
    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let dy = d1 - c1;
        let dx = d2 - c2;
        let r = dy.hypot(dx).max(1e-6);
        let rho = r / r_scale;
        let phi = dy.atan2(dx);
        let dr = 4.5 * rho.powi(3) - 1.2 * rho.powi(2) * (2.0 * phi).cos();
        (dr * dy / r, dr * dx / r, 0.0)
    };
    let pts = sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, distort);

    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::RadialOptical { max_order: 5 },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("RadialOptical fit");

    assert!(res.significant, "expected significant distortion: {res:?}");
    assert!(res.rms_before_px > 0.5, "before RMS={}", res.rms_before_px);
    assert!(
        res.rms_after_px < 0.03,
        "after RMS too large: {:.4} px",
        res.rms_after_px
    );
    assert!(
        res.cv_rms_px < 0.05,
        "CV RMS too large: {:.4} px",
        res.cv_rms_px
    );

    // Export to Fit2D Spline and round-trip parse it!
    let sp = res
        .field
        .to_spline(dim1, dim2, poni.pixel1, poni.pixel2)
        .expect("to_spline");
    let reparsed = Spline::parse(&sp.content).expect("Spline::parse round-trip");
    // Detector::position evaluates the spline at pixel center (d2 + 0.5, d1 + 0.5)
    let (dx_fit, dy_fit) = reparsed.displacement(850.5, 750.5);
    let (true_dd1, true_dd2, _) = distort(750.0, 850.0);
    assert!(
        (dy_fit - true_dd1).abs() < 0.05 && (dx_fit - true_dd2).abs() < 0.05,
        "spline mismatch at (750,850): got ({dy_fit:.3}, {dx_fit:.3}), expected ({true_dd1:.3}, {true_dd2:.3})"
    );
}

#[test]
fn smooth_spline_recovers_general_warp_and_builds_detector() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let c1 = 511.5;
    let c2 = 511.5;
    let r_scale = 512.0;

    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let dy = d1 - c1;
        let dx = d2 - c2;
        let r = dy.hypot(dx).max(1e-6);
        let rho = r / r_scale;
        let phi = dy.atan2(dx);
        let dr = 3.0 * rho.powi(3) + 1.5 * rho.powi(2) * (3.0 * phi).sin();
        (dr * dy / r, dr * dx / r, 0.0)
    };
    let pts = sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, distort);

    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::SmoothSpline {
                grid_nx: 8,
                grid_ny: 8,
                smoothness: 0.2,
            },
            refine_poni: true,
            ..Default::default()
        },
    )
    .expect("SmoothSpline fit");

    assert!(res.significant);
    assert!(
        res.rms_after_px < 0.05,
        "SmoothSpline after RMS={:.4} px",
        res.rms_after_px
    );
    assert!(
        res.cv_rms_px < 0.08,
        "SmoothSpline CV RMS={:.4} px",
        res.cv_rms_px
    );

    let det = res
        .field
        .to_detector(dim1, dim2, poni.pixel1, poni.pixel2, None)
        .expect("to_detector");
    assert!(det.spline.is_some());
}

#[test]
fn bow_z_recovers_out_of_plane_detector_curvature() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;

    // 2 mm quadratic saddle bow across the detector
    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let x = (d2 - 512.0) / 512.0;
        let y = (d1 - 512.0) / 512.0;
        let dz = 2.0e-3 * (x * x - 0.6 * y * y);
        (0.0, 0.0, dz)
    };
    let pts = sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, distort);

    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::BowZ {
                max_degree: 3,
                smoothness: 1e-6,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("BowZ fit");

    assert!(res.significant);
    assert!(
        res.rms_after_px < 0.02,
        "BowZ after RMS={:.4} px",
        res.rms_after_px
    );
    let dz_est = res.field.dz_m(512.0, 900.0);
    let dz_true = distort(512.0, 900.0).2;
    assert!(
        (dz_est - dz_true).abs() < 1e-4,
        "BowZ dz mismatch: est={:.3}mm, true={:.3}mm",
        dz_est * 1e3,
        dz_true * 1e3
    );
}

#[test]
fn per_module_recovers_tile_offsets() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    // 2×2 tile layout (500×500 modules, 24 px gaps)
    let mod_h = 500usize;
    let mod_w = 500usize;
    let gap_h = 24usize;
    let gap_w = 24usize;
    let true_shifts = [
        (1.2, -0.8),  // (0, 0)
        (-1.2, 0.8),  // (0, 1)
        (0.7, 1.1),   // (1, 0)
        (-0.7, -1.1), // (1, 1)
    ];

    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        if let Some(m) = module_index(d1, d2, mod_h, mod_w, gap_h, gap_w, 2, 2) {
            (true_shifts[m].0, true_shifts[m].1, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        }
    };
    let pts = sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, distort);

    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::PerModule {
                module_height: mod_h,
                module_width: mod_w,
                gap_height: gap_h,
                gap_width: gap_w,
                fit_rotation: false,
                fit_z: false,
                regularization: 1e-4,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("PerModule fit");

    assert!(res.significant);
    assert!(
        res.rms_after_px < 0.03,
        "PerModule after RMS={:.4} px",
        res.rms_after_px
    );
    assert_eq!(res.module_offsets.len(), 4);
    for (m, off) in res.module_offsets.iter().enumerate() {
        assert!(
            (off.dd1_px - true_shifts[m].0).abs() < 0.08
                && (off.dd2_px - true_shifts[m].1).abs() < 0.08,
            "module {m} mismatch: got ({:.2}, {:.2}), expected {:?}",
            off.dd1_px,
            off.dd2_px,
            true_shifts[m]
        );
    }
}

#[test]
fn per_module_recovers_tile_shifts_rotations_and_z_from_shifted_beam_centers() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let base_poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let mod_h = 500usize;
    let mod_w = 500usize;
    let gap_h = 24usize;
    let gap_w = 24usize;
    let true_offsets = [
        ModuleOffset {
            row_index: 0,
            col_index: 0,
            dd1_px: 1.4,
            dd2_px: -1.1,
            rot_rad: 0.25_f64.to_radians(),
            dz_m: -0.25e-3,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 0,
            col_index: 1,
            dd1_px: -1.4,
            dd2_px: 0.9,
            rot_rad: -0.22_f64.to_radians(),
            dz_m: 0.25e-3,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 1,
            col_index: 0,
            dd1_px: 0.8,
            dd2_px: 1.5,
            rot_rad: -0.18_f64.to_radians(),
            dz_m: 0.20e-3,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 1,
            col_index: 1,
            dd1_px: -0.8,
            dd2_px: -1.3,
            rot_rad: 0.20_f64.to_radians(),
            dz_m: -0.20e-3,
            n_points: 0,
        },
    ];

    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        if let Some(m) = module_index(d1, d2, mod_h, mod_w, gap_h, gap_w, 2, 2) {
            let (dd1, dd2) = module_displacement_at_grid(
                &true_offsets[m],
                d1 + 0.5,
                d2 + 0.5,
                mod_h,
                mod_w,
                gap_h,
                gap_w,
            );
            (dd1, dd2, true_offsets[m].dz_m)
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    // Four shifted beam-center exposures at the same detector distance.
    let ponis: Vec<Poni> = [(0.0, 0.0), (0.025, -0.025), (-0.025, 0.025), (0.025, 0.025)]
        .into_iter()
        .map(|(dp1, dp2)| Poni {
            poni1: base_poni.poni1 + dp1,
            poni2: base_poni.poni2 + dp2,
            ..base_poni.clone()
        })
        .collect();
    let pts: Vec<CalibrationPoints> = ponis
        .iter()
        .map(|p| sample_ring_points_with_distortion(p, &cal, dim1, dim2, distort))
        .collect();
    let obs: Vec<DistortionObservation<'_>> = pts
        .iter()
        .zip(&ponis)
        .map(|(points, poni)| DistortionObservation {
            points,
            poni,
            calibrant: &cal,
        })
        .collect();

    let res = estimate_distortion_multi(
        &obs,
        dim1,
        dim2,
        &DistortionOptions {
            model: DistortionModel::PerModule {
                module_height: mod_h,
                module_width: mod_w,
                gap_height: gap_h,
                gap_width: gap_w,
                fit_rotation: true,
                fit_z: true,
                regularization: 1e-4,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("PerModule rotation + z fit");

    assert!(res.significant);
    assert!(
        res.rms_after_px < 0.04,
        "PerModule rotation+z after RMS={:.4} px",
        res.rms_after_px
    );
    assert_eq!(res.module_offsets.len(), 4);
    for (m, off) in res.module_offsets.iter().enumerate() {
        let exp = &true_offsets[m];
        assert!(
            (off.dd1_px - exp.dd1_px).abs() < 0.12
                && (off.dd2_px - exp.dd2_px).abs() < 0.12
                && (off.rot_rad - exp.rot_rad).abs() < 4e-4
                && (off.dz_m - exp.dz_m).abs() < 6e-5,
            "module {m} mismatch: got (dd1={:.3}, dd2={:.3}, rot={:.4} deg, dz={:.3} mm), expected (dd1={:.3}, dd2={:.3}, rot={:.4} deg, dz={:.3} mm)",
            off.dd1_px,
            off.dd2_px,
            off.rot_rad.to_degrees(),
            off.dz_m * 1e3,
            exp.dd1_px,
            exp.dd2_px,
            exp.rot_rad.to_degrees(),
            exp.dz_m * 1e3
        );
    }
}

#[test]
fn undistorted_detector_is_flagged_not_significant() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let mut pts =
        sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, |_, _| (0.0, 0.0, 0.0));
    // Add small i.i.d. random jitter (~0.15 px) with zero true distortion
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u = || -> f64 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((rng >> 11) as f64) / ((1u64 << 53) as f64)) - 0.5
    };
    for i in 0..pts.len() {
        pts.d1[i] += 0.3 * next_u();
        pts.d2[i] += 0.3 * next_u();
    }
    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::SmoothSpline {
                grid_nx: 8,
                grid_ny: 8,
                smoothness: 1.0,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("undistorted fit");
    assert!(
        !res.significant,
        "pure noise must not be flagged significant: before={:.4}, cv={:.4}",
        res.rms_before_px, res.cv_rms_px
    );
}

#[test]
fn multi_position_recovers_full_2d_shear_and_twist_distortion() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let dim1 = 1024usize;
    let dim2 = 1024usize;

    // Non-radial 2D shear + twist warp (partially tangential from any single
    // center, so multiple detector positions are required to recover both
    // δd₁ and δd₂ across the whole detector).
    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let y = (d1 - 512.0) / 512.0;
        let x = (d2 - 512.0) / 512.0;
        let dd1 = 2.5 * x * y + 1.5 * x * x * y;
        let dd2 = -2.0 * y * y + 1.8 * x * y * y;
        (dd1, dd2, 0.0)
    };

    // 3 translated detector positions + slightly different distances
    let mut p1 = make_test_poni();
    p1.poni1 = 360.0 * p1.pixel1;
    p1.poni2 = 380.0 * p1.pixel2;
    p1.distance = 0.19;

    let mut p2 = make_test_poni();
    p2.poni1 = 680.0 * p2.pixel1;
    p2.poni2 = 400.0 * p2.pixel2;
    p2.distance = 0.21;

    let mut p3 = make_test_poni();
    p3.poni1 = 440.0 * p3.pixel1;
    p3.poni2 = 690.0 * p3.pixel2;
    p3.distance = 0.23;

    let pts1 = sample_ring_points_with_distortion(&p1, &cal, dim1, dim2, distort);
    let pts2 = sample_ring_points_with_distortion(&p2, &cal, dim1, dim2, distort);
    let pts3 = sample_ring_points_with_distortion(&p3, &cal, dim1, dim2, distort);

    let obs = [
        DistortionObservation {
            points: &pts1,
            poni: &p1,
            calibrant: &cal,
        },
        DistortionObservation {
            points: &pts2,
            poni: &p2,
            calibrant: &cal,
        },
        DistortionObservation {
            points: &pts3,
            poni: &p3,
            calibrant: &cal,
        },
    ];

    let res = estimate_distortion_multi(
        &obs,
        dim1,
        dim2,
        &DistortionOptions {
            model: DistortionModel::SmoothSpline {
                grid_nx: 8,
                grid_ny: 8,
                smoothness: 0.2,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("multi-position SmoothSpline fit");

    assert_eq!(res.ponis.len(), 3);
    assert!(res.significant);
    assert!(
        res.rms_after_px < 0.04,
        "multi-position after RMS={:.4} px",
        res.rms_after_px
    );
    assert!(
        res.cv_rms_px < 0.06,
        "multi-position CV RMS={:.4} px",
        res.cv_rms_px
    );

    // Verify BOTH (δd₁, δd₂) components recovered accurately in the interior!
    for &(r, c) in &[
        (300.0, 300.0),
        (700.0, 350.0),
        (350.0, 720.0),
        (680.0, 680.0),
    ] {
        let (est_d1, est_d2) = res.field.displacement_px(r, c);
        let (true_d1, true_d2, _) = distort(r, c);
        assert!(
            (est_d1 - true_d1).abs() < 0.15 && (est_d2 - true_d2).abs() < 0.15,
            "2D displacement mismatch at ({r},{c}): got ({est_d1:.3}, {est_d2:.3}), expected ({true_d1:.3}, {true_d2:.3})"
        );
    }
}

#[test]
fn image_repicking_pulls_in_large_corner_distortion() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let poni = make_test_poni();
    let dim1 = 512usize;
    let dim2 = 512usize;
    let mut p = poni.clone();
    p.poni1 = 256.0 * p.pixel1;
    p.poni2 = 256.0 * p.pixel2;
    p.distance = 0.11;
    let tc = TrigonometricConstants::new(&p);
    let tths: Vec<f64> = cal
        .two_theta_rad(p.wavelength)
        .into_iter()
        .take(12)
        .flatten()
        .filter(|t| t.is_finite() && *t > 0.03 && *t < 0.7)
        .collect();

    // Synthesize a 2D image with a strong 6 px corner pincushion distortion
    // (larger than a 4 px radial search half-width!)
    let c1 = 255.5;
    let c2 = 255.5;
    let r_scale = 256.0;
    let mut img = vec![50.0_f64; dim1 * dim2];
    for r in 0..dim1 {
        for c in 0..dim2 {
            let dy = r as f64 - c1;
            let dx = c as f64 - c2;
            let rad = dy.hypot(dx).max(1e-6);
            let rho = rad / r_scale;
            let dr = 6.0 * rho.powi(3);
            let dd1 = dr * dy / rad;
            let dd2 = dr * dx / rad;
            let tth = eval_tth_at(&p, &tc, r as f64 + dd1, c as f64 + dd2, 0.0);
            let mut val = 50.0;
            for &rt in &tths {
                let dt = (tth - rt) / 0.002;
                if dt.abs() < 5.0 {
                    val += 2000.0 * (-0.5 * dt * dt).exp();
                }
            }
            img[r * dim2 + c] = val;
        }
    }

    let opts_1pass = DistortionImageOptions {
        distortion: DistortionOptions {
            model: DistortionModel::RadialOptical { max_order: 5 },
            refine_poni: false,
            ..Default::default()
        },
        n_passes: 1,
        search_half_width_px: Some(4),
        ..Default::default()
    };
    let res_1pass = estimate_distortion_image(&img, dim1, dim2, None, &p, &cal, &opts_1pass)
        .expect("1-pass estimate_distortion_image");

    let opts = DistortionImageOptions {
        distortion: DistortionOptions {
            model: DistortionModel::RadialOptical { max_order: 5 },
            refine_poni: false,
            ..Default::default()
        },
        n_passes: 3,
        ..Default::default()
    };
    let res = estimate_distortion_image(&img, dim1, dim2, None, &p, &cal, &opts)
        .expect("estimate_distortion_image");
    assert_eq!(res.n_passes_completed, 3);
    assert!(res.distortion.significant);
    // Iterative re-picking must pull in outer points missed by the 1-pass ±4 px window.
    assert!(
        res.points[0].len() > res_1pass.points[0].len(),
        "expected 3-pass re-picking to recover more points than 1-pass: {} vs {}",
        res.points[0].len(),
        res_1pass.points[0].len()
    );
    let outer_pts = (0..res.points[0].len())
        .filter(|&i| {
            let r = (res.points[0].d1[i] - c1).hypot(res.points[0].d2[i] - c2);
            r > 235.0
        })
        .count();
    assert!(
        outer_pts >= 20,
        "expected >= 20 outer corner points (r > 235 px), got {outer_pts}"
    );
    // Verify fitted displacement at corner matches true +6*rho^3 in both sign and magnitude.
    let (est_d1, est_d2) = res.distortion.field.displacement_px(440.0, 440.0);
    let dy = 440.0 - c1;
    let dx = 440.0 - c2;
    let rad = dy.hypot(dx);
    let dr_true = 6.0 * (rad / r_scale).powi(3);
    let true_d1 = dr_true * dy / rad;
    let true_d2 = dr_true * dx / rad;
    assert!(
        (est_d1 - true_d1).abs() < 0.35 && (est_d2 - true_d2).abs() < 0.35,
        "corner displacement mismatch: got ({est_d1:.2}, {est_d2:.2}), expected ({true_d1:.2}, {true_d2:.2})"
    );
    assert!(
        res.distortion.rms_after_px < 0.15,
        "expected < 0.15 px after iterative re-picking, got {:.3} px (init={:.3} px)",
        res.distortion.rms_after_px,
        res.initial_rms_px
    );
    assert!(
        res.distortion.cv_rms_px < 0.20,
        "CV RMS too large: {:.3} px",
        res.distortion.cv_rms_px
    );
}

#[test]
fn smooth_spline_suppresses_rigid_rotation_nullspace_while_preserving_real_twist() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let mut p = make_test_poni();
    p.poni1 = 512.0 * p.pixel1;
    p.poni2 = 512.0 * p.pixel2;
    p.rot1 = 1.2_f64.to_radians();
    p.rot2 = -0.9_f64.to_radians();

    // 1. Single centered exposure with pure radial pincushion distortion + small noise:
    //    SmoothSpline at grid=10 and grid=16 must have near-zero net rigid rotation
    //    and near-zero mean curl (|mean_curl * R| << max |δ|).
    let r_scale = 512.0;
    let distort_radial = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let dy = d1 - 512.0;
        let dx = d2 - 512.0;
        let r = dy.hypot(dx).max(1e-6);
        let rho = r / r_scale;
        let dr = 3.5 * rho.powi(3) - 0.8 * rho.powi(5);
        (dr * dy / r, dr * dx / r, 0.0)
    };
    let mut pts = sample_ring_points_with_distortion(&p, &cal, dim1, dim2, distort_radial);
    // Add deterministic ~0.08 px measurement noise to excite any nullspace mode.
    let mut seed = 0x1234_5678_9abc_def0_u64;
    for i in 0..pts.len() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u1 = ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u2 = ((seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
        pts.d1[i] += 0.15 * u1;
        pts.d2[i] += 0.15 * u2;
    }

    for grid in [10usize, 16usize] {
        let res = estimate_distortion(
            &pts,
            dim1,
            dim2,
            &p,
            &cal,
            &DistortionOptions {
                model: DistortionModel::SmoothSpline {
                    grid_nx: grid,
                    grid_ny: grid,
                    smoothness: 1.0,
                },
                refine_poni: true,
                ..Default::default()
            },
        )
        .expect("SmoothSpline single centered radial fit");

        assert!(res.significant);
        assert!(
            res.rms_after_px < 0.12,
            "grid={grid}: expected rms_after_px < 0.12, got {:.4}",
            res.rms_after_px
        );

        // Measure max |δ|, mean curl (∂δd₁/∂d₂ - ∂δd₂/∂d₁), and net rigid rotation
        // amplitude across the interior.
        let mut max_disp = 0.0_f64;
        let mut curl_sum = 0.0_f64;
        let mut rot_num = 0.0_f64;
        let mut rot_den = 0.0_f64;
        let mut cnt = 0usize;
        let h = 4.0;
        for gr in 0..16 {
            let d1 = 96.0 + (gr as f64) * (832.0 / 15.0);
            let dy = d1 - 512.0;
            for gc in 0..16 {
                let d2 = 96.0 + (gc as f64) * (832.0 / 15.0);
                let dx = d2 - 512.0;
                let (dd1, dd2) = res.field.displacement_px(d1, d2);
                max_disp = max_disp.max(dd1.hypot(dd2));
                rot_num += dx * dd1 - dy * dd2;
                rot_den += dx * dx + dy * dy;
                let (p_x1, _) = res.field.displacement_px(d1, d2 + h);
                let (m_x1, _) = res.field.displacement_px(d1, d2 - h);
                let (_, p_y2) = res.field.displacement_px(d1 + h, d2);
                let (_, m_y2) = res.field.displacement_px(d1 - h, d2);
                let curl = (p_x1 - m_x1) / (2.0 * h) - (p_y2 - m_y2) / (2.0 * h);
                curl_sum += curl;
                cnt += 1;
            }
        }
        let mean_curl_px = (curl_sum / cnt as f64).abs() * r_scale;
        let net_rot_px = (rot_num / rot_den).abs() * r_scale;
        assert!(
            max_disp > 1.5,
            "grid={grid}: expected real radial field (max |δ| > 1.5 px), got {max_disp:.3}"
        );
        assert!(
            mean_curl_px < 0.05 * max_disp,
            "grid={grid}: spurious curl swirl too large: |mean curl|*R = {mean_curl_px:.4} px vs max |δ| = {max_disp:.3} px"
        );
        assert!(
            net_rot_px < 0.02 * max_disp,
            "grid={grid}: spurious net rigid rotation too large: {net_rot_px:.4} px vs max |δ| = {max_disp:.3} px"
        );
    }

    // 2. Multi-exposure fit with a real non-uniform twist + shear across shifted
    //    beam centers must still recover both (δd₁, δd₂) accurately.
    let distort_twist = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let y = (d1 - 512.0) / 512.0;
        let x = (d2 - 512.0) / 512.0;
        let r2 = x * x + y * y;
        // Non-uniform radial-dependent twist (zero mean rigid rotation) + shear:
        let swirl = 2.0 * (r2 - 0.5);
        let dd1 = swirl * x + 1.5 * x * y;
        let dd2 = -swirl * y + 1.2 * (x * x - y * y);
        (dd1, dd2, 0.0)
    };
    let mut p1 = make_test_poni();
    p1.poni1 = 350.0 * p1.pixel1;
    p1.poni2 = 370.0 * p1.pixel2;
    let mut p2 = make_test_poni();
    p2.poni1 = 680.0 * p2.pixel1;
    p2.poni2 = 390.0 * p2.pixel2;
    let mut p3 = make_test_poni();
    p3.poni1 = 460.0 * p3.pixel1;
    p3.poni2 = 690.0 * p3.pixel2;

    let pts1 = sample_ring_points_with_distortion(&p1, &cal, dim1, dim2, distort_twist);
    let pts2 = sample_ring_points_with_distortion(&p2, &cal, dim1, dim2, distort_twist);
    let pts3 = sample_ring_points_with_distortion(&p3, &cal, dim1, dim2, distort_twist);
    let obs = [
        DistortionObservation {
            points: &pts1,
            poni: &p1,
            calibrant: &cal,
        },
        DistortionObservation {
            points: &pts2,
            poni: &p2,
            calibrant: &cal,
        },
        DistortionObservation {
            points: &pts3,
            poni: &p3,
            calibrant: &cal,
        },
    ];
    let res_multi = estimate_distortion_multi(
        &obs,
        dim1,
        dim2,
        &DistortionOptions {
            model: DistortionModel::SmoothSpline {
                grid_nx: 10,
                grid_ny: 10,
                smoothness: 0.2,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("multi-exposure real twist SmoothSpline fit");

    assert!(res_multi.significant);
    assert!(
        res_multi.rms_after_px < 0.12,
        "multi-exposure twist rms_after_px={:.4}",
        res_multi.rms_after_px
    );
    for &(r, c) in &[
        (280.0, 280.0),
        (740.0, 300.0),
        (310.0, 730.0),
        (720.0, 720.0),
    ] {
        let (est1, est2) = res_multi.field.displacement_px(r, c);
        let (t1, t2, _) = distort_twist(r, c);
        assert!(
            (est1 - t1).abs() < 0.25 && (est2 - t2).abs() < 0.25,
            "multi-exposure twist mismatch at ({r}, {c}): got ({est1:.3}, {est2:.3}), expected ({t1:.3}, {t2:.3})"
        );
    }

    // 3. Real centered MarCCD dataset (LaB6_40keV_MarCCD, grid=10, smoothness=1.0):
    //    must have near-zero net rigid rotation and near-zero mean curl instead of
    //    drifting into a multi-pixel swirl.
    if std::path::Path::new("test_data/LaB6_40keV_MarCCD.tif").exists() {
        let frame = crate::frame::Frame::from_tiff("test_data/LaB6_40keV_MarCCD.tif".to_string())
            .expect("load LaB6_40keV_MarCCD.tif");
        let poni_mar =
            Poni::load("test_data/LaB6_40keV_MarCCD.poni").expect("load LaB6_40keV_MarCCD.poni");
        let cal_lab6 = Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D")
            .expect("load LaB6_SRM660b.D");
        let mar_res = estimate_distortion_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &poni_mar,
            &cal_lab6,
            &DistortionImageOptions {
                distortion: DistortionOptions {
                    model: DistortionModel::SmoothSpline {
                        grid_nx: 10,
                        grid_ny: 10,
                        smoothness: 1.0,
                    },
                    refine_poni: true,
                    ..Default::default()
                },
                n_passes: 2,
                ..Default::default()
            },
        )
        .expect("LaB6_40keV_MarCCD SmoothSpline fit");

        let r_half = 0.5 * (frame.dim1.max(frame.dim2) as f64);
        let c1 = 0.5 * (frame.dim1 as f64);
        let c2 = 0.5 * (frame.dim2 as f64);
        let mut max_disp = 0.0_f64;
        let mut curl_sum = 0.0_f64;
        let mut rot_num = 0.0_f64;
        let mut rot_den = 0.0_f64;
        let mut cnt = 0usize;
        let h = 4.0;
        for gr in 0..16 {
            let d1 = 0.15 * frame.dim1 as f64 + (gr as f64) * (0.70 * frame.dim1 as f64 / 15.0);
            let dy = d1 - c1;
            for gc in 0..16 {
                let d2 = 0.15 * frame.dim2 as f64 + (gc as f64) * (0.70 * frame.dim2 as f64 / 15.0);
                let dx = d2 - c2;
                let (dd1, dd2) = mar_res.distortion.field.displacement_px(d1, d2);
                max_disp = max_disp.max(dd1.hypot(dd2));
                rot_num += dx * dd1 - dy * dd2;
                rot_den += dx * dx + dy * dy;
                let (p_x1, _) = mar_res.distortion.field.displacement_px(d1, d2 + h);
                let (m_x1, _) = mar_res.distortion.field.displacement_px(d1, d2 - h);
                let (_, p_y2) = mar_res.distortion.field.displacement_px(d1 + h, d2);
                let (_, m_y2) = mar_res.distortion.field.displacement_px(d1 - h, d2);
                curl_sum += (p_x1 - m_x1) / (2.0 * h) - (p_y2 - m_y2) / (2.0 * h);
                cnt += 1;
            }
        }
        let mean_curl_px = (curl_sum / cnt as f64).abs() * r_half;
        let net_rot_px = (rot_num / rot_den).abs() * r_half;
        assert!(
            net_rot_px < 0.05 && mean_curl_px < 0.15,
            "LaB6_40keV_MarCCD drifted into rigid rotation / curl swirl: net_rot={net_rot_px:.4} px, |mean_curl|*R={mean_curl_px:.4} px (max|δ|={max_disp:.3} px)"
        );
    }
}

#[test]
fn per_module_fit_rotation_without_z_and_to_detector_roundtrip() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let base_poni = make_test_poni();
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let mod_h = 500usize;
    let mod_w = 500usize;
    let gap_h = 24usize;
    let gap_w = 24usize;
    let true_offsets = [
        ModuleOffset {
            row_index: 0,
            col_index: 0,
            dd1_px: 1.0,
            dd2_px: -0.9,
            rot_rad: 0.22_f64.to_radians(),
            dz_m: 0.0,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 0,
            col_index: 1,
            dd1_px: -1.0,
            dd2_px: 0.9,
            rot_rad: -0.22_f64.to_radians(),
            dz_m: 0.0,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 1,
            col_index: 0,
            dd1_px: 0.6,
            dd2_px: 1.1,
            rot_rad: -0.18_f64.to_radians(),
            dz_m: 0.0,
            n_points: 0,
        },
        ModuleOffset {
            row_index: 1,
            col_index: 1,
            dd1_px: -0.6,
            dd2_px: -1.1,
            rot_rad: 0.18_f64.to_radians(),
            dz_m: 0.0,
            n_points: 0,
        },
    ];

    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        if let Some(m) = module_index(d1, d2, mod_h, mod_w, gap_h, gap_w, 2, 2) {
            let (dd1, dd2) = module_displacement_at_grid(
                &true_offsets[m],
                d1 + 0.5,
                d2 + 0.5,
                mod_h,
                mod_w,
                gap_h,
                gap_w,
            );
            (dd1, dd2, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    let ponis: Vec<Poni> = [(0.0, 0.0), (0.025, -0.025), (-0.025, 0.025)]
        .into_iter()
        .map(|(dp1, dp2)| Poni {
            poni1: base_poni.poni1 + dp1,
            poni2: base_poni.poni2 + dp2,
            ..base_poni.clone()
        })
        .collect();
    let pts: Vec<CalibrationPoints> = ponis
        .iter()
        .map(|p| sample_ring_points_with_distortion(p, &cal, dim1, dim2, distort))
        .collect();
    let obs: Vec<DistortionObservation<'_>> = pts
        .iter()
        .zip(&ponis)
        .map(|(points, poni)| DistortionObservation {
            points,
            poni,
            calibrant: &cal,
        })
        .collect();

    let res = estimate_distortion_multi(
        &obs,
        dim1,
        dim2,
        &DistortionOptions {
            model: DistortionModel::PerModule {
                module_height: mod_h,
                module_width: mod_w,
                gap_height: gap_h,
                gap_width: gap_w,
                fit_rotation: true,
                fit_z: false,
                regularization: 1e-4,
            },
            refine_poni: true,
            ..Default::default()
        },
    )
    .expect("PerModule rotation without z");

    assert!(res.significant);
    assert!(res.rms_after_px < 0.03, "rms_after={:.4}", res.rms_after_px);
    for (m, off) in res.module_offsets.iter().enumerate() {
        assert_eq!(off.dz_m, 0.0);
        let exp = &true_offsets[m];
        assert!(
            (off.rot_rad - exp.rot_rad).abs() < 3e-4
                && (off.dd1_px - exp.dd1_px).abs() < 0.1
                && (off.dd2_px - exp.dd2_px).abs() < 0.1,
            "module {m} mismatch: got ({:.3}, {:.3}, {:.4}°), expected ({:.3}, {:.3}, {:.4}°)",
            off.dd1_px,
            off.dd2_px,
            off.rot_rad.to_degrees(),
            exp.dd1_px,
            exp.dd2_px,
            exp.rot_rad.to_degrees()
        );
    }

    // Verify to_detector pixel centers match displacement_px identically for active pixels.
    let det = res
        .field
        .to_detector(dim1, dim2, base_poni.pixel1, base_poni.pixel2, None)
        .expect("to_detector");
    for &(r, c) in &[(100usize, 120usize), (420, 410), (700, 200), (800, 820)] {
        let [p0, p1, p2] = det.position([dim1, dim2], r as f64 + 0.5, c as f64 + 0.5);
        let (dd1, dd2) = res.field.displacement_px(r as f64, c as f64);
        let exp1 = (r as f64 + 0.5 + dd1) * base_poni.pixel1;
        let exp2 = (c as f64 + 0.5 + dd2) * base_poni.pixel2;
        assert!(
            p0.abs() < 1e-12 && (p1 - exp1).abs() < 1e-11 && (p2 - exp2).abs() < 1e-11,
            "to_detector mismatch at ({r}, {c}): got ({p0:.3e}, {p1:.9}, {p2:.9}), expected (0, {exp1:.9}, {exp2:.9})"
        );
    }

    // Regression: rotation-free shifts fitted with fit_rotation=true keep rot_rad near 0.
    let pts_no_rot: Vec<CalibrationPoints> = ponis
        .iter()
        .map(|p| {
            sample_ring_points_with_distortion(p, &cal, dim1, dim2, |d1, d2| {
                if let Some(m) = module_index(d1, d2, mod_h, mod_w, gap_h, gap_w, 2, 2) {
                    (true_offsets[m].dd1_px, true_offsets[m].dd2_px, 0.0)
                } else {
                    (0.0, 0.0, 0.0)
                }
            })
        })
        .collect();
    let obs_no_rot: Vec<DistortionObservation<'_>> = pts_no_rot
        .iter()
        .zip(&ponis)
        .map(|(points, poni)| DistortionObservation {
            points,
            poni,
            calibrant: &cal,
        })
        .collect();
    let res_no_rot = estimate_distortion_multi(
        &obs_no_rot,
        dim1,
        dim2,
        &DistortionOptions {
            model: DistortionModel::PerModule {
                module_height: mod_h,
                module_width: mod_w,
                gap_height: gap_h,
                gap_width: gap_w,
                fit_rotation: true,
                fit_z: false,
                regularization: 1e-4,
            },
            refine_poni: false,
            ..Default::default()
        },
    )
    .expect("PerModule zero rotation regression");
    for off in &res_no_rot.module_offsets {
        assert!(
            off.rot_rad.abs() < 2e-4,
            "spurious rotation {:.5} deg on rotation-free tiles",
            off.rot_rad.to_degrees()
        );
    }
}

#[test]
fn per_module_single_exposure_rotation_gauge_stays_bounded() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let mut poni = make_test_poni();
    // Perpendicular geometry: a global rigid in-plane detector rotation is completely
    // unobservable from concentric powder rings on a single exposure.
    poni.rot1 = 0.0;
    poni.rot2 = 0.0;
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let mod_h = 500usize;
    let mod_w = 500usize;
    let gap_h = 24usize;
    let gap_w = 24usize;
    let alpha = 0.25_f64.to_radians();
    let distort = |d1: f64, d2: f64| -> (f64, f64, f64) {
        let dr = (d1 + 0.5) - 512.0;
        let dc = (d2 + 0.5) - 512.0;
        let (s, c) = alpha.sin_cos();
        ((c - 1.0) * dr - s * dc, s * dr + (c - 1.0) * dc, 0.0)
    };
    let pts = sample_ring_points_with_distortion(&poni, &cal, dim1, dim2, distort);
    let res = estimate_distortion(
        &pts,
        dim1,
        dim2,
        &poni,
        &cal,
        &DistortionOptions {
            model: DistortionModel::PerModule {
                module_height: mod_h,
                module_width: mod_w,
                gap_height: gap_h,
                gap_width: gap_w,
                fit_rotation: true,
                fit_z: false,
                regularization: 1e-2,
            },
            refine_poni: true,
            ..Default::default()
        },
    )
    .expect("single exposure global rotation gauge");
    // The rigid-array rotation gauge must suppress unobservable global swirl instead of
    // attributing it to spurious module rotations or shifts.
    assert!(
        !res.significant,
        "global array rotation unexpectedly significant: rms {:.4} -> {:.4}, cv {:.4}",
        res.rms_before_px, res.rms_after_px, res.cv_rms_px
    );
    for off in &res.module_offsets {
        assert!(
            off.rot_rad.abs() < 5e-4,
            "unobservable global array rotation leaked into module ({}, {}): {:.4} deg",
            off.row_index,
            off.col_index,
            off.rot_rad.to_degrees()
        );
    }
}

#[test]
fn dz_pixel_shift_rejects_non_finite_dz() {
    let poni = Poni {
        distance: 0.2,
        poni1: 0.05,
        poni2: 0.05,
        pixel1: 1e-4,
        pixel2: 1e-4,
        wavelength: 1e-10,
        ..Default::default()
    };
    let tc = TrigonometricConstants::new(&poni);
    assert!(dz_pixel_shift(&poni, &tc, 600.0, 600.0, f64::NAN).is_none());
    assert!(dz_pixel_shift(&poni, &tc, 600.0, 600.0, f64::INFINITY).is_none());
    assert_eq!(
        dz_pixel_shift(&poni, &tc, 600.0, 600.0, 0.0),
        Some((0.0, 0.0))
    );
}

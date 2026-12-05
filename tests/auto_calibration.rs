use std::f64::consts::PI;

use dioptrin::calibration::{
    AutoCalibrateError, AutoCalibrateImageOptions, Calibrant, auto_calibrate_image,
    auto_calibrate_image_with_mask,
};
use dioptrin::frame::Frame;
use dioptrin::poni::Poni;

fn assert_poni_close(
    label: &str,
    got: &Poni,
    truth: &Poni,
    max_rel_dist: f64,
    max_poni_px: f64,
    max_rot_rad: f64,
) {
    let rel_dist = (got.distance - truth.distance).abs() / truth.distance;
    let dp1_px = (got.poni1 - truth.poni1).abs() / truth.pixel1;
    let dp2_px = (got.poni2 - truth.poni2).abs() / truth.pixel2;
    let drot1 = (got.rot1 - truth.rot1).abs();
    let drot2 = (got.rot2 - truth.rot2).abs();
    assert!(
        rel_dist < max_rel_dist,
        "{label}: distance rel err {rel_dist:.3e} >= {max_rel_dist:.3e} (got {}, truth {})",
        got.distance,
        truth.distance
    );
    assert!(
        dp1_px < max_poni_px && dp2_px < max_poni_px,
        "{label}: poni err ({dp1_px:.2} px, {dp2_px:.2} px) >= {max_poni_px} px"
    );
    assert!(
        drot1 < max_rot_rad && drot2 < max_rot_rad,
        "{label}: rot err ({drot1:.3e}, {drot2:.3e}) >= {max_rot_rad:.3e} rad"
    );
}

// ---------- Synthetic diffraction image helper ----------

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f64(state: &mut u64) -> f64 {
    (next_u64(state) >> 11) as f64 / ((1u64 << 53) as f64)
}

fn tth_forward(poni: &Poni, d1: f64, d2: f64) -> f64 {
    let p1 = (d1 + 0.5) * poni.pixel1 - poni.poni1;
    let p2 = (d2 + 0.5) * poni.pixel2 - poni.poni2;
    let p3 = poni.distance;
    let (sr1, cr1) = poni.rot1.sin_cos();
    let (sr2, cr2) = poni.rot2.sin_cos();
    let (sr3, cr3) = poni.rot3.sin_cos();
    let x =
        p1 * cr2 * cr3 + p2 * (cr3 * sr1 * sr2 - cr1 * sr3) - p3 * (cr1 * cr3 * sr2 + sr1 * sr3);
    let y =
        p1 * cr2 * sr3 + p2 * (cr1 * cr3 + sr1 * sr2 * sr3) - p3 * (-(cr3 * sr1) + cr1 * sr2 * sr3);
    let z = p1 * sr2 - p2 * cr2 * sr1 + p3 * cr1 * cr2;
    (x * x + y * y).sqrt().atan2(z)
}

struct SynthSpec {
    dim1: usize,
    dim2: usize,
    ring_sigma_rad: f64,
    baseline: f64,
    noise_amp: f64,
    spots_per_ring: Option<usize>,
    n_outliers: usize,
    seed: u64,
}

fn render_synthetic(poni: &Poni, cal: &Calibrant, spec: &SynthSpec) -> Vec<f64> {
    let mut rng = spec.seed;
    let mut img = vec![spec.baseline; spec.dim1 * spec.dim2];
    let rings: Vec<f64> = cal
        .two_theta_rad(poni.wavelength)
        .into_iter()
        .flatten()
        .take(20)
        .collect();

    if let Some(n_spots) = spec.spots_per_ring {
        let (sr1, cr1) = poni.rot1.sin_cos();
        let (sr2, cr2) = poni.rot2.sin_cos();
        let (sr3, cr3) = poni.rot3.sin_cos();
        let r00 = cr2 * cr3;
        let r01 = cr3 * sr1 * sr2 - cr1 * sr3;
        let r02 = -(cr1 * cr3 * sr2 + sr1 * sr3);
        let r10 = cr2 * sr3;
        let r11 = cr1 * cr3 + sr1 * sr2 * sr3;
        let r12 = cr3 * sr1 - cr1 * sr2 * sr3;
        let r20 = sr2;
        let r21 = -cr2 * sr1;
        let r22 = cr1 * cr2;

        for (k, &tth) in rings.iter().enumerate() {
            let amp_base = 800.0 / (1.0 + 0.15 * k as f64);
            for _ in 0..n_spots {
                let phi = 2.0 * PI * rand_f64(&mut rng);
                let (st, ct) = tth.sin_cos();
                let (sp, cp) = phi.sin_cos();
                let (ux, uy, uz) = (st * cp, st * sp, ct);
                let q1 = r00 * ux + r10 * uy + r20 * uz;
                let q2 = r01 * ux + r11 * uy + r21 * uz;
                let q3 = r02 * ux + r12 * uy + r22 * uz;
                if q3 <= 1e-6 {
                    continue;
                }
                let t = poni.distance / q3;
                let d1 = (t * q1 + poni.poni1) / poni.pixel1 - 0.5;
                let d2 = (t * q2 + poni.poni2) / poni.pixel2 - 0.5;
                if d1 < 3.0
                    || d2 < 3.0
                    || d1 >= spec.dim1 as f64 - 3.0
                    || d2 >= spec.dim2 as f64 - 3.0
                {
                    continue;
                }
                let amp = amp_base * (0.5 + rand_f64(&mut rng));
                let sig = 1.5;
                let i0 = (d1 as isize - 5).max(0) as usize;
                let i1 = (d1 as isize + 5).min(spec.dim1 as isize - 1) as usize;
                let j0 = (d2 as isize - 5).max(0) as usize;
                let j1 = (d2 as isize + 5).min(spec.dim2 as isize - 1) as usize;
                for i in i0..=i1 {
                    let dy = i as f64 - d1;
                    for j in j0..=j1 {
                        let dx = j as f64 - d2;
                        img[i * spec.dim2 + j] +=
                            amp * (-(dy * dy + dx * dx) / (2.0 * sig * sig)).exp();
                    }
                }
            }
        }
    } else {
        let two_s2 = 2.0 * spec.ring_sigma_rad * spec.ring_sigma_rad;
        for i in 0..spec.dim1 {
            for j in 0..spec.dim2 {
                let tth = tth_forward(poni, i as f64, j as f64);
                let mut val = spec.baseline;
                for (k, &rt) in rings.iter().enumerate() {
                    let dt = tth - rt;
                    if dt.abs() < 4.5 * spec.ring_sigma_rad {
                        let amp = 600.0 / (1.0 + 0.12 * k as f64);
                        val += amp * (-(dt * dt) / two_s2).exp();
                    }
                }
                img[i * spec.dim2 + j] = val;
            }
        }
    }

    for _ in 0..spec.n_outliers {
        let d1 = 8.0 + rand_f64(&mut rng) * (spec.dim1 - 16) as f64;
        let d2 = 8.0 + rand_f64(&mut rng) * (spec.dim2 - 16) as f64;
        let amp = 3000.0 + 4000.0 * rand_f64(&mut rng);
        let sig = 1.8;
        let i0 = (d1 as isize - 6).max(0) as usize;
        let i1 = (d1 as isize + 6).min(spec.dim1 as isize - 1) as usize;
        let j0 = (d2 as isize - 6).max(0) as usize;
        let j1 = (d2 as isize + 6).min(spec.dim2 as isize - 1) as usize;
        for i in i0..=i1 {
            let dy = i as f64 - d1;
            for j in j0..=j1 {
                let dx = j as f64 - d2;
                img[i * spec.dim2 + j] += amp * (-(dy * dy + dx * dx) / (2.0 * sig * sig)).exp();
            }
        }
    }

    if spec.noise_amp > 0.0 {
        for v in &mut img {
            let u = rand_f64(&mut rng) + rand_f64(&mut rng) - 1.0;
            *v += u * spec.noise_amp;
        }
    }
    img
}

// ---------- Self-contained synthetic tests (always run on CI) ----------

#[test]
fn auto_calibrate_image_synthetic_variants() {
    let ceo2 = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");

    // (a) Standard 512x512 tilted CeO2, blind and hinted.
    let mut truth = Poni::new();
    truth.pixel1 = 100e-6;
    truth.pixel2 = 100e-6;
    truth.distance = 0.15;
    truth.poni1 = (270.3 + 0.5) * 100e-6;
    truth.poni2 = (241.7 + 0.5) * 100e-6;
    truth.rot1 = 0.03;
    truth.rot2 = -0.02;
    truth.wavelength = 3.0e-11;

    let img = render_synthetic(
        &truth,
        &ceo2,
        &SynthSpec {
            dim1: 512,
            dim2: 512,
            ring_sigma_rad: 8.0e-4,
            baseline: 100.0,
            noise_amp: 5.0,
            spots_per_ring: None,
            n_outliers: 0,
            seed: 42,
        },
    );
    for d0 in [None, Some(0.18)] {
        let opts = AutoCalibrateImageOptions {
            starting_distance: d0,
            ..Default::default()
        };
        let (res, diag) = auto_calibrate_image(
            &img,
            512,
            512,
            &ceo2,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
        )
        .expect("synthetic CeO2 should calibrate");
        assert!(diag.n_identified_ellipses >= 5);
        assert_poni_close(
            &format!("synth standard (d0={d0:?})"),
            &res.poni,
            &truth,
            5e-4,
            0.5,
            5e-4,
        );
    }

    // (b) Gap row/col (-1), zero border, and explicit user mask.
    let mut img_masked = img.clone();
    for j in 0..512 {
        img_masked[256 * 512 + j] = -1.0;
        for b in 0..10 {
            img_masked[b * 512 + j] = 0.0;
            img_masked[(511 - b) * 512 + j] = 0.0;
        }
    }
    for i in 0..512 {
        img_masked[i * 512 + 256] = -1.0;
    }
    let mut user_mask = vec![false; 512 * 512];
    for i in 0..40 {
        for j in 0..40 {
            user_mask[i * 512 + j] = true;
            img_masked[i * 512 + j] = 1e6; // bright artifact hidden behind user mask
        }
    }
    let (res_m, _) = auto_calibrate_image_with_mask(
        &img_masked,
        512,
        512,
        Some(&user_mask),
        &ceo2,
        truth.wavelength,
        truth.pixel1,
        truth.pixel2,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("masked synthetic CeO2 should calibrate");
    assert_poni_close("synth masked", &res_m.poni, &truth, 1e-3, 1.0, 1e-3);

    // (c) Non-square pixels (100 x 150 um).
    let mut truth_ns = truth.clone();
    truth_ns.pixel1 = 100e-6;
    truth_ns.pixel2 = 150e-6;
    truth_ns.poni1 = (270.3 + 0.5) * 100e-6;
    truth_ns.poni2 = (180.4 + 0.5) * 150e-6;
    let img_ns = render_synthetic(
        &truth_ns,
        &ceo2,
        &SynthSpec {
            dim1: 512,
            dim2: 384,
            ring_sigma_rad: 8.0e-4,
            baseline: 100.0,
            noise_amp: 5.0,
            spots_per_ring: None,
            n_outliers: 0,
            seed: 43,
        },
    );
    let (res_ns, _) = auto_calibrate_image(
        &img_ns,
        512,
        384,
        &ceo2,
        truth_ns.wavelength,
        truth_ns.pixel1,
        truth_ns.pixel2,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("non-square pixel synthetic CeO2 should calibrate");
    assert_poni_close("synth non-square", &res_ns.poni, &truth_ns, 1e-3, 1.0, 1e-3);

    // (d) Dark-subtracted image with zero-mean background noise (~50% negative pixels).
    let img_dark = render_synthetic(
        &truth,
        &ceo2,
        &SynthSpec {
            dim1: 512,
            dim2: 512,
            ring_sigma_rad: 8.0e-4,
            baseline: 0.0,
            noise_amp: 12.0,
            spots_per_ring: None,
            n_outliers: 0,
            seed: 44,
        },
    );
    let (res_dark, _) = auto_calibrate_image(
        &img_dark,
        512,
        512,
        &ceo2,
        truth.wavelength,
        truth.pixel1,
        truth.pixel2,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("dark-subtracted synthetic CeO2 should calibrate");
    assert_poni_close(
        "synth dark-subtracted",
        &res_dark.poni,
        &truth,
        1e-3,
        1.0,
        1e-3,
    );

    // (e) Spotty powder (24 discrete spots/ring + 20 bright outliers), blind.
    let mut truth_sp = truth.clone();
    truth_sp.distance = 0.10;
    let img_spotty = render_synthetic(
        &truth_sp,
        &ceo2,
        &SynthSpec {
            dim1: 512,
            dim2: 512,
            ring_sigma_rad: 8.0e-4,
            baseline: 100.0,
            noise_amp: 6.0,
            spots_per_ring: Some(24),
            n_outliers: 20,
            seed: 45,
        },
    );
    let (res_sp, _) = auto_calibrate_image(
        &img_spotty,
        512,
        512,
        &ceo2,
        truth_sp.wavelength,
        truth_sp.pixel1,
        truth_sp.pixel2,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("spotty synthetic CeO2 should calibrate blind");
    assert_poni_close("synth spotty", &res_sp.poni, &truth_sp, 2e-3, 3.0, 3e-3);
}

#[test]
fn auto_calibrate_image_rejects_invalid_and_uncalibratable_inputs() {
    let ceo2 = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let opts = AutoCalibrateImageOptions::default();

    // Shape mismatch → InvalidInput (must not panic).
    let err =
        auto_calibrate_image(&[1.0; 100], 16, 16, &ceo2, 3e-11, 1e-4, 1e-4, &opts).unwrap_err();
    assert!(matches!(err, AutoCalibrateError::InvalidInput(_)));

    // Too small → InvalidInput.
    let err = auto_calibrate_image(&[1.0; 64], 8, 8, &ceo2, 3e-11, 1e-4, 1e-4, &opts).unwrap_err();
    assert!(matches!(err, AutoCalibrateError::InvalidInput(_)));

    // Non-positive wavelength / pixel size → InvalidInput.
    let img = vec![10.0; 64 * 64];
    assert!(matches!(
        auto_calibrate_image(&img, 64, 64, &ceo2, 0.0, 1e-4, 1e-4, &opts),
        Err(AutoCalibrateError::InvalidInput(_))
    ));
    assert!(matches!(
        auto_calibrate_image(&img, 64, 64, &ceo2, 3e-11, -1e-4, 1e-4, &opts),
        Err(AutoCalibrateError::InvalidInput(_))
    ));

    // Flat image → Err.
    assert!(auto_calibrate_image(&img, 64, 64, &ceo2, 3e-11, 1e-4, 1e-4, &opts).is_err());

    // All-NaN image → Err.
    let nan_img = vec![f64::NAN; 64 * 64];
    assert!(auto_calibrate_image(&nan_img, 64, 64, &ceo2, 3e-11, 1e-4, 1e-4, &opts).is_err());

    // Pure random noise → Err.
    let mut rng = 99u64;
    let noise: Vec<f64> = (0..128 * 128)
        .map(|_| 100.0 + 10.0 * rand_f64(&mut rng))
        .collect();
    assert!(auto_calibrate_image(&noise, 128, 128, &ceo2, 3e-11, 1e-4, 1e-4, &opts).is_err());

    // Long-distance strip (D=1.0 m) with hint 1.0 m must NOT return an unverified wrong geometry.
    let mut strip_poni = Poni::new();
    strip_poni.pixel1 = 172e-6;
    strip_poni.pixel2 = 172e-6;
    strip_poni.distance = 1.0;
    strip_poni.poni1 = 150.0 * 172e-6;
    strip_poni.poni2 = 200.0 * 172e-6;
    strip_poni.rot1 = 0.05;
    strip_poni.wavelength = 2.0e-11;
    let strip_img = render_synthetic(
        &strip_poni,
        &ceo2,
        &SynthSpec {
            dim1: 200,
            dim2: 800,
            ring_sigma_rad: 5.0e-4,
            baseline: 100.0,
            noise_amp: 5.0,
            spots_per_ring: None,
            n_outliers: 0,
            seed: 77,
        },
    );
    let strip_opts = AutoCalibrateImageOptions {
        starting_distance: Some(1.0),
        ..Default::default()
    };
    if let Ok((res, _)) = auto_calibrate_image(
        &strip_img,
        200,
        800,
        &ceo2,
        strip_poni.wavelength,
        strip_poni.pixel1,
        strip_poni.pixel2,
        &strip_opts,
    ) {
        assert!(
            (res.poni.distance - 1.0).abs() / 1.0 < 0.02,
            "returned Ok with wrong distance: {}",
            res.poni.distance
        );
    }
}

// ---------- Real detector image tests ----------

#[test]
fn auto_calibrate_image_ceo2_pilatus1m_blind_and_hinted() {
    let frame = Frame::from_tiff("test_data/CeO2_Pilatus1M.tif".to_string()).expect("load tiff");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load calibrant");
    let truth = Poni::load("test_data/v1.poni").expect("load truth poni");

    for starting_distance in [None, Some(0.20)] {
        let opts = AutoCalibrateImageOptions {
            starting_distance,
            ..AutoCalibrateImageOptions::default()
        };
        let (res, diag) = auto_calibrate_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            &cal,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
        )
        .expect("CeO2_Pilatus1M auto-calibration should succeed");

        assert!(res.rms_rad < 5e-4, "RMS too high: {:e}", res.rms_rad);
        assert!(
            diag.n_identified_ellipses >= 10,
            "expected >= 10 rings, got {}",
            diag.n_identified_ellipses
        );
        assert_poni_close(
            &format!("CeO2_Pilatus1M (d0={starting_distance:?})"),
            &res.poni,
            &truth,
            2e-3,
            3.0,
            2e-3,
        );
    }
}

#[test]
fn auto_calibrate_image_lab6_marccd_blind_and_hinted() {
    let frame = Frame::from_tiff("test_data/LaB6_40keV_MarCCD.tif".to_string()).expect("load tiff");
    let cal =
        Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load calibrant");
    let truth = Poni::load("test_data/LaB6_40keV_MarCCD.poni").expect("load truth poni");

    for starting_distance in [None, Some(0.20)] {
        let opts = AutoCalibrateImageOptions {
            starting_distance,
            ..AutoCalibrateImageOptions::default()
        };
        let (res, diag) = auto_calibrate_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            &cal,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
        )
        .expect("LaB6_40keV_MarCCD auto-calibration should succeed");

        assert!(res.rms_rad < 5e-4, "RMS too high: {:e}", res.rms_rad);
        assert!(
            diag.n_identified_ellipses >= 12,
            "expected >= 12 rings, got {}",
            diag.n_identified_ellipses
        );
        assert_poni_close(
            &format!("LaB6_40keV_MarCCD (d0={starting_distance:?})"),
            &res.poni,
            &truth,
            2e-3,
            8.0,
            3e-3,
        );
    }
}

#[test]
fn auto_calibrate_legacy_ceo2_side_grid() {
    use dioptrin::calibration::{
        AutoCalibrateOptions, AutoMethod, ImagePeakOptions, auto_calibrate, find_peaks_image,
    };
    let frame = Frame::from_tiff("test_data/ceo2_side.tif".to_string()).expect("load tiff");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load calibrant");
    let truth = Poni::load("test_data/ceo2_side.poni").expect("load truth poni");
    let peaks = find_peaks_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        &ImagePeakOptions {
            threshold_factor: 3.0,
            max_peaks: 5000,
            ..ImagePeakOptions::default()
        },
    );
    let mut opts = AutoCalibrateOptions {
        method: AutoMethod::Auto,
        ..AutoCalibrateOptions::default()
    };
    opts.grid.distance_min = 0.05;
    opts.grid.distance_max = 0.6;
    opts.grid.distance_steps = 18;
    opts.grid.rot_max = 45.0_f64.to_radians();
    opts.grid.rot_steps = 15;
    opts.grid.poni_search_radius_px = 400.0;
    opts.grid.poni_grid_steps = 13;
    opts.grid.tolerance_rad = 8.0e-3;
    opts.grid.max_peaks_for_grid = 400;
    opts.grid.max_ring_index = 12;
    opts.grid.top_k = 50;
    let (res, _diag) = auto_calibrate(
        &peaks,
        &cal,
        truth.wavelength,
        truth.pixel1,
        truth.pixel2,
        &opts,
    )
    .expect("legacy auto_calibrate ceo2_side");
    assert_poni_close("legacy ceo2_side", &res.poni, &truth, 5e-3, 6.0, 1e-2);
}

#[test]
#[ignore = "requires untracked local fixture test_data/LaB6_OffCenter_PE.tif"]
fn auto_calibrate_image_lab6_offcenter_pe_blind_and_hinted() {
    let frame = Frame::from_tiff("test_data/LaB6_OffCenter_PE.tif".to_string()).expect("load tiff");
    let cal =
        Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load calibrant");
    let wavelength = 3.344e-11;
    let pixel = 200e-6;

    for starting_distance in [None, Some(0.50)] {
        let opts = AutoCalibrateImageOptions {
            starting_distance,
            ..AutoCalibrateImageOptions::default()
        };
        let (res, diag) = auto_calibrate_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            &cal,
            wavelength,
            pixel,
            pixel,
            &opts,
        )
        .expect("LaB6_OffCenter_PE auto-calibration should succeed");

        assert!(
            (res.poni.distance - 0.500).abs() < 0.01,
            "expected distance ~0.500 m, got {}",
            res.poni.distance
        );
        assert!(
            res.rms_rad < 1e-3,
            "RMS too high: {:e} (poni={:?}, rings={})",
            res.rms_rad,
            res.poni,
            diag.n_identified_ellipses
        );
        assert!(
            diag.n_identified_ellipses >= 12,
            "expected >= 12 rings, got {}",
            diag.n_identified_ellipses
        );
        // Beam center lies off the 2048-wide detector along axis 2 (> 2048 * 200 µm = 0.4096 m).
        assert!(
            res.poni.poni2 > 2048.0 * pixel,
            "expected off-detector poni2, got {}",
            res.poni.poni2
        );
    }
}

#[test]
fn auto_calibrate_image_ceo2_side_strip_blind_and_hinted() {
    let frame = Frame::from_tiff("test_data/ceo2_side.tif".to_string()).expect("load tiff");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load calibrant");
    let truth = Poni::load("test_data/ceo2_side.poni").expect("load truth poni");

    for starting_distance in [None, Some(0.25)] {
        let opts = AutoCalibrateImageOptions {
            starting_distance,
            ..AutoCalibrateImageOptions::default()
        };
        let mut trace = Vec::new();
        let (res, diag) = dioptrin::calibration::auto_calibrate_image_with_progress(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &cal,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
            |ev| {
                trace.push(format!("{:?}: {}", ev.stage, ev.message));
                true
            },
        )
        .unwrap_or_else(|e| panic!("ceo2_side failed: {e}\ntrace:\n{}", trace.join("\n")));

        assert!(
            res.rms_rad < 1e-3,
            "RMS too high: {:e} (poni={:?}, rings={})",
            res.rms_rad,
            res.poni,
            diag.n_identified_ellipses
        );
        assert!(
            diag.n_identified_ellipses >= 8,
            "expected >= 8 rings, got {}",
            diag.n_identified_ellipses
        );
        assert_poni_close(
            &format!("ceo2_side (d0={starting_distance:?})"),
            &res.poni,
            &truth,
            5e-3,
            6.0,
            5e-3,
        );
    }
}

#[test]
#[ignore = "requires untracked local fixture test_data/LaB6_OffCenter_PE.tif"]
fn auto_calibrate_lab6_offcenter_pe_quarter_sections() {
    use std::time::Instant;

    let frame = Frame::from_tiff("test_data/LaB6_OffCenter_PE.tif".to_string()).expect("load tiff");
    let cal =
        Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load calibrant");
    let wavelength = 3.344e-11;
    let pixel = 200e-6;

    // Reference geometry from the full 2048×2048 image.
    let (full_res, _) = auto_calibrate_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        &cal,
        wavelength,
        pixel,
        pixel,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("full LaB6_OffCenter_PE calibration");
    let truth = full_res.poni;
    println!(
        "\nFull-frame truth: D={:.4} m, poni=({:.1}, {:.1}) px, rot=({:.2}°, {:.2}°)",
        truth.distance,
        truth.poni1 / pixel,
        truth.poni2 / pixel,
        truth.rot1.to_degrees(),
        truth.rot2.to_degrees(),
    );

    // 1/4 area sections (1024×1024) tiled across a 3×3 grid covering every region.
    let crop_h = frame.dim1 / 2;
    let crop_w = frame.dim2 / 2;
    let offsets = [0usize, frame.dim1 / 4, frame.dim1 / 2];

    println!(
        "{:<18} | {:<40} | {:<40}",
        "SECTION (r0,c0)", "BLIND (d0=None)", "HINTED (d0=0.50 m)"
    );
    println!("{}", "-".repeat(104));

    let mut blind_ok = 0usize;
    let mut hinted_ok = 0usize;
    let mut total = 0usize;

    for &r0 in &offsets {
        for &c0 in &offsets {
            total += 1;
            let mut crop = Vec::with_capacity(crop_h * crop_w);
            for i in r0..(r0 + crop_h) {
                let row = i * frame.dim2;
                crop.extend_from_slice(&frame.data[row + c0..row + c0 + crop_w]);
            }
            let expected_p1 = truth.poni1 - (r0 as f64) * pixel;
            let expected_p2 = truth.poni2 - (c0 as f64) * pixel;

            let mut cols = Vec::new();
            for (idx, d0) in [None, Some(0.50)].into_iter().enumerate() {
                let opts = AutoCalibrateImageOptions {
                    starting_distance: d0,
                    ..AutoCalibrateImageOptions::default()
                };
                let t0 = Instant::now();
                let out = auto_calibrate_image(
                    &crop, crop_h, crop_w, &cal, wavelength, pixel, pixel, &opts,
                );
                let ms = t0.elapsed().as_millis();
                match out {
                    Ok((res, diag)) => {
                        let rel_d = (res.poni.distance - truth.distance).abs() / truth.distance;
                        let dp1 = (res.poni.poni1 - expected_p1).abs() / pixel;
                        let dp2 = (res.poni.poni2 - expected_p2).abs() / pixel;
                        let drot = (res.poni.rot1 - truth.rot1)
                            .abs()
                            .max((res.poni.rot2 - truth.rot2).abs())
                            .to_degrees();
                        let ok = rel_d < 0.015 && dp1.max(dp2) < 15.0 && drot < 0.75;
                        if ok {
                            if idx == 0 {
                                blind_ok += 1;
                            } else {
                                hinted_ok += 1;
                            }
                        }
                        let tag = if ok { "OK  " } else { "WRNG" };
                        cols.push(format!(
                            "{tag} d={:.2}% p={:.1}px r={:.2}° {}r {ms}ms",
                            rel_d * 100.0,
                            dp1.max(dp2),
                            drot,
                            diag.n_identified_ellipses
                        ));
                    }
                    Err(e) => {
                        cols.push(format!("ERR  ({e:?}) {ms}ms"));
                    }
                }
            }
            println!(
                "({:>4},{:>4}) {:>4}x{:<4} | {:<40} | {:<40}",
                r0, c0, crop_h, crop_w, cols[0], cols[1]
            );
        }
    }
    println!("{}", "-".repeat(104));
    println!("SUMMARY: blind {blind_ok}/{total} passed, hinted {hinted_ok}/{total} passed\n");
}

#[test]
fn extract_ring_peaks_and_refine_image_from_perturbed_poni() {
    use dioptrin::calibration::{RefineImageOptions, extract_ring_peaks, refine_image};
    use dioptrin::geometry::Geometry;
    use dioptrin::simulation::{RingIntensity, SimulationOptions, simulate_diffraction};

    // 1. Real CeO2_Pilatus1M from a perturbed starting PONI (offset by ~8 px and +2% distance).
    let frame = Frame::from_tiff("test_data/CeO2_Pilatus1M.tif".into()).expect("load CeO2");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2.D");
    let truth = Poni::load("test_data/v1.poni").expect("load v1.poni");

    let mut perturbed = truth.clone();
    perturbed.distance *= 1.02;
    perturbed.poni1 += 6.0 * truth.pixel1;
    perturbed.poni2 -= 7.0 * truth.pixel2;
    perturbed.rot1 += 0.5_f64.to_radians();

    let pts = extract_ring_peaks(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &truth,
        &cal,
        &RefineImageOptions::default(),
    )
    .expect("extract_ring_peaks should succeed");
    assert!(
        pts.len() >= 200,
        "expected >= 200 ring points, got {}",
        pts.len()
    );

    let refined = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &perturbed,
        &cal,
        &RefineImageOptions::default(),
    )
    .expect("refine_image on CeO2_Pilatus1M should succeed");
    assert!(refined.n_rings >= 12);
    assert!(
        refined.points.len() >= 150,
        "expected >= 150 refined ring points, got {}",
        refined.points.len()
    );
    assert_poni_close(
        "refine_image CeO2_Pilatus1M",
        &refined.calibration.poni,
        &truth,
        1.5e-3,
        1.5,
        2e-3,
    );

    // 2. Simulated polarized image with known rot3 = +24°: refine_image recovers
    //    geometry AND rot3 in one call.
    let mut truth_pol = Poni {
        pixel1: 172e-6,
        pixel2: 172e-6,
        distance: 0.12,
        poni1: 256.0 * 172e-6,
        poni2: 240.0 * 172e-6,
        rot1: 5.0_f64.to_radians(),
        rot2: -4.0_f64.to_radians(),
        rot3: 24.0_f64.to_radians(),
        wavelength: 0.4066e-10,
        ..Poni::new()
    };
    let geom = Geometry::new(512, 512, truth_pol.clone());
    let sim = simulate_diffraction(
        &geom,
        &cal,
        &SimulationOptions {
            fwhm_rad: 2.5e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 20_000.0 },
            background: 50.0,
            apply_solid_angle: true,
            polarization_factor: Some(0.99),
            poisson_noise: true,
            rng_seed: 2026,
            ..Default::default()
        },
    )
    .expect("simulate polarized");

    let mut start_pol = truth_pol.clone();
    start_pol.distance *= 0.985;
    start_pol.poni1 -= 5.0 * truth_pol.pixel1;
    start_pol.rot3 = 0.0;

    let opts_pol = RefineImageOptions {
        polarization_factor: Some(0.99),
        ..Default::default()
    };
    let ref_pol = refine_image(
        &sim.data, sim.dim1, sim.dim2, None, &start_pol, &cal, &opts_pol,
    )
    .expect("refine_image polarized should succeed");
    let pol = ref_pol
        .rot3_calibration
        .as_ref()
        .expect("rot3_calibration should be populated");
    assert!(pol.reliable, "expected reliable rot3 fit, got {pol:?}");
    let rot3_err_deg = (ref_pol.calibration.poni.rot3 - truth_pol.rot3)
        .abs()
        .to_degrees();
    assert!(
        rot3_err_deg < 2.0,
        "expected rot3 ~24°, got {:.2}° (err={rot3_err_deg:.2}°)",
        ref_pol.calibration.poni.rot3.to_degrees()
    );
    truth_pol.rot3 = ref_pol.calibration.poni.rot3;
    assert_poni_close(
        "refine_image polarized",
        &ref_pol.calibration.poni,
        &truth_pol,
        1e-3,
        1.0,
        2e-3,
    );

    // 3. Fast 2D multi-pass path on small (2 px) perturbation without fallback.
    let mut small_pert = truth.clone();
    small_pert.poni1 += 2.0 * truth.pixel1;
    small_pert.poni2 -= 2.0 * truth.pixel2;
    let ref_small = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &small_pert,
        &cal,
        &RefineImageOptions {
            search_half_width_px: Some(3), // must not panic when hw < 6
            ..Default::default()
        },
    )
    .expect("small perturbation with hw=3 should succeed without panicking");
    assert_poni_close(
        "refine_image small pert hw=3",
        &ref_small.calibration.poni,
        &truth,
        1.5e-3,
        1.5,
        2e-3,
    );

    // 4. Input validation & wrong-calibrant rejection.
    assert!(matches!(
        refine_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &truth,
            &cal,
            &RefineImageOptions {
                search_half_width_px: Some(0),
                ..Default::default()
            },
        ),
        Err(dioptrin::calibration::AutoCalibrateError::InvalidInput(_))
    ));
    assert!(matches!(
        refine_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &truth,
            &cal,
            &RefineImageOptions {
                polarization_factor: Some(1.5),
                ..Default::default()
            },
        ),
        Err(dioptrin::calibration::AutoCalibrateError::InvalidInput(_))
    ));
    let lab6 = Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load LaB6.D");
    assert!(
        refine_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &truth,
            &lab6,
            &RefineImageOptions::default(),
        )
        .is_err(),
        "wrong calibrant (LaB6 on CeO2) must be rejected"
    );
}

#[test]
#[ignore = "requires untracked local fixture test_data/LaB6_OffCenter_PE.tif"]
fn auto_calibrate_and_refine_lab6_offcenter_extends_to_full_detector_rings() {
    use dioptrin::calibration::{RefineImageOptions, refine_image};

    let frame = Frame::from_tiff("test_data/LaB6_OffCenter_PE.tif".into()).expect("load tiff");
    let cal =
        Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load calibrant");
    let wavelength = 3.344e-11;
    let pixel = 200e-6;

    let (auto_res, auto_diag) = auto_calibrate_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        &cal,
        wavelength,
        pixel,
        pixel,
        &AutoCalibrateImageOptions::default(),
    )
    .expect("auto_calibrate_image LaB6_OffCenter_PE");

    println!(
        "auto_calibrate_image LaB6_OffCenter_PE: rings={}, D={:.5}m, poni=({:.2}, {:.2})px, rot=({:.3}°, {:.3}°), rms={:.5}°",
        auto_diag.n_identified_ellipses,
        auto_res.poni.distance,
        auto_res.poni.poni1 / pixel,
        auto_res.poni.poni2 / pixel,
        auto_res.poni.rot1.to_degrees(),
        auto_res.poni.rot2.to_degrees(),
        auto_res.rms_rad.to_degrees(),
    );

    let ref_res = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &auto_res.poni,
        &cal,
        &RefineImageOptions {
            polarization_factor: Some(0.99),
            ..Default::default()
        },
    )
    .expect("refine_image LaB6_OffCenter_PE");

    println!(
        "refine_image         LaB6_OffCenter_PE: rings={}, pts={}, D={:.5}m, poni=({:.2}, {:.2})px, rot=({:.3}°, {:.3}°, {:.2}°), rms={:.5}°",
        ref_res.n_rings,
        ref_res.points.len(),
        ref_res.calibration.poni.distance,
        ref_res.calibration.poni.poni1 / pixel,
        ref_res.calibration.poni.poni2 / pixel,
        ref_res.calibration.poni.rot1.to_degrees(),
        ref_res.calibration.poni.rot2.to_degrees(),
        ref_res.calibration.poni.rot3.to_degrees(),
        ref_res.calibration.rms_rad.to_degrees(),
    );
    let mut per_ring = std::collections::BTreeMap::<usize, usize>::new();
    for r in ref_res.points.ring.iter().flatten() {
        *per_ring.entry(*r).or_default() += 1;
    }
    let max_ring_idx = per_ring.keys().copied().max().unwrap_or(0);
    println!("max ring index reached: {max_ring_idx}");

    // Must extend all the way into outer rings (past index 60) with zero drift.
    assert!(
        auto_diag.n_identified_ellipses >= 35,
        "expected >= 35 rings, got {}",
        auto_diag.n_identified_ellipses
    );
    assert!(
        ref_res.n_rings >= 35 && max_ring_idx >= 60,
        "expected refine_image >= 35 rings reaching index >= 60, got {} rings (max idx {max_ring_idx})",
        ref_res.n_rings
    );
    let dp1 = (ref_res.calibration.poni.poni1 - auto_res.poni.poni1).abs() / pixel;
    let dp2 = (ref_res.calibration.poni.poni2 - auto_res.poni.poni2).abs() / pixel;
    assert!(
        dp1.max(dp2) < 10.0,
        "refine_image drifted from auto_calibrate_image by ({dp1:.1}, {dp2:.1}) px"
    );
}

#[test]
fn refine_image_respects_explicit_ring_caps() {
    use dioptrin::calibration::{RefineImageOptions, refine_image};

    let frame = Frame::from_tiff("test_data/CeO2_Pilatus1M.tif".into()).expect("load CeO2");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2.D");
    let truth = Poni::load("test_data/v1.poni").expect("load v1.poni");

    let capped_rings = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &truth,
        &cal,
        &RefineImageOptions {
            max_rings: Some(4),
            ..Default::default()
        },
    )
    .expect("capped max_rings=4 should succeed");
    assert!(
        capped_rings.n_rings <= 4,
        "expected <= 4 rings when max_rings=Some(4), got {}",
        capped_rings.n_rings
    );

    let capped_idx = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &truth,
        &cal,
        &RefineImageOptions {
            max_ring_index: 6,
            ..Default::default()
        },
    )
    .expect("capped max_ring_index=6 should succeed");
    let max_idx = capped_idx
        .points
        .ring
        .iter()
        .flatten()
        .copied()
        .max()
        .unwrap_or(0);
    assert!(
        max_idx < 6,
        "expected all ring indices < 6 when max_ring_index=6, got {max_idx}"
    );
}

#[test]
fn ring_extension_does_not_hallucinate_absent_outer_rings() {
    use dioptrin::calibration::{RefineImageOptions, refine_image};
    use dioptrin::geometry::Geometry;
    use dioptrin::simulation::{RingIntensity, SimulationOptions, simulate_diffraction};

    let full_cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2.D");
    // Render only the first 5 rings into a noisy 1024×1024 image, then refine
    // with the full CeO2 calibrant (15+ rings on detector): extension must not
    // hallucinate phantom outer rings from background noise.
    let five_ring_cal = Calibrant::from_d_spacings("CeO2-5", full_cal.d_spacings[..5].to_vec());
    let truth = Poni {
        pixel1: 172e-6,
        pixel2: 172e-6,
        distance: 0.18,
        poni1: 512.0 * 172e-6,
        poni2: 512.0 * 172e-6,
        rot1: 2.0_f64.to_radians(),
        rot2: -1.5_f64.to_radians(),
        rot3: 0.0,
        wavelength: 0.4066e-10,
        ..Poni::new()
    };
    let geom = Geometry::new(1024, 1024, truth.clone());
    let frame = simulate_diffraction(
        &geom,
        &five_ring_cal,
        &SimulationOptions {
            fwhm_rad: 2.0e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 1_500.0 },
            background: 50.0,
            poisson_noise: true,
            readout_noise: 5.0,
            rng_seed: 909,
            ..Default::default()
        },
    )
    .expect("simulate 5-ring CeO2");

    let res = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &truth,
        &full_cal,
        &RefineImageOptions::default(),
    )
    .expect("refine_image on 5-ring CeO2 should succeed");

    assert!(
        res.n_rings <= 6,
        "extension hallucinated phantom outer rings: expected <= 6, got {}",
        res.n_rings
    );
    assert_poni_close(
        "5-ring CeO2 no phantom extension",
        &res.calibration.poni,
        &truth,
        2e-3,
        5.0,
        5e-3,
    );

    // 14-bit saturation (clipped at 16_383, well below 65_000): must auto-detect
    // the flat-topped plateau and still calibrate accurately without explicit intensity_limit.
    let mut sat14 = simulate_diffraction(
        &geom,
        &full_cal,
        &SimulationOptions {
            fwhm_rad: 2.0e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 40_000.0 },
            background: 50.0,
            poisson_noise: true,
            readout_noise: 5.0,
            rng_seed: 910,
            ..Default::default()
        },
    )
    .expect("simulate 14-bit saturated");
    for v in &mut sat14.data {
        if *v > 16_383.0 {
            *v = 16_383.0;
        }
    }
    let res_sat14 = refine_image(
        &sat14.data,
        sat14.dim1,
        sat14.dim2,
        None,
        &truth,
        &full_cal,
        &RefineImageOptions::default(),
    )
    .expect("refine_image on 14-bit saturated image should succeed");
    assert_poni_close(
        "14-bit saturated CeO2",
        &res_sat14.calibration.poni,
        &truth,
        1e-3,
        1.0,
        2e-3,
    );
}

#[test]
fn auto_calibrate_image_locks_rot3_in_lm_even_when_caller_passes_free_rot3() {
    let frame = Frame::from_tiff("test_data/ceo2_side.tif".to_string()).expect("load ceo2_side");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let truth = Poni::load("test_data/ceo2_side.poni").expect("load ceo2_side.poni");

    for pol in [None, Some(0.99)] {
        let mut mask = dioptrin::calibration::ParamMask::fix_wavelength();
        mask.rot3 = true; // Simulate UI leaving rot3 unlocked during auto-calibration
        let opts = AutoCalibrateImageOptions {
            refine_mask: mask,
            polarization_factor: pol,
            ..Default::default()
        };
        let (res, _diag) = auto_calibrate_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            &cal,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
        )
        .expect("ceo2_side auto_calibrate_image should succeed");

        // ceo2_side is a narrow strip where polarization rot3 is unreliable, and
        // 2θ L-M refinement must never drift rot3 away from 0.
        assert!(
            res.poni.rot3.abs() < 1e-12,
            "expected rot3 == 0.0 on ceo2_side (pol={pol:?}) even with refine_mask.rot3=true, got {:.4}°",
            res.poni.rot3.to_degrees()
        );
    }
}

#[test]
fn distorted_detector_image_auto_calibrate_and_refine_recover_true_poni() {
    use std::sync::Arc;

    use dioptrin::calibration::{
        DistortionField, RefineImageOptions, auto_calibrate_image_with_progress,
        extract_ring_peaks, refine_image,
    };
    use dioptrin::geometry::Geometry;
    use dioptrin::simulation::{RingIntensity, SimulationOptions, simulate_diffraction};

    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let pixel = 1.0e-4_f64;

    let mut truth = Poni::new();
    truth.pixel1 = pixel;
    truth.pixel2 = pixel;
    truth.distance = 0.18;
    truth.poni1 = 500.0 * pixel;
    truth.poni2 = 520.0 * pixel;
    truth.rot1 = 2.5_f64.to_radians();
    truth.rot2 = -1.8_f64.to_radians();
    truth.rot3 = 0.0;
    truth.wavelength = 3.738e-11; // ~33.2 keV

    // Build a distorted spline Detector with ~8 px corner shift (radial + tangential + astigmatism).
    let field = DistortionField::RadialOptical {
        center_d1: 512.0,
        center_d2: 512.0,
        r_scale: 512.0,
        max_order: 2,
        // [k1, k2, p1, p2, a1, a2] in pixels at r = r_scale (~8–10 px corner shift)
        coeffs: vec![6.0, -1.5, 1.2, -0.9, 1.5, -0.8],
    };
    let det = Arc::new(
        field
            .to_detector(dim1, dim2, pixel, pixel, None)
            .expect("build spline detector from RadialOptical"),
    );

    // Sanity-check that the corner distortion is indeed substantial (~5–15 px).
    let corner_pos = det.position([dim1, dim2], 1000.5, 1000.5);
    let corner_shift_px = (corner_pos[1] / pixel - 1000.5).hypot(corner_pos[2] / pixel - 1000.5);
    assert!(
        corner_shift_px > 5.0,
        "expected >= 5 px corner shift in synthetic detector, got {corner_shift_px:.2} px"
    );

    let geom = Geometry::new(dim1, dim2, truth.clone())
        .with_detector(Arc::clone(&det))
        .expect("attach distorted detector to Geometry");
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");
    let frame = simulate_diffraction(
        &geom,
        &cal,
        &SimulationOptions {
            fwhm_rad: 2.0e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 15_000.0 },
            background: 50.0,
            poisson_noise: true,
            readout_noise: 5.0,
            rng_seed: 2026,
            ..Default::default()
        },
    )
    .expect("simulate distorted CeO2 image");

    let px_per_rad = truth.distance / pixel;

    // 1. Blind auto_calibrate_image_with_progress with distorted Detector.
    let auto_opts = AutoCalibrateImageOptions {
        detector: Some(Arc::clone(&det)),
        ..Default::default()
    };
    let (auto_res, _diag) = auto_calibrate_image_with_progress(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &cal,
        truth.wavelength,
        pixel,
        pixel,
        &auto_opts,
        |_| true,
    )
    .expect("auto_calibrate_image_with_progress with distorted detector should succeed");

    let auto_rms_px = auto_res.rms_rad * px_per_rad;
    assert!(
        auto_rms_px < 0.5,
        "distorted auto_calibrate RMS too high: {auto_rms_px:.3} px ({:.5}°)",
        auto_res.rms_rad.to_degrees()
    );
    assert_poni_close(
        "distorted auto_calibrate_image_with_progress",
        &auto_res.poni,
        &truth,
        2e-3,
        1.0,
        2e-3,
    );

    // 2. refine_image from a perturbed PONI with distorted Detector.
    let mut perturbed = truth.clone();
    perturbed.distance *= 1.015;
    perturbed.poni1 += 4.5 * pixel;
    perturbed.poni2 -= 3.8 * pixel;
    perturbed.rot1 += 0.25_f64.to_radians();
    perturbed.rot2 -= 0.20_f64.to_radians();

    let ref_opts = RefineImageOptions {
        detector: Some(Arc::clone(&det)),
        ..Default::default()
    };
    let ref_res = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &perturbed,
        &cal,
        &ref_opts,
    )
    .expect("refine_image with distorted detector should succeed");

    let ref_rms_px = ref_res.calibration.rms_rad * px_per_rad;
    assert!(
        ref_rms_px < 0.5,
        "distorted refine_image RMS too high: {ref_rms_px:.3} px ({:.5}°)",
        ref_res.calibration.rms_rad.to_degrees()
    );
    assert_poni_close(
        "distorted refine_image",
        &ref_res.calibration.poni,
        &truth,
        1.5e-3,
        0.8,
        1.5e-3,
    );

    // 3. extract_ring_peaks with distorted Detector extracts points on the distorted rings.
    let pts = extract_ring_peaks(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &truth,
        &cal,
        &ref_opts,
    )
    .expect("extract_ring_peaks with distorted detector should succeed");
    assert!(
        pts.len() >= 300,
        "expected >= 300 extracted ring peaks on distorted image, got {}",
        pts.len()
    );

    // 4. Flat calibration (no Detector) should have much worse RMS on the same image.
    let flat_res = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &perturbed,
        &cal,
        &RefineImageOptions::default(),
    );
    if let Ok(flat) = flat_res {
        let flat_rms_px = flat.calibration.rms_rad * px_per_rad;
        assert!(
            flat_rms_px > ref_rms_px * 3.0,
            "expected distorted refine ({ref_rms_px:.3} px) to beat flat refine ({flat_rms_px:.3} px) by >3x"
        );
    }

    // 5. PixelMap::Corners detector (NeXus .h5 style) gives the same sub-0.5 px recovery.
    let mut corner_vals = Vec::with_capacity(dim1 * dim2);
    for r in 0..dim1 {
        let rf = r as f64;
        for c in 0..dim2 {
            let cf = c as f64;
            corner_vals.push([
                det.position([dim1, dim2], rf, cf),
                det.position([dim1, dim2], rf + 1.0, cf),
                det.position([dim1, dim2], rf + 1.0, cf + 1.0),
                det.position([dim1, dim2], rf, cf + 1.0),
            ]);
        }
    }
    let mut corners_det = dioptrin::detector::Detector::custom(pixel, pixel);
    corners_det.max_shape = Some([dim1, dim2]);
    corners_det.map = dioptrin::detector::PixelMap::Corners {
        shape: [dim1, dim2],
        values: Arc::new(corner_vals),
    };
    let corners_det = Arc::new(corners_det);
    let corners_res = refine_image(
        &frame.data,
        frame.dim1,
        frame.dim2,
        None,
        &perturbed,
        &cal,
        &RefineImageOptions {
            detector: Some(Arc::clone(&corners_det)),
            ..Default::default()
        },
    )
    .expect("refine_image with PixelMap::Corners detector should succeed");
    let corners_rms_px = corners_res.calibration.rms_rad * px_per_rad;
    assert!(
        corners_rms_px < 0.5,
        "PixelMap::Corners refine_image RMS too high: {corners_rms_px:.3} px"
    );
    assert_poni_close(
        "PixelMap::Corners refine_image",
        &corners_res.calibration.poni,
        &truth,
        1.5e-3,
        0.8,
        1.5e-3,
    );

    // 6. Shape-mismatched Detector is rejected cleanly with InvalidInput.
    let mut bad_det = dioptrin::detector::Detector::custom(pixel, pixel);
    bad_det.max_shape = Some([512, 512]);
    let bad_det = Arc::new(bad_det);
    assert!(matches!(
        refine_image(
            &frame.data,
            frame.dim1,
            frame.dim2,
            None,
            &truth,
            &cal,
            &RefineImageOptions {
                detector: Some(Arc::clone(&bad_det)),
                ..Default::default()
            },
        ),
        Err(dioptrin::calibration::AutoCalibrateError::InvalidInput(_))
    ));
}

#[test]
fn auto_calibrate_image_extreme_tilt_variants() {
    let cal = Calibrant::from_d_file("test_data/calibrants/CeO2.D").expect("load CeO2");

    // 1. 75° horizontal tilt (Varex-like hyperbolic rings, PONI far from peak centroid).
    let mut poni_75 = Poni::new();
    poni_75.pixel1 = 3.0e-4;
    poni_75.pixel2 = 3.0e-4;
    poni_75.distance = 0.171;
    poni_75.poni1 = 220.0 * poni_75.pixel1;
    poni_75.poni2 = 180.0 * poni_75.pixel2;
    poni_75.rot1 = -74.5_f64.to_radians();
    poni_75.rot2 = -0.4_f64.to_radians();
    poni_75.wavelength = 5.1337e-11;

    // 2. 70° vertical tilt (tilted around X axis: rot2 = +70°).
    let mut poni_vert = Poni::new();
    poni_vert.pixel1 = 3.0e-4;
    poni_vert.pixel2 = 3.0e-4;
    poni_vert.distance = 0.16;
    poni_vert.poni1 = 150.0 * poni_vert.pixel1;
    poni_vert.poni2 = 420.0 * poni_vert.pixel2;
    poni_vert.rot1 = 0.8_f64.to_radians();
    poni_vert.rot2 = 70.0_f64.to_radians();
    poni_vert.wavelength = 5.0e-11;

    // 3. 78° diagonal tilt with BOTH |rot1| > 60° and |rot2| > 60°
    //    (cannot be accepted by the ±45° / 60°-capped step-4 grid fallback).
    let alpha = 78.0_f64.to_radians();
    let psi = 25.0_f64.to_radians();
    let mut poni_diag = Poni::new();
    poni_diag.pixel1 = 3.0e-4;
    poni_diag.pixel2 = 3.0e-4;
    poni_diag.distance = 0.16;
    poni_diag.poni1 = 220.0 * poni_diag.pixel1;
    poni_diag.poni2 = 240.0 * poni_diag.pixel2;
    poni_diag.rot2 = (alpha.sin() * psi.cos()).asin();
    poni_diag.rot1 = (-alpha.sin() * psi.sin()).atan2(alpha.cos());
    poni_diag.wavelength = 5.0e-11;
    assert!(poni_diag.rot1.abs() > 60.0_f64.to_radians());
    assert!(poni_diag.rot2.abs() > 60.0_f64.to_radians());

    // 4. 68° tilt with non-square pixels (pixel1 != pixel2).
    let mut poni_nonsq = Poni::new();
    poni_nonsq.pixel1 = 2.4e-4;
    poni_nonsq.pixel2 = 3.6e-4;
    poni_nonsq.distance = 0.165;
    poni_nonsq.poni1 = 280.0 * poni_nonsq.pixel1;
    poni_nonsq.poni2 = 160.0 * poni_nonsq.pixel2;
    poni_nonsq.rot1 = -68.0_f64.to_radians();
    poni_nonsq.rot2 = 2.0_f64.to_radians();
    poni_nonsq.wavelength = 5.0e-11;

    let cases: [(&str, Poni, usize, usize, u64); 4] = [
        ("extreme_75deg_horiz", poni_75.clone(), 1024, 1024, 7316),
        ("extreme_70deg_vert", poni_vert, 1024, 1024, 7317),
        ("extreme_78deg_diag", poni_diag, 1024, 1024, 7318),
        ("extreme_68deg_nonsquare", poni_nonsq, 1024, 800, 7319),
    ];

    for (label, truth, dim1, dim2, seed) in cases {
        let img = render_synthetic(
            &truth,
            &cal,
            &SynthSpec {
                dim1,
                dim2,
                ring_sigma_rad: 1.5e-3,
                baseline: 5.0,
                noise_amp: 1.0,
                spots_per_ring: None,
                n_outliers: 40,
                seed,
            },
        );
        let opts = AutoCalibrateImageOptions::default();
        let mut used_extreme_path = false;
        let (res, diag) = dioptrin::calibration::auto_calibrate_image_with_progress(
            &img,
            dim1,
            dim2,
            None,
            &cal,
            truth.wavelength,
            truth.pixel1,
            truth.pixel2,
            &opts,
            |p| {
                if p.message.contains("Verified extreme-tilt fit") {
                    used_extreme_path = true;
                }
                true
            },
        )
        .unwrap_or_else(|e| panic!("{label}: blind auto-calibration failed: {e:?}"));

        assert!(
            used_extreme_path,
            "{label}: expected extreme-tilt fallback path to be exercised"
        );
        assert!(
            res.rms_rad < 8e-4,
            "{label}: RMS too high: {:e}",
            res.rms_rad
        );
        assert!(
            diag.n_identified_ellipses >= 8,
            "{label}: expected >= 8 rings, got {}",
            diag.n_identified_ellipses
        );
        assert_poni_close(label, &res.poni, &truth, 1.5e-2, 4.0, 8e-3);
    }

    // Negative rejection checks: extreme-tilt fallback must NOT accept wrong
    // calibrant, wrong wavelength, or random spots on a large detector.
    let lab6 = Calibrant::from_d_file("test_data/calibrants/LaB6_SRM660b.D").expect("load LaB6");
    let lab6_75_img = render_synthetic(
        &poni_75,
        &lab6,
        &SynthSpec {
            dim1: 1024,
            dim2: 1024,
            ring_sigma_rad: 1.5e-3,
            baseline: 5.0,
            noise_amp: 1.0,
            spots_per_ring: None,
            n_outliers: 20,
            seed: 7320,
        },
    );
    let opts = AutoCalibrateImageOptions::default();
    assert!(
        auto_calibrate_image(
            &lab6_75_img,
            1024,
            1024,
            &cal,
            poni_75.wavelength,
            poni_75.pixel1,
            poni_75.pixel2,
            &opts,
        )
        .is_err(),
        "LaB6 extreme-tilt image calibrated as CeO2 should be rejected"
    );

    let ceo2_75_img = render_synthetic(
        &poni_75,
        &cal,
        &SynthSpec {
            dim1: 1024,
            dim2: 1024,
            ring_sigma_rad: 1.5e-3,
            baseline: 5.0,
            noise_amp: 1.0,
            spots_per_ring: None,
            n_outliers: 20,
            seed: 7321,
        },
    );
    assert!(
        auto_calibrate_image(
            &ceo2_75_img,
            1024,
            1024,
            &cal,
            poni_75.wavelength * 1.6,
            poni_75.pixel1,
            poni_75.pixel2,
            &opts,
        )
        .is_err(),
        "CeO2 extreme-tilt image with 1.6x wrong wavelength should be rejected"
    );

    let mut rng = 7322u64;
    let mut random_spots: Vec<f64> = (0..1024 * 1024).map(|_| 5.0 + rand_f64(&mut rng)).collect();
    for _ in 0..800 {
        let r = (rand_f64(&mut rng) * 1020.0) as usize + 2;
        let c = (rand_f64(&mut rng) * 1020.0) as usize + 2;
        for dr in -1isize..=1 {
            for dc in -1isize..=1 {
                let idx = (r as isize + dr) as usize * 1024 + (c as isize + dc) as usize;
                random_spots[idx] += 80.0;
            }
        }
    }
    assert!(
        auto_calibrate_image(
            &random_spots,
            1024,
            1024,
            &cal,
            poni_75.wavelength,
            poni_75.pixel1,
            poni_75.pixel2,
            &opts,
        )
        .is_err(),
        "Random spots on 1024x1024 detector should be rejected"
    );
}

#[test]
fn transformed_and_oriented_detector_auto_calibrate_and_refine_match_base() {
    use std::sync::Arc;

    use dioptrin::calibration::{
        RefineImageOptions, auto_calibrate_image_with_mask, extract_ring_peaks, refine_image,
    };
    use dioptrin::detector::{Detector, DetectorTransform, PixelMap};
    use dioptrin::geometry::Geometry;
    use dioptrin::simulation::{RingIntensity, SimulationOptions, simulate_diffraction};

    fn transform_image(
        data: &[f64],
        h: usize,
        w: usize,
        op: DetectorTransform,
    ) -> (Vec<f64>, usize, usize) {
        let (oh, ow) = match op {
            DetectorTransform::Left
            | DetectorTransform::Right
            | DetectorTransform::Transpose
            | DetectorTransform::Transverse => (w, h),
            _ => (h, w),
        };
        let mut out = vec![0.0; oh * ow];
        for r in 0..oh {
            for c in 0..ow {
                let (ir, ic) = match op {
                    DetectorTransform::Identity => (r, c),
                    DetectorTransform::Half => (oh - 1 - r, ow - 1 - c),
                    DetectorTransform::Transpose => (c, r),
                    DetectorTransform::Transverse => (ow - 1 - c, oh - 1 - r),
                    DetectorTransform::Left => (c, oh - 1 - r),
                    DetectorTransform::Right => (ow - 1 - c, r),
                    DetectorTransform::Horizontal => (r, ow - 1 - c),
                    DetectorTransform::Vertical => (oh - 1 - r, c),
                };
                out[r * ow + c] = data[ir * w + ic];
            }
        }
        (out, oh, ow)
    }

    // 1. Jungfrau 500k (512x1024, PixelMap::Separable) with off-detector beam center
    //    (matching EuXFEL HED CeO2 at 23.3 keV).
    let jf_base = dioptrin::detector::named("Jungfrau 500k").expect("Jungfrau 500k");
    let [bh, bw] = jf_base.max_shape.expect("Jungfrau 500k shape");
    let px = jf_base.pixel1;
    let wl = 12.398_419_843_320_026e-10 / 23.3;
    let cal = Calibrant::builtin("CeO2").expect("builtin CeO2");

    let mut truth = Poni::new();
    truth.pixel1 = px;
    truth.pixel2 = px;
    truth.distance = 0.255;
    truth.poni1 = -0.011;
    truth.poni2 = -0.010;
    truth.rot1 = -0.5_f64.to_radians();
    truth.rot2 = -1.0_f64.to_radians();
    truth.wavelength = wl;

    let base_geom = Geometry::new(bh, bw, truth.clone())
        .with_detector(Arc::new(jf_base.clone()))
        .expect("attach Jungfrau 500k");
    let base_frame = simulate_diffraction(
        &base_geom,
        &cal,
        &SimulationOptions {
            fwhm_rad: 1.5e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 8_000.0 },
            background: 5.0,
            poisson_noise: true,
            readout_noise: 1.0,
            rng_seed: 2026_0103,
            ..Default::default()
        },
    )
    .expect("simulate Jungfrau 500k CeO2");

    // Perturbed starting PONI for refine_image.
    let mut perturbed = truth.clone();
    perturbed.distance *= 1.015;
    perturbed.poni1 += 3.0 * px;
    perturbed.poni2 -= 3.0 * px;
    perturbed.rot1 += 0.3_f64.to_radians();
    perturbed.rot2 -= 0.25_f64.to_radians();

    let mut identity_auto: Option<Poni> = None;
    let mut identity_ref: Option<Poni> = None;

    for op in [
        DetectorTransform::Identity,
        DetectorTransform::Half,
        DetectorTransform::Horizontal,
        DetectorTransform::Vertical,
        DetectorTransform::Left,
        DetectorTransform::Right,
        DetectorTransform::Transpose,
        DetectorTransform::Transverse,
    ] {
        let (img, h, w) = transform_image(&base_frame.data, bh, bw, op);
        let det = Arc::new(jf_base.transformed(op).expect("transform Jungfrau 500k"));

        let auto_opts = AutoCalibrateImageOptions {
            starting_distance: Some(0.20),
            detector: Some(Arc::clone(&det)),
            ..Default::default()
        };
        let (auto_res, _) = auto_calibrate_image_with_mask(
            &img, h, w, None, &cal, wl, det.pixel1, det.pixel2, &auto_opts,
        )
        .unwrap_or_else(|e| panic!("Jungfrau 500k {op:?} auto_calibrate failed: {e:?}"));
        assert!(
            auto_res.rms_rad < 3e-4,
            "Jungfrau 500k {op:?} auto_calibrate RMS too high: {:.5}°",
            auto_res.rms_rad.to_degrees()
        );
        assert_poni_close(
            &format!("Jungfrau 500k {op:?} auto_calibrate"),
            &auto_res.poni,
            &truth,
            5e-3,
            6.0,
            5e-3,
        );
        if let Some(ref base_p) = identity_auto {
            assert_poni_close(
                &format!("Jungfrau 500k {op:?} vs Identity auto_calibrate"),
                &auto_res.poni,
                base_p,
                2e-3,
                2.0,
                2e-3,
            );
        } else {
            identity_auto = Some(auto_res.poni.clone());
        }

        let ref_opts = RefineImageOptions {
            detector: Some(Arc::clone(&det)),
            ..Default::default()
        };
        let pts = extract_ring_peaks(&img, h, w, None, &truth, &cal, &ref_opts)
            .unwrap_or_else(|e| panic!("Jungfrau 500k {op:?} extract_ring_peaks failed: {e:?}"));
        assert!(
            pts.len() >= 100,
            "Jungfrau 500k {op:?}: expected >= 100 extracted ring peaks, got {}",
            pts.len()
        );

        let ref_res = refine_image(&img, h, w, None, &perturbed, &cal, &ref_opts)
            .unwrap_or_else(|e| panic!("Jungfrau 500k {op:?} refine_image failed: {e:?}"));
        assert!(
            ref_res.calibration.rms_rad < 3e-4,
            "Jungfrau 500k {op:?} refine_image RMS too high: {:.5}°",
            ref_res.calibration.rms_rad.to_degrees()
        );
        assert_poni_close(
            &format!("Jungfrau 500k {op:?} refine_image"),
            &ref_res.calibration.poni,
            &truth,
            5e-3,
            6.0,
            5e-3,
        );
        if let Some(ref base_p) = identity_ref {
            assert_poni_close(
                &format!("Jungfrau 500k {op:?} vs Identity refine_image"),
                &ref_res.calibration.poni,
                base_p,
                2e-3,
                2.0,
                2e-3,
            );
        } else {
            identity_ref = Some(ref_res.calibration.poni.clone());
        }
    }

    // 2. Non-3 orientations (1, 2, 4) directly on a Separable detector.
    for (orient, op) in [
        (1u8, DetectorTransform::Half),
        (2u8, DetectorTransform::Vertical),
        (4u8, DetectorTransform::Horizontal),
    ] {
        let (img, h, w) = transform_image(&base_frame.data, bh, bw, op);
        let mut det = jf_base.clone();
        det.orientation = orient;
        let det = Arc::new(det);
        let auto_opts = AutoCalibrateImageOptions {
            starting_distance: Some(0.20),
            detector: Some(Arc::clone(&det)),
            ..Default::default()
        };
        let (auto_res, _) =
            auto_calibrate_image_with_mask(&img, h, w, None, &cal, wl, px, px, &auto_opts)
                .unwrap_or_else(|e| panic!("orientation={orient} auto_calibrate failed: {e:?}"));
        assert_poni_close(
            &format!("Jungfrau 500k orientation={orient} auto_calibrate"),
            &auto_res.poni,
            &truth,
            5e-3,
            6.0,
            5e-3,
        );

        let ref_opts = RefineImageOptions {
            detector: Some(Arc::clone(&det)),
            ..Default::default()
        };
        let pts = extract_ring_peaks(&img, h, w, None, &truth, &cal, &ref_opts)
            .unwrap_or_else(|e| panic!("orientation={orient} extract_ring_peaks failed: {e:?}"));
        assert!(
            pts.len() >= 100,
            "Jungfrau 500k orientation={orient}: expected >= 100 peaks, got {}",
            pts.len()
        );
        let ref_res = refine_image(&img, h, w, None, &perturbed, &cal, &ref_opts)
            .unwrap_or_else(|e| panic!("orientation={orient} refine_image failed: {e:?}"));
        assert_poni_close(
            &format!("Jungfrau 500k orientation={orient} refine_image"),
            &ref_res.calibration.poni,
            &truth,
            5e-3,
            6.0,
            5e-3,
        );
    }

    // 2b. 2x2 binned + Left-rotated Jungfrau 500k (512x256, exercises binned PixelMap::Transformed
    //     and base_effective_pixels with swapped binning).
    {
        let (bin_h, bin_w) = (bh / 2, bw / 2);
        let mut bin_base = vec![0.0; bin_h * bin_w];
        for r in 0..bin_h {
            for c in 0..bin_w {
                bin_base[r * bin_w + c] = 0.25
                    * (base_frame.data[(2 * r) * bw + (2 * c)]
                        + base_frame.data[(2 * r) * bw + (2 * c + 1)]
                        + base_frame.data[(2 * r + 1) * bw + (2 * c)]
                        + base_frame.data[(2 * r + 1) * bw + (2 * c + 1)]);
            }
        }
        let (bin_rot, rh, rw) = transform_image(&bin_base, bin_h, bin_w, DetectorTransform::Left);
        let det_left = Arc::new(
            jf_base
                .transformed(DetectorTransform::Left)
                .expect("Left-transform Jungfrau 500k"),
        );
        let [eff_p1, eff_p2] = det_left.effective_pixels([rh, rw]);
        let (bin_auto, _) = auto_calibrate_image_with_mask(
            &bin_rot,
            rh,
            rw,
            None,
            &cal,
            wl,
            eff_p1,
            eff_p2,
            &AutoCalibrateImageOptions {
                starting_distance: Some(0.20),
                detector: Some(Arc::clone(&det_left)),
                ..Default::default()
            },
        )
        .expect("2x2 binned Left-rotated Jungfrau 500k auto_calibrate should succeed");
        assert_poni_close(
            "2x2 binned Left-rotated Jungfrau 500k auto_calibrate",
            &bin_auto.poni,
            &truth,
            8e-3,
            8.0,
            6e-3,
        );
        let mut bin_perturbed = perturbed.clone();
        bin_perturbed.pixel1 = eff_p1;
        bin_perturbed.pixel2 = eff_p2;
        let bin_ref = refine_image(
            &bin_rot,
            rh,
            rw,
            None,
            &bin_perturbed,
            &cal,
            &RefineImageOptions {
                detector: Some(Arc::clone(&det_left)),
                ..Default::default()
            },
        )
        .expect("2x2 binned Left-rotated Jungfrau 500k refine_image should succeed");
        assert_poni_close(
            "2x2 binned Left-rotated Jungfrau 500k refine_image",
            &bin_ref.calibration.poni,
            &truth,
            8e-3,
            8.0,
            6e-3,
        );
    }

    // 3. Non-square pixels + swapped axes + PixelMap::Corners with out-of-plane bow (dz != 0)
    //    + tilted geometry (exercises swapped base pitches, dz sensitivities, and 5D grid fallback).
    let (nh, nw) = (256usize, 384usize);
    let (p1_base, p2_base) = (1.5e-4_f64, 2.5e-4_f64);
    let mut corner_vals = Vec::with_capacity(nh * nw);
    for r in 0..nh {
        for c in 0..nw {
            let corner = |rf: f64, cf: f64| {
                let nr = (rf - 0.5 * nh as f64) / (0.5 * nh as f64);
                let nc = (cf - 0.5 * nw as f64) / (0.5 * nw as f64);
                let dz = 6.0e-4 * (nr * nr + nc * nc);
                [dz, rf * p1_base, cf * p2_base]
            };
            let (rf, cf) = (r as f64, c as f64);
            corner_vals.push([
                corner(rf, cf),
                corner(rf + 1.0, cf),
                corner(rf + 1.0, cf + 1.0),
                corner(rf, cf + 1.0),
            ]);
        }
    }
    let mut corners_base = Detector::custom(p1_base, p2_base);
    corners_base.max_shape = Some([nh, nw]);
    corners_base.map = PixelMap::Corners {
        shape: [nh, nw],
        values: Arc::new(corner_vals),
    };
    let mut tilt_truth = Poni::new();
    tilt_truth.pixel1 = p1_base;
    tilt_truth.pixel2 = p2_base;
    tilt_truth.distance = 0.085;
    tilt_truth.poni1 = 128.0 * p1_base;
    tilt_truth.poni2 = 192.0 * p2_base;
    tilt_truth.rot1 = 22.0_f64.to_radians();
    tilt_truth.rot2 = -14.0_f64.to_radians();
    tilt_truth.wavelength = 3.738e-11;

    let tilt_geom = Geometry::new(nh, nw, tilt_truth.clone())
        .with_detector(Arc::new(corners_base.clone()))
        .expect("attach non-square Corners detector");
    let tilt_frame = simulate_diffraction(
        &tilt_geom,
        &cal,
        &SimulationOptions {
            fwhm_rad: 2.0e-3,
            ring_intensity: RingIntensity::FromCalibrant { fallback: 10_000.0 },
            background: 10.0,
            poisson_noise: true,
            readout_noise: 2.0,
            rng_seed: 2026_0104,
            ..Default::default()
        },
    )
    .expect("simulate tilted non-square Corners CeO2");

    let (rot_img, rh, rw) = transform_image(&tilt_frame.data, nh, nw, DetectorTransform::Left);
    let rot_det = Arc::new(
        corners_base
            .transformed(DetectorTransform::Left)
            .expect("rotate non-square Corners detector"),
    );
    let (rot_res, _) = auto_calibrate_image_with_mask(
        &rot_img,
        rh,
        rw,
        None,
        &cal,
        tilt_truth.wavelength,
        rot_det.pixel1,
        rot_det.pixel2,
        &AutoCalibrateImageOptions {
            starting_distance: Some(0.085),
            detector: Some(Arc::clone(&rot_det)),
            ..Default::default()
        },
    )
    .expect("tilted non-square Left-rotated Corners auto_calibrate should succeed");
    assert_poni_close(
        "tilted non-square Left-rotated Corners auto_calibrate",
        &rot_res.poni,
        &tilt_truth,
        5e-3,
        2.0,
        5e-3,
    );

    let mut tilt_perturbed = tilt_truth.clone();
    tilt_perturbed.pixel1 = rot_det.pixel1;
    tilt_perturbed.pixel2 = rot_det.pixel2;
    tilt_perturbed.distance *= 1.02;
    tilt_perturbed.poni1 += 2.5 * p1_base;
    tilt_perturbed.poni2 -= 2.5 * p2_base;
    let rot_ref = refine_image(
        &rot_img,
        rh,
        rw,
        None,
        &tilt_perturbed,
        &cal,
        &RefineImageOptions {
            detector: Some(Arc::clone(&rot_det)),
            ..Default::default()
        },
    )
    .expect("tilted non-square Left-rotated Corners refine_image should succeed");
    assert_poni_close(
        "tilted non-square Left-rotated Corners refine_image",
        &rot_ref.calibration.poni,
        &tilt_truth,
        5e-3,
        2.0,
        5e-3,
    );
}

use std::f64::consts::PI;

use super::preprocess::fast_gaussian_blur_bg_f32;
use super::ring_extract::project_ring_pixel;
use super::*;

#[test]
fn project_ring_pixel_inverts_tth_for_tilted_poni() {
    let mut poni = Poni::new();
    poni.pixel1 = 1.72e-4;
    poni.pixel2 = 1.72e-4;
    poni.distance = 0.246;
    poni.poni1 = 0.0177;
    poni.poni2 = 0.1007;
    poni.rot1 = -0.552;
    poni.rot2 = 0.08;
    poni.rot3 = 0.12;
    poni.wavelength = 2.91e-11;

    for tth in [0.05, 0.12, 0.25, 0.4] {
        for a in 0..16 {
            let phi = 2.0 * PI * (a as f64) / 16.0;
            if let Some((d1, d2)) = project_ring_pixel(&poni, tth, phi) {
                let r = rotation_matrix(&poni);
                let p1 = (d1 + 0.5) * poni.pixel1 - poni.poni1;
                let p2 = (d2 + 0.5) * poni.pixel2 - poni.poni2;
                let p3 = poni.distance;
                let x = p1 * r[0][0] + p2 * r[0][1] + p3 * r[0][2];
                let y = p1 * r[1][0] + p2 * r[1][1] + p3 * r[1][2];
                let z = p1 * r[2][0] + p2 * r[2][1] + p3 * r[2][2];
                let tth_check = (x * x + y * y).sqrt().atan2(z);
                assert!(
                    (tth_check - tth).abs() < 1e-12,
                    "tth mismatch: {tth_check} vs {tth}"
                );
            }
        }
    }
}

#[test]
fn fast_box_blur_preserves_constant_and_symmetry() {
    let dim1 = 64;
    let dim2 = 80;
    let constant = vec![42.5_f32; dim1 * dim2];
    let blurred = fast_gaussian_blur_bg_f32(&constant, dim1, dim2, 6.0);
    for &v in &blurred {
        assert!((v - 42.5).abs() < 1e-4, "constant drift: {v}");
    }

    let mut impulse = vec![0.0_f32; dim1 * dim2];
    impulse[32 * dim2 + 40] = 1000.0;
    let b = fast_gaussian_blur_bg_f32(&impulse, dim1, dim2, 6.0);
    assert!(b[32 * dim2 + 40] > b[32 * dim2 + 45]);
    assert!((b[32 * dim2 + 35] - b[32 * dim2 + 45]).abs() < 1e-4);
    assert!((b[27 * dim2 + 40] - b[37 * dim2 + 40]).abs() < 1e-4);
}

#[test]
fn cancel_during_retry_returns_cancelled() {
    // Pure noise with a few bright fake spots so primary fails verification
    // and triggers the automatic retry; cancel as soon as retry begins.
    let dim1 = 128;
    let dim2 = 128;
    let mut img = vec![100.0; dim1 * dim2];
    for k in 0..40 {
        let r = 10 + (k * 23) % 108;
        let c = 10 + (k * 37) % 108;
        for dr in 0..3 {
            for dc in 0..3 {
                img[(r + dr) * dim2 + (c + dc)] = 500.0;
            }
        }
    }
    let cal = Calibrant::builtin("CeO2").expect("builtin CeO2");
    let opts = AutoCalibrateImageOptions {
        enable_tilt_fallback: false,
        ..Default::default()
    };
    let mut saw_retry = false;
    let res = auto_calibrate_image_with_progress(
        &img,
        dim1,
        dim2,
        None,
        &cal,
        0.31e-10,
        100e-6,
        100e-6,
        &opts,
        |ev| {
            if ev.message.contains("retrying") {
                saw_retry = true;
                return false;
            }
            true
        },
    );
    assert!(saw_retry, "expected retry message to fire");
    assert!(
        matches!(res, Err(AutoCalibrateError::Cancelled)),
        "expected Cancelled during retry, got {res:?}"
    );
}

#[test]
fn build_valid_mask_auto_detects_saturation_plateaus() {
    let (dim1, dim2) = (64, 64);

    // 1. 14-bit clipped 4x4 plateau at 16_383 (plus a masked 1e7 hot pixel).
    let mut img = vec![100.0; dim1 * dim2];
    for i in 20..24 {
        for j in 20..24 {
            img[i * dim2 + j] = 16_383.0;
        }
    }
    let mut mask = vec![false; dim1 * dim2];
    img[5 * dim2 + 5] = 1.0e7;
    mask[5 * dim2 + 5] = true;
    let (valid, _, upper) = build_valid_mask(&img, Some(&mask), dim1, dim2, None);
    assert!(
        upper < 16_380.0 && upper > 16_000.0,
        "expected 14-bit ceiling ~16300, got {upper}"
    );
    assert!(!valid[21 * dim2 + 21], "saturated core must be masked");

    // 2. Dark-subtracted 16-bit plateau (65_420..65_535, within 0.2%).
    let mut img_dark = vec![50.0; dim1 * dim2];
    for i in 30..34 {
        for j in 30..34 {
            img_dark[i * dim2 + j] = 65_535.0 - ((i + j) % 7) as f64 * 15.0;
        }
    }
    let (valid_d, _, upper_d) = build_valid_mask(&img_dark, None, dim1, dim2, None);
    assert!(
        upper_d < 65_500.0 && upper_d > 64_000.0,
        "expected dark-subtracted 16-bit ceiling, got {upper_d}"
    );
    assert!(!valid_d[31 * dim2 + 31]);

    // 3. Unsaturated smooth Gaussian peak at 30_000 must stay unmasked.
    let mut img_unsat = vec![50.0; dim1 * dim2];
    for i in 0..dim1 {
        for j in 0..dim2 {
            let d2 = (i as f64 - 32.0).powi(2) + (j as f64 - 32.0).powi(2);
            img_unsat[i * dim2 + j] += 30_000.0 * (-d2 / 8.0).exp();
        }
    }
    let (valid_u, _, upper_u) = build_valid_mask(&img_unsat, None, dim1, dim2, None);
    assert!(
        upper_u > 3.9e9,
        "unsaturated peak should not trigger ceiling, got {upper_u}"
    );
    assert!(valid_u[32 * dim2 + 32]);
}

#[test]
fn refine_image_extends_outer_rings_with_and_without_max_rings_cap() {
    // Synthetic 26-ring calibrant on a 1024x1024 tilted detector with a small
    // outer-ring parallax-like radial shift so inner-16-only fit differs
    // slightly from the full-detector fit, mirroring a high-tilt detector.
    let dim1 = 1024usize;
    let dim2 = 1024usize;
    let pix = 1.5e-4;
    let wl = 0.5e-10;
    let true_poni = Poni {
        distance: 0.11,
        poni1: 512.0 * pix,
        poni2: 512.0 * pix,
        rot1: 0.25,
        rot2: -0.05,
        rot3: 0.0,
        pixel1: pix,
        pixel2: pix,
        wavelength: wl,
        ..Default::default()
    };
    let d_spacings: Vec<f64> = (0..26)
        .map(|k| {
            let tth = (4.0 + k as f64 * 1.45).to_radians();
            wl / (2.0 * (0.5 * tth).sin()) * 1e10
        })
        .collect();
    let cal = Calibrant::from_d_spacings("Synthetic26", d_spacings);
    let tth_targets: Vec<f64> = cal.two_theta_rad(wl).into_iter().flatten().collect();

    let tc = crate::geometry::math::TrigonometricConstants::new(&true_poni);
    let mut image = vec![20.0_f64; dim1 * dim2];
    for r in 0..dim1 {
        for c in 0..dim2 {
            let (p1, p2, p3) = pixel_p123(None, dim1, dim2, &true_poni, r as f64, c as f64);
            let x1 = crate::geometry::math::f_x1(&p1, &p2, &p3, &tc);
            let x2 = crate::geometry::math::f_x2(&p1, &p2, &p3, &tc);
            let x3 = crate::geometry::math::f_x3(&p1, &p2, &p3, &tc);
            let tth = crate::geometry::math::f_tth(&x1, &x2, &x3);
            // Add a small quadratic 2theta drift so inner-16-only fit differs
            // slightly from the full-detector fit, mirroring a high-tilt detector.
            let tth_shifted = tth + 8.0e-4 * (tth - 0.08).max(0.0).powi(2);
            let mut val = 20.0 + ((r * 31 + c * 17) % 7) as f64 * 0.2;
            for &target in &tth_targets {
                let dt = tth_shifted - target;
                if dt.abs() < 0.01 {
                    val += 500.0 * (-0.5 * (dt / 0.0016).powi(2)).exp();
                }
            }
            image[r * dim2 + c] = val;
        }
    }

    let mut start_poni = true_poni.clone();
    start_poni.distance += 0.0005;
    start_poni.poni1 += 1.5 * pix;

    let mask = ParamMask {
        distance: true,
        poni1: true,
        poni2: true,
        rot1: true,
        rot2: true,
        rot3: false,
        wavelength: false,
    };

    let res_all = refine_image(
        &image,
        dim1,
        dim2,
        None,
        &start_poni,
        &cal,
        &RefineImageOptions {
            refine_mask: mask,
            max_rings: None,
            max_ring_index: 50,
            ..Default::default()
        },
    )
    .expect("refine_image(max_rings=None) should succeed");
    assert!(
        res_all.n_rings >= 22,
        "expected outer-ring extension beyond 16 rings, got {}",
        res_all.n_rings
    );

    let res_cap = refine_image(
        &image,
        dim1,
        dim2,
        None,
        &start_poni,
        &cal,
        &RefineImageOptions {
            refine_mask: mask,
            max_rings: Some(20),
            max_ring_index: 50,
            ..Default::default()
        },
    )
    .expect("refine_image(max_rings=Some(20)) should succeed");
    assert!(
        (19..=20).contains(&res_cap.n_rings),
        "expected refine_image(max_rings=Some(20)) to reach ~20 rings, got {}",
        res_cap.n_rings
    );
}

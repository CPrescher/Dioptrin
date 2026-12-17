use super::*;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::frame::Frame;
use crate::geometry::Geometry;
use crate::integration::{IntegrationMethod, Integrator, MaskMode};
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::mask::Mask;
use crate::poni::Poni;

fn test_integrator(method: IntegrationMethod, shape: (usize, usize)) -> Integrator {
    let poni = Poni::load("test_data/v1.poni").expect("v1.poni");
    let geom = Geometry::new(shape.0, shape.1, poni);
    let mut ai = Integrator::new(geom)
        .with_method(method)
        .with_mask_mode(MaskMode::Fixed);
    ai.set_polarization_factor(Some(0.965));
    ai
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn make_frame(data: Vec<f64>, shape: (usize, usize)) -> Frame {
    Frame {
        name: String::new(),
        data,
        dim1: shape.0,
        dim2: shape.1,
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn synthetic_frame_f64(rows: usize, cols: usize, seed: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|i| {
            let x = ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(374761393)) % 10_000) as f64;
            if i % 97 == 0 { -5.0 } else { x * 0.25 }
        })
        .collect()
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn assert_close(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let rel = if e.abs() > 0.0 { diff / e.abs() } else { diff };
        if diff > atol + rtol * e.abs() {
            panic!("{label}: bin {i} mismatch: actual={a}, expected={e}, diff={diff}, rel={rel}");
        }
    }
}

#[test]
fn metal_info_does_not_panic() {
    let info = metal_info(0);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        assert!(info.compiled);
        assert!(info.available, "expected Metal GPU: {:?}", info.reason);
        assert!(info.device_name.is_some());
    }
    #[cfg(not(feature = "metal"))]
    {
        assert!(!info.compiled);
        assert!(!info.available);
    }
}

#[test]
fn configuration_validation_runs_before_device() {
    let ai =
        test_integrator(IntegrationMethod::PixelSplit, (64, 64)).with_mask_mode(MaskMode::Dynamic);
    let err = ai
        .prepare_metal1d((64, 64), 100, &Metal1dOptions::new())
        .unwrap_err();
    assert!(matches!(err, MetalError::Unsupported(_)));

    let ai = test_integrator(IntegrationMethod::PixelSplit, (64, 64));
    let err = ai
        .prepare_metal1d((64, 64), 0, &Metal1dOptions::new())
        .unwrap_err();
    assert!(matches!(err, MetalError::InvalidInput(_)));
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_1d_matches_cpu_across_methods_precisions_and_dtypes() {
    let shape = (128, 128);
    let pixels = shape.0 * shape.1;
    let bins = 200;

    let mut mask_data = vec![0u8; pixels];
    for i in (0..pixels).step_by(19) {
        mask_data[i] = 1;
    }

    let methods = [
        IntegrationMethod::Counting,
        IntegrationMethod::PixelSplit,
        IntegrationMethod::PyfaiFull,
        IntegrationMethod::Supersampled { n_ss: 4 },
    ];

    let frames_f64: Vec<Vec<f64>> = (0..9)
        .map(|f| synthetic_frame_f64(shape.0, shape.1, f + 1))
        .collect();
    let frames_f32: Vec<Vec<f32>> = frames_f64
        .iter()
        .map(|fr| fr.iter().map(|&v| v as f32).collect())
        .collect();
    let frames_u16: Vec<Vec<u16>> = (0..9)
        .map(|f| {
            (0..pixels)
                .map(|i| ((i.wrapping_mul(31) + f * 17) % 4096) as u16)
                .collect()
        })
        .collect();
    let frames_u32: Vec<Vec<u32>> = frames_u16
        .iter()
        .map(|fr| fr.iter().map(|&v| v as u32 * 3).collect())
        .collect();
    let frames_i32: Vec<Vec<i32>> = frames_u16
        .iter()
        .map(|fr| {
            fr.iter()
                .enumerate()
                .map(|(i, &v)| if i % 23 == 0 { -(v as i32) } else { v as i32 })
                .collect()
        })
        .collect();

    for method in methods {
        let mut ai = test_integrator(method, shape);
        ai.set_mask(Mask::from_vec(mask_data.clone(), shape.0, shape.1).unwrap());

        for precision in [MetalPrecision::F32, MetalPrecision::F32Compensated] {
            let plan = ai
                .prepare_metal1d(
                    shape,
                    bins,
                    &Metal1dOptions::new().with_precision(precision),
                )
                .expect("prepare_metal1d");

            // f32 stack (9 frames -> tests 8-frame tiled + 1 remainder frame)
            let stack_f32: Vec<f32> = frames_f32.iter().flatten().copied().collect();
            let batch_res = plan.integrate_stack(&stack_f32, true).expect("batch f32");
            assert_eq!(batch_res.len(), 9);

            // Single-frame must be bit-identical to batch for the same frame.
            let single_res = plan
                .integrate_frame(&frames_f32[0], true)
                .expect("single f32");
            assert_eq!(single_res.intensity, batch_res[0].intensity);
            assert_eq!(single_res.errors, batch_res[0].errors);

            // Check against CPU strict f64 reference
            for (f, res) in batch_res.iter().enumerate() {
                let frame = make_frame(frames_f64[f].clone(), shape);
                let (_rad, cpu_int, cpu_err) = ai.integrate1d_with_errors(&frame, bins);
                let rtol = if precision == MetalPrecision::F32Compensated {
                    2e-6
                } else {
                    2e-5
                };
                assert_close(
                    &res.intensity,
                    &cpu_int,
                    rtol,
                    1e-5,
                    &format!("{method:?}/{precision}/f32/frame{f}/int"),
                );
                assert_close(
                    res.errors.as_ref().unwrap(),
                    &cpu_err,
                    rtol,
                    1e-5,
                    &format!("{method:?}/{precision}/f32/frame{f}/err"),
                );
            }

            // Native u16, u32, i32
            let stack_u16: Vec<u16> = frames_u16.iter().flatten().copied().collect();
            let res_u16 = plan.integrate_stack(&stack_u16, true).expect("u16");
            let cpu_u16_0 = make_frame(frames_u16[0].iter().map(|&v| v as f64).collect(), shape);
            let (_, ref_u16_int, _) = ai.integrate1d_with_errors(&cpu_u16_0, bins);
            assert_close(
                &res_u16[0].intensity,
                &ref_u16_int,
                2e-5,
                1e-4,
                &format!("{method:?}/{precision}/u16/int"),
            );

            let stack_u32: Vec<u32> = frames_u32.iter().flatten().copied().collect();
            let res_u32 = plan.integrate_stack(&stack_u32, false).expect("u32");
            let cpu_u32_0 = make_frame(frames_u32[0].iter().map(|&v| v as f64).collect(), shape);
            let (_, ref_u32_int) = ai.integrate1d(&cpu_u32_0, bins);
            assert_close(
                &res_u32[0].intensity,
                &ref_u32_int,
                2e-5,
                1e-4,
                &format!("{method:?}/{precision}/u32/int"),
            );

            let stack_i32: Vec<i32> = frames_i32.iter().flatten().copied().collect();
            let res_i32 = plan.integrate_stack(&stack_i32, true).expect("i32");
            let cpu_i32_0 = make_frame(frames_i32[0].iter().map(|&v| v as f64).collect(), shape);
            let (_, ref_i32_int, ref_i32_err) = ai.integrate1d_with_errors(&cpu_i32_0, bins);
            assert_close(
                &res_i32[0].intensity,
                &ref_i32_int,
                2e-5,
                1e-4,
                &format!("{method:?}/{precision}/i32/int"),
            );
            assert_close(
                res_i32[0].errors.as_ref().unwrap(),
                &ref_i32_err,
                2e-5,
                1e-4,
                &format!("{method:?}/{precision}/i32/err"),
            );
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_2d_matches_cpu_including_subwarp_and_shared_zero_copy() {
    let shape = (128, 128);
    let pixels = shape.0 * shape.1;
    let n_rad = 64;
    let n_azim = 36;

    for method in [
        IntegrationMethod::Counting,
        IntegrationMethod::PixelSplit,
        IntegrationMethod::PyfaiFull,
        IntegrationMethod::Supersampled { n_ss: 4 },
    ] {
        let ai = test_integrator(method, shape);
        let plan = ai
            .prepare_metal2d(shape, n_rad, n_azim, None, &Metal2dOptions::new())
            .expect("prepare_metal2d");
        let avg = plan.table_entries() / (n_rad * n_azim);
        let expected_layout = if avg <= device::THREAD_MAX_ENTRIES_PER_BIN {
            device::Layout::Thread
        } else {
            device::Layout::SubWarp
        };
        assert_eq!(plan.engine.layout(), expected_layout);

        // Allocate shared buffer for 4 frames (tests zero-copy binding!)
        let mut shared = plan
            .alloc_shared_bytes(4 * pixels * size_of::<f32>())
            .expect("alloc_shared_bytes");
        let frames_f64: Vec<Vec<f64>> = (0..4)
            .map(|f| synthetic_frame_f64(shape.0, shape.1, 100 + f))
            .collect();
        {
            let slice_f32: &mut [f32] = unsafe {
                std::slice::from_raw_parts_mut(shared.as_mut_ptr().cast::<f32>(), 4 * pixels)
            };
            for (f, fr) in frames_f64.iter().enumerate() {
                for (i, &v) in fr.iter().enumerate() {
                    slice_f32[f * pixels + i] = v as f32;
                }
            }
        }
        let stack_f32: &[f32] = unsafe {
            std::slice::from_raw_parts(shared.as_slice().as_ptr().cast::<f32>(), 4 * pixels)
        };

        let mut out_int = vec![0.0_f64; 4 * n_rad * n_azim];
        let mut out_err = vec![0.0_f64; 4 * n_rad * n_azim];
        plan.integrate_stack_into(stack_f32, &mut out_int, Some(&mut out_err))
            .expect("2d zero-copy integrate_stack_into");

        for (f, fr) in frames_f64.iter().enumerate() {
            let frame = make_frame(fr.clone(), shape);
            let (cpu_int, cpu_err) = ai.integrate2d_with_errors(&frame, n_rad, n_azim);
            let s = f * n_rad * n_azim;
            assert_close(
                &out_int[s..s + n_rad * n_azim],
                &cpu_int,
                2e-6,
                1e-5,
                &format!("2d/{method:?}/frame{f}/int"),
            );
            assert_close(
                &out_err[s..s + n_rad * n_azim],
                &cpu_err,
                2e-6,
                1e-5,
                &format!("2d/{method:?}/frame{f}/err"),
            );
        }
    }
}

/// Minimal Bitshuffle + uncompressed-literal LZ4 encoder for unit testing GPU decode.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn encode_bslz4_literals(raw: &[u8], elem_bytes: usize, block_bytes: usize) -> Vec<u8> {
    let n_elems = raw.len() / elem_bytes;
    let block_elems = block_bytes / elem_bytes;
    let n_full = n_elems / block_elems;
    let rem_elems = n_elems % block_elems;
    let rem_comp_elems = (rem_elems / 8) * 8;
    let tail_raw_elems = rem_elems % 8;

    let mut out = Vec::new();
    out.extend_from_slice(&(raw.len() as u64).to_be_bytes());
    out.extend_from_slice(&(block_bytes as u32).to_be_bytes());

    let bitshuffle_and_lz4 = |src: &[u8], dst: &mut Vec<u8>| {
        let count = src.len() / elem_bytes;
        let plane_bytes = count / 8;
        let bit_count = elem_bytes * 8;
        let mut shuffled = vec![0u8; src.len()];
        for e in 0..count {
            let mut val = 0u32;
            for b in 0..elem_bytes {
                val |= (src[e * elem_bytes + b] as u32) << (b * 8);
            }
            for bit in 0..bit_count {
                if ((val >> bit) & 1) != 0 {
                    shuffled[bit * plane_bytes + (e >> 3)] |= 1u8 << (e & 7);
                }
            }
        }
        let mut lz4 = Vec::with_capacity(shuffled.len() + 32);
        let lit_len = shuffled.len();
        if lit_len < 15 {
            lz4.push((lit_len as u8) << 4);
        } else {
            lz4.push(15u8 << 4);
            let mut rem = lit_len - 15;
            while rem >= 255 {
                lz4.push(255);
                rem -= 255;
            }
            lz4.push(rem as u8);
        }
        lz4.extend_from_slice(&shuffled);
        dst.extend_from_slice(&(lz4.len() as u32).to_be_bytes());
        dst.extend_from_slice(&lz4);
    };

    for b in 0..n_full {
        let start = b * block_bytes;
        bitshuffle_and_lz4(&raw[start..start + block_bytes], &mut out);
    }
    if rem_comp_elems > 0 {
        let start = n_full * block_bytes;
        let len = rem_comp_elems * elem_bytes;
        bitshuffle_and_lz4(&raw[start..start + len], &mut out);
    }
    if tail_raw_elems > 0 {
        let start = (n_full * block_elems + rem_comp_elems) * elem_bytes;
        out.extend_from_slice(&raw[start..]);
    }
    out
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_bslz4_decode_and_integrate_u16_and_u32() {
    let shape = (65, 67); // non-multiple of 8 to exercise full, partial, and raw-tail paths!
    let pixels = shape.0 * shape.1;
    let bins = 120;

    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    let plan1d = ai
        .prepare_metal1d(shape, bins, &Metal1dOptions::new())
        .expect("prepare_metal1d");
    let plan2d = ai
        .prepare_metal2d(shape, 32, 18, None, &Metal2dOptions::new())
        .expect("prepare_metal2d");

    // u16 test
    let frame_u16: Vec<u16> = (0..pixels)
        .map(|i| ((i * 73 + 11) % 65000) as u16)
        .collect();
    let raw_u16: Vec<u8> = frame_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_u16 = encode_bslz4_literals(&raw_u16, 2, 1024);

    let direct_1d = plan1d.integrate_frame(&frame_u16, true).unwrap();
    let bslz4_1d = plan1d
        .integrate_bslz4(&[chunk_u16.as_slice()], Bslz4Dtype::U16, true)
        .unwrap();
    assert_eq!(bslz4_1d[0].intensity, direct_1d.intensity);
    assert_eq!(bslz4_1d[0].errors, direct_1d.errors);

    // u32 test (2D)
    let frame_u32: Vec<u32> = (0..pixels)
        .map(|i| ((i * 197 + 5) % 500_000) as u32)
        .collect();
    let raw_u32: Vec<u8> = frame_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk_u32 = encode_bslz4_literals(&raw_u32, 4, 2048);

    let direct_2d = plan2d.integrate_frame(&frame_u32, true).unwrap();
    let bslz4_2d = plan2d
        .integrate_bslz4(&[chunk_u32.as_slice()], Bslz4Dtype::U32, true)
        .unwrap();
    assert_eq!(bslz4_2d[0].intensity, direct_2d.intensity);
    assert_eq!(bslz4_2d[0].errors, direct_2d.errors);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_readonly_static_memory_integrates_cleanly() {
    // Static `.rodata` array in read-only memory pages exercises
    // `newBufferWithBytesNoCopy` (and fallback) on read-only input pages.
    static READONLY_FRAME: [u16; 64 * 64] = [42u16; 64 * 64];
    let shape = (64, 64);
    let bins = 64;
    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    let plan = ai
        .prepare_metal1d(shape, bins, &Metal1dOptions::new())
        .expect("prepare_metal1d");
    let res = plan
        .integrate_frame(&READONLY_FRAME[..], true)
        .expect("readonly frame integration");
    let cpu_frame = make_frame(READONLY_FRAME.iter().map(|&v| v as f64).collect(), shape);
    let (_, cpu_int, cpu_err) = ai.integrate1d_with_errors(&cpu_frame, bins);
    assert_close(&res.intensity, &cpu_int, 2e-6, 1e-5, "readonly/int");
    assert_close(
        res.errors.as_ref().unwrap(),
        &cpu_err,
        2e-6,
        1e-5,
        "readonly/err",
    );
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_flip_vertical_matches_flipped_detector_order() {
    use crate::integration::InputOrder;

    let shape = (65, 67);
    let pixels = shape.0 * shape.1;
    let bins = 120;
    let (n_rad, n_azim) = (32, 18);

    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    let det_1d = ai
        .prepare_metal1d(shape, bins, &Metal1dOptions::new())
        .expect("prepare_metal1d detector");
    let flip_1d = ai
        .prepare_metal1d(
            shape,
            bins,
            &Metal1dOptions::new().with_input_order(InputOrder::FlipVertical),
        )
        .expect("prepare_metal1d flip");
    let det_2d = ai
        .prepare_metal2d(shape, n_rad, n_azim, None, &Metal2dOptions::new())
        .expect("prepare_metal2d detector");
    let flip_2d = ai
        .prepare_metal2d(
            shape,
            n_rad,
            n_azim,
            None,
            &Metal2dOptions::new().with_input_order(InputOrder::FlipVertical),
        )
        .expect("prepare_metal2d flip");

    // Non-symmetric frame so vertical flip produces a genuinely different result if unmapped.
    let frame_u16: Vec<u16> = (0..pixels)
        .map(|i| {
            let r = i / shape.1;
            let c = i % shape.1;
            ((r * 97 + c * 13 + 7) % 60_000) as u16
        })
        .collect();
    let flipped_u16: Vec<u16> = frame_u16
        .chunks_exact(shape.1)
        .rev()
        .flatten()
        .copied()
        .collect();

    // 1D: flipped input with FlipVertical must be bit-identical to unflipped input with Detector.
    let r_det_1d = det_1d.integrate_frame(&frame_u16, true).unwrap();
    let r_flip_1d = flip_1d.integrate_frame(&flipped_u16, true).unwrap();
    assert_eq!(r_flip_1d.intensity, r_det_1d.intensity);
    assert_eq!(r_flip_1d.errors, r_det_1d.errors);
    assert_ne!(
        det_1d
            .integrate_frame(&flipped_u16, false)
            .unwrap()
            .intensity,
        r_det_1d.intensity,
        "test frame should be vertically asymmetric"
    );

    // 2D: flipped input with FlipVertical must be bit-identical to unflipped input with Detector.
    let r_det_2d = det_2d.integrate_frame(&frame_u16, true).unwrap();
    let r_flip_2d = flip_2d.integrate_frame(&flipped_u16, true).unwrap();
    assert_eq!(r_flip_2d.intensity, r_det_2d.intensity);
    assert_eq!(r_flip_2d.errors, r_det_2d.errors);

    // BSLZ4 1D + 2D on flipped raw chunk.
    let raw_flipped: Vec<u8> = flipped_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let chunk = encode_bslz4_literals(&raw_flipped, 2, 1024);
    let b_1d = flip_1d
        .integrate_bslz4(&[chunk.as_slice()], Bslz4Dtype::U16, true)
        .unwrap();
    assert_eq!(b_1d[0].intensity, r_det_1d.intensity);
    assert_eq!(b_1d[0].errors, r_det_1d.errors);

    let b_2d = flip_2d
        .integrate_bslz4(&[chunk.as_slice()], Bslz4Dtype::U16, true)
        .unwrap();
    assert_eq!(b_2d[0].intensity, r_det_2d.intensity);
    assert_eq!(b_2d[0].errors, r_det_2d.errors);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_2d_thread_layout_matches_cpu_and_batch_is_bit_identical() {
    use super::sealed::Frames;
    let shape = (128, 128);
    // Prime-ish bin dimensions (not a multiple of 128) exercise tail-warp bounds.
    let (n_rad, n_azim) = (65, 37);
    let frames_f64: Vec<Vec<f64>> = (0..5)
        .map(|f| synthetic_frame_f64(shape.0, shape.1, 200 + f))
        .collect();
    let frames_f32: Vec<Vec<f32>> = frames_f64
        .iter()
        .map(|fr| fr.iter().map(|&v| v as f32).collect())
        .collect();
    let frame_refs: Vec<&[f32]> = frames_f32.iter().map(|v| v.as_slice()).collect();

    for method in [
        IntegrationMethod::Counting,
        IntegrationMethod::PixelSplit,
        IntegrationMethod::PyfaiFull,
        IntegrationMethod::Supersampled { n_ss: 4 },
    ] {
        let ai = test_integrator(method, shape);
        for precision in [MetalPrecision::F32, MetalPrecision::F32Compensated] {
            let options = Metal2dOptions::new().with_precision(precision);
            let plan = ai
                .prepare_metal2d(shape, n_rad, n_azim, None, &options)
                .expect("prepare_metal2d");
            let total_bins = n_rad * n_azim;
            let mut out_int = vec![0.0_f64; frames_f32.len() * total_bins];
            let mut out_err = vec![0.0_f64; frames_f32.len() * total_bins];
            plan.engine
                .run_into_with_layout(
                    Frames::F32(&frame_refs),
                    false,
                    &mut out_int,
                    Some(&mut out_err),
                    Some(device::Layout::Thread),
                )
                .expect("thread layout 2D batch");

            let (tol_rel, tol_abs) = match precision {
                MetalPrecision::F32 => (2e-4, 1e-3),
                MetalPrecision::F32Compensated => (2e-6, 1e-5),
            };
            for (f, fr) in frames_f64.iter().enumerate() {
                let frame = make_frame(fr.clone(), shape);
                let (cpu_int, cpu_err) = ai.integrate2d_with_errors(&frame, n_rad, n_azim);
                let s = f * total_bins;
                assert_close(
                    &out_int[s..s + total_bins],
                    &cpu_int,
                    tol_rel,
                    tol_abs,
                    &format!("thread2d/{method:?}/{precision:?}/f{f}/int"),
                );
                assert_close(
                    &out_err[s..s + total_bins],
                    &cpu_err,
                    tol_rel,
                    tol_abs,
                    &format!("thread2d/{method:?}/{precision:?}/f{f}/err"),
                );

                // Single-frame Thread layout must be bit-identical to batch Thread layout.
                let mut one_int = vec![0.0_f64; total_bins];
                let mut one_err = vec![0.0_f64; total_bins];
                plan.engine
                    .run_into_with_layout(
                        Frames::F32(&[frame_refs[f]]),
                        false,
                        &mut one_int,
                        Some(&mut one_err),
                        Some(device::Layout::Thread),
                    )
                    .expect("thread layout 2D single");
                assert_eq!(one_int, out_int[s..s + total_bins]);
                assert_eq!(one_err, out_err[s..s + total_bins]);
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_f64_zero_copy_matches_cpu_cast_bit_for_bit_including_edge_values() {
    fn assert_same_bits_or_nan(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label}: bin {i} mismatch: actual={a} ({:#018x}), expected={e} ({:#018x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }

    let shape = (64, 64);
    let pixels = shape.0 * shape.1;
    let bins = 64;
    let (n_rad, n_azim) = (32, 18);

    // Every finite IEEE-754 f64 -> f32 corner case in one pattern:
    // - normal positive/negative values & -0.0
    // - exact midpoint tie-to-even (even LSB stays, odd LSB rounds up)
    // - f32 subnormals (2^-149, 2^-127), subnormal midpoint down/up, subnormal -> normal carry
    // - underflow to +0.0 / -0.0
    let finite_edge_values: [f64; 16] = [
        0.0,
        -0.0,
        1.5,
        -123.75,
        f32::from_bits(0x3f80_0000) as f64 + 2.0_f64.powi(-24), // tie -> even (stays 1.0)
        f32::from_bits(0x3f80_0001) as f64 + 2.0_f64.powi(-24), // tie -> odd (rounds up)
        2.0_f64.powi(-149),                                     // smallest f32 subnormal
        2.0_f64.powi(-127),                                     // large f32 subnormal
        2.0_f64.powi(-150),                                     // tie -> 0 (even)
        f64::from_bits(0x3690_0000_0000_0001),                  // just > 2^-150 -> 2^-149
        f32::from_bits(0x007f_ffff) as f64 + 2.0_f64.powi(-150), // subnormal -> normal carry (2^-126)
        1.0e-46,                                                 // underflow to +0.0
        -1.0e-46,                                                // underflow to -0.0
        f32::MAX as f64,
        -f32::MAX as f64,
        (f32::from_bits(0x7f7f_fffe) as f64) + 2.0_f64.powi(104), // tie to odd max finite
    ];
    let overflow_pos = f32::MAX as f64 * 2.0; // > 2^128 -> +Inf
    let overflow_pos_tie = 3.402_823_567_797_336_6e38_f64; // rounds max finite -> +Inf
    let overflow_neg = -overflow_pos_tie;

    let mut cases: Vec<(&str, Vec<f64>)> = Vec::new();
    cases.push((
        "finite_edges",
        (0..pixels)
            .map(|i| finite_edge_values[i % finite_edge_values.len()])
            .collect(),
    ));
    for (tag, val) in [
        ("overflow_pos", overflow_pos),
        ("overflow_pos_tie", overflow_pos_tie),
        ("overflow_neg", overflow_neg),
        ("neg_zero", -0.0),
        ("pos_inf", f64::INFINITY),
        ("neg_inf", f64::NEG_INFINITY),
        ("nan", f64::NAN),
        ("quiet_neg_nan", -f64::NAN),
    ] {
        cases.push((tag, vec![val; pixels]));
    }

    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    for precision in [MetalPrecision::F32, MetalPrecision::F32Compensated] {
        let plan1d = ai
            .prepare_metal1d(
                shape,
                bins,
                &Metal1dOptions::new().with_precision(precision),
            )
            .expect("prepare_metal1d");
        let plan2d = ai
            .prepare_metal2d(
                shape,
                n_rad,
                n_azim,
                None,
                &Metal2dOptions::new().with_precision(precision),
            )
            .expect("prepare_metal2d");

        for (tag, frame_f64) in &cases {
            let frame_f32: Vec<f32> = frame_f64.iter().map(|&v| v as f32).collect();
            let stack_f64 = frame_f64.repeat(2);
            let stack_f32 = frame_f32.repeat(2);

            // 1-frame exercises CPU staging fallback; 2-frame stacked exercises GPU `integrate_f64` (`f64_bits_to_f32`).
            let r64_1d_single = plan1d.integrate_frame(frame_f64.as_slice(), true).unwrap();
            let r32_1d_single = plan1d.integrate_frame(frame_f32.as_slice(), true).unwrap();
            assert_same_bits_or_nan(
                &r64_1d_single.intensity,
                &r32_1d_single.intensity,
                &format!("1d_1f/{precision:?}/{tag}/int"),
            );
            assert_same_bits_or_nan(
                r64_1d_single.errors.as_ref().unwrap(),
                r32_1d_single.errors.as_ref().unwrap(),
                &format!("1d_1f/{precision:?}/{tag}/err"),
            );

            let r64_1d = plan1d.integrate_stack(&stack_f64, true).unwrap();
            let r32_1d = plan1d.integrate_stack(&stack_f32, true).unwrap();
            for f in 0..2 {
                assert_same_bits_or_nan(
                    &r64_1d[f].intensity,
                    &r32_1d[f].intensity,
                    &format!("1d_zc/{precision:?}/{tag}/f{f}/int"),
                );
                assert_same_bits_or_nan(
                    r64_1d[f].errors.as_ref().unwrap(),
                    r32_1d[f].errors.as_ref().unwrap(),
                    &format!("1d_zc/{precision:?}/{tag}/f{f}/err"),
                );
            }

            let r64_2d_single = plan2d.integrate_frame(frame_f64.as_slice(), true).unwrap();
            let r32_2d_single = plan2d.integrate_frame(frame_f32.as_slice(), true).unwrap();
            assert_same_bits_or_nan(
                &r64_2d_single.intensity,
                &r32_2d_single.intensity,
                &format!("2d_1f/{precision:?}/{tag}/int"),
            );
            assert_same_bits_or_nan(
                r64_2d_single.errors.as_ref().unwrap(),
                r32_2d_single.errors.as_ref().unwrap(),
                &format!("2d_1f/{precision:?}/{tag}/err"),
            );

            let r64_2d = plan2d.integrate_stack(&stack_f64, true).unwrap();
            let r32_2d = plan2d.integrate_stack(&stack_f32, true).unwrap();
            for f in 0..2 {
                assert_same_bits_or_nan(
                    &r64_2d[f].intensity,
                    &r32_2d[f].intensity,
                    &format!("2d_zc/{precision:?}/{tag}/f{f}/int"),
                );
                assert_same_bits_or_nan(
                    r64_2d[f].errors.as_ref().unwrap(),
                    r32_2d[f].errors.as_ref().unwrap(),
                    &format!("2d_zc/{precision:?}/{tag}/f{f}/err"),
                );
            }
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_list_of_arrays_zero_copy_matches_stacked_and_cpu_across_all_dtypes() {
    let shape = (96, 80);
    let pixels = shape.0 * shape.1;
    let bins = 96;
    let (n_rad, n_azim) = (32, 18);
    let n_frames = 12;

    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    let plan1d = ai
        .prepare_metal1d(
            shape,
            bins,
            &Metal1dOptions::new().with_precision(MetalPrecision::F32Compensated),
        )
        .expect("prepare_metal1d");
    let plan2d = ai
        .prepare_metal2d(
            shape,
            n_rad,
            n_azim,
            None,
            &Metal2dOptions::new().with_precision(MetalPrecision::F32Compensated),
        )
        .expect("prepare_metal2d");

    let base_f64: Vec<Vec<f64>> = (0..n_frames)
        .map(|s| synthetic_frame_f64(shape.0, shape.1, s + 10))
        .collect();
    let cpu_1d: Vec<_> = base_f64
        .iter()
        .map(|fr| ai.integrate1d_with_errors(&make_frame(fr.clone(), shape), bins))
        .collect();
    let cpu_2d: Vec<_> = base_f64
        .iter()
        .map(|fr| ai.integrate2d_with_errors(&make_frame(fr.clone(), shape), n_rad, n_azim))
        .collect();

    struct ParityCtx<'a> {
        plan1d: &'a Metal1dPlan,
        plan2d: &'a Metal2dPlan,
        cpu_1d: &'a [(Vec<f64>, Vec<f64>, Vec<f64>)],
        cpu_2d: &'a [(Vec<f64>, Vec<f64>)],
        pixels: usize,
        tol_rel: f64,
        tol_abs: f64,
    }

    fn verify_dtype<T: super::MetalPixel>(ctx: &ParityCtx<'_>, label: &str, frames: Vec<Vec<T>>) {
        // Interleave spacers so separate heap buffers cannot sit contiguously.
        let mut spacers = Vec::with_capacity(frames.len());
        let mut separate = Vec::with_capacity(frames.len());
        let mut stacked = Vec::with_capacity(frames.len() * ctx.pixels);
        for f in frames {
            stacked.extend_from_slice(&f);
            separate.push(f);
            spacers.push(vec![0u8; 4096]);
        }
        let refs: Vec<&[T]> = separate.iter().map(Vec::as_slice).collect();
        let _ = &spacers;

        for errors in [false, true] {
            let list_1d = ctx.plan1d.integrate_frames(&refs, errors).unwrap();
            let stack_1d = ctx.plan1d.integrate_stack(&stacked, errors).unwrap();
            assert_eq!(list_1d.len(), stack_1d.len());
            for f in 0..list_1d.len() {
                assert_eq!(
                    list_1d[f].intensity, stack_1d[f].intensity,
                    "{label}/1d/err={errors}/f{f}/int"
                );
                assert_eq!(
                    list_1d[f].errors, stack_1d[f].errors,
                    "{label}/1d/err={errors}/f{f}/err"
                );
                assert_close(
                    &list_1d[f].intensity,
                    &ctx.cpu_1d[f].1,
                    ctx.tol_rel,
                    ctx.tol_abs,
                    &format!("{label}/1d/cpu/f{f}/int"),
                );
                if errors {
                    assert_close(
                        list_1d[f].errors.as_ref().unwrap(),
                        &ctx.cpu_1d[f].2,
                        ctx.tol_rel,
                        ctx.tol_abs,
                        &format!("{label}/1d/cpu/f{f}/err"),
                    );
                }
            }

            let list_2d = ctx.plan2d.integrate_frames(&refs, errors).unwrap();
            let stack_2d = ctx.plan2d.integrate_stack(&stacked, errors).unwrap();
            assert_eq!(list_2d.len(), stack_2d.len());
            for f in 0..list_2d.len() {
                assert_eq!(
                    list_2d[f].intensity, stack_2d[f].intensity,
                    "{label}/2d/err={errors}/f{f}/int"
                );
                assert_eq!(
                    list_2d[f].errors, stack_2d[f].errors,
                    "{label}/2d/err={errors}/f{f}/err"
                );
                assert_close(
                    &list_2d[f].intensity,
                    &ctx.cpu_2d[f].0,
                    ctx.tol_rel,
                    ctx.tol_abs,
                    &format!("{label}/2d/cpu/f{f}/int"),
                );
                if errors {
                    assert_close(
                        list_2d[f].errors.as_ref().unwrap(),
                        &ctx.cpu_2d[f].1,
                        ctx.tol_rel,
                        ctx.tol_abs,
                        &format!("{label}/2d/cpu/f{f}/err"),
                    );
                }
            }
        }
    }

    let float_ctx = ParityCtx {
        plan1d: &plan1d,
        plan2d: &plan2d,
        cpu_1d: &cpu_1d,
        cpu_2d: &cpu_2d,
        pixels,
        tol_rel: 2e-6,
        tol_abs: 1e-5,
    };
    verify_dtype(&float_ctx, "f64", base_f64.clone());
    verify_dtype(
        &float_ctx,
        "f32",
        base_f64
            .iter()
            .map(|f| f.iter().map(|&v| v as f32).collect())
            .collect(),
    );

    // Use integer-exact values for u16/u32/i32 CPU parity checks.
    let int_f64: Vec<Vec<f64>> = (0..n_frames)
        .map(|s| {
            (0..pixels)
                .map(|i| (((i.wrapping_mul(17) ^ s) % 500) + 1) as f64)
                .collect()
        })
        .collect();
    let cpu_1d_int: Vec<_> = int_f64
        .iter()
        .map(|fr| ai.integrate1d_with_errors(&make_frame(fr.clone(), shape), bins))
        .collect();
    let cpu_2d_int: Vec<_> = int_f64
        .iter()
        .map(|fr| ai.integrate2d_with_errors(&make_frame(fr.clone(), shape), n_rad, n_azim))
        .collect();
    let int_ctx = ParityCtx {
        plan1d: &plan1d,
        plan2d: &plan2d,
        cpu_1d: &cpu_1d_int,
        cpu_2d: &cpu_2d_int,
        pixels,
        tol_rel: 2e-6,
        tol_abs: 1e-5,
    };
    verify_dtype(
        &int_ctx,
        "u16",
        int_f64
            .iter()
            .map(|f| f.iter().map(|&v| v as u16).collect())
            .collect(),
    );
    verify_dtype(
        &int_ctx,
        "u32",
        int_f64
            .iter()
            .map(|f| f.iter().map(|&v| v as u32).collect())
            .collect(),
    );
    verify_dtype(
        &int_ctx,
        "i32",
        int_f64
            .iter()
            .map(|f| f.iter().map(|&v| v as i32).collect())
            .collect(),
    );
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn metal_readonly_static_f64_and_mixed_list_fallback_cleanly() {
    static READONLY_F64: [f64; 64 * 64] = [37.5_f64; 64 * 64];
    let shape = (64, 64);
    let bins = 64;
    let (n_rad, n_azim) = (32, 18);

    let ai = test_integrator(IntegrationMethod::PixelSplit, shape);
    let plan1d = ai
        .prepare_metal1d(shape, bins, &Metal1dOptions::new())
        .expect("prepare_metal1d");
    let plan2d = ai
        .prepare_metal2d(shape, n_rad, n_azim, None, &Metal2dOptions::new())
        .expect("prepare_metal2d");

    // 1-frame static .rodata f64 must fall back cleanly to staging.
    let single_1d = plan1d.integrate_frame(&READONLY_F64[..], true).unwrap();
    let (_, cpu_i, cpu_e) =
        ai.integrate1d_with_errors(&make_frame(READONLY_F64.to_vec(), shape), bins);
    assert_close(
        &single_1d.intensity,
        &cpu_i,
        2e-4,
        1e-3,
        "rodata_f64/1d/int",
    );
    assert_close(
        single_1d.errors.as_ref().unwrap(),
        &cpu_e,
        2e-4,
        1e-3,
        "rodata_f64/1d/err",
    );

    // Mixed list: writable heap Vec<f64> + read-only static f64 must fall back cleanly
    // when any slice fails `is_rw_mapped`.
    let heap_frames: Vec<Vec<f64>> = (0..4)
        .map(|s| synthetic_frame_f64(shape.0, shape.1, s + 20))
        .collect();
    let list: [&[f64]; 5] = [
        &heap_frames[0],
        &READONLY_F64[..],
        &heap_frames[1],
        &heap_frames[2],
        &heap_frames[3],
    ];
    let mixed_1d = plan1d.integrate_frames(&list, true).unwrap();
    let mixed_2d = plan2d.integrate_frames(&list, true).unwrap();
    for (idx, frame_data) in list.iter().enumerate() {
        let f = make_frame(frame_data.to_vec(), shape);
        let (_, want_1d_i, want_1d_e) = ai.integrate1d_with_errors(&f, bins);
        assert_close(
            &mixed_1d[idx].intensity,
            &want_1d_i,
            2e-4,
            1e-3,
            &format!("mixed/1d/f{idx}/int"),
        );
        assert_close(
            mixed_1d[idx].errors.as_ref().unwrap(),
            &want_1d_e,
            2e-4,
            1e-3,
            &format!("mixed/1d/f{idx}/err"),
        );

        let (want_2d_i, want_2d_e) = ai.integrate2d_with_errors(&f, n_rad, n_azim);
        assert_close(
            &mixed_2d[idx].intensity,
            &want_2d_i,
            2e-4,
            1e-3,
            &format!("mixed/2d/f{idx}/int"),
        );
        assert_close(
            mixed_2d[idx].errors.as_ref().unwrap(),
            &want_2d_e,
            2e-4,
            1e-3,
            &format!("mixed/2d/f{idx}/err"),
        );
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn alloc_shared_bytes_rejects_overflowing_sizes() {
    let poni = Poni::load("test_data/v1.poni").unwrap();
    let ai = Integrator::new(Geometry::new(16, 16, poni));
    let plan = ai
        .prepare_metal1d((16, 16), 8, &Metal1dOptions::new())
        .expect("prepare_metal1d");
    assert!(matches!(
        plan.alloc_shared_bytes(usize::MAX),
        Err(MetalError::InvalidInput(_))
    ));
    assert!(matches!(
        plan.alloc_shared_bytes(isize::MAX as usize),
        Err(MetalError::InvalidInput(_))
    ));
}

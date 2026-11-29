//! R41 — real-GPU JIT + CPU/GPU parity for R24's f32-direct teeth LUT.
//!
//! No private assets: the atlases are R24's slice-continuous synthetic 3D LUT
//! (64 blue slices x 8x8 quads x 64x64 texels), copied verbatim from
//! `kernels/face_detail.rs::tests::synthetic_atlas`. The same three UI
//! documents and the same 64x64 warm ramp / mask sweep are used, so the numbers
//! are directly comparable with R24's CPU-only `worst=1` measurement.
//!
//! Run with `PORTRAIT_CUDA_REQUIRED=1` so a host that silently fell back to the
//! CPU lane fails instead of reporting a false GPU result.

#![cfg(windows)]

use aurora_portrait::cuda_teeth::{Teeth, KERNEL, LUT_BYTES};
use aurora_portrait::kernels::face_detail;
use aurora_portrait::Image;

/// Exactly the bytes `cuda_teeth::PTX` compiles in.
const PTX: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/native/cuda/teeth_lut.ptx"));

fn require_gpu() -> Teeth {
    match Teeth::open() {
        Ok(gpu) => gpu,
        Err(error) => {
            assert!(
                std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none(),
                "PORTRAIT_CUDA_REQUIRED=1 but teeth PTX could not be JIT-loaded: {error:?}"
            );
            eprintln!("R41 SKIP_NO_NVIDIA_DRIVER: {error:?}");
            std::process::exit(0);
        }
    }
}

/// A slice-continuous synthetic 3D LUT in the vendor layout.
fn synthetic_atlas(scale: u32) -> Vec<u8> {
    let mut lut = vec![0u8; 512 * 512 * 3];
    for slice in 0..64u32 {
        let (qx, qy) = (slice % 8, slice / 8);
        for ly in 0..64u32 {
            for lx in 0..64u32 {
                let r = lx * 255 / 63;
                let g = ly * 255 / 63;
                let b = slice * 255 / 63;
                let (ax, ay) = ((qx * 64 + lx) as usize, (qy * 64 + ly) as usize);
                for channel in 0..3u32 {
                    let value = (30 + (r * 2 + g + b) * scale / 12 + channel * 12).min(255);
                    lut[(ay * 512 + ax) * 3 + channel as usize] = value as u8;
                }
            }
        }
    }
    lut
}

fn warm_teeth_frame(width: u32, height: u32) -> Image {
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let step = ((x * 7 + y * 11) % 24) as u8;
            let base = ((y * width + x) * 4) as usize;
            pixels[base] = 200 + step;
            pixels[base + 1] = 160 + step;
            pixels[base + 2] = 120 + step;
            pixels[base + 3] = 255;
        }
    }
    Image::new(width, height, pixels).expect("warm frame")
}

fn teeth_mask_sweep(width: u32, height: u32) -> Vec<u8> {
    (0..width * height).map(|index| (index % 256) as u8).collect()
}

/// B1: `cuModuleLoadDataEx` really accepts the regenerated R24 PTX.
#[test]
fn r41_teeth_ptx_is_jit_loaded_by_the_driver() {
    assert!(
        PTX.as_bytes().len() == 32_418,
        "expected R24's 32,418-byte PTX, got {}",
        PTX.as_bytes().len()
    );
    assert!(PTX.contains(".target sm_89"), "PTX must target sm_89");

    let gpu = require_gpu();

    // The module is process-cached, so the load counter is asserted after the
    // dispatch rather than as a before/after delta: any sibling test that opens
    // the same PTX first would otherwise make this order-dependent.
    let source = warm_teeth_frame(1, 1);
    let mask = vec![255u8];
    let whiten = synthetic_atlas(1);
    let bright = synthetic_atlas(1);
    let (_, dispatches) = gpu
        .apply(&source, &mask, &whiten, &bright, 100.0, 70.0, 70.0)
        .expect("a real device launch");
    assert_eq!(dispatches.len(), 1);
    let dispatch = &dispatches[0];
    assert_eq!(dispatch.kernel, KERNEL);
    assert_eq!(dispatch.ptx_bytes, PTX.as_bytes().len());
    let before = 0usize;
    let after = aurora_portrait::cuda::driver_metrics().ptx_module_load_calls;
    assert!(
        after >= 1,
        "the PTX must have gone through cuModuleLoadDataEx at least once"
    );
    eprintln!(
        "R41-JIT ptx_bytes={} ptx_isa={}.{} device={} compute_cap={}.{} driver={} grid={:?} block={:?} module_load_calls={}->{}",
        dispatch.ptx_bytes,
        dispatch.ptx_isa.0,
        dispatch.ptx_isa.1,
        dispatch.device,
        dispatch.compute_cap.0,
        dispatch.compute_cap.1,
        dispatch.driver_version,
        dispatch.grid,
        dispatch.block,
        before,
        after
    );
}

/// B2: same input, CPU kernel vs the JIT'd PTX, in R24's exact measuring frame.
#[test]
fn r41_teeth_cpu_vs_gpu_worst_and_histogram_on_synthetic_atlas() {
    let gpu = require_gpu();
    let source = warm_teeth_frame(64, 64);
    let mask = teeth_mask_sweep(64, 64);

    for (label, scale) in [("response surface", 1u32), ("doubled slope", 2u32)] {
        let whiten = synthetic_atlas(scale);
        let bright = synthetic_atlas(scale);
        let mut histogram = [0usize; 8];
        let mut changed_pixels = 0usize;
        let mut worst = 0i32;
        let mut alpha_changes = 0usize;
        let mut outside_mask_changes = 0usize;
        let mut channels = 0usize;
        for (common, bright_ui, deyellow_ui) in [
            (100.0f32, 70.0f32, 70.0f32),
            (100.0, 100.0, 100.0),
            (50.0, 60.0, 40.0),
        ] {
            let cpu = face_detail::teeth_whitening(
                &source,
                &mask,
                &whiten,
                &bright,
                common,
                bright_ui,
                deyellow_ui,
            )
            .expect("CPU oracle")
            .output;
            let (device, dispatches) = gpu
                .apply(&source, &mask, &whiten, &bright, common, bright_ui, deyellow_ui)
                .expect("real GPU dispatch");
            assert_eq!(dispatches.len(), 1, "a two-pass document must dispatch once");
            assert_eq!(dispatches[0].kernel, KERNEL);

            for (index, (gpu_pixel, cpu_pixel)) in device
                .pixels
                .chunks_exact(4)
                .zip(cpu.pixels.chunks_exact(4))
                .enumerate()
            {
                let mut differs = false;
                for channel in 0..3 {
                    let delta = (gpu_pixel[channel] as i32 - cpu_pixel[channel] as i32).abs();
                    histogram[(delta as usize).min(7)] += 1;
                    channels += 1;
                    worst = worst.max(delta);
                    differs |= delta != 0;
                }
                if gpu_pixel[3] != cpu_pixel[3] {
                    alpha_changes += 1;
                }
                if differs {
                    changed_pixels += 1;
                    if mask[index] == 0 {
                        outside_mask_changes += 1;
                    }
                }
            }
        }
        assert_eq!(channels, 36_864, "3 UI x 64x64 x 3 channels");
        eprintln!(
            "R41 GPU-vs-CPU [{label}]: pixels={changed_pixels} worst={worst} \
             histogram(delta 0..=7)={histogram:?} channels={channels} \
             alpha={alpha_changes} outside_mask={outside_mask_changes}"
        );
        assert_eq!(alpha_changes, 0, "[{label}] alpha is copied on both lanes");
        assert_eq!(outside_mask_changes, 0, "[{label}] zero mask keeps its bytes");
        assert!(
            worst <= 1,
            "[{label}] GPU/CPU must agree inside one code value, got {worst} over {changed_pixels} pixels"
        );
    }
}

/// B3: single-pass documents must stay byte-identical across lanes (R24 §3.3).
#[test]
fn r41_teeth_single_pass_gpu_is_bit_identical() {
    let gpu = require_gpu();
    let source = warm_teeth_frame(16, 16);
    let mask = teeth_mask_sweep(16, 16);
    let whiten = synthetic_atlas(1);
    let bright = synthetic_atlas(1);
    for (common, bright_ui, deyellow_ui) in [
        (100.0f32, 100.0f32, 0.0f32),
        (100.0, 0.0, 100.0),
        (70.0, 55.0, 0.0),
        (70.0, 0.0, 55.0),
        (30.0, 100.0, 0.0),
    ] {
        let cpu = face_detail::teeth_whitening(
            &source,
            &mask,
            &whiten,
            &bright,
            common,
            bright_ui,
            deyellow_ui,
        )
        .expect("CPU oracle")
        .output;
        let (device, _) = gpu
            .apply(
                &source,
                &mask,
                &whiten,
                &bright,
                common,
                bright_ui,
                deyellow_ui,
            )
            .expect("real GPU dispatch");
        assert_eq!(
            device.pixels, cpu.pixels,
            "single-pass ui ({common},{bright_ui},{deyellow_ui}) must be byte-identical"
        );
    }
    let _ = LUT_BYTES;
}

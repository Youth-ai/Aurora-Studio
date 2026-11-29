//! R41 — real-GPU re-verification of R30 (face-flush high frequency) and
//! R34 (one wrinkle gain, `g = 0.4286`) on the RTX 4070 Ti.
//!
//! Both checks are synthetic: no `private-assets/`. They exist because the R30
//! sharpness assertion only ever ran on `raster::rasterize_with_fragment` (the
//! CPU rasteriser), and the R34 gain claim — "the mask amplitude is the one
//! place that reaches the CPU kernel *and* the CUDA composite" — was argued from
//! code alone.
//!
//! Run with `PORTRAIT_CUDA_REQUIRED=1` so a silent CPU fallback fails instead of
//! producing a false GPU result.

#![cfg(windows)]

use aurora_portrait::cuda_mesh::MeshRaster;
use aurora_portrait::cuda_wrinkle::WrinkleGpu;
use aurora_portrait::kernels::skin_adjust::{
    self, Roi, StoreMode, WrinkleUniforms,
};
use aurora_portrait::raster;
use aurora_portrait::raster_fragment;
use aurora_portrait::Image;

fn require_cuda<T>(label: &str, opened: Result<T, aurora_portrait::cuda::CudaError>) -> T {
    match opened {
        Ok(value) => value,
        Err(error) => {
            assert!(
                std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_none(),
                "{label}: PORTRAIT_CUDA_REQUIRED=1 but the device lane is unavailable: {error:?}"
            );
            eprintln!("R41 SKIP_NO_NVIDIA_DRIVER [{label}]: {error:?}");
            std::process::exit(0);
        }
    }
}

fn laplacian_variance(image: &Image) -> f32 {
    let luma = |x: usize, y: usize| -> f32 {
        let index = (y * image.width as usize + x) * 4;
        f32::from(image.pixels[index])
    };
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0.0f64;
    for y in 1..image.height as usize - 1 {
        for x in 1..image.width as usize - 1 {
            let value = 4.0 * luma(x, y)
                - luma(x - 1, y)
                - luma(x + 1, y)
                - luma(x, y - 1)
                - luma(x, y + 1);
            sum += f64::from(value);
            sum_sq += f64::from(value * value);
            count += 1.0;
        }
    }
    let mean = sum / count;
    ((sum_sq / count) - mean * mean) as f32
}

/// R30's exact fixture (160x160 checkerboard + ramp, four warp chains).
fn r30_fixture() -> Image {
    let (width, height) = (160u32, 160u32);
    let mut image = Image::solid(width, height, [16, 16, 16, 255]);
    for y in 0..height as usize {
        for x in 0..width as usize {
            let index = (y * width as usize + x) * 4;
            let checker: u8 = if (x / 4 + y / 4) % 2 == 0 { 220 } else { 30 };
            let ramp = ((x + y) % 32) as u8;
            let value = checker.saturating_sub(ramp / 4);
            image.pixels[index] = value;
            image.pixels[index + 1] = value;
            image.pixels[index + 2] = value;
            image.pixels[index + 3] = 255;
        }
    }
    image
}

struct MeshFixture {
    dest: Vec<[f32; 2]>,
    uv: Vec<[f32; 2]>,
    ebo: Vec<u16>,
}

fn r30_mesh(width: u32, height: u32, chains: usize) -> MeshFixture {
    let centres = [
        [0.30f32, 0.30f32],
        [0.70, 0.30],
        [0.30, 0.70],
        [0.70, 0.70],
    ];
    let angle = 0.010f32;
    let warp = |point: [f32; 2]| -> [f32; 2] {
        let mut out = point;
        for centre in centres {
            let cx = centre[0] * width as f32;
            let cy = centre[1] * height as f32;
            let dx = out[0] - cx;
            let dy = out[1] - cy;
            let (sin, cos) = angle.sin_cos();
            let radius2 = dx * dx + dy * dy;
            let falloff = (-radius2 / (2.0 * 40.0 * 40.0)).exp();
            out[0] = cx + dx * cos - dy * sin * falloff;
            out[1] = cy + dx * sin * falloff + dy * cos;
        }
        out
    };
    let axis = |extent: f32| -> Vec<f32> { (0..=40).map(|i| i as f32 / 40.0 * extent).collect() };
    let xs = axis(width as f32);
    let ys = axis(height as f32);
    let mut dest = Vec::with_capacity(xs.len() * ys.len());
    let mut uv = Vec::with_capacity(xs.len() * ys.len());
    for &y in &ys {
        for &x in &xs {
            uv.push([x / width as f32, y / height as f32]);
            let mut point = [x, y];
            for _ in 0..chains {
                point = warp(point);
            }
            dest.push([
                point[0].clamp(0.0, width as f32),
                point[1].clamp(0.0, height as f32),
            ]);
        }
    }
    let mut ebo = Vec::with_capacity((xs.len() - 1) * (ys.len() - 1) * 6);
    for row in 0..ys.len() - 1 {
        for column in 0..xs.len() - 1 {
            let i00 = (row * xs.len() + column) as u16;
            let i10 = i00 + 1;
            let i01 = i00 + xs.len() as u16;
            let i11 = i01 + 1;
            ebo.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
        }
    }
    MeshFixture { dest, uv, ebo }
}

fn rules() -> raster::Rules {
    raster::Rules {
        winding: raster::Winding::PositiveAreaIsFront,
        cull: raster::Cull::None,
        edge: raster::Edge::Inclusive,
        overlap: raster::Overlap::Last,
    }
}

fn sampler() -> raster::Sampler {
    raster::Sampler {
        wrap: raster::Wrap::ClampToEdge,
    }
}

fn defines() -> raster_fragment::Defines {
    raster_fragment::Defines {
        clamp_edge: true,
        uv_map: false,
        uv_map_ba: false,
        catmull_rom: false,
    }
}

fn raster_cpu(input: &Image, width: u32, height: u32, chains: usize) -> Image {
    let mesh = r30_mesh(width, height, chains);
    raster::rasterize_with_fragment(
        input,
        raster::Mesh {
            dest: &mesh.dest,
            source_uv: &mesh.uv,
            ebo: &mesh.ebo,
        },
        rules(),
        sampler(),
        raster_fragment::Edge::ReshapeNormal,
        defines(),
        raster_fragment::Clamp::disabled(),
        raster::Tolerance::RESHAPE,
    )
    .expect("CPU radial raster")
}

fn raster_gpu(
    gpu: &MeshRaster,
    input: &Image,
    width: u32,
    height: u32,
    chains: usize,
) -> Image {
    let mesh = r30_mesh(width, height, chains);
    gpu.rasterize_fragment(
        input,
        raster::Mesh {
            dest: &mesh.dest,
            source_uv: &mesh.uv,
            ebo: &mesh.ebo,
        },
        rules(),
        sampler(),
        raster_fragment::Edge::ReshapeNormal,
        defines(),
        raster_fragment::Clamp::disabled(),
        raster::Tolerance::RESHAPE,
    )
    .expect("CUDA radial raster")
    .image
}

/// R30: the "merged flush keeps more high frequency" direction must hold on the
/// CUDA rasteriser too, not only on the CPU one the original test used.
#[test]
fn r41_face_flush_high_frequency_direction_holds_on_cuda() {
    let gpu = require_cuda("mesh_raster", MeshRaster::open());
    let (width, height) = (160u32, 160u32);
    let source = r30_fixture();

    // Sequential: one writeback per chain, each resampling the previous result.
    let mut sequential_cpu = source.clone();
    let mut sequential_gpu = source.clone();
    for _ in 0..4 {
        sequential_cpu = raster_cpu(&sequential_cpu, width, height, 1);
        sequential_gpu = raster_gpu(&gpu, &sequential_gpu, width, height, 1);
    }
    // Merged: one composed writeback.
    let merged_cpu = raster_cpu(&source, width, height, 4);
    let merged_gpu = raster_gpu(&gpu, &source, width, height, 4);

    let seq_cpu = laplacian_variance(&sequential_cpu);
    let seq_gpu = laplacian_variance(&sequential_gpu);
    let mrg_cpu = laplacian_variance(&merged_cpu);
    let mrg_gpu = laplacian_variance(&merged_gpu);

    let differing = merged_cpu
        .pixels
        .iter()
        .zip(&merged_gpu.pixels)
        .filter(|(a, b)| a != b)
        .count();
    let mut worst = 0i32;
    for (a, b) in merged_cpu.pixels.iter().zip(&merged_gpu.pixels) {
        worst = worst.max((i32::from(*a) - i32::from(*b)).abs());
    }

    eprintln!(
        "R41 R30 flush sharpness: CPU sequential={seq_cpu:.2} merged={mrg_cpu:.2} ratio={:.4} | \
         CUDA sequential={seq_gpu:.2} merged={mrg_gpu:.2} ratio={:.4} | \
         merged CPU-vs-CUDA differing_bytes={differing}/{} worst={worst}",
        mrg_cpu / seq_cpu,
        mrg_gpu / seq_gpu,
        merged_cpu.pixels.len()
    );

    assert!(
        mrg_cpu > seq_cpu,
        "CPU direction lost ({mrg_cpu:.2} <= {seq_cpu:.2})"
    );
    assert!(
        mrg_gpu > seq_gpu,
        "CUDA direction lost ({mrg_gpu:.2} <= {seq_gpu:.2}); the merge loses high frequency on the device lane"
    );
    assert_eq!(
        differing, 0,
        "the CUDA fragment rasteriser and its CPU twin must agree on the merged frame \
         ({differing} bytes differ, worst {worst})"
    );
}

fn wrinkle_uniforms() -> WrinkleUniforms {
    WrinkleUniforms {
        legal_alpha: 1.0,
        dark_circle_alpha: 1.0,
        diff_factor: 1.0,
        diff_factor2: 0.0,
        color_threshold_factor: 0.0,
        mix_alpha: 1.0,
        diff_min_threshold: -1.0,
        diff_max_threshold: 1.0,
        high_freq_min_threshold: -1.0,
        high_freq_max_threshold: 1.0,
    }
}

fn wrinkle_source(seed: u64, width: u32, height: u32) -> Image {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    };
    Image::new(
        width,
        height,
        (0..width * height * 4).map(|_| byte()).collect(),
    )
    .expect("wrinkle fixture")
}

/// R34's mask law, as `portrait_face_input_stage::build_pf_mask` writes it:
/// `w_max = w * c * gain`, then one u8 store `round(255 * w_max * skin)`.
fn wrinkle_mask(width: u32, height: u32, gain: f32) -> (Vec<u8>, Vec<u8>) {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    let mut skin = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) as usize;
            let fx = x as f32 / width as f32 - 0.5;
            let fy = y as f32 / height as f32 - 0.5;
            let falloff = 1.0 - (fx * fx + fy * fy).sqrt().min(1.0);
            let weight = falloff * falloff;
            let sk = 1.0f32;
            let byte = (255.0 * (weight * 1.0 * gain) * sk)
                .round()
                .clamp(0.0, 255.0) as u8;
            let offset = index * 4;
            rgba[offset] = byte;
            rgba[offset + 1] = byte;
            rgba[offset + 2] = byte;
            rgba[offset + 3] = 255;
            skin[index] = 255;
        }
    }
    (rgba, skin)
}

fn mean_delta_from(source: &Image, rendered: &Image) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0.0f64;
    for (a, b) in source.pixels.chunks_exact(4).zip(rendered.pixels.chunks_exact(4)) {
        for channel in 0..3 {
            sum += f64::from((i32::from(a[channel]) - i32::from(b[channel])).abs());
            count += 1.0;
        }
    }
    (sum / count) as f32
}

/// R34: the single mask gain must move the CPU kernel **and** the CUDA
/// composite by the same amount, because the gain lives in the mask amplitude
/// (data), not in the PTX.
#[test]
fn r41_wrinkle_gain_reaches_the_cuda_composite() {
    let gpu = require_cuda("cuda_wrinkle", WrinkleGpu::open());
    let (width, height) = (37u32, 29u32);
    let source = wrinkle_source(0x514, width, height);
    let base = wrinkle_source(0x1514, width, height);
    let residual = wrinkle_source(0x2514, width, height);
    let roi = Roi {
        x: 0,
        y: 0,
        width,
        height,
    };
    let uniforms = wrinkle_uniforms();
    let degree = skin_adjust::wrinkle_degree(21025, 50.0).expect("degree");
    assert!((degree - 0.5).abs() < 1e-6, "PF21025 degree=ui/100");

    let mut rows = Vec::new();
    for gain in [1.0f32, 0.4286f32] {
        let (mask, skin) = wrinkle_mask(width, height, gain);
        let cpu = skin_adjust::wrinkle_apply(
            &source, &base, &residual, &mask, &skin, roi, degree, uniforms,
        )
        .expect("CPU wrinkle");
        let (device, dispatches) = gpu
            .apply_route(
                21025,
                &source,
                &base,
                &residual,
                &mask,
                &skin,
                roi,
                50.0,
                uniforms,
                StoreMode::TruncU8,
            )
            .expect("CUDA wrinkle");
        assert_eq!(dispatches.len(), 1, "gain {gain}: one real dispatch");
        let differing = cpu
            .pixels
            .iter()
            .zip(&device.pixels)
            .filter(|(a, b)| a != b)
            .count();
        let mut worst = 0i32;
        for (a, b) in cpu.pixels.iter().zip(&device.pixels) {
            worst = worst.max((i32::from(*a) - i32::from(*b)).abs());
        }
        assert_eq!(
            differing, 0,
            "gain {gain}: CUDA composite and CPU kernel must agree byte for byte \
             ({differing} bytes differ, worst {worst})"
        );
        rows.push((
            gain,
            cpu.clone(),
            mean_delta_from(&source, &cpu),
            mean_delta_from(&source, &device),
        ));
    }

    let (g1, out1, cpu1, gpu1) = &rows[0];
    let (g2, out2, cpu2, gpu2) = &rows[1];
    let changed = out1
        .pixels
        .iter()
        .zip(&out2.pixels)
        .filter(|(a, b)| a != b)
        .count();
    eprintln!(
        "R41 R34 gain: g={g1} mean|delta| CPU={cpu1:.4} CUDA={gpu1:.4} | \
         g={g2} mean|delta| CPU={cpu2:.4} CUDA={gpu2:.4} | differing_bytes_between_gains={changed}/{}",
        out1.pixels.len()
    );

    assert!(changed > 0, "the two gains must render different frames");
    assert!(
        cpu2 < cpu1,
        "a smaller mask amplitude must attenuate the CPU response ({cpu2:.4} !< {cpu1:.4})"
    );
    assert!(
        gpu2 < gpu1,
        "a smaller mask amplitude must attenuate the CUDA response ({gpu2:.4} !< {gpu1:.4})"
    );
}

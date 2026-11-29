//! Full-resolution 16-bit export (R45): real NEF -> `start_export` -> PNG16.
//!
//! Why this exists: `crates/engine/examples/` has `export16_probe.rs`, which
//! proves `write_export16` round-trips 16-bit exactly, but it renders a
//! *synthetic* `Source::from_rgba16`. Nothing in the example set drives a real
//! NEF through `ImageEngine::start_export` at full resolution and writes PNG at
//! 16 bits, so the palette-parity run has no PNG16 input to compare against.
//! This example is that missing call site. It is a probe, not product code.
//!
//! Usage:
//! ```text
//! export16_fullres <image> <pf=value,...|-> <out_dir> [png16|png8|tiff16] [--readback]
//! ```
//! Example:
//! `export16_fullres _DSC5123.NEF - out\png16 png16 --readback`
//!
//! The engine root is the image's own folder: `FileEngine::open` opens (and, if
//! missing, creates) the session/catalog beside the image, exactly like
//! `nef_render_probe`. Point it at a *copy* of the NEF inside the lane so the
//! original folder is not touched.
//!
//! What it prints, and why each line exists:
//! - `declared_*`: what the recipe asked for.
//! - `header_*`: what the file's own IHDR actually says, read from the bytes.
//!   A declared 16 that lands as 8 is the failure this probe exists to catch,
//!   so `depth_ok` is a hard field, not a comment.
//! - `size_ok`: the IHDR dimensions against the source's reported sensor size.
//!   A proxy-sized output (long side 2048) means the full-resolution native RAW
//!   decode was not used — that is the "全尺寸" claim failing, separately from
//!   the bit-depth claim.
//! - `--readback`: decodes the written PNG and counts how many of the sampled
//!   samples are exact multiples of 257 (i.e. an 8-bit value widened to 16).
//!   100% multiples = `u8-step`, i.e. 8-bit data in a 16-bit container.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use aurora_engine::{
    AdjustmentSet, ExportFormat, ExportJob, FileEngine, ImageEngine, JobStatus, MetadataPolicy,
    ProcessRecipe,
};

fn parse_params(spec: &str) -> Vec<(u32, f32)> {
    spec.split(',')
        .filter_map(|item| {
            let item = item.trim();
            if item.is_empty() || item == "-" {
                return None;
            }
            match item.split_once('=') {
                Some((pf, value)) => Some((pf.trim().parse().ok()?, value.trim().parse().ok()?)),
                None => Some((item.parse().ok()?, 0.5)),
            }
        })
        .collect()
}

/// IHDR of a PNG: (width, height, bit depth, colour type). `None` when the file
/// is not a PNG at all — reported, never guessed.
fn probe_png(path: &Path) -> Option<(u32, u32, u8, u8)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 33 || bytes[..8] != [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        return None;
    }
    if &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Some((w, h, bytes[24], bytes[25]))
}

/// TIFF IFD0 `BitsPerSample` (258) / `ImageWidth` (256) / `ImageLength` (257).
fn probe_tiff(path: &Path) -> Option<(u32, u32, u16)> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 16 || !(&bytes[..4] == b"II*\0" || &bytes[..4] == b"MM\0*") {
        return None;
    }
    let le = &bytes[..2] == b"II";
    let u16at = |o: usize| -> u16 {
        if le {
            u16::from_le_bytes([bytes[o], bytes[o + 1]])
        } else {
            u16::from_be_bytes([bytes[o], bytes[o + 1]])
        }
    };
    let u32at = |o: usize| -> u32 {
        let a = [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]];
        if le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    };
    let ifd = u32at(4) as usize;
    if ifd + 2 > bytes.len() {
        return None;
    }
    let count = u16at(ifd) as usize;
    let (mut bits, mut width, mut height) = (0u16, 0u32, 0u32);
    for k in 0..count {
        let e = ifd + 2 + k * 12;
        if e + 12 > bytes.len() {
            break;
        }
        let tag = u16at(e);
        let typ = u16at(e + 2);
        let cnt = u32at(e + 4);
        let inline_u16 = typ == 3 && cnt == 1;
        match tag {
            256 | 257 => {
                let value = if typ == 3 && cnt == 1 {
                    u16at(e + 8) as u32
                } else {
                    u32at(e + 8)
                };
                if tag == 256 {
                    width = value;
                } else {
                    height = value;
                }
            }
            258 => {
                bits = if inline_u16 {
                    u16at(e + 8)
                } else {
                    let off = u32at(e + 8) as usize;
                    if off + 2 <= bytes.len() { u16at(off) } else { 0 }
                };
            }
            _ => {}
        }
    }
    Some((width, height, bits))
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let image_path = PathBuf::from(args.next().expect("usage: <image> <pf=value|-> <out_dir> [fmt]"));
    let spec = args.next().unwrap_or_else(|| "-".into());
    let out_dir = PathBuf::from(args.next().expect("out_dir"));
    let mut format_arg = String::from("png16");
    let mut readback = false;
    for rest in args {
        match rest.as_str() {
            "--readback" => readback = true,
            other => format_arg = other.to_string(),
        }
    }
    std::fs::create_dir_all(&out_dir)?;

    let (export_format, bit_depth) = match format_arg.as_str() {
        "png8" => (ExportFormat::Png, 8u8),
        "tiff16" => (ExportFormat::Tiff, 16),
        "tiff8" => (ExportFormat::Tiff, 8),
        _ => (ExportFormat::Png, 16),
    };

    let root = image_path
        .parent()
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let opened = Instant::now();
    let engine = FileEngine::open(&root)?;
    let imported = engine.import(&[image_path.clone()])?;
    let image = match imported.first() {
        Some(row) => row.id,
        None => engine
            .images()
            .into_iter()
            .find(|row| row.path == image_path)
            .map(|row| row.id)
            .expect("imported image"),
    };
    let info = engine
        .images()
        .into_iter()
        .find(|row| row.id == image)
        .expect("imported row");

    let mut adjustments: AdjustmentSet = engine.load_adjustments(image);
    adjustments.extra.clear();
    let params = parse_params(&spec);
    for (pf, value) in &params {
        adjustments.extra.insert(format!("pc:{pf}"), *value);
    }
    engine.save_adjustments(image, &adjustments)?;

    let recipe = ProcessRecipe {
        format: export_format,
        bit_depth,
        quality: 100,
        include_metadata: MetadataPolicy::StripAll,
        scale: Default::default(),
        output_sharpening: Default::default(),
        destination: Some(out_dir.clone()),
        ..ProcessRecipe::default()
    };

    let started = Instant::now();
    engine.start_export(ExportJob {
        job_id: 1,
        image,
        recipe,
    })?;
    let output = loop {
        match engine.job_status(1) {
            JobStatus::Done { output } => break output,
            JobStatus::Failed { message } => anyhow::bail!("export failed: {message}"),
            JobStatus::Queued | JobStatus::Running { .. } => {
                if started.elapsed() > Duration::from_secs(900) {
                    anyhow::bail!("export did not settle within 900 s");
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    };
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let bytes = std::fs::metadata(&output).map(|m| m.len()).unwrap_or(0);

    let header = match export_format {
        ExportFormat::Tiff => probe_tiff(&output).map(|(w, h, b)| (w, h, b as u8, 0u8)),
        _ => probe_png(&output),
    };

    println!("image\t{}", image_path.display());
    println!("pf_spec\t{spec}");
    println!("params\t{params:?}");
    println!("format\t{format_arg}");
    println!("declared_bit_depth\t{bit_depth}");
    println!("source_reported\t{}x{}", info.width, info.height);
    println!("open_and_import_ms\t{:.1}", opened.elapsed().as_secs_f64() * 1000.0);
    println!("export_wall_ms\t{wall_ms:.1}");
    println!("output\t{}", output.display());
    println!("bytes\t{bytes}");

    let mut full_res_ok = false;
    let mut depth_ok = false;
    match header {
        Some((w, h, depth, color)) => {
            // A portrait shot is exported rotated to its EXIF orientation, so
            // the written frame is the transposed sensor size. Both spellings
            // are full resolution; a proxy is a *smaller* long side (2048).
            let exact = (w, h) == (info.width, info.height);
            let transposed = (w, h) == (info.height, info.width);
            let same_megapixels = (w as u64) * (h as u64) == (info.width as u64) * (info.height as u64);
            full_res_ok = exact || transposed || same_megapixels;
            depth_ok = depth == bit_depth;
            println!("header_size\t{w}x{h}");
            println!("header_depth\t{depth}");
            println!("header_color_type\t{color}");
            println!("alpha_present\t{}", color == 4 || color == 6);
            println!("orientation_exact\t{exact}");
            println!("orientation_transposed\t{transposed}");
            println!("full_res_ok\t{full_res_ok}");
            println!("depth_ok\t{depth_ok}");
            if !depth_ok {
                eprintln!(
                    "[export16_fullres] warning: declared {bit_depth}-bit, file header says {depth} \
                     — the bit depth did not land"
                );
            }
            if !full_res_ok {
                eprintln!(
                    "[export16_fullres] warning: header {w}x{h} != source {}x{} — a proxy-sized \
                     frame, not a full-resolution export",
                    info.width, info.height
                );
            }
        }
        None => {
            println!("header_size\t?");
            println!("header_depth\t?");
            println!("full_res_ok\tfalse");
            println!("depth_ok\tfalse");
            eprintln!("[export16_fullres] warning: the output is not a readable PNG/TIFF header");
        }
    }

    if readback {
        // Sampled, not full-frame: the point is the value lattice, not the
        // picture. A 16-bit container holding widened 8-bit data has every
        // sample on a multiple of 257 (== u8 * 257).
        let wide = image::open(&output)?.to_rgba16();
        let limit = 400_000u64;
        let total = wide.width() as u64 * wide.height() as u64;
        let stride = (total / limit).max(1);
        let mut codes = BTreeSet::new();
        let mut on_step = 0u64;
        let mut seen = 0u64;
        for (i, p) in wide.pixels().enumerate() {
            if (i as u64) % stride != 0 {
                continue;
            }
            for channel in [0usize, 1, 2] {
                let v = p.0[channel];
                codes.insert(v);
                if v % 257 == 0 {
                    on_step += 1;
                }
                seen += 1;
            }
        }
        println!("readback_samples\t{seen}");
        println!("readback_distinct_codes\t{}", codes.len());
        println!("readback_on_u8_step_pct\t{:.3}", 100.0 * on_step as f64 / seen.max(1) as f64);
        println!(
            "readback_verdict\t{}",
            // An 8-bit file read back through `to_rgba16` is widened by the
            // reader, so every sample is trivially on the 257 lattice; that is
            // the control, not a verdict about the writer.
            if bit_depth == 8 {
                "8-bit-container (control: widened by the reader, not by us)"
            } else if seen > 0 && on_step == seen {
                "u8-step (widened 8-bit in a 16-bit container)"
            } else if seen > 0 && (codes.len() as f64) > 256.0 {
                "true-16bit-fine"
            } else {
                "inconclusive"
            }
        );
    }
    Ok(())
}

//! Capture full-size neutral and single-effect PNGs through the product export job.
//!
//! portrait_parity_export <source.nef> <new-case-dir> <pf> <signed-degree> <8|16> <case-id> <face-id>

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use aurora_engine::export::stages::ExportRenderObservation;
use aurora_engine::{
    AdjustmentSet, ExportFormat, ExportJob, FileEngine, ImageEngine, ImageId, JobStatus,
    MetadataPolicy, OutputSharpening, ProcessRecipe, ScaleMode,
};

fn export(
    engine: &FileEngine,
    image: ImageId,
    job_id: u64,
    destination: &Path,
    stem: &str,
    bit_depth: u8,
) -> Result<(PathBuf, ExportRenderObservation)> {
    let observation = engine.start_export_observed(ExportJob {
        job_id,
        image,
        recipe: ProcessRecipe {
            format: ExportFormat::Png,
            bit_depth,
            icc_profile: "sRGB IEC61966-2.1".into(),
            include_metadata: MetadataPolicy::StripAll,
            scale: ScaleMode::Fixed100,
            output_sharpening: OutputSharpening::Disabled,
            destination: Some(destination.to_path_buf()),
            file_name_format: stem.into(),
            ..ProcessRecipe::default()
        },
    })?;

    let started = Instant::now();
    loop {
        match engine.job_status(job_id) {
            JobStatus::Done { output } => {
                let rendered = observation
                    .try_recv()
                    .context("missing export render observation")?;
                return Ok((output, rendered));
            }
            JobStatus::Failed { message } => anyhow::bail!("{stem}.png: {message}"),
            JobStatus::Queued | JobStatus::Running { .. } => {
                if started.elapsed() >= Duration::from_secs(300) {
                    engine.cancel_job(job_id);
                    anyhow::bail!("{stem}.png: product export timed out");
                }
                std::thread::sleep(Duration::from_millis(40));
            }
        }
    }
}

fn verified_effects(
    observation: &ExportRenderObservation,
    expected: Option<u32>,
) -> Result<Vec<u32>> {
    ensure!(
        !observation.unexpected_portrait_fallback,
        "unexpected portrait device fallback: {:?}",
        observation
            .portrait
            .as_ref()
            .and_then(|report| report.device_fallback.as_ref())
    );
    let rows = observation
        .portrait
        .as_ref()
        .into_iter()
        .flat_map(|report| &report.effects);
    let mut effects = Vec::new();
    for row in rows {
        if row.executed || expected == Some(row.pf) {
            ensure!(
                row.executed && !row.skipped && row.refusal.is_none() && row.skip_reason.is_none(),
                "PF{} was not applied: {:?} {:?}",
                row.pf,
                row.refusal,
                row.skip_reason
            );
            effects.push(row.pf);
        }
    }
    ensure!(
        effects.iter().copied().eq(expected),
        "unexpected executed effects: {effects:?}; expected {expected:?}"
    );
    Ok(effects)
}

fn file_sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(aurora_portrait::model_sha256::hex(
        &aurora_portrait::model_sha256::sha256(&bytes),
    ))
}

fn inspect_png(path: &Path, expected_depth: u8) -> Result<(u32, u32)> {
    let mut header = [0; 29];
    File::open(path)?.read_exact(&mut header)?;
    ensure!(
        &header[..8] == b"\x89PNG\r\n\x1a\n" && &header[12..16] == b"IHDR",
        "expected PNG"
    );
    ensure!(
        header[24] == expected_depth,
        "unexpected PNG depth {}",
        header[24]
    );
    ensure!(matches!(header[25], 2 | 6), "expected RGB/RGBA PNG");
    let width = u32::from_be_bytes(header[16..20].try_into()?);
    let height = u32::from_be_bytes(header[20..24].try_into()?);
    ensure!(width != 0 && height != 0, "empty PNG");
    Ok((width, height))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let usage = "usage: portrait_parity_export <source.nef> <new-case-dir> <pf> <signed-degree> <8|16> <case-id> <face-id>";
    let source = PathBuf::from(args.next().context(usage)?);
    let destination = PathBuf::from(args.next().context(usage)?);
    let pf: u32 = args
        .next()
        .context(usage)?
        .to_str()
        .context(usage)?
        .parse()?;
    let degree: f32 = args
        .next()
        .context(usage)?
        .to_str()
        .context(usage)?
        .parse()?;
    let bit_depth: u8 = args
        .next()
        .context(usage)?
        .to_str()
        .context(usage)?
        .parse()?;
    let case_id = args
        .next()
        .context(usage)?
        .into_string()
        .map_err(|_| anyhow::anyhow!("{usage}"))?;
    let face_id = args
        .next()
        .context(usage)?
        .into_string()
        .map_err(|_| anyhow::anyhow!("{usage}"))?;
    ensure!(args.next().is_none(), "{usage}");
    ensure!(
        degree.is_finite() && degree != 0.0 && degree.abs() <= 1.0,
        "expected signed degree in [-1, 1], excluding zero"
    );
    ensure!(
        matches!(bit_depth, 8 | 16),
        "expected PNG bit depth 8 or 16"
    );
    ensure!(
        source.is_file()
            && source
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("nef")),
        "expected a readable NEF"
    );
    ensure!(
        !case_id.is_empty()
            && !face_id.is_empty()
            && !case_id
                .chars()
                .chain(face_id.chars())
                .any(|c| c.is_control()
                    || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')),
        "<case-id> and <face-id> must be non-empty path-safe labels"
    );
    ensure!(
        destination.file_name().and_then(|name| name.to_str()) == Some("aurora"),
        "<new-case-dir> must be the fresh leaf cases/<case-id>/aurora"
    );
    let case_dir = destination
        .parent()
        .context("<new-case-dir> must be the fresh leaf cases/<case-id>/aurora")?;
    ensure!(
        case_dir.file_name().and_then(|name| name.to_str()) == Some(case_id.as_str()),
        "<new-case-dir> parent must be named after <case-id>"
    );
    ensure!(
        case_dir
            .parent()
            .and_then(|dir| dir.file_name())
            .and_then(|name| name.to_str())
            == Some("cases"),
        "<new-case-dir> must be the fresh leaf cases/<case-id>/aurora"
    );

    // A fresh catalog contains only the copied source. Adjustment and catalog
    // writes cannot reach the original NEF, its sidecars or its catalog.
    fs::create_dir(&destination)
        .context("case directory must be fresh and its parent must exist")?;
    let destination = destination.canonicalize()?;
    let catalog = destination.join("catalog");
    fs::create_dir(&catalog)?;
    let copied_source = catalog.join(source.file_name().context("NEF filename")?);
    fs::copy(&source, &copied_source)?;
    let source_sha256 = file_sha256(&copied_source)?;

    let engine = FileEngine::open(&catalog)?;
    let images = engine.images();
    ensure!(
        images.len() == 1,
        "the isolated catalog must contain exactly one image"
    );
    let image = images[0].id;
    let mut adjustments = AdjustmentSet::default();
    engine.save_adjustments(image, &adjustments)?;
    let (base, base_render) = export(&engine, image, 1, &destination, "aurora_base", bit_depth)?;
    adjustments.extra.insert(format!("pc:{pf}"), degree);
    engine.save_adjustments(image, &adjustments)?;
    let (on, on_render) = export(&engine, image, 2, &destination, "aurora_on", bit_depth)?;

    let (width, height) = inspect_png(&base, bit_depth)?;
    ensure!(
        inspect_png(&on, bit_depth)? == (width, height),
        "export sizes differ"
    );
    ensure!(
        base_render.source_snapshot == on_render.source_snapshot,
        "export source snapshots differ"
    );
    ensure!(
        [
            base_render.source_size,
            base_render.output_size,
            on_render.source_size,
            on_render.output_size,
        ]
        .into_iter()
        .all(|size| size == (width, height)),
        "exports must retain the native source size"
    );
    let neutral_effects = verified_effects(&base_render, None)?;
    let target_effects = verified_effects(&on_render, Some(pf))?;
    let receipt = serde_json::json!({
        "case_id": case_id,
        "face_id": face_id,
        "pf": pf,
        "degree_aurora": degree,
        "source_sha256": source_sha256,
        "frame_sha256": {
            "aurora_base": file_sha256(&base)?,
            "aurora_on": file_sha256(&on)?,
        },
        "color_space": "sRGB IEC61966-2.1",
        "scale": 100,
        "render": {
            "source_size": [width, height],
            "neutral_effects": neutral_effects,
            "target_effects": target_effects,
        },
    });
    let receipt_path = destination.join("aurora_receipt.json");
    fs::write(
        &receipt_path,
        format!("{}\n", serde_json::to_string_pretty(&receipt)?),
    )?;
    println!("aurora_base\t{}", base.display());
    println!("aurora_on\t{}", on.display());
    println!("receipt\t{}", receipt_path.display());
    println!(
        "pf\t{pf}\ndegree\t{degree}\nwidth\t{width}\nheight\t{height}\nbit_depth\t{bit_depth}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aurora_engine::{PortraitBackend, PortraitEffectRun, PortraitRunReport};

    fn effect(pf: u32, executed: bool) -> PortraitEffectRun {
        PortraitEffectRun {
            pf,
            backend: if executed {
                PortraitBackend::Cpu
            } else {
                PortraitBackend::Skipped
            },
            dispatches: Vec::new(),
            metal_dispatches: Vec::new(),
            fallback_reason: None,
            skipped: !executed,
            executed,
            refusal: None,
            skip_reason: None,
        }
    }

    #[test]
    fn receipt_requires_exactly_the_requested_effect_to_execute() {
        let mut observation = ExportRenderObservation {
            source_snapshot: 1,
            source_size: (64, 32),
            output_size: (64, 32),
            portrait: None,
            unexpected_portrait_fallback: false,
        };
        assert!(verified_effects(&observation, None).unwrap().is_empty());
        assert!(verified_effects(&observation, Some(30021)).is_err());

        for (effects, neutral_ok, target_ok) in [
            (vec![effect(30021, true)], false, true),
            (vec![effect(30021, false)], true, false),
            (vec![effect(90001, true), effect(30021, true)], false, false),
            (vec![effect(30021, true), effect(30021, true)], false, false),
        ] {
            observation.portrait = Some(PortraitRunReport {
                effects,
                ..PortraitRunReport::default()
            });
            assert_eq!(
                verified_effects(&observation, Some(30021)).is_ok(),
                target_ok
            );
            assert_eq!(verified_effects(&observation, None).is_ok(), neutral_ok);
        }
    }

    #[test]
    fn receipt_rejects_unexpected_fallback_even_when_the_requested_effect_executed() {
        let mut executed = effect(30021, true);
        executed.fallback_reason = Some("reported row path".into());
        let mut observation = ExportRenderObservation {
            source_snapshot: 1,
            source_size: (64, 32),
            output_size: (64, 32),
            portrait: Some(PortraitRunReport {
                effects: vec![executed],
                ..PortraitRunReport::default()
            }),
            unexpected_portrait_fallback: false,
        };
        assert_eq!(
            verified_effects(&observation, Some(30021)).unwrap(),
            [30021]
        );
        observation.unexpected_portrait_fallback = true;
        let error = verified_effects(&observation, Some(30021)).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unexpected portrait device fallback")
        );
    }
}

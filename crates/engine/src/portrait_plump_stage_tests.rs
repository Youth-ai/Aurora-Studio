use super::*;
use std::collections::BTreeMap;

use aurora_portrait::kernels::plump_pipeline::{
    ChannelMap, ColorEncoding, ModelInput, OutputSink, PlumpLayer, PlumpProducer, Roi,
    SessionOutput, Tensor,
};
use aurora_portrait::model_sha256::sha256;
use aurora_portrait::plump_session::{Route, SessionBinding, SessionStamp};

const SIZE: (u32, u32) = (4, 3);
const TICKET: u64 = 0x51_30210;
const ROI: Roi = Roi {
    x: 1,
    y: 1,
    width: 2,
    height: 2,
};

fn frame() -> Image {
    Image::new(
        SIZE.0,
        SIZE.1,
        (0..SIZE.0 * SIZE.1 * 4)
            .map(|index| ((index * 37 + 11) % 251) as u8)
            .collect(),
    )
    .unwrap()
}

fn binding() -> SessionBinding {
    SessionBinding {
        model_id: 3_861_222_348,
        route: Route::HighRes3,
        net_sha256: [7; 32],
        input_shape: [1, 3, 2, 2],
        input_tensor: "1929493859",
        output_tensor: "1132647165",
    }
}

fn model_input(source: &Image, roi: Roi) -> ModelInput {
    let nchw = super::portrait_plump_onnx::pack_nchw(source, roi, 3, 2, 2, None)
        .expect("fixture model input");
    let mut raw = Vec::with_capacity(nchw.len() * 4);
    for value in &nchw {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    ModelInput {
        shape: [1, 3, 2, 2],
        nchw,
        digest: sha256(&raw),
    }
}

fn model_output_splits(input_digest: [u8; 32], active: f32, inactive: f32) -> SessionOutput {
    let mut data = Vec::new();
    for channel in 0..4 {
        for pixel in 0..4 {
            data.push(match channel {
                3 if pixel < 2 => active,
                3 => inactive,
                _ => (channel as f32 + 1.0) / 4.0,
            });
        }
    }
    SessionOutput {
        stamp: SessionStamp {
            model_id: binding().model_id,
            net_sha256: binding().net_sha256,
            input_digest,
            input_shape: binding().input_shape,
            output_tensor: binding().output_tensor,
        },
        tensor: Tensor {
            shape: [1, 4, 2, 2],
            data,
        },
    }
}

fn model_output(input_digest: [u8; 32]) -> SessionOutput {
    model_output_splits(input_digest, 2.0, 0.0)
}

fn product_layer(model_input: &ModelInput, model_output: &SessionOutput) -> PlumpLayer {
    PlumpProducer::produce(
        &binding(),
        model_input,
        model_output,
        ChannelMap {
            color: [0, 1, 2],
            split_mask: 3,
        },
        ColorEncoding::Unit,
        ROI,
        OutputSink::FacialPlumpingLayer,
    )
    .expect("fixture product layer")
}

fn final_composite(
    source: &Image,
    requested_pfs: &[u32],
    model_input: &ModelInput,
    model_output: &SessionOutput,
) -> PlumpFinalComposite {
    let layer = product_layer(model_input, model_output);
    let frame = super::portrait_plump_onnx::compose_layer(
        source,
        &layer,
        ColorEncoding::Unit,
        1.0,
        requested_pfs.contains(&30_191),
    )
    .expect("fixture product composite");
    PlumpFinalComposite {
        receipt: PlumpCompositeReceipt {
            ticket: TICKET,
            face_id: 2,
            requested_pfs: requested_pfs.to_vec(),
            source_sha256: sha256(&source.pixels),
            backend: PlumpRasterBackend::Cpu,
            model_id: model_output.stamp.model_id,
            net_sha256: model_output.stamp.net_sha256,
            model_input_digest: model_input.digest,
            output_tensor: model_output.stamp.output_tensor,
        },
        frame,
    }
}

fn producer_from_parts(
    source: &Image,
    requested_pfs: &[u32],
    model_input: ModelInput,
    model_output: SessionOutput,
) -> PlumpProducerInputs {
    let same_frame = PlumpSameFrameEvidence::from_same_frame(
        source,
        &vec![[1.0, 2.0]; PLUMP_LANDMARK_COUNT],
        ROI,
        [1.0; 17],
        None,
    )
    .expect("fixture same-frame evidence");
    PlumpProducerInputs {
        ticket: TICKET,
        face_id: 2,
        slots: [1.0; 17],
        requested_pfs: requested_pfs.to_vec(),
        full_face_descriptor: requested_pfs.contains(&30_210).then_some(4.0),
        session: binding(),
        backend: PlumpRasterBackend::Cpu,
        raster_fallback: None,
        final_composite: Some(final_composite(
            source,
            requested_pfs,
            &model_input,
            &model_output,
        )),
        model_input: Some(model_input),
        model_output: Some(model_output),
        channel_map: ChannelMap {
            color: [0, 1, 2],
            split_mask: 3,
        },
        color_encoding: ColorEncoding::Unit,
        roi: ROI,
        same_frame: Some(same_frame),
    }
}

fn producer(source: &Image, requested_pfs: &[u32]) -> PlumpProducerInputs {
    let model_input = model_input(source, ROI);
    let model_output = model_output(model_input.digest);
    producer_from_parts(source, requested_pfs, model_input, model_output)
}

fn bind_ticket(mut producer: PlumpProducerInputs, ticket: u64) -> PlumpProducerInputs {
    producer.ticket = ticket;
    producer
        .final_composite
        .as_mut()
        .expect("fixture composite")
        .receipt
        .ticket = ticket;
    producer
}

fn controls(requested_pfs: &[u32]) -> BTreeMap<String, f32> {
    requested_pfs
        .iter()
        .map(|pf| {
            (
                format!("pc:{pf}"),
                if *pf == 30_210 { 4.0 } else { 50.0 },
            )
        })
        .collect()
}

#[test]
fn all_eight_plump_rows_execute_one_same_job_group() {
    let source = frame();
    let requested = PLUMP_PFS.to_vec();
    let extra = controls(&requested);
    let masks = PortraitMasks::default();
    let receipt = PortraitJobReceipt::from_renderer_receipt(
        &source.pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &masks,
    );
    let requested_producer = bind_ticket(producer(&source, &requested), receipt.job_id());
    let owner = ProducerInputs {
        plump: Some(requested_producer),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );

    assert_eq!(report.effects.len(), PLUMP_PFS.len());
    for (run, pf) in report.effects.iter().zip(PLUMP_PFS) {
        assert_eq!(run.pf, pf);
        assert!(run.executed && !run.skipped, "PF{pf}: {run:?}");
        assert_eq!(run.backend, PortraitBackend::Cpu);
        assert!(run.refusal.is_none(), "PF{pf}: {run:?}");
    }
    assert_eq!(
        pixels,
        bind_ticket(producer(&source, &requested), receipt.job_id())
            .final_composite
            .unwrap()
            .frame
            .pixels
    );
}

#[test]
fn missing_plump_payload_reports_its_real_producer_refusal() {
    let source = frame();
    let requested = [30_191, 30_197];
    let extra = controls(&requested);
    let masks = PortraitMasks::default();
    let runtime_error = Refusal::MissingInput("FacePlump ONNX dispatch");
    for (producer_refusal, expected_fallback) in [
        (Some(runtime_error.clone()), Some(DeviceFallback::Inference(runtime_error))),
        (Some(Refusal::MissingInput("FacePlump test model")), None),
        (None, None),
    ] {
        let owner = ProducerInputs {
            plump_refusal: producer_refusal.clone(),
            ..Default::default()
        };
        let expected = producer_refusal.unwrap_or(Refusal::MissingInput(
            portrait_plump_stage::SAME_JOB_INPUT_REFUSAL,
        ));
        let receipt = PortraitJobReceipt::from_renderer_receipt(
            &source.pixels,
            SIZE.0,
            SIZE.1,
            NormRect::FULL,
            &extra,
            &masks,
        );
        let mut job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
        job.fill_from_producer_inputs(&owner);
        let mut pixels = source.pixels.clone();
        let report = apply_portrait_effects_with_job(
            &mut pixels,
            SIZE.0,
            SIZE.1,
            NormRect::FULL,
            &extra,
            &job,
        );
        assert_eq!(report.effects.len(), requested.len());
        assert_eq!(report.device_fallback, expected_fallback);
        for run in &report.effects {
            assert_eq!(run.refusal.as_ref(), Some(&expected));
            assert!(!run.executed);
        }
        assert_eq!(pixels, source.pixels);
    }
}

#[test]
fn empty_split_mask_with_unchanged_composite_is_not_ready() {
    let source = frame();
    let requested = [30_197];
    let model_input = model_input(&source, ROI);
    let model_output = model_output_splits(model_input.digest, 0.0, 0.0);
    let inputs = producer_from_parts(&source, &requested, model_input, model_output);

    let outcome = portrait_plump_stage::apply_with_context(
        &source,
        &requested.into_iter().collect(),
        None,
        Some(TICKET),
        Some(&inputs),
        true,
        Some(sha256(&source.pixels)),
        true,
    );
    assert_eq!(outcome, Err(Refusal::MissingInput("FacePlump split-mask coverage")));
}

#[test]
fn absent_model_output_or_final_composite_is_typed_refusal() {
    let source = frame();
    let requested = vec![30_191];
    let extra = controls(&requested);
    let masks = PortraitMasks::default();
    let receipt = PortraitJobReceipt::from_renderer_receipt(
        &source.pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &masks,
    );

    let mut missing_output = bind_ticket(producer(&source, &requested), receipt.job_id());
    missing_output.model_output = None;
    let owner = ProducerInputs {
        plump: Some(missing_output),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(report.effects[0].refusal, Some(Refusal::MissingInput("plump_model_output")));
    assert_eq!(pixels, source.pixels);

    let mut missing_composite = bind_ticket(producer(&source, &requested), receipt.job_id());
    missing_composite.final_composite = None;
    let owner = ProducerInputs {
        plump: Some(missing_composite),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(
        report.effects[0].refusal,
        Some(Refusal::MissingInput("facial_plumping_final_composite"))
    );
    assert_eq!(pixels, source.pixels);
}

#[test]
fn stale_source_set_and_job_are_refused_before_pixels_change() {
    let source = frame();
    let requested = vec![30_191];
    let extra = controls(&requested);
    let masks = PortraitMasks::default();

    let mut stale = producer(&source, &requested);
    stale.requested_pfs = vec![30_194];
    let owner = ProducerInputs {
        plump: Some(stale),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_job(TICKET, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(
        report.effects[0].refusal,
        Some(Refusal::ValueOutOfRange("plump requested PF set"))
    );
    assert_eq!(pixels, source.pixels);

    let mut stale_frame = producer(&source, &requested);
    stale_frame
        .final_composite
        .as_mut()
        .unwrap()
        .receipt
        .source_sha256 = [9; 32];
    let owner = ProducerInputs {
        plump: Some(stale_frame),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_job(TICKET, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(
        report.effects[0].refusal,
        Some(Refusal::ValueOutOfRange(
            "plump final composite same-frame digest"
        ))
    );
    assert_eq!(pixels, source.pixels);

    let owner = ProducerInputs {
        plump: Some(producer(&source, &requested)),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_job(TICKET + 1, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(
        report.effects[0].refusal,
        Some(Refusal::ValueOutOfRange("plump same-job ticket"))
    );
    assert_eq!(pixels, source.pixels);
}

#[test]
fn zero_ui_control_needs_no_model_or_composite() {
    let source = frame();
    let masks = PortraitMasks::default();
    let extra = BTreeMap::from([("pc:30191".to_string(), 0.0)]);
    let receipt = PortraitJobReceipt::from_renderer_receipt(
        &source.pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &masks,
    );
    let job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert!(report.effects[0].skipped);
    assert!(!report.effects[0].executed);
    assert!(report.effects[0].refusal.is_none());
    assert_eq!(pixels, source.pixels);
}

#[test]
fn foreign_model_output_is_refused_by_session_identity() {
    let source = frame();
    let requested = vec![30_191];
    let extra = controls(&requested);
    let masks = PortraitMasks::default();
    let mut plump = producer(&source, &requested);
    plump
        .model_output
        .as_mut()
        .expect("fixture output")
        .stamp
        .input_digest = [9; 32];
    let owner = ProducerInputs {
        plump: Some(plump),
        ..Default::default()
    };
    let mut job = PortraitJobInputs::from_renderer_job(TICKET, &masks);
    job.fill_from_producer_inputs(&owner);
    let mut pixels = source.pixels.clone();
    let report = apply_portrait_effects_with_job(
        &mut pixels,
        SIZE.0,
        SIZE.1,
        NormRect::FULL,
        &extra,
        &job,
    );
    assert_eq!(
        report.effects[0].refusal,
        Some(Refusal::ValueOutOfRange("model output session"))
    );
    assert_eq!(pixels, source.pixels);
}

#[test]
fn legacy_normalized_plump_level_and_new_integer_choose_the_same_stage_output() {
    let source = frame();
    let requested = [30_210];
    let masks = PortraitMasks::default();
    let render = |stored: f32| {
        let extra = BTreeMap::from([("pc:30210".to_owned(), stored)]);
        let receipt = PortraitJobReceipt::from_renderer_receipt(&source.pixels, SIZE.0, SIZE.1, NormRect::FULL, &extra, &masks);
        let owner = ProducerInputs { plump: Some(bind_ticket(producer(&source, &requested), receipt.job_id())), ..Default::default() };
        let mut job = PortraitJobInputs::from_renderer_receipt(receipt, &masks);
        job.fill_from_producer_inputs(&owner);
        let mut pixels = source.pixels.clone();
        let report = apply_portrait_effects_with_job(&mut pixels, SIZE.0, SIZE.1, NormRect::FULL, &extra, &job);
        assert_eq!(report.effects.len(), 1);
        assert!(report.effects[0].executed, "{:?}", report.effects[0]);
        pixels
    };
    let current = render(4.0);
    assert_ne!(current, source.pixels);
    assert_eq!(render(0.9), current);
    assert_eq!(portrait_plump_stage::full_face_descriptor_from_store(1.0), Ok(1.0));
    assert!(full_face_descriptor_from_ui(0.9).is_err(), "only old documents use the normalized encoding");
}

#[test]
fn fractional_full_face_ui_is_refused() {
    assert_eq!(
        full_face_descriptor_from_ui(2.5),
        Err(Refusal::ValueOutOfRange("PF30210 UI"))
    );
}

#[test]
fn full_face_ui_accepts_only_integer_zero_through_four() {
    assert_eq!(full_face_descriptor_from_ui(0.0), Ok(0.0));
    assert_eq!(full_face_descriptor_from_ui(4.0), Ok(4.0));
    for value in [-1.0, 5.0, 2.5, f32::NAN, f32::INFINITY] {
        assert_eq!(
            full_face_descriptor_from_ui(value),
            Err(Refusal::ValueOutOfRange("PF30210 UI"))
        );
    }
}

#[test]
fn same_frame_evidence_rejects_414_point_roi_and_weight_drift() {
    let source = frame();
    let landmarks = vec![[1.0, 2.0]; PLUMP_LANDMARK_COUNT];
    let roi = Roi {
        x: 0,
        y: 0,
        width: SIZE.0,
        height: SIZE.1,
    };
    let evidence =
        PlumpSameFrameEvidence::from_same_frame(&source, &landmarks, roi, [1.0; 17], None)
            .unwrap();
    assert_eq!(evidence.validate(&source, roi, [1.0; 17]), Ok(()));

    let mut stale_source = source.clone();
    stale_source.pixels[0] ^= 1;
    assert_eq!(
        evidence.validate(&stale_source, roi, [1.0; 17]),
        Err(Refusal::ValueOutOfRange("FacePlump same-frame source"))
    );
    assert_eq!(
        evidence.validate(
            &source,
            Roi {
                x: 1,
                ..roi
            },
            [1.0; 17],
        ),
        Err(Refusal::ValueOutOfRange("FacePlump same-frame ROI"))
    );
    assert_eq!(
        evidence.validate(&source, roi, [2.0; 17]),
        Err(Refusal::ValueOutOfRange("FacePlump same-frame weights"))
    );
    assert_eq!(
        PlumpSameFrameEvidence::from_same_frame(
            &source,
            &landmarks[..PLUMP_LANDMARK_COUNT - 1],
            roi,
            [1.0; 17],
            None,
        ),
        Err(Refusal::ShapeMismatch("FacePlump 414 landmarks"))
    );
}

fn apply_direct(
    current: &Image,
    requested_pfs: &[u32],
    inputs: &PlumpProducerInputs,
    stage_sha256: Option<[u8; 32]>,
    allow_stage_replay: bool,
    roi_geometry_stable: bool,
) -> Result<Option<PlumpGroupRun>, Refusal> {
    portrait_plump_stage::apply_with_context(
        current,
        &requested_pfs.iter().copied().collect(),
        None,
        Some(TICKET),
        Some(inputs),
        allow_stage_replay,
        stage_sha256,
        roi_geometry_stable,
    )
}

#[test]
fn prior_pixels_outside_roi_and_alpha_survive_plump_recomposition() {
    let stage = frame();
    let mut current = stage.clone();
    current.pixels[0] ^= 0x5a;
    current.pixels[3] = 7;
    let inside_alpha = ((ROI.y as usize * SIZE.0 as usize + ROI.x as usize) * 4) + 3;
    current.pixels[inside_alpha] = 13;

    let requested = [30_197];
    let inputs = producer(&stage, &requested);
    let layer = product_layer(
        inputs.model_input.as_ref().unwrap(),
        inputs.model_output.as_ref().unwrap(),
    );
    let expected = super::portrait_plump_onnx::compose_layer(
        &current,
        &layer,
        ColorEncoding::Unit,
        1.0,
        false,
    )
    .unwrap();
    let run = apply_direct(
        &current,
        &requested,
        &inputs,
        Some(sha256(&stage.pixels)),
        true,
        true,
    )
    .expect("recomposition")
    .expect("plump run");

    assert_eq!(run.image, expected);
    for y in 0..SIZE.1 as usize {
        for x in 0..SIZE.0 as usize {
            let inside = (ROI.x as usize..ROI.x as usize + ROI.width as usize).contains(&x)
                && (ROI.y as usize..ROI.y as usize + ROI.height as usize).contains(&y);
            if inside {
                continue;
            }
            let at = (y * SIZE.0 as usize + x) * 4;
            assert_eq!(
                &run.image.pixels[at..at + 4],
                &current.pixels[at..at + 4],
                "outside ROI ({x},{y})"
            );
        }
    }
    assert_eq!(
        run.image.pixels[inside_alpha], current.pixels[inside_alpha],
        "alpha inside the ROI is never composited"
    );
}

#[test]
fn changed_roi_sample_refuses_plump_recomposition() {
    let stage = frame();
    let mut current = stage.clone();
    let at = (ROI.y as usize * SIZE.0 as usize + ROI.x as usize) * 4;
    current.pixels[at] ^= 1;
    let requested = [30_197];
    let inputs = producer(&stage, &requested);

    assert_eq!(
        apply_direct(
            &current,
            &requested,
            &inputs,
            Some(sha256(&stage.pixels)),
            true,
            true,
        ),
        Err(Refusal::ValueOutOfRange(
            "FacePlump ROI resample changed"
        ))
    );
}

#[test]
fn executed_reprojection_blocks_internal_replay_even_with_identical_bytes() {
    let stage = frame();
    let requested = [30_197];
    let inputs = producer(&stage, &requested);
    let stage_sha256 = sha256(&stage.pixels);

    assert_eq!(
        apply_direct(&stage, &requested, &inputs, Some(stage_sha256), true, false),
        Err(Refusal::ValueOutOfRange(
            "FacePlump ROI geometry changed"
        )),
        "same bytes do not prove the ROI coordinates kept their meaning"
    );

    let mut changed = stage.clone();
    changed.pixels[0] ^= 1;
    assert_eq!(
        apply_direct(&changed, &requested, &inputs, Some(stage_sha256), true, false),
        Err(Refusal::ValueOutOfRange(
            "FacePlump ROI geometry changed"
        ))
    );
}

#[test]
fn lowres_route_cannot_enter_changed_frame_recomposition() {
    let stage = frame();
    let mut current = stage.clone();
    current.pixels[0] ^= 1;
    let requested = [30_197];
    let mut inputs = producer(&stage, &requested);
    inputs.session.route = Route::LowRes3;

    assert_eq!(
        apply_direct(
            &current,
            &requested,
            &inputs,
            Some(sha256(&stage.pixels)),
            true,
            true,
        ),
        Err(Refusal::ValueOutOfRange(
            "FacePlump HighRes3 changed-frame recompose"
        ))
    );
}

#[test]
fn external_precomposed_payload_still_requires_the_current_frame_sha() {
    let stage = frame();
    let mut current = stage.clone();
    current.pixels[0] ^= 1;
    let requested = [30_197];
    let external = producer(&current, &requested);
    let stage_sha256 = sha256(&stage.pixels);
    assert!(
        apply_direct(&current, &requested, &external, Some(stage_sha256), false, true)
            .unwrap()
            .is_some()
    );

    current.pixels[0] ^= 1;
    assert_eq!(
        apply_direct(&current, &requested, &external, Some(stage_sha256), false, true),
        Err(Refusal::ValueOutOfRange(
            "FacePlump same-frame source"
        ))
    );
}

#[test]
fn legal_entry_sha_without_product_origin_is_external_current_bound() {
    let stage = frame();
    let mut current = stage.clone();
    current.pixels[0] ^= 1;
    let requested = [30_197];
    let inputs = producer(&stage, &requested);
    assert_eq!(
        apply_direct(
            &current,
            &requested,
            &inputs,
            Some(sha256(&stage.pixels)),
            false,
            true,
        ),
        Err(Refusal::ValueOutOfRange("FacePlump same-frame source"))
    );
}

#[test]
fn absent_stage_entry_digest_is_refused_instead_of_using_current() {
    let source = frame();
    let requested = [30_197];
    let inputs = producer(&source, &requested);
    assert_eq!(
        apply_direct(&source, &requested, &inputs, None, true, true),
        Err(Refusal::MissingInput("FacePlump stage-entry digest"))
    );
}

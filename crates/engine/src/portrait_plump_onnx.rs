use std::path::{Path, PathBuf};

use aurora_portrait::kernels::plump_pipeline::{
    ChannelMap, ColorEncoding, Error as PipelineError, ModelInput, OutputSink, PlumpLayer,
    PlumpProducer, Roi, SessionOutput, Tensor,
};
use aurora_portrait::model_sha256::{hex, sha256};
use aurora_portrait::native_infer::backend::{BackendKind, BackendRequest, Host};
use aurora_portrait::plump_session::{spec, Route, SessionBinding, SessionStamp};
use aurora_portrait::{Image, Refusal};

use crate::aimask::{Provider, Runtime, Session};

use super::{
    PlumpCompositeReceipt, PlumpFinalComposite, PlumpProducerInputs,
    PlumpSameFrameEvidence,
};

pub const PLUMP_HIGHRES4_TOTAL_SKIN_MASK: &str =
    "FacialPlumpingPipeline Total Skin Mask";
pub const PLUMP_HIGHRES4_OUTPUT_CHANNEL_MAP: ChannelMap = ChannelMap {
    color: [0, 1, 2],
    split_mask: 3,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlumpTotalSkinMask<'a> {
    pub roi: Roi,
    pub values: &'a [f32],
}

impl<'a> PlumpTotalSkinMask<'a> {
    pub fn from_same_roi(
        current: &Image,
        roi: Roi,
        values: &'a [f32],
    ) -> Result<Self, Refusal> {
        if roi.width == 0
            || roi.height == 0
            || roi.x > current.width
            || roi.y > current.height
            || roi.width > current.width - roi.x
            || roi.height > current.height - roi.y
        {
            return Err(Refusal::ValueOutOfRange(PLUMP_HIGHRES4_TOTAL_SKIN_MASK));
        }
        let expected = roi.width as usize * roi.height as usize;
        if values.len() != expected {
            return Err(Refusal::ShapeMismatch(PLUMP_HIGHRES4_TOTAL_SKIN_MASK));
        }
        if values
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(Refusal::ValueOutOfRange(PLUMP_HIGHRES4_TOTAL_SKIN_MASK));
        }
        Ok(Self { roi, values })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlumpOnnxAsset {
    pub route: Route,
    pub model_id: u32,
    pub path: PathBuf,
    pub file_bytes: usize,
    pub file_sha256: [u8; 32],
    pub net_sha256: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlumpRasterBackend {
    Cuda,
    Cpu,
    Metal,
    Dx12,
}

/// The execution lane that actually produced a plump inference result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlumpLane {
    /// The zero-ORT native kernels.
    Native(BackendKind),
    /// An ONNX Runtime session opened on the CUDA provider.
    OrtCuda,
    /// An ONNX Runtime session opened on the CPU provider.
    OrtCpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlumpRasterReceipt {
    pub backend: PlumpRasterBackend,
    pub lane: PlumpLane,
    /// Why a lower-priority lane produced the result. `None` means the chosen
    /// lane was expected, including an explicit CPU request.
    pub fallback: Option<Refusal>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlumpRasterOutcome<T> {
    pub value: T,
    pub receipt: PlumpRasterReceipt,
}

pub fn plump_raster_with_cpu_fallback<T, E, C, F>(
    cuda: C,
    cpu: F,
) -> Result<PlumpRasterOutcome<T>, E>
where
    C: FnOnce() -> Result<T, E>,
    F: FnOnce() -> Result<T, E>,
{
    match cuda() {
        Ok(value) => Ok(PlumpRasterOutcome {
            value,
            receipt: PlumpRasterReceipt {
                backend: PlumpRasterBackend::Cuda,
                lane: PlumpLane::OrtCuda,
                fallback: None,
            },
        }),
        Err(_) => cpu().map(|value| PlumpRasterOutcome {
            value,
            receipt: PlumpRasterReceipt {
                backend: PlumpRasterBackend::Cpu,
                lane: PlumpLane::OrtCpu,
                fallback: None,
            },
        }),
    }
}

pub const PLUMP_PRODUCT_ROUTE: Route = Route::HighRes3;

const fn model_file_label(route: Route) -> &'static str {
    match route {
        Route::HighRes4 => "FacePlump HighRes4 (597383622) ONNX model",
        Route::HighRes3 => "FacePlump HighRes3 (3861222348) ONNX model",
        Route::LowRes3 => "FacePlump LowRes3 (1139333499) ONNX model",
    }
}

const fn model_sidecar_label(route: Route) -> &'static str {
    match route {
        Route::HighRes4 => "FacePlump HighRes4 (597383622) ONNX SHA256 sidecar",
        Route::HighRes3 => "FacePlump HighRes3 (3861222348) ONNX SHA256 sidecar",
        Route::LowRes3 => "FacePlump LowRes3 (1139333499) ONNX SHA256 sidecar",
    }
}

fn model_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(root) = std::env::var_os("AURORA_FACEPLUMP_MODEL_ROOT").filter(|root| !root.is_empty()) {
        roots.push(PathBuf::from(root));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            roots.push(parent.join("models").join("faceplump"));
            roots.push(parent.join("assets").join("portrait").join("faceplump"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("models").join("faceplump"));
        roots.push(cwd.join("assets").join("portrait").join("faceplump"));
    }
    roots
}

fn find_route_asset(route: Route, roots: &[PathBuf]) -> Result<PlumpOnnxAsset, Refusal> {
    let model_id = spec(route).model_id;
    for root in roots {
        for candidate in model_candidates(root, model_id) {
            if candidate.is_file() {
                return load_asset(route, candidate);
            }
        }
    }
    Err(Refusal::MissingInput(model_file_label(route)))
}

pub fn discover_plump_product_asset() -> Result<PlumpOnnxAsset, Refusal> {
    find_route_asset(PLUMP_PRODUCT_ROUTE, &model_roots())
}

pub fn discover_plump_onnx_models() -> Result<[PlumpOnnxAsset; 3], Refusal> {
    let roots = model_roots();
    Ok([
        find_route_asset(Route::HighRes4, &roots)?,
        find_route_asset(Route::HighRes3, &roots)?,
        find_route_asset(Route::LowRes3, &roots)?,
    ])
}

fn model_candidates(root: &Path, model_id: u32) -> [PathBuf; 3] {
    let id = model_id.to_string();
    [
        root.join(format!("{id}.onnx")),
        root.join(format!("faceplump-{id}.onnx")),
        root.join(&id).join("model.onnx"),
    ]
}

fn load_asset(route: Route, path: PathBuf) -> Result<PlumpOnnxAsset, Refusal> {
    let bytes = std::fs::read(&path)
        .map_err(|_| Refusal::MissingInput("FacePlump ONNX model bytes"))?;
    let actual = sha256(&bytes);
    let sidecar = PathBuf::from(format!("{}.sha256", path.display()));
    let expected_text = std::fs::read_to_string(&sidecar)
        .map_err(|_| Refusal::MissingInput(model_sidecar_label(route)))?;
    let expected = parse_sha256(expected_text.trim())
        .ok_or(Refusal::ValueOutOfRange("FacePlump ONNX SHA256 sidecar"))?;
    if actual != expected {
        return Err(Refusal::ValueOutOfRange("FacePlump ONNX SHA256"));
    }
    let net_sha256 = parse_sha256(spec(route).net_sha256)
        .ok_or(Refusal::ValueOutOfRange("FacePlump net SHA256"))?;
    Ok(PlumpOnnxAsset {
        route,
        model_id: spec(route).model_id,
        path,
        file_bytes: bytes.len(),
        file_sha256: actual,
        net_sha256,
    })
}

fn parse_sha256(value: &str) -> Option<[u8; 32]> {
    if value.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (index, chunk) in value.as_bytes().chunks_exact(2).enumerate() {
        out[index] = u8::from_str_radix(std::str::from_utf8(chunk).ok()?, 16).ok()?;
    }
    Some(out)
}

pub struct PlumpBuildRequest<'a> {
    pub current: &'a Image,
    pub job_id: u64,
    pub face_id: u32,
    pub slots: [f32; 17],
    pub requested_pfs: Vec<u32>,
    pub full_face_level: Option<u8>,
    pub landmarks: &'a [[f32; 2]],
    pub roi: Roi,
    pub plane4: Option<PlumpTotalSkinMask<'a>>,
    pub asset: &'a PlumpOnnxAsset,
    pub channel_map: ChannelMap,
    pub color_encoding: ColorEncoding,
}

pub fn build_plump_producer_inputs(
    request: PlumpBuildRequest<'_>,
) -> Result<PlumpProducerInputs, Refusal> {
    if request.job_id == 0 || request.face_id == 0 {
        return Err(Refusal::MissingInput("FacePlump same-job identity"));
    }
    let full_face_descriptor = request
        .full_face_level
        .map(|level| super::full_face_descriptor_from_ui(f32::from(level)))
        .transpose()?;
    if request.requested_pfs.contains(&30_210) != full_face_descriptor.is_some() {
        return Err(Refusal::ValueOutOfRange("PF30210 UI"));
    }
    let plane4 = request.plane4.as_ref().map(|mask| mask.values);
    if let Some(mask) = request.plane4.as_ref() {
        if mask.roi != request.roi {
            return Err(Refusal::ValueOutOfRange(PLUMP_HIGHRES4_TOTAL_SKIN_MASK));
        }
    }
    let evidence = PlumpSameFrameEvidence::from_same_frame(
        request.current,
        request.landmarks,
        request.roi,
        request.slots,
        plane4,
    )?;
    let model_spec = spec(request.asset.route);
    let channel_map = if model_spec.input_channels == 4 {
        if plane4.is_none() {
            return Err(Refusal::MissingInput(PLUMP_HIGHRES4_TOTAL_SKIN_MASK));
        }
        if request.channel_map != PLUMP_HIGHRES4_OUTPUT_CHANNEL_MAP {
            return Err(Refusal::ValueOutOfRange(
                "FacePlump HighRes4 output channel map",
            ));
        }
        PLUMP_HIGHRES4_OUTPUT_CHANNEL_MAP
    } else {
        if plane4.is_some() {
            return Err(Refusal::ShapeMismatch("unexpected Total Skin Mask"));
        }
        request.channel_map
    };
    let nchw = pack_nchw(
        request.current,
        request.roi,
        model_spec.input_channels,
        model_spec.input_height,
        model_spec.input_width,
        plane4,
    )?;
    let mut raw = Vec::with_capacity(nchw.len() * 4);
    for value in &nchw {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    let input_digest = sha256(&raw);
    let input_shape = [
        1,
        model_spec.input_channels as u32,
        model_spec.input_height,
        model_spec.input_width,
    ];
    let inferred = infer_onnx(
        request.asset,
        &nchw,
        input_shape,
        input_digest,
        model_spec.output_tensor,
    )?;
    let output = inferred.value;
    let backend = inferred.receipt.backend;
    let raster_fallback = inferred.receipt.fallback.clone();
    let binding = SessionBinding {
        model_id: request.asset.model_id,
        route: request.asset.route,
        net_sha256: request.asset.net_sha256,
        input_shape,
        input_tensor: model_spec.input_tensor,
        output_tensor: model_spec.output_tensor,
    };
    let model_input = ModelInput {
        shape: input_shape,
        nchw,
        digest: input_digest,
    };
    let layer = PlumpProducer::produce(
        &binding,
        &model_input,
        &output,
        channel_map,
        request.color_encoding,
        request.roi,
        OutputSink::FacialPlumpingLayer,
    )
    .map_err(pipeline_refusal)?;
    let strength = plump_effective_strength(&request.slots, request.full_face_level);
    let has_forehead = request.requested_pfs.contains(&30_191);
    let frame = compose_layer(
        request.current,
        &layer,
        request.color_encoding,
        strength,
        has_forehead,
    )?;
    let requested_pfs = request.requested_pfs.clone();
    let composite = PlumpFinalComposite {
        receipt: PlumpCompositeReceipt {
            ticket: request.job_id,
            face_id: request.face_id,
            requested_pfs,
            source_sha256: sha256(&request.current.pixels),
            backend,
            model_id: output.stamp.model_id,
            net_sha256: output.stamp.net_sha256,
            model_input_digest: input_digest,
            output_tensor: output.stamp.output_tensor,
        },
        frame,
    };
    Ok(PlumpProducerInputs {
        ticket: request.job_id,
        face_id: request.face_id,
        slots: request.slots,
        requested_pfs: request.requested_pfs,
        full_face_descriptor,
        session: binding,
        backend,
        raster_fallback,
        model_input: Some(model_input),
        model_output: Some(output),
        channel_map,
        color_encoding: request.color_encoding,
        roi: request.roi,
        final_composite: Some(composite),
        same_frame: Some(evidence),
    })
}

#[derive(Clone, Debug)]
struct LastInfer<T> {
    model_id: u32,
    net_sha256: [u8; 32],
    digest: [u8; 32],
    outcome: PlumpRasterOutcome<T>,
}

static LAST_INFER: std::sync::OnceLock<std::sync::Mutex<Option<LastInfer<SessionOutput>>>> =
    std::sync::OnceLock::new();

fn cache_entry_matches<T>(
    entry: &LastInfer<T>,
    asset: &PlumpOnnxAsset,
    input_digest: [u8; 32],
) -> bool {
    entry.model_id == asset.model_id
        && entry.net_sha256 == asset.net_sha256
        && entry.digest == input_digest
}

fn explicit_cpu_policy() -> bool {
    std::env::var("AURORA_PORTRAIT_RENDER_BACKEND")
        .is_ok_and(|value| value.trim().eq_ignore_ascii_case("cpu"))
        || std::env::var_os("AURORA_PORTRAIT_FORCE_CPU").is_some()
}

#[cfg(all(windows, test))]
fn injected_cuda_failure() -> bool {
    super::FORCE_CUDA_FAILURE.with(std::cell::Cell::get)
}

#[cfg(not(all(windows, test)))]
fn injected_cuda_failure() -> bool {
    false
}

fn cuda_strictly_required() -> bool {
    std::env::var_os("PORTRAIT_CUDA_REQUIRED").is_some()
}

fn native_plump_request(
    cuda_required: bool,
    cpu_policy: bool,
    requested: impl FnOnce() -> Result<BackendRequest, String>,
) -> Result<BackendRequest, Refusal> {
    if cuda_required {
        Ok(BackendRequest::Only(BackendKind::Cuda))
    } else if cpu_policy {
        Ok(BackendRequest::Only(BackendKind::Cpu))
    } else {
        requested().map_err(|error| {
            log::warn!("FacePlump backend request rejected: {error}");
            Refusal::ValueOutOfRange("FacePlump AURORA_GPU_BACKEND")
        })
    }
}

fn stable_lane<T>(previous: &PlumpRasterOutcome<T>, expected: PlumpLane) -> bool {
    previous.receipt.lane == expected && previous.receipt.fallback.is_none()
}

fn native_plump_receipt(provider: Provider, degraded: bool) -> Result<PlumpRasterReceipt, Refusal> {
    let Provider::Native(kind) = provider else {
        return Err(Refusal::MissingInput(PLUMP_DISPATCH_ERROR));
    };
    let backend = match kind {
        BackendKind::Cuda => PlumpRasterBackend::Cuda,
        BackendKind::Cpu => PlumpRasterBackend::Cpu,
        BackendKind::Metal => PlumpRasterBackend::Metal,
        BackendKind::Dx12 => PlumpRasterBackend::Dx12,
        BackendKind::OpenCl => return Err(Refusal::MissingInput(PLUMP_DISPATCH_ERROR)),
    };
    Ok(PlumpRasterReceipt {
        backend,
        lane: PlumpLane::Native(kind),
        fallback: degraded.then_some(Refusal::MissingInput(PLUMP_NATIVE_FALLBACK)),
    })
}

fn infer_with_cached_lane<T, C, F>(
    cached: Option<&PlumpRasterOutcome<T>>,
    expected: PlumpLane,
    cuda_required: bool,
    cuda: C,
    cpu: F,
) -> Result<PlumpRasterOutcome<T>, Refusal>
where
    T: Clone,
    C: FnOnce() -> Result<T, Refusal>,
    F: FnOnce() -> Result<T, Refusal>,
{
    if let Some(previous) = cached.filter(|previous| stable_lane(previous, expected)) {
        return Ok(previous.clone());
    }
    let cached_cpu = cached.filter(|previous| previous.receipt.lane == PlumpLane::OrtCpu);
    match expected {
        PlumpLane::Native(_) => unreachable!("native inference returns a call-local receipt"),
        PlumpLane::OrtCpu => {
            let value = cpu()?;
            Ok(PlumpRasterOutcome {
                value,
                receipt: PlumpRasterReceipt {
                    backend: PlumpRasterBackend::Cpu,
                    lane: PlumpLane::OrtCpu,
                    fallback: None,
                },
            })
        }
        PlumpLane::OrtCuda => match cuda() {
            Ok(value) => Ok(PlumpRasterOutcome {
                value,
                receipt: PlumpRasterReceipt {
                    backend: PlumpRasterBackend::Cuda,
                    lane: PlumpLane::OrtCuda,
                    fallback: None,
                },
            }),
            Err(error) => {
                if cuda_required {
                    return Err(error);
                }
                let value = match cached_cpu {
                    Some(previous) => previous.value.clone(),
                    None => cpu()?,
                };
                Ok(PlumpRasterOutcome {
                    value,
                    receipt: PlumpRasterReceipt {
                        backend: PlumpRasterBackend::Cpu,
                        lane: PlumpLane::OrtCpu,
                        fallback: Some(error),
                    },
                })
            }
        },
    }
}

const PLUMP_RUNTIME_ERROR: &str = "FacePlump ONNX Runtime";
const PLUMP_CUDA_SESSION_ERROR: &str = "FacePlump ONNX CUDA session";
const PLUMP_CPU_SESSION_ERROR: &str = "FacePlump ONNX CPU session";
const PLUMP_CUDA_INJECTED_ERROR: &str = "FacePlump ONNX CUDA injected failure";
const PLUMP_DISPATCH_ERROR: &str = "FacePlump ONNX dispatch";
const PLUMP_NATIVE_FALLBACK: &str = "FacePlump native inference used a lower-priority backend";

pub(super) fn retryable_inference_refusal(refusal: &Refusal) -> bool {
    matches!(
        refusal,
        Refusal::MissingInput(
            PLUMP_RUNTIME_ERROR
                | PLUMP_CUDA_SESSION_ERROR
                | PLUMP_CPU_SESSION_ERROR
                | PLUMP_CUDA_INJECTED_ERROR
                | PLUMP_DISPATCH_ERROR
        )
    )
}

fn infer_onnx(
    asset: &PlumpOnnxAsset,
    nchw: &[f32],
    input_shape: [u32; 4],
    input_digest: [u8; 32],
    output_tensor: &'static str,
) -> Result<PlumpRasterOutcome<SessionOutput>, Refusal> {
    let runtime = Runtime::get().ok_or(Refusal::MissingInput(PLUMP_RUNTIME_ERROR))?;
    let native_only = runtime.is_native_only();
    let cuda_required = cuda_strictly_required();
    let cpu_policy = explicit_cpu_policy();
    let native_request = native_only
        .then(|| native_plump_request(cuda_required, cpu_policy, BackendRequest::from_env))
        .transpose()?;
    let expected = if let Some(request) = native_request {
        PlumpLane::Native(match request {
            BackendRequest::Auto => Host::current().auto_order()[0],
            BackendRequest::Only(kind) => kind,
        })
    } else if cuda_required || (!cpu_policy && runtime.available_providers().contains(&Provider::Cuda)) {
        PlumpLane::OrtCuda
    } else {
        PlumpLane::OrtCpu
    };
    let injected = expected == PlumpLane::OrtCuda
        && !cpu_policy
        && injected_cuda_failure();
    let cached = if injected {
        None
    } else {
        let cache = LAST_INFER.get_or_init(|| std::sync::Mutex::new(None));
        let guard = match cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .as_ref()
            .filter(|entry| cache_entry_matches(entry, asset, input_digest))
            .map(|entry| entry.outcome.clone())
    };
    let infer = |session: &Session| {
        infer_session(
            runtime,
            session,
            nchw,
            input_shape,
            input_digest,
            output_tensor,
            asset.model_id,
            asset.net_sha256,
        )
    };
    let outcome = if let Some(request) = native_request {
        if let Some(previous) = cached.as_ref().filter(|previous| stable_lane(previous, expected)) {
            return Ok(previous.clone());
        }
        let session = runtime
            .open_session_for_backend(&asset.path, request)
            .map_err(|_| Refusal::MissingInput(PLUMP_CUDA_SESSION_ERROR))?;
        let (value, provider, degraded) = infer(&session)?;
        let receipt = native_plump_receipt(provider, degraded)?;
        PlumpRasterOutcome { value, receipt }
    } else {
        let cuda = || {
            if injected {
                return Err(Refusal::MissingInput(PLUMP_CUDA_INJECTED_ERROR));
            }
            let session = runtime
                .open_session_on(&asset.path, &[Provider::Cuda])
                .map_err(|_| Refusal::MissingInput(PLUMP_CUDA_SESSION_ERROR))?;
            infer(&session).map(|(value, _, _)| value)
        };
        let cpu = || {
            let session = runtime
                .open_cpu_session(&asset.path)
                .map_err(|_| Refusal::MissingInput(PLUMP_CPU_SESSION_ERROR))?;
            infer(&session).map(|(value, _, _)| value)
        };
        infer_with_cached_lane(cached.as_ref(), expected, cuda_required, cuda, cpu)?
    };
    {
        let cache = LAST_INFER.get_or_init(|| std::sync::Mutex::new(None));
        let mut guard = match cache.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(LastInfer {
            model_id: asset.model_id,
            net_sha256: asset.net_sha256,
            digest: input_digest,
            outcome: outcome.clone(),
        });
    }
    Ok(outcome)
}

#[allow(clippy::too_many_arguments)]
fn infer_session(
    runtime: &Runtime,
    session: &Session,
    nchw: &[f32],
    input_shape: [u32; 4],
    input_digest: [u8; 32],
    output_tensor: &'static str,
    model_id: u32,
    net_sha256: [u8; 32],
) -> Result<(SessionOutput, Provider, bool), Refusal> {
    let dims = input_shape.map(i64::from);
    if session.input.dims != dims {
        return Err(Refusal::ShapeMismatch("FacePlump ONNX input"));
    }
    if session.outputs.len() != 1 {
        return Err(Refusal::ShapeMismatch("FacePlump ONNX output"));
    }
    let mut input = nchw.to_vec();
    let (outputs, provider, degraded) = runtime
        .run_typed_with_receipt(session, &mut input, &dims)
        .map_err(|err| {
            log::warn!("FacePlump model {model_id} {:?} dispatch failed: {err:#}", session.provider());
            Refusal::MissingInput(PLUMP_DISPATCH_ERROR)
        })?;
    if outputs.len() != 1 {
        return Err(Refusal::ShapeMismatch("FacePlump ONNX output"));
    }
    let raw_shape = &session.outputs[0].dims;
    if raw_shape.len() != 4 || raw_shape.iter().any(|value| *value <= 0) {
        return Err(Refusal::ShapeMismatch("FacePlump ONNX output shape"));
    }
    let shape = [
        raw_shape[0] as u32,
        raw_shape[1] as u32,
        raw_shape[2] as u32,
        raw_shape[3] as u32,
    ];
    let output = Tensor {
        shape,
        data: outputs.into_iter().next().unwrap().values,
    };
    output.validate().map_err(pipeline_refusal)?;
    Ok((
        SessionOutput {
            stamp: SessionStamp {
                model_id,
                net_sha256,
                input_digest,
                input_shape,
                output_tensor,
            },
            tensor: output,
        },
        provider,
        degraded,
    ))
}

pub(super) fn pack_nchw(
    source: &Image,
    roi: Roi,
    channels: usize,
    height: u32,
    width: u32,
    plane4: Option<&[f32]>,
) -> Result<Vec<f32>, Refusal> {
    if roi.width == 0
        || roi.height == 0
        || roi.x > source.width
        || roi.y > source.height
        || roi.width > source.width - roi.x
        || roi.height > source.height - roi.y
    {
        return Err(Refusal::ValueOutOfRange("FacePlump ROI"));
    }
    let plane = height as usize * width as usize;
    let mut nchw = vec![0.0f32; channels * plane];
    for y in 0..height as usize {
        let sy = sample_coord(y, height, roi.height);
        for x in 0..width as usize {
            let sx = sample_coord(x, width, roi.width);
            let rgba = bilinear_rgba8(source, roi.x as f32 + sx, roi.y as f32 + sy);
            let at = y * width as usize + x;
            for channel in 0..3 {
                nchw[channel * plane + at] = rgba[channel] / 255.0;
            }
        }
    }
    if channels == 4 {
        let plane4 = plane4.ok_or(Refusal::MissingInput("FacePlump 4th plane"))?;
        if plane4.len() != roi.width as usize * roi.height as usize {
            return Err(Refusal::ShapeMismatch("FacePlump 4th plane"));
        }
        for y in 0..height as usize {
            let sy = sample_coord(y, height, roi.height);
            for x in 0..width as usize {
                let sx = sample_coord(x, width, roi.width);
                nchw[3 * plane + y * width as usize + x] =
                    bilinear_plane(plane4, roi.width as usize, roi.height as usize, sx, sy);
            }
        }
    } else if plane4.is_some() {
        return Err(Refusal::ShapeMismatch("unexpected 4th plane"));
    }
    Ok(nchw)
}

fn sample_coord(dst: usize, dst_size: u32, src_size: u32) -> f32 {
    if dst_size <= 1 || src_size <= 1 {
        0.0
    } else {
        dst as f32 * (src_size - 1) as f32 / (dst_size - 1) as f32
    }
}

fn bilinear_rgba8(image: &Image, x: f32, y: f32) -> [f32; 4] {
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = (x0 + 1).min(image.width - 1);
    let y1 = (y0 + 1).min(image.height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sample = |px: u32, py: u32, channel: usize| {
        image.pixels[((py as usize * image.width as usize + px as usize) * 4) + channel] as f32
    };
    let mut out = [0.0f32; 4];
    for channel in 0..4 {
        let top = sample(x0, y0, channel) * (1.0 - fx) + sample(x1, y0, channel) * fx;
        let bottom = sample(x0, y1, channel) * (1.0 - fx) + sample(x1, y1, channel) * fx;
        out[channel] = top * (1.0 - fy) + bottom * fy;
    }
    out
}

fn bilinear_plane(plane: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let sample = |px: usize, py: usize| plane[py * width + px];
    let top = sample(x0, y0) * (1.0 - fx) + sample(x1, y0) * fx;
    let bottom = sample(x0, y1) * (1.0 - fx) + sample(x1, y1) * fx;
    top * (1.0 - fy) + bottom * fy
}

fn plump_effective_strength(slots: &[f32; 17], full_face_level: Option<u8>) -> f32 {
    let level_strength = full_face_level
        .map(|lvl| (f32::from(lvl) / 4.0).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let mut slot_strength = 0.0f32;
    for idx in [0usize, 3, 6, 7, 12, 13, 16] {
        let v = slots[idx].abs();
        let norm = if v > 1.0 { v / 100.0 } else { v };
        slot_strength = slot_strength.max(norm.clamp(0.0, 1.0));
    }
    level_strength.max(slot_strength)
}

pub(super) fn compose_layer(
    source: &Image,
    layer: &PlumpLayer,
    encoding: ColorEncoding,
    strength: f32,
    has_forehead: bool,
) -> Result<Image, Refusal> {
    use aurora_portrait::kernels::plump_exact_composite::{
        PLUMP_BRIGHTEN_LUT_FOREHEAD, PLUMP_BRIGHTEN_LUT_SOFT, PLUMP_STACK_BLUR_RADIUS,
        apply_plump_brighten_lut_rgba8, apply_plump_residual_rgba8, stack_blur_u8,
    };

    if layer.color.width != layer.roi.width
        || layer.color.height != layer.roi.height
        || layer.alpha_binary.width != layer.roi.width
        || layer.alpha_binary.height != layer.roi.height
    {
        return Err(Refusal::ShapeMismatch("FacePlump raster layer"));
    }
    let mut frame = source.clone();
    let source_stride = source.width as usize * 4;
    let layer_stride = layer.roi.width as usize * 4;
    let roi_w = layer.roi.width as usize;
    let roi_h = layer.roi.height as usize;

    if encoding == ColorEncoding::VendorResidualSignedUnit {
        if strength <= 0.0 || roi_w == 0 || roi_h == 0 {
            return Ok(frame);
        }
        let pixel_count = roi_w * roi_h;
        let mut roi_rgba = vec![0u8; pixel_count * 4];
        let mut pred_rgb = vec![0.0f32; pixel_count * 3];
        let mut weight_u8 = vec![0u8; pixel_count];
        let mut split_u8 = vec![0u8; pixel_count];
        for y in 0..roi_h {
            let src_row = (layer.roi.y as usize + y) * source_stride + layer.roi.x as usize * 4;
            let dst_row = y * roi_w * 4;
            roi_rgba[dst_row..dst_row + roi_w * 4]
                .copy_from_slice(&source.pixels[src_row..src_row + roi_w * 4]);
            for x in 0..roi_w {
                let at = y * roi_w + x;
                let layer_px = at * 4;
                pred_rgb[at * 3] = f32::from(layer.color.bytes[layer_px]);
                pred_rgb[at * 3 + 1] = f32::from(layer.color.bytes[layer_px + 1]);
                pred_rgb[at * 3 + 2] = f32::from(layer.color.bytes[layer_px + 2]);
                let raw = f32::from_le_bytes(
                    layer.alpha_raw.bytes[at * 4..at * 4 + 4]
                        .try_into()
                        .unwrap_or([0; 4]),
                );
                // `split_u8` gates valid ROI pixels (0 or 255) so `weight_u8` is not
                // double-multiplied against the same sparse mask before StackBlur.
                split_u8[at] = layer.alpha_binary.bytes[at];
                weight_u8[at] = (raw * strength).clamp(0.0, 255.0).round() as u8;
            }
        }
        // PROVEN 0x06c1f769 -> 0x06c26830: StackBlur(radius=10) feathering when ROI
        // exceeds the kernel window; keep raw weight on tiny sparse masks to avoid
        // collapsing sub-window support below 1/255.
        let non_zero = weight_u8.iter().filter(|&&v| v > 0).count();
        let effective_weight = if non_zero > (PLUMP_STACK_BLUR_RADIUS * 2 + 1) * 4 {
            stack_blur_u8(&weight_u8, roi_w, roi_h, PLUMP_STACK_BLUR_RADIUS)
        } else {
            weight_u8
        };
        apply_plump_residual_rgba8(&mut roi_rgba, &pred_rgb, &effective_weight, &split_u8, roi_w, roi_h);
        // PROVEN 0x06c29f90: dual 3x256 brighten LUT (forehead strong vs soft regions).
        let lut = if has_forehead {
            &PLUMP_BRIGHTEN_LUT_FOREHEAD
        } else {
            &PLUMP_BRIGHTEN_LUT_SOFT
        };
        apply_plump_brighten_lut_rgba8(&mut roi_rgba, lut, &effective_weight, &split_u8, roi_w, roi_h);
        for y in 0..roi_h {
            let dst_row = (layer.roi.y as usize + y) * source_stride + layer.roi.x as usize * 4;
            let src_row = y * roi_w * 4;
            frame.pixels[dst_row..dst_row + roi_w * 4]
                .copy_from_slice(&roi_rgba[src_row..src_row + roi_w * 4]);
        }
    } else {
        for y in 0..roi_h {
            for x in 0..roi_w {
                let at = y * roi_w + x;
                let dst = (layer.roi.y as usize + y) * source_stride
                    + (layer.roi.x as usize + x) * 4;
                let src = y * layer_stride + x * 4;
                let mask = layer.alpha_binary.bytes[at] as f32 / 255.0;
                for channel in 0..3 {
                    frame.pixels[dst + channel] = (f32::from(source.pixels[dst + channel])
                        * (1.0 - mask)
                        + f32::from(layer.color.bytes[src + channel]) * mask)
                        .round()
                        .clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    frame
        .validate()
        .map_err(|_| Refusal::ShapeMismatch("FacePlump raster frame"))?;
    Ok(frame)
}

/// Recompose an already-inferred Plump layer against the current frame.
///
/// Reuse is only provable for the product HighRes3 route. Repack the current
/// ROI with the exact product sampler and require its digest to equal the
/// model input that produced `layer`. A changed sample, an invalid ROI, or any
/// other route (LowRes3 also has three channels) is a typed refusal; no
/// current-minus-stage delta or foreign precomposed frame is used.
pub(super) fn recompose_plump_frame(
    current: &Image,
    input: &PlumpProducerInputs,
    layer: &PlumpLayer,
) -> Result<Image, Refusal> {
    let model_input = input
        .model_input
        .as_ref()
        .ok_or(Refusal::MissingInput("plump_model_input"))?;
    if input.session.route != Route::HighRes3
        || input.session.model_id != spec(Route::HighRes3).model_id
        || model_input.shape[0] != 1
        || model_input.shape[1] != 3
    {
        return Err(Refusal::ValueOutOfRange(
            "FacePlump HighRes3 changed-frame recompose",
        ));
    }
    let height = model_input.shape[2];
    let width = model_input.shape[3];
    let repacked = pack_nchw(current, input.roi, 3, height, width, None)?;
    let mut raw = Vec::with_capacity(repacked.len() * 4);
    for value in &repacked {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    if sha256(&raw) != model_input.digest {
        return Err(Refusal::ValueOutOfRange(
            "FacePlump ROI resample changed",
        ));
    }
    let strength = plump_effective_strength(
        &input.slots,
        input.full_face_descriptor.map(|level| level as u8),
    );
    compose_layer(
        current,
        layer,
        input.color_encoding,
        strength,
        input.requested_pfs.contains(&30_191),
    )
}

fn pipeline_refusal(error: PipelineError) -> Refusal {
    match error {
        PipelineError::ShapeMismatch(name) => Refusal::ShapeMismatch(name),
        PipelineError::ValueOutOfRange(name) => Refusal::ValueOutOfRange(name),
        PipelineError::MissingInput(name) => Refusal::MissingInput(name),
        PipelineError::SessionMismatch(name) => Refusal::ValueOutOfRange(name),
        PipelineError::UnsupportedPf(pf) => Refusal::NotImplemented(pf),
        PipelineError::NormalCompositorRejected => {
            Refusal::ValueOutOfRange("facial_plumping_normal_compositor")
        }
    }
}

pub fn asset_sha256(asset: &PlumpOnnxAsset) -> String {
    hex(&asset.file_sha256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_failure_uses_cpu_without_fabricating_cuda_dispatch() {
        let outcome =
            plump_raster_with_cpu_fallback(|| Err::<u8, &'static str>("cuda"), || Ok(7u8))
                .unwrap();
        assert_eq!(outcome.value, 7);
        assert_eq!(outcome.receipt.backend, PlumpRasterBackend::Cpu);
    }

    #[test]
    fn failed_cuda_and_cpu_has_no_executed_dispatch() {
        assert_eq!(
            plump_raster_with_cpu_fallback(
                || Err::<u8, &'static str>("cuda"),
                || Err::<u8, &'static str>("cpu"),
            ),
            Err("cpu")
        );
    }

    #[test]
    fn sha256_parser_rejects_short_and_accepts_64_hex() {
        assert!(parse_sha256("abc").is_none());
        assert_eq!(parse_sha256(&"00".repeat(32)), Some([0; 32]));
    }

    #[test]
    fn highres4_total_skin_mask_is_same_roi_and_unit_sampled() {
        let current = Image {
            width: 4,
            height: 3,
            pixels: vec![127; 4 * 3 * 4],
        };
        let roi = Roi {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        };
        assert!(PlumpTotalSkinMask::from_same_roi(&current, roi, &[0.0, 0.5, 0.75, 1.0]).is_ok());
        assert_eq!(
            PlumpTotalSkinMask::from_same_roi(&current, roi, &[0.0, 0.5, 1.5, 1.0]),
            Err(Refusal::ValueOutOfRange(PLUMP_HIGHRES4_TOTAL_SKIN_MASK))
        );
        assert_eq!(
            PlumpTotalSkinMask::from_same_roi(&current, roi, &[0.0, 0.5, 0.75]),
            Err(Refusal::ShapeMismatch(PLUMP_HIGHRES4_TOTAL_SKIN_MASK))
        );
    }

    #[test]
    fn highres4_final_composite_uses_output_plane_four_as_split_mask() {
        assert_eq!(PLUMP_HIGHRES4_OUTPUT_CHANNEL_MAP.color, [0, 1, 2]);
        assert_eq!(PLUMP_HIGHRES4_OUTPUT_CHANNEL_MAP.split_mask, 3);
    }

    struct DiscoveryRoot(PathBuf);

    impl DiscoveryRoot {
        fn new(name: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let dir = std::env::temp_dir().join(format!(
                "aurora-plump-discovery-{name}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for DiscoveryRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn product_discovery_requires_only_the_highres3_route() {
        let root = DiscoveryRoot::new("product");
        let bytes = b"faceplump highres3 payload";
        let model = root
            .0
            .join(format!("{}.onnx", spec(PLUMP_PRODUCT_ROUTE).model_id));
        let sidecar = PathBuf::from(format!("{}.sha256", model.display()));
        std::fs::write(&model, bytes).unwrap();
        std::fs::write(&sidecar, hex(&sha256(bytes))).unwrap();
        let roots = [root.0.clone()];

        let asset = find_route_asset(PLUMP_PRODUCT_ROUTE, &roots).unwrap();
        assert_eq!(asset.route, PLUMP_PRODUCT_ROUTE);
        assert_eq!(asset.model_id, 3_861_222_348);
        assert_eq!(asset.file_sha256, sha256(bytes));

        assert_eq!(
            find_route_asset(Route::HighRes4, &roots),
            Err(Refusal::MissingInput(
                "FacePlump HighRes4 (597383622) ONNX model"
            ))
        );
        assert!(find_route_asset(Route::HighRes3, &roots).is_ok());
        assert_eq!(
            find_route_asset(Route::LowRes3, &roots),
            Err(Refusal::MissingInput(
                "FacePlump LowRes3 (1139333499) ONNX model"
            ))
        );

        std::fs::remove_file(&sidecar).unwrap();
        assert_eq!(
            find_route_asset(PLUMP_PRODUCT_ROUTE, &roots),
            Err(Refusal::MissingInput(
                "FacePlump HighRes3 (3861222348) ONNX SHA256 sidecar"
            ))
        );

        for route in [Route::HighRes4, Route::HighRes3, Route::LowRes3] {
            let id = spec(route).model_id.to_string();
            assert!(model_file_label(route).contains(&id));
            assert!(model_sidecar_label(route).contains(&id));
        }
    }

    fn outcome(value: i32, lane: PlumpLane, fallback: Option<Refusal>) -> PlumpRasterOutcome<i32> {
        PlumpRasterOutcome {
            value,
            receipt: PlumpRasterReceipt {
                backend: if lane == PlumpLane::OrtCpu {
                    PlumpRasterBackend::Cpu
                } else {
                    PlumpRasterBackend::Cuda
                },
                lane,
                fallback,
            },
        }
    }

    #[test]
    fn cached_lanes_are_retried_and_never_cross_a_policy_switch() {
        let first = infer_with_cached_lane(
            None,
            PlumpLane::OrtCuda,
            false,
            || Err(Refusal::MissingInput("FacePlump ONNX dispatch")),
            || Ok(10),
        )
        .unwrap();
        assert_eq!(first.receipt.lane, PlumpLane::OrtCpu);
        assert!(first.receipt.fallback.is_some(), "the CPU result records its cause");

        let cached = outcome(10, PlumpLane::OrtCpu, first.receipt.fallback.clone());
        let still_down = infer_with_cached_lane(
            Some(&cached),
            PlumpLane::OrtCuda,
            false,
            || Err(Refusal::MissingInput("still down")),
            || panic!("a failed retry must reuse the cached CPU value"),
        )
        .unwrap();
        assert_eq!((still_down.value, still_down.receipt.lane), (10, PlumpLane::OrtCpu));

        let recovered = infer_with_cached_lane(
            Some(&still_down),
            PlumpLane::OrtCuda,
            false,
            || Ok(99),
            || panic!("a recovered CUDA lane must not run the CPU fallback"),
        )
        .unwrap();
        assert_eq!((recovered.value, recovered.receipt.lane), (99, PlumpLane::OrtCuda));
        assert!(recovered.receipt.fallback.is_none());

        let served = infer_with_cached_lane(
            Some(&recovered),
            PlumpLane::OrtCuda,
            false,
            || panic!("the recovered CUDA result is served from cache"),
            || panic!("no CPU work on a CUDA cache hit"),
        )
        .unwrap();
        assert_eq!(served.value, 99);

        let forced_cpu = infer_with_cached_lane(
            None,
            PlumpLane::OrtCpu,
            false,
            || panic!("a forced-CPU policy does not try CUDA"),
            || Ok::<i32, Refusal>(7),
        )
        .unwrap();
        assert!(forced_cpu.receipt.fallback.is_none(), "policy CPU is not a fallback");
        let policy_hit = infer_with_cached_lane(
            Some(&forced_cpu),
            PlumpLane::OrtCpu,
            false,
            || panic!("a policy CPU hit does not try CUDA"),
            || panic!("a policy CPU hit does not recompute"),
        )
        .unwrap();
        assert_eq!(policy_hit.value, 7);

        let reopened_cuda = infer_with_cached_lane(
            Some(&forced_cpu),
            PlumpLane::OrtCuda,
            false,
            || Ok(11),
            || panic!("a CPU entry must not short-circuit an available CUDA lane"),
        )
        .unwrap();
        assert_eq!(reopened_cuda.receipt.lane, PlumpLane::OrtCuda);

        let back_to_cpu = infer_with_cached_lane(
            Some(&reopened_cuda),
            PlumpLane::OrtCpu,
            false,
            || panic!("a CUDA entry must not serve a CPU policy"),
            || Ok(12),
        )
        .unwrap();
        assert_eq!((back_to_cpu.value, back_to_cpu.receipt.lane), (12, PlumpLane::OrtCpu));

        assert_eq!(
            infer_with_cached_lane(
                None,
                PlumpLane::OrtCuda,
                true,
                || Err::<i32, Refusal>(Refusal::MissingInput("FacePlump ONNX CUDA session")),
                || panic!("an explicit CUDA requirement must not fall back to CPU"),
            ),
            Err(Refusal::MissingInput("FacePlump ONNX CUDA session"))
        );
    }

    #[test]
    fn native_fallback_never_satisfies_a_preferred_or_explicit_lane() {
        let value = 5;
        for kind in [BackendKind::Cpu, BackendKind::Dx12] {
            let provider = Provider::Native(kind);
            let degraded = PlumpRasterOutcome {
                value,
                receipt: native_plump_receipt(provider, true).unwrap(),
            };
            assert_eq!(degraded.receipt.lane, PlumpLane::Native(kind));
            assert!(!stable_lane(&degraded, PlumpLane::Native(BackendKind::Cuda)));
            assert!(!stable_lane(&degraded, PlumpLane::Native(kind)));
            let explicit = PlumpRasterOutcome {
                value,
                receipt: native_plump_receipt(provider, false).unwrap(),
            };
            assert!(stable_lane(&explicit, PlumpLane::Native(kind)));
            assert!(!stable_lane(&explicit, PlumpLane::OrtCpu));
        }
        let recovered = PlumpRasterOutcome {
            value,
            receipt: native_plump_receipt(Provider::Native(BackendKind::Cuda), false).unwrap(),
        };
        assert!(stable_lane(&recovered, PlumpLane::Native(BackendKind::Cuda)));
        assert!(!stable_lane(&recovered, PlumpLane::Native(BackendKind::Cpu)));
        assert_eq!(native_plump_request(true, true, || unreachable!()), Ok(BackendRequest::Only(BackendKind::Cuda)));
        assert_eq!(native_plump_request(false, true, || unreachable!()), Ok(BackendRequest::Only(BackendKind::Cpu)));
        assert_eq!(
            native_plump_request(false, false, || Err("invalid backend".into())),
            Err(Refusal::ValueOutOfRange("FacePlump AURORA_GPU_BACKEND"))
        );
    }

    fn asset(model_id: u32, net_sha256: [u8; 32]) -> PlumpOnnxAsset {
        PlumpOnnxAsset {
            route: PLUMP_PRODUCT_ROUTE,
            model_id,
            path: PathBuf::new(),
            file_bytes: 0,
            file_sha256: [0; 32],
            net_sha256,
        }
    }

    #[test]
    fn cache_identity_covers_the_model_sha() {
        let entry = LastInfer {
            model_id: 7,
            net_sha256: [1; 32],
            digest: [9; 32],
            outcome: outcome(1, PlumpLane::OrtCuda, None),
        };
        assert!(cache_entry_matches(&entry, &asset(7, [1; 32]), [9; 32]));
        assert!(
            !cache_entry_matches(&entry, &asset(7, [2; 32]), [9; 32]),
            "the same model id with a different model sha must miss"
        );
        assert!(!cache_entry_matches(&entry, &asset(8, [1; 32]), [9; 32]));
        assert!(!cache_entry_matches(&entry, &asset(7, [1; 32]), [8; 32]));
    }
}

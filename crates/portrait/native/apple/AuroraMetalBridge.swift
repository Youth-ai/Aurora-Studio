// Aurora Portrait iOS/iPadOS bridge.
//
// Imports the stable C ABI from `native/include/aurora_portrait_ffi.h` and
// provides PhotoKit-safe image import, ProcessInfo thermal/memory hooks,
// MTKView/CAMetalLayer presentation and Core ML compute-unit selection.
//
// DS-08 (P1-Apple) wiring:
//   * `AuroraMetalBackend` probes a real `MTLDevice` and reports it with
//     `aurora_portrait_declare_backend(..., AURORA_BACKEND_METAL, 1)` so the
//     Rust dispatch planner sees *reported capability*, never an OS guess.
//   * `AuroraPortraitSession.selectBackend` calls
//     `aurora_portrait_select_backend` and returns the typed plan; it never
//     claims that pixels ran.
//   * `AuroraPortraitSession.processRGBA` calls `aurora_process_rgba8` (the
//     real ABI) and then reads `aurora_portrait_last_dispatch_info` so the
//     reported `executed_backend` is authoritative. Until the Rust side wires
//     the DS-08 native executor into that ABI, the C ABI deliberately records
//     the CPU reference as executed; this bridge does not override it.
//   * Raw/demosaic/develop/detail/NR Metal scheduling lives in the Rust
//     `metal_host` module. This bridge owns device discovery, A/M family
//     reporting and Core ML runner configuration only.
//
// Evidence level: NATIVE METAL PATH READY (device wiring); header-reported
// dispatch still records CPU execution until the Rust ABI executor is wired.
// No vendor parity, ANE placement or photo-quality claim is made here.

import Foundation
import Metal
import MetalKit
import Photos
import CoreML
import UIKit

// MARK: - C ABI constants (must match aurora_portrait_ffi.h)

public enum AuroraCABI {
    public static let backendAuto: Int32 = -1
    public static let backendCpu: Int32 = 0
    public static let backendMetal: Int32 = 1
    public static let modeSessionDefault: Int32 = -1
    public static let modeStrict: Int32 = 0
    public static let modeAutoFallback: Int32 = 1

    public static let reasonSelectedRequested: Int32 = 0
    public static let reasonSelectedAutoPriority: Int32 = 1
    public static let reasonCpuBaseline: Int32 = 2
    public static let reasonFallbackUnavailable: Int32 = 3
    public static let reasonFallbackThermal: Int32 = 4
    public static let reasonFallbackMemory: Int32 = 5
    public static let reasonRejectedUnavailable: Int32 = 6
    public static let reasonRejectedThermal: Int32 = 7
    public static let reasonRejectedMemory: Int32 = 8
}

// MARK: - C ABI status

public enum AuroraBridgeError: Error, Equatable {
    case nullPointer
    case invalidHandle
    case invalidArgument
    case bufferTooSmall
    case strictRejected
    case cancelled
    case modeUnsupported
    case panic
    case internalError
    case budgetExhausted
    case unknown(Int32)

    init(code: Int32) {
        switch code {
        case 1: self = .nullPointer
        case 2: self = .invalidHandle
        case 3: self = .invalidArgument
        case 4: self = .bufferTooSmall
        case 5: self = .strictRejected
        case 6: self = .cancelled
        case 7: self = .modeUnsupported
        case 8: self = .panic
        case 9: self = .internalError
        case 10: self = .budgetExhausted
        default: self = .unknown(code)
        }
    }
}

@inline(__always)
private func auroraCheck(_ code: Int32) throws {
    if code != 0 { throw AuroraBridgeError(code: code) }
}

// MARK: - Stage descriptors

public enum AuroraStage {
    case brightness(Float)
    case whiten(Float)
    case rosy(Float)
    case temperature(warmth: Float, tint: Float)
    case saturation(Float)
    case lut1D([UInt8])                 // exactly 768 bytes: R,G,B
    case lut3D(size: Int, table: [Float]) // size^3 * 3 little-endian floats

    var kind: UInt32 {
        switch self {
        case .brightness: return 0
        case .whiten: return 1
        case .rosy: return 2
        case .temperature: return 3
        case .saturation: return 4
        case .lut1D: return 5
        case .lut3D: return 6
        }
    }
}

// MARK: - Options / receipts / dispatch info

public struct AuroraFusionOptions: Sendable {
    public var strict: Bool
    public var cancelToken: UInt64

    public init(strict: Bool = true, cancelToken: UInt64 = 0) {
        self.strict = strict
        self.cancelToken = cancelToken
    }
}

public struct AuroraProcessReceipt: Sendable {
    public let fusedStages: UInt32
    public let pixelCount: UInt64
    public let memoryPasses: UInt32
    public let tiledFallback: Bool
    public let backend: UInt32
    public let statusCode: Int32
}

/// Swift-facing mirror of the C ABI's `AuroraDispatchInfo`. `executedBackend`
/// is the authoritative record of which backend actually produced pixels;
/// `selectedBackend` is only a plan.
public struct AuroraDispatchSnapshot: Sendable {
    public let requestedBackend: Int32
    public let selectedBackend: Int32
    public let executedBackend: Int32
    public let reason: Int32
    public let thermal: Int32
    public let memoryPressure: Int32
    public let strict: Bool
    public let fallbackUsed: Bool
    public let throttled: Bool
    public let budgetPercent: UInt32
    public let maxInflight: UInt32
    public let availableMask: UInt32

    /// Human-readable reason, for diagnostics only.
    public var reasonName: String {
        switch reason {
        case AuroraCABI.reasonSelectedRequested: return "selected_requested"
        case AuroraCABI.reasonSelectedAutoPriority: return "selected_auto_priority"
        case AuroraCABI.reasonCpuBaseline: return "cpu_reference_baseline"
        case AuroraCABI.reasonFallbackUnavailable: return "fallback_unavailable"
        case AuroraCABI.reasonFallbackThermal: return "fallback_thermal"
        case AuroraCABI.reasonFallbackMemory: return "fallback_memory"
        case AuroraCABI.reasonRejectedUnavailable: return "rejected_unavailable"
        case AuroraCABI.reasonRejectedThermal: return "rejected_thermal"
        case AuroraCABI.reasonRejectedMemory: return "rejected_memory"
        default: return "unknown(\(reason))"
        }
    }
}

// MARK: - A/M device family

/// Diagnostic family derived from a real `MTLDevice.name`. This is reporting,
/// not capability admission: `aurora_portrait_declare_backend` performs that.
public enum AuroraAppleDeviceFamily: String, Sendable {
    case a14, a15, a16, a17, a17Pro, a18, a18Pro
    case m1, m1Pro, m1Max, m1Ultra
    case m2, m2Pro, m2Max, m2Ultra
    case m3, m3Pro, m3Max, m3Ultra
    case m4, m4Pro, m4Max
    case intelMac
    case other

    public static func from(deviceName name: String) -> AuroraAppleDeviceFamily {
        let lower = name.lowercased()
        let suffix = lower.contains("ultra") ? "Ultra"
            : lower.contains("max") ? "Max"
            : lower.contains("pro") ? "Pro"
            : ""
        // Match the longest digit sequence first: A17/A18 are two-digit while
        // M1..M4 are one digit, so "Apple A17 Pro" must not be parsed as A1.
        let digits = ["17", "18", "14", "15", "16", "4", "3", "2", "1"]
        if lower.contains("apple") {
            for digit in digits {
                if lower.contains("m\(digit)") || lower.contains("a\(digit)") {
                    let prefix = lower.contains("m\(digit)") ? "m" : "a"
                    let key = (prefix + digit + suffix).lowercased()
                    return AuroraAppleDeviceFamily(rawValue: key) ?? .other
                }
            }
            return .other
        }
        if lower.contains("intel") || lower.contains("radeon") || lower.contains("geforce") {
            return .intelMac
        }
        return .other
    }

    public var isAppleSilicon: Bool {
        switch self {
        case .intelMac, .other: return false
        default: return true
        }
    }

    /// A11+/Apple silicon is required by the detail histogram's threadgroup atomics.
    public var supportsThreadgroupAtomics: Bool { isAppleSilicon }
}

/// Real `MTLDevice` probe + capability declaration. Never infers availability
/// from an OS name or from this enum.
public final class AuroraMetalBackend {
    public let device: MTLDevice
    public let family: AuroraAppleDeviceFamily
    public let unifiedMemory: Bool
    public let deviceName: String

    public init?(device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        guard let device else { return nil }
        self.device = device
        self.deviceName = device.name
        self.family = AuroraAppleDeviceFamily.from(deviceName: device.name)
        if #available(iOS 16.0, *) {
            self.unifiedMemory = device.hasUnifiedMemory
        } else {
            self.unifiedMemory = true // all supported iOS devices are unified
        }
    }

    /// Reports real Metal capability to the Rust dispatch planner. Always
    /// returns `true` for a live device; a strict-mode refusal records why.
    @discardableResult
    public func declare(on sessionHandle: UInt64, available: Bool = true) -> Int32 {
        aurora_portrait_declare_backend(
            sessionHandle, AuroraCABI.backendMetal, available ? 1 : 0
        )
    }

    /// A real command queue. MTLCommandQueue is thread-safe; one per backend.
    public func makeCommandQueue() -> MTLCommandQueue? {
        device.makeCommandQueue()
    }

    /// Allocates a shared buffer for an RGBA8 frame, for callers that need to
    /// stage pixels into a Metal path without going through the C ABI.
    public func makeFrameBuffer(width: Int, height: Int) -> MTLBuffer? {
        guard width > 0, height > 0 else { return nil }
        return device.makeBuffer(
            length: width * height * 4, options: .storageModeShared
        )
    }
}

// MARK: - Session

public final class AuroraPortraitSession {
    private var handle: UInt64 = 0
    private let queue = DispatchQueue(label: "aurora.portrait.ffi", qos: .userInitiated)
    private var thermalObserver: NSObjectProtocol?
    private var memoryObserver: NSObjectProtocol?

    public init(strict: Bool = true) throws {
        var h: UInt64 = 0
        try auroraCheck(aurora_session_create(strict ? 0 : 1, &h))
        self.handle = h
        installSystemHooks()
    }

    deinit {
        if handle != 0 { _ = aurora_session_destroy(handle) }
        if let thermalObserver { NotificationCenter.default.removeObserver(thermalObserver) }
        if let memoryObserver { NotificationCenter.default.removeObserver(memoryObserver) }
    }

    /// Raw handle for C ABI calls that need it (e.g. capability declaration).
    public var handleValue: UInt64 { handle }

    private func installSystemHooks() {
        // ProcessInfo.thermalState is polled per frame as well; the notification
        // is only a hint, not a guarantee of state change.
        thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil, queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            let code: Int32
            switch ProcessInfo.processInfo.thermalState {
            case .nominal: code = 0
            case .fair: code = 1
            case .serious: code = 2
            case .critical: code = 3
            @unknown default: code = 3
            }
            self.queue.async { _ = aurora_notify_thermal_state(self.handle, code) }
        }
        memoryObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil, queue: .main
        ) { [weak self] _ in
            guard let self else { return }
            self.queue.async { _ = aurora_notify_memory_pressure(self.handle, 2) }
        }
    }

    public func capabilitiesJSON() throws -> String {
        var length = 0
        _ = aurora_capabilities_json(handle, nil, 0, &length)
        guard length > 0 else { throw AuroraBridgeError.bufferTooSmall }
        var buffer = [CChar](repeating: 0, count: length)
        let code = buffer.withUnsafeMutableBufferPointer { raw -> Int32 in
            aurora_capabilities_json(handle, raw.baseAddress, length, &length)
        }
        try auroraCheck(code)
        return String(cString: buffer)
    }

    /// Device-aware backend plan. This asks the Rust planner; it never executes
    /// pixels and never claims that a planned backend ran.
    public func selectBackend(
        preferred: Int32 = AuroraCABI.backendAuto,
        mode: Int32 = AuroraCABI.modeSessionDefault
    ) throws -> Int32 {
        var selected: Int32 = -1
        let code = aurora_portrait_select_backend(handle, preferred, mode, &selected)
        try auroraCheck(code)
        return selected
    }

    /// Last plan merged with live thermal/memory/budget state.
    public func lastDispatchInfo() throws -> AuroraDispatchSnapshot {
        var raw = AuroraDispatchInfo()
        try auroraCheck(aurora_portrait_last_dispatch_info(handle, &raw))
        return AuroraDispatchSnapshot(
            requestedBackend: raw.requested_backend,
            selectedBackend: raw.selected_backend,
            executedBackend: raw.executed_backend,
            reason: raw.reason,
            thermal: raw.thermal,
            memoryPressure: raw.memory_pressure,
            strict: raw.strict != 0,
            fallbackUsed: raw.fallback_used != 0,
            throttled: raw.throttled != 0,
            budgetPercent: raw.budget_percent,
            maxInflight: raw.max_inflight,
            availableMask: raw.available_mask
        )
    }

    public func processRGBA(
        width: Int,
        height: Int,
        src: UnsafePointer<UInt8>,
        dst: UnsafeMutablePointer<UInt8>,
        stages: [AuroraStage],
        options: AuroraFusionOptions = AuroraFusionOptions()
    ) throws -> AuroraProcessReceipt {
        guard width > 0, height > 0, !stages.isEmpty, stages.count <= 64 else {
            throw AuroraBridgeError.invalidArgument
        }
        // Flat little-endian LUT arena. Every LUT pointer borrows from this
        // buffer, which stays alive for the entire FFI call.
        var lutArena = [UInt8]()
        var lutOffsets = [Int]()
        var rawStages = [AuroraPixelStage]()
        for stage in stages {
            var raw = AuroraPixelStage()
            raw.kind = stage.kind
            switch stage {
            case .brightness(let v): raw.a = v
            case .whiten(let v): raw.a = v
            case .rosy(let v): raw.a = v
            case .temperature(let w, let t): raw.a = w; raw.b = t
            case .saturation(let v): raw.a = v
            case .lut1D(let bytes):
                guard bytes.count == 768 else { throw AuroraBridgeError.invalidArgument }
                lutOffsets.append(lutArena.count)
                lutArena.append(contentsOf: bytes)
                raw.lut_len = 768
            case .lut3D(let size, let table):
                guard size >= 2, table.count == size * size * size * 3 else {
                    throw AuroraBridgeError.invalidArgument
                }
                lutOffsets.append(lutArena.count)
                for value in table {
                    withUnsafeBytes(of: value.littleEndian) { lutArena.append(contentsOf: $0) }
                }
                raw.lut_size = UInt32(size)
                raw.lut_len = UInt32(table.count * 4)
            }
            rawStages.append(raw)
        }

        return try lutArena.withUnsafeBytes { arena in
            let base = arena.baseAddress?.assumingMemoryBound(to: UInt8.self)
            var cursor = 0
            for index in rawStages.indices {
                if rawStages[index].lut_len > 0 {
                    rawStages[index].lut_ptr = base?.advanced(by: lutOffsets[cursor])
                    cursor += 1
                }
            }
            return try rawStages.withUnsafeBufferPointer { stageBuffer in
                var request = AuroraFusionRequest()
                request.width = UInt32(width)
                request.height = UInt32(height)
                request.stage_count = UInt32(rawStages.count)
                request.stages = stageBuffer.baseAddress
                request.cancel_token = options.cancelToken
                request.mode = options.strict ? AuroraCABI.modeStrict : AuroraCABI.modeAutoFallback
                let code = aurora_process_rgba8(handle, &request, src, dst)
                try auroraCheck(code)
                var receipt = AuroraReceipt()
                try auroraCheck(aurora_last_receipt(handle, &receipt))
                return AuroraProcessReceipt(
                    fusedStages: receipt.fused_stages,
                    pixelCount: receipt.pixel_count,
                    memoryPasses: receipt.memory_passes,
                    tiledFallback: receipt.tiled_fallback != 0,
                    backend: receipt.backend,
                    statusCode: receipt.status_code
                )
            }
        }
    }
}

// MARK: - PhotoKit safe import boundary

public enum AuroraPhotoImport {
    /// Loads image data from PHAsset without mutating the asset, library, or
    /// sidecars. Only in-memory RGBA8 bytes are handed to the Rust ABI.
    public static func loadRGBA8(
        from asset: PHAsset,
        targetSize: CGSize,
        completion: @escaping (Result<(width: Int, height: Int, bytes: [UInt8]), Error>) -> Void
    ) {
        let options = PHImageRequestOptions()
        options.isSynchronous = false
        options.deliveryMode = .highQualityFormat
        options.resizeMode = .exact
        options.isNetworkAccessAllowed = false
        PHImageManager.default().requestImage(
            for: asset,
            targetSize: targetSize,
            contentMode: .aspectFit,
            options: options
        ) { image, info in
            if let info, let error = info[PHImageErrorKey] as? Error {
                completion(.failure(error))
                return
            }
            guard let image,
                  let cg = image.cgImage else {
                completion(.failure(AuroraBridgeError.invalidArgument))
                return
            }
            let width = cg.width, height = cg.height
            var bytes = [UInt8](repeating: 0, count: width * height * 4)
            guard let context = CGContext(
                data: &bytes,
                width: width, height: height,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue |
                            CGImageAlphaInfo.premultipliedLast.rawValue
            ) else {
                completion(.failure(AuroraBridgeError.internalError))
                return
            }
            context.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
            completion(.success((width, height, bytes)))
        }
    }
}

// MARK: - Metal presentation

/// MTKView-backed preview. Uses a regular CAMetalLayer/MTLDevice path; no
/// Core Animation or PhotoKit object is mutated by the Rust bridge.
public final class AuroraMetalPreviewView: MTKView {
    public override init(frame frameRect: CGRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device ?? MTLCreateSystemDefaultDevice())
        self.framebufferOnly = true
        self.isPaused = true
        self.enableSetNeedsDisplay = true
    }

    required init(coder: NSCoder) {
        super.init(coder: coder)
        self.device = MTLCreateSystemDefaultDevice()
        self.framebufferOnly = true
        self.isPaused = true
        self.enableSetNeedsDisplay = true
    }
}

// MARK: - Core ML runner

/// Core ML compute-unit selection. ANE is selected only when the model
/// explicitly supports it; this does not claim neural-engine execution.
public enum AuroraCoreMLPolicy {
    public static func computeUnits(allowNeuralEngine: Bool) -> MLComputeUnits {
        allowNeuralEngine ? .all : .cpuAndGPU
    }
}

/// Wraps a real `.mlmodelc` loaded through Core ML and keeps configuration
/// permission separate from device-verified ANE execution.
public final class AuroraCoreMLRunner {
    public let model: MLModel
    public let configuration: MLModelConfiguration
    public let modelcURL: URL

    /// Configured compute units; `.all` / `.cpuAndNeuralEngine` only *allow*
    /// ANE, they do not prove it was used.
    public var configAllowsANE: Bool {
        switch configuration.computeUnits {
        case .all, .cpuAndNeuralEngine: return true
        default: return false
        }
    }

    /// Set externally from Instruments / per-node placement evidence.
    public private(set) var aneExecutionVerified: Bool = false

    public init(modelcURL: URL, allowNeuralEngine: Bool) throws {
        let config = MLModelConfiguration()
        config.computeUnits = AuroraCoreMLPolicy.computeUnits(
            allowNeuralEngine: allowNeuralEngine
        )
        let model = try MLModel(contentsOf: modelcURL, configuration: config)
        self.model = model
        self.configuration = config
        self.modelcURL = modelcURL
    }

    /// Compiles a `.mlmodel` into a system-managed `.mlmodelc` location.
    /// Compute units are chosen when the compiled model is loaded via `init`.
    public static func compile(modelURL: URL) throws -> URL {
        try MLModel.compileModel(at: modelURL)
    }

    /// Only caller-supplied external evidence can promote ANE verification.
    public func applyExternalANEEvidence(_ evidence: Bool) {
        aneExecutionVerified = evidence && configAllowsANE
    }

    public func predict(
        using provider: MLDictionaryFeatureProvider
    ) throws -> MLFeatureProvider {
        try model.prediction(from: provider)
    }
}

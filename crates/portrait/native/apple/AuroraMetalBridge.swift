// Aurora Portrait iOS/iPadOS bridge.
//
// Imports the stable C ABI from `native/include/aurora_portrait_ffi.h` and
// provides PhotoKit-safe image import, ProcessInfo thermal/memory hooks,
// MTKView/CAMetalLayer presentation and Core ML compute-unit selection.
//
// DS-08 (P1-Apple) wiring:
//   * `AuroraMetalBackend` probes a real `MTLDevice`, owns its command-queue
//     lifecycle and reports it with
//     `aurora_portrait_declare_backend(..., AURORA_BACKEND_METAL, 1)` so the
//     Rust dispatch planner sees *reported capability*, never an OS guess.
//   * `AuroraPortraitSession.selectBackend` calls
//     `aurora_portrait_select_backend` and returns the typed plan; it never
//     claims that pixels ran.
//   * `AuroraPortraitSession.processRGBA` calls `aurora_process_rgba8` (the
//     real ABI) and then reads `aurora_portrait_last_dispatch_info` so the
//     reported `executed_backend` is authoritative. That ABI now runs the real
//     Rust Metal executor (`crates/portrait/src/metal_backend.rs`, MSL
//     `native/metal/pixel_fusion.metal`) when the plan selected Metal and the
//     host declared it. A failed device path is a Strict refusal or an explicit
//     AutoFallback to the CPU reference, both recorded in the dispatch info.
//   * Raw/demosaic/develop/detail/NR Metal scheduling lives in the Rust
//     `metal_host` module. This bridge owns device discovery, A/M family
//     reporting, queue lifecycle, thermal/memory notification and Core ML
//     runner configuration.
//
// Lifecycle / scheduling additions in this file:
//   * thermal state is graded with `ProcessInfo.thermalState` and polled before
//     every submission, not only on the change notification;
//   * `UIApplication.didReceiveMemoryWarningNotification` reports Critical
//     memory pressure, cancels in-flight jobs and releases cached queue state;
//   * background/foreground transitions suspend new work and cancel in-flight
//     jobs, then re-declare the device on return;
//   * `submitRGBA` runs the blocking ABI call on a work queue with a Rust
//     cancellation token, and `AuroraJob.cancel()` asks that token to stop the
//     frame at the kernel's bounded cancellation cadence.
//
// Evidence level: NATIVE METAL PATH READY (device wiring + FFI executor
// dispatch). This file has not been compiled by swiftc on the authoring host,
// and no on-device run, vendor parity, ANE placement or photo-quality claim is
// made here.

import Foundation
import Metal
import MetalKit
import Photos
import CoreML
import UIKit

// The C ABI is the Clang module `CAuroraPortraitFFI`, supplied by the module
// map `Package.swift` requires (see the resolution order documented there).
// The import is unconditional because every `aurora_*` call below needs it: a
// SwiftPM target compiles on its own and does not inherit a host app's
// bridging header.
import CAuroraPortraitFFI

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
    /// New work was refused because the app is in the background. Pending jobs
    /// are cancelled rather than left queued against a suspended session.
    case suspended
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

// MARK: - Thermal / memory policy

/// Graded `ProcessInfo.thermalState`, mirroring `AuroraThermalState` in the
/// Rust ABI. The bridge reports the measured state; it never infers heat from an
/// OS name.
public enum AuroraThermalLevel: Int32, Sendable, CaseIterable {
    case nominal = 0
    case fair = 1
    case serious = 2
    case critical = 3

    public init(_ state: ProcessInfo.ThermalState) {
        switch state {
        case .nominal: self = .nominal
        case .fair: self = .fair
        case .serious: self = .serious
        case .critical: self = .critical
        @unknown default: self = .critical
        }
    }

    public var name: String {
        switch self {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        }
    }

    /// Mirrors the Rust policy: GPU-class work stops at `serious`, NPU-class
    /// work is allowed until `critical`, CPU is never heat-gated.
    public var allowsGPUWork: Bool {
        self == .nominal || self == .fair
    }

    public var allowsAccelerators: Bool {
        self != .critical
    }

    /// Share of the declared budget usable under this state (Rust policy).
    public var budgetPercent: UInt32 {
        switch self {
        case .nominal: return 100
        case .fair: return 80
        case .serious: return 50
        case .critical: return 25
        }
    }
}

/// Host-observed memory pressure, mirroring `AuroraMemoryPressure`. iOS only
/// delivers the warning edge through `didReceiveMemoryWarningNotification`;
/// `normal` is reported when the app returns to the foreground or when the host
/// explicitly clears the state.
public enum AuroraMemoryPressureLevel: Int32, Sendable, CaseIterable {
    case normal = 0
    case warning = 1
    case critical = 2

    public var name: String {
        switch self {
        case .normal: return "normal"
        case .warning: return "warning"
        case .critical: return "critical"
        }
    }

    /// Mirrors `dispatch_budget_percent`'s pressure factor in the Rust ABI.
    public var budgetPercent: UInt32 {
        switch self {
        case .normal: return 100
        case .warning: return 60
        case .critical: return 25
        }
    }
}

// MARK: - Stage descriptors

public enum AuroraStage: Sendable {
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
    /// Strict refuses a hardware request it cannot satisfy instead of running
    /// the CPU reference. Ignored when `mode` names a concrete mode.
    public var strict: Bool
    /// Rust cancel token from `aurora_cancel_token_create`; 0 means none.
    public var cancelToken: UInt64
    /// `AURORA_MODE_*`; the session default keeps `strict` in charge.
    public var mode: Int32
    /// Backend preference used by the async submission path.
    public var preferredBackend: Int32

    public init(
        strict: Bool = true,
        cancelToken: UInt64 = 0,
        mode: Int32 = AuroraCABI.modeSessionDefault,
        preferredBackend: Int32 = AuroraCABI.backendAuto
    ) {
        self.strict = strict
        self.cancelToken = cancelToken
        self.mode = mode
        self.preferredBackend = preferredBackend
    }

    /// Effective `AURORA_MODE_*` for a request built from these options.
    var effectiveMode: Int32 {
        mode == AuroraCABI.modeSessionDefault
            ? (strict ? AuroraCABI.modeStrict : AuroraCABI.modeAutoFallback)
            : mode
    }
}

public struct AuroraProcessReceipt: Sendable {
    public let fusedStages: UInt32
    public let pixelCount: UInt64
    public let memoryPasses: UInt32
    public let tiledFallback: Bool
    /// Backend that actually produced these pixels (0 CPU, 1 Metal). This is
    /// the ABI receipt, not the plan.
    public let backend: UInt32
    public let statusCode: Int32

    /// Whether the pixels came from the device executor rather than the CPU
    /// reference. `true` is evidence that the Metal path ran, nothing more.
    public var executedOnDevice: Bool { backend != 0 }
}

/// Result of one asynchronous frame.
public struct AuroraProcessResult: Sendable {
    public let width: Int
    public let height: Int
    public let pixels: [UInt8]
    public let receipt: AuroraProcessReceipt
    public let dispatch: AuroraDispatchSnapshot?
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

    /// Whether the last executed frame came from a device backend.
    public var executedOnDevice: Bool { executedBackend > AuroraCABI.backendCpu }

    /// Whether the plan was overruled by a fallback or a Strict refusal.
    public var planNotHonoured: Bool { fallbackUsed || selectedBackend < 0 }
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

/// Real `MTLDevice` probe plus an explicit command-queue lifecycle.
///
/// The device itself is process-owned and cannot be "released"; the lifecycle
/// here covers the queue and cached resources so background/memory-warning
/// transitions return device memory without losing the device identity. A
/// closed backend refuses to declare capability.
public final class AuroraMetalBackend: @unchecked Sendable {
    public enum Lifecycle: Sendable, Equatable {
        case open
        case closed
    }

    public let device: MTLDevice
    public let family: AuroraAppleDeviceFamily
    public let unifiedMemory: Bool
    public let deviceName: String

    private let lifecycleLock = NSLock()
    private var cachedQueue: MTLCommandQueue?
    private var currentLifecycle: Lifecycle = .open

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

    deinit {
        close()
    }

    public var lifecycle: Lifecycle {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        return currentLifecycle
    }

    public var isOpen: Bool { lifecycle == .open }

    /// Drops the cached queue and marks the backend closed. No Metal call is
    /// made afterwards until `reopen()` succeeds.
    public func close() {
        lifecycleLock.lock()
        cachedQueue = nil
        currentLifecycle = .closed
        lifecycleLock.unlock()
    }

    /// Reopens a closed backend. The `MTLDevice` identity is preserved; only
    /// the command queue is recreated lazily.
    @discardableResult
    public func reopen() -> Bool {
        lifecycleLock.lock()
        if currentLifecycle == .open {
            lifecycleLock.unlock()
            return true
        }
        currentLifecycle = .open
        cachedQueue = nil
        lifecycleLock.unlock()
        guard commandQueue() != nil else {
            close()
            return false
        }
        return true
    }

    /// Drops cached queue state without closing the backend, for memory
    /// warnings where the device should stay usable.
    public func releaseCachedResources() {
        lifecycleLock.lock()
        cachedQueue = nil
        lifecycleLock.unlock()
    }

    /// Reports real Metal capability to the Rust dispatch planner. Always
    /// returns the ABI status; a closed backend refuses with `.invalidHandle`
    /// semantics by not being declared at all.
    @discardableResult
    public func declare(on sessionHandle: UInt64, available: Bool = true) -> Int32 {
        guard available else {
            return aurora_portrait_declare_backend(sessionHandle, AuroraCABI.backendMetal, 0)
        }
        guard isOpen else { return AuroraBridgeError.invalidHandle.codeValue }
        return aurora_portrait_declare_backend(sessionHandle, AuroraCABI.backendMetal, 1)
    }

    /// Session-typed convenience that only declares an open device.
    @discardableResult
    public func declare(on session: AuroraPortraitSession, available: Bool = true) -> Bool {
        declare(on: session.handleValue, available: available && isOpen) == 0
    }

    /// A real command queue. `MTLCommandQueue` is thread-safe; one is cached per
    /// backend and recreated after `close()`/`releaseCachedResources()`.
    public func commandQueue() -> MTLCommandQueue? {
        lifecycleLock.lock()
        defer { lifecycleLock.unlock() }
        guard currentLifecycle == .open else { return nil }
        if let cachedQueue { return cachedQueue }
        let queue = device.makeCommandQueue()
        cachedQueue = queue
        return queue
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

private extension AuroraBridgeError {
    /// Numeric ABI code for errors the bridge has to synthesise.
    var codeValue: Int32 {
        switch self {
        case .invalidHandle: return 2
        case .invalidArgument: return 3
        case .cancelled: return 6
        case .internalError: return 9
        default: return 9
        }
    }
}

// MARK: - Async job

/// One submitted frame. `cancel()` asks the Rust cancel token to stop the
/// dispatch; the ABI samples the token at a bounded cadence, so a cancelled
/// frame may already have written part of the destination buffer. The
/// completion result reports what actually happened.
public final class AuroraJob: @unchecked Sendable {
    public let id: UInt64
    public let cancelToken: UInt64

    private let lock = NSLock()
    private var cancelled = false
    private var finished = false

    init(id: UInt64, cancelToken: UInt64) {
        self.id = id
        self.cancelToken = cancelToken
    }

    public var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    public var isFinished: Bool {
        lock.lock()
        defer { lock.unlock() }
        return finished
    }

    /// Marks the job cancelled and signals the Rust token. Safe to call from any
    /// thread and after completion (it becomes a no-op).
    public func cancel() {
        lock.lock()
        if finished {
            lock.unlock()
            return
        }
        cancelled = true
        lock.unlock()
        _ = aurora_cancel_token_cancel(cancelToken)
    }

    /// Marks the job finished and releases the Rust token.
    @discardableResult
    func finish() -> Bool {
        lock.lock()
        let wasCancelled = cancelled
        finished = true
        lock.unlock()
        _ = aurora_cancel_token_destroy(cancelToken)
        return wasCancelled
    }
}

// MARK: - Session

public final class AuroraPortraitSession: @unchecked Sendable {
    private let handle: UInt64
    private let defaultStrict: Bool

    /// Serialises select/process pairs so a plan cannot be replaced between the
    /// decision and the frame that consumes it. Recursive because helpers may
    /// be reached from inside a locked section.
    private let ffiLock = NSRecursiveLock()

    /// Protects thermal/memory/suspension state.
    private let stateLock = NSLock()
    private var thermalLevel: AuroraThermalLevel = .nominal
    private var memoryPressure: AuroraMemoryPressureLevel = .normal
    private var suspended = false
    private var memoryPressureFromWarning = false

    /// Protects the in-flight job registry.
    private let jobsLock = NSLock()
    private var jobs: [UInt64: AuroraJob] = [:]
    private var nextJobID: UInt64 = 1

    private let jobsQueue = DispatchQueue(
        label: "aurora.portrait.jobs",
        qos: .userInitiated,
        attributes: .concurrent
    )

    /// Serial queue for notification-driven ABI calls. The main thread only
    /// flips local state and cancels jobs; it never waits for the FFI lock, so a
    /// memory warning or a background transition cannot block the main run loop
    /// behind a long frame.
    private let stateQueue = DispatchQueue(label: "aurora.portrait.state", qos: .utility)

    private var systemObservers: [NSObjectProtocol] = []

    /// Real device, when this session declared Metal. `nil` means the host had
    /// no usable `MTLDevice` (or the caller opted out).
    public let metalBackend: AuroraMetalBackend?

    /// Creates a session. `declareMetal` reports a real Metal device to the Rust
    /// planner; it never guesses capability from the OS or the device name.
    public init(strict: Bool = true, declareMetal: Bool = true) throws {
        var handle: UInt64 = 0
        try auroraCheck(
            aurora_session_create(
                strict ? AuroraCABI.modeStrict : AuroraCABI.modeAutoFallback,
                &handle
            )
        )
        self.handle = handle
        self.defaultStrict = strict
        if declareMetal, let backend = AuroraMetalBackend() {
            self.metalBackend = backend
            _ = backend.declare(on: handle)
        } else {
            self.metalBackend = nil
        }
        installSystemHooks()
        refreshThermalState(force: true)
    }

    deinit {
        cancelAllJobs()
        for observer in systemObservers {
            NotificationCenter.default.removeObserver(observer)
        }
        if handle != 0 { _ = aurora_session_destroy(handle) }
    }

    /// Raw handle for C ABI calls that need it (e.g. capability declaration).
    public var handleValue: UInt64 { handle }

    public var isStrict: Bool { defaultStrict }

    /// Whether the app is in the background and new work is refused.
    public var isSuspended: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return suspended
    }

    public var currentThermalLevel: AuroraThermalLevel {
        stateLock.lock()
        defer { stateLock.unlock() }
        return thermalLevel
    }

    public var currentMemoryPressure: AuroraMemoryPressureLevel {
        stateLock.lock()
        defer { stateLock.unlock() }
        return memoryPressure
    }

    /// Low Power Mode is a user setting, not a thermal measurement; it is
    /// exposed for callers that want to reduce their own frame rate.
    public var isLowPowerModeEnabled: Bool {
        ProcessInfo.processInfo.isLowPowerModeEnabled
    }

    // MARK: System hooks

    private func installSystemHooks() {
        let center = NotificationCenter.default

        // Polling before each submission is authoritative; this is a hint.
        systemObservers.append(
            center.addObserver(
                forName: ProcessInfo.thermalStateDidChangeNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.scheduleThermalRefresh()
            }
        )
        systemObservers.append(
            center.addObserver(
                forName: UIApplication.didReceiveMemoryWarningNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.handleMemoryWarning()
            }
        )
        systemObservers.append(
            center.addObserver(
                forName: UIApplication.didEnterBackgroundNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.suspend()
            }
        )
        systemObservers.append(
            center.addObserver(
                forName: UIApplication.willEnterForegroundNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.resume()
            }
        )
    }

    private func handleMemoryWarning() {
        stateLock.lock()
        memoryPressureFromWarning = true
        memoryPressure = .critical
        stateLock.unlock()
        // Cancel first so in-flight frames release their buffers, then report.
        cancelAllJobs()
        // Keep the device identity; just return the queue and its cached state.
        metalBackend?.releaseCachedResources()
        stateQueue.async { [weak self] in
            guard let self else { return }
            _ = self.withFFILock { () -> Int32 in
                aurora_notify_memory_pressure(
                    self.handle,
                    AuroraMemoryPressureLevel.critical.rawValue
                )
            }
        }
    }

    private func withFFILock<T>(_ body: () throws -> T) rethrows -> T {
        ffiLock.lock()
        defer { ffiLock.unlock() }
        return try body()
    }

    // MARK: Thermal / memory reporting

    /// Polls `ProcessInfo.thermalState` and reports a changed value to the Rust
    /// session. Returns the observed level. Cheap enough for a per-frame call.
    @discardableResult
    public func refreshThermalState(force: Bool = false) -> AuroraThermalLevel {
        let observed = AuroraThermalLevel(ProcessInfo.processInfo.thermalState)
        stateLock.lock()
        let changed = observed != thermalLevel
        thermalLevel = observed
        stateLock.unlock()
        if force || changed {
            _ = withFFILock { aurora_notify_thermal_state(handle, observed.rawValue) }
        }
        return observed
    }

    /// Notification-driven refresh. The measured state is stored immediately and
    /// the ABI call runs on `stateQueue`, so a main-thread callback never waits
    /// behind a frame holding the FFI lock.
    private func scheduleThermalRefresh() {
        let observed = AuroraThermalLevel(ProcessInfo.processInfo.thermalState)
        stateLock.lock()
        let changed = observed != thermalLevel
        thermalLevel = observed
        stateLock.unlock()
        guard changed else { return }
        let handle = self.handle
        let raw = observed.rawValue
        stateQueue.async { [weak self] in
            guard let self else { return }
            _ = self.withFFILock { aurora_notify_thermal_state(handle, raw) }
        }
    }

    /// Reports memory pressure. `cancelJobs` drops queued/in-flight frames first
    /// so their buffers are not competing for the memory the OS is asking for.
    public func notifyMemoryPressure(
        _ level: AuroraMemoryPressureLevel,
        cancelJobs: Bool = false
    ) {
        stateLock.lock()
        memoryPressure = level
        if level == .normal { memoryPressureFromWarning = false }
        stateLock.unlock()
        if cancelJobs && level != .normal {
            cancelAllJobs()
        }
        _ = withFFILock { aurora_notify_memory_pressure(handle, level.rawValue) }
    }

    /// Stops new work and cancels in-flight frames. Local state changes at once;
    /// the undeclare reaches the ABI on `stateQueue` so the caller (often the
    /// main thread) is never blocked behind a running frame.
    public func suspend() {
        stateLock.lock()
        suspended = true
        stateLock.unlock()
        cancelAllJobs()
        // Stop planning Metal while backgrounded; `resume()` re-declares it.
        metalBackend?.close()
        guard metalBackend != nil else { return }
        let handle = self.handle
        stateQueue.async { [weak self] in
            guard let self else { return }
            _ = self.withFFILock {
                aurora_portrait_declare_backend(handle, AuroraCABI.backendMetal, 0)
            }
        }
    }

    /// Re-enables work after `suspend()`, re-declares the device and re-syncs
    /// heat. A memory warning raised while backgrounded is cleared here because
    /// the app has re-entered the foreground with a smaller working set.
    public func resume() {
        stateLock.lock()
        suspended = false
        let clearWarning = memoryPressureFromWarning
        memoryPressureFromWarning = false
        if clearWarning { memoryPressure = .normal }
        stateLock.unlock()

        let handle = self.handle
        let backend = metalBackend
        let thermal = AuroraThermalLevel(ProcessInfo.processInfo.thermalState)
        stateLock.lock()
        thermalLevel = thermal
        stateLock.unlock()

        stateQueue.async { [weak self] in
            guard let self else { return }
            if let backend {
                backend.reopen()
                // Declares only when the backend actually reopened; otherwise the
                // Rust planner keeps Metal undeclared for this session.
                _ = backend.declare(on: handle, available: backend.isOpen)
            }
            _ = self.withFFILock { () -> Int32 in
                let thermalCode = aurora_notify_thermal_state(handle, thermal.rawValue)
                if clearWarning {
                    _ = aurora_notify_memory_pressure(
                        handle,
                        AuroraMemoryPressureLevel.normal.rawValue
                    )
                }
                return thermalCode
            }
        }
    }

    // MARK: Jobs

    public func cancelAllJobs() {
        jobsLock.lock()
        let snapshot = Array(jobs.values)
        jobsLock.unlock()
        for job in snapshot { job.cancel() }
    }

    private func register(_ job: AuroraJob) {
        jobsLock.lock()
        jobs[job.id] = job
        jobsLock.unlock()
    }

    private func unregister(_ job: AuroraJob) {
        jobsLock.lock()
        jobs.removeValue(forKey: job.id)
        jobsLock.unlock()
    }

    // MARK: Capability / plan

    public func capabilitiesJSON() throws -> String {
        try withFFILock {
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
    }

    /// Device-aware backend plan. This asks the Rust planner; it never executes
    /// pixels and never claims that a planned backend ran.
    public func selectBackend(
        preferred: Int32 = AuroraCABI.backendAuto,
        mode: Int32 = AuroraCABI.modeSessionDefault
    ) throws -> Int32 {
        try withFFILock {
            var selected: Int32 = -1
            let code = aurora_portrait_select_backend(handle, preferred, mode, &selected)
            try auroraCheck(code)
            return selected
        }
    }

    /// Last plan merged with live thermal/memory/budget state.
    public func lastDispatchInfo() throws -> AuroraDispatchSnapshot {
        try withFFILock {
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
    }

    // MARK: Synchronous frame

    /// Runs one fused RGBA8 frame through the C ABI. The plan must already have
    /// been selected with `selectBackend`; the returned receipt's `backend`
    /// is the authoritative execution record.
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
        if isSuspended { throw AuroraBridgeError.suspended }
        refreshThermalState()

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
                    // The ABI blob stores each channel as a little-endian f32.
                    let bits = value.bitPattern.littleEndian
                    withUnsafeBytes(of: bits) { lutArena.append(contentsOf: $0) }
                }
                raw.lut_size = UInt32(size)
                raw.lut_len = UInt32(table.count * 4)
            }
            rawStages.append(raw)
        }

        return try withFFILock { () -> AuroraProcessReceipt in
            try lutArena.withUnsafeBytes { arena -> AuroraProcessReceipt in
                let base = arena.baseAddress?.assumingMemoryBound(to: UInt8.self)
                var cursor = 0
                for index in rawStages.indices {
                    if rawStages[index].lut_len > 0 {
                        rawStages[index].lut_ptr = base?.advanced(by: lutOffsets[cursor])
                        cursor += 1
                    }
                }
                return try rawStages.withUnsafeBufferPointer { stageBuffer -> AuroraProcessReceipt in
                    var request = AuroraFusionRequest()
                    request.width = UInt32(width)
                    request.height = UInt32(height)
                    request.stage_count = UInt32(rawStages.count)
                    request.stages = stageBuffer.baseAddress
                    request.cancel_token = options.cancelToken
                    request.mode = options.effectiveMode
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

    // MARK: Asynchronous submission

    /// Submits a frame on a work queue. The pixel arrays are owned by the job,
    /// so the caller may release its buffers immediately.
    ///
    /// The plan is selected inside the job, immediately before the frame, under
    /// the same lock, so a concurrent selection cannot replace it.
    @discardableResult
    public func submitRGBA(
        width: Int,
        height: Int,
        pixels: [UInt8],
        stages: [AuroraStage],
        options: AuroraFusionOptions = AuroraFusionOptions(),
        completion: @escaping @Sendable (Result<AuroraProcessResult, AuroraBridgeError>) -> Void
    ) throws -> AuroraJob {
        guard width > 0, height > 0,
              pixels.count == width * height * 4,
              !stages.isEmpty, stages.count <= 64
        else {
            throw AuroraBridgeError.invalidArgument
        }

        // Refuse up front rather than mint a token for work that cannot start.
        if isSuspended { throw AuroraBridgeError.suspended }

        var token: UInt64 = 0
        try auroraCheck(aurora_cancel_token_create(&token))

        let jobID: UInt64 = {
            jobsLock.lock()
            defer { jobsLock.unlock() }
            let id = nextJobID
            nextJobID &+= 1
            return id
        }()
        let job = AuroraJob(id: jobID, cancelToken: token)
        register(job)

        jobsQueue.async { [weak self] in
            guard let self else {
                job.finish()
                completion(.failure(AuroraBridgeError.invalidHandle))
                return
            }
            let complete: (Result<AuroraProcessResult, AuroraBridgeError>) -> Void = { result in
                job.finish()
                self.unregister(job)
                completion(result)
            }

            if job.isCancelled {
                complete(.failure(AuroraBridgeError.cancelled))
                return
            }
            if self.isSuspended {
                complete(.failure(AuroraBridgeError.suspended))
                return
            }

            do {
                self.refreshThermalState()
                let result = try self.executeFrame(
                    width: width,
                    height: height,
                    pixels: pixels,
                    stages: stages,
                    options: options,
                    cancelToken: job.cancelToken
                )
                complete(.success(result))
            } catch let error as AuroraBridgeError {
                complete(.failure(error))
            } catch {
                complete(.failure(.internalError))
            }
        }
        return job
    }

    /// Swift-concurrency wrapper around `submitRGBA`. Cancelling the enclosing
    /// `Task` is not wired to the job; keep the returned `AuroraJob` when the
    /// caller needs explicit cancellation.
    public func processRGBAAsync(
        width: Int,
        height: Int,
        pixels: [UInt8],
        stages: [AuroraStage],
        options: AuroraFusionOptions = AuroraFusionOptions()
    ) async throws -> AuroraProcessResult {
        try await withCheckedThrowingContinuation { continuation in
            do {
                _ = try submitRGBA(
                    width: width,
                    height: height,
                    pixels: pixels,
                    stages: stages,
                    options: options
                ) { result in
                    switch result {
                    case .success(let value):
                        continuation.resume(returning: value)
                    case .failure(let error):
                        continuation.resume(throwing: error)
                    }
                }
            } catch {
                continuation.resume(throwing: error)
            }
        }
    }

    private func executeFrame(
        width: Int,
        height: Int,
        pixels: [UInt8],
        stages: [AuroraStage],
        options: AuroraFusionOptions,
        cancelToken: UInt64
    ) throws -> AuroraProcessResult {
        try withFFILock {
            // Apply a memory warning that is still queued for `stateQueue`, so
            // this frame's plan and budget already see the reduced staging cap.
            let pressure = currentMemoryPressure
            if pressure != .normal {
                _ = aurora_notify_memory_pressure(handle, pressure.rawValue)
            }
            let mode = options.effectiveMode
            _ = try selectBackend(preferred: options.preferredBackend, mode: mode)

            var output = [UInt8](repeating: 0, count: pixels.count)
            let receipt = try pixels.withUnsafeBufferPointer { source -> AuroraProcessReceipt in
                try output.withUnsafeMutableBufferPointer { destination in
                    try processRGBA(
                        width: width,
                        height: height,
                        src: source.baseAddress!,
                        dst: destination.baseAddress!,
                        stages: stages,
                        options: AuroraFusionOptions(
                            strict: options.strict,
                            cancelToken: cancelToken,
                            mode: mode,
                            preferredBackend: options.preferredBackend
                        )
                    )
                }
            }
            let dispatch = try? lastDispatchInfo()
            return AuroraProcessResult(
                width: width,
                height: height,
                pixels: output,
                receipt: receipt,
                dispatch: dispatch
            )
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
            // The context writes through the array's buffer, which is only
            // guaranteed valid inside `withUnsafeMutableBytes`; creating the
            // context outside it would leave `draw` writing through a pointer
            // the array may already have released or moved.
            let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
                guard let base = buffer.baseAddress,
                      let context = CGContext(
                          data: base,
                          width: width, height: height,
                          bitsPerComponent: 8, bitsPerPixel: 32,
                          bytesPerRow: width * 4,
                          space: CGColorSpaceCreateDeviceRGB(),
                          // Match the FFI contract: `aurora_process_rgba8`
                          // (native/include/aurora_portrait_ffi.h) consumes
                          // RGBA8, so the drawn bytes must be R,G,B,A.
                          // byteOrder32Big + premultipliedLast stores them in
                          // that order; byteOrder32Little would produce
                          // B,G,R,A and swap red/blue in every imported frame.
                          bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue |
                                      CGImageAlphaInfo.premultipliedLast.rawValue
                      ) else {
                    return false
                }
                context.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
                return true
            }
            guard drawn else {
                completion(.failure(AuroraBridgeError.internalError))
                return
            }
            completion(.success((width, height, bytes)))
        }
    }
}

// MARK: - Metal presentation

/// MTKView-backed preview. Uses a regular CAMetalLayer/MTLDevice path; no
/// Core Animation or PhotoKit object is mutated by the Rust bridge.
public final class AuroraMetalPreviewView: MTKView {
    private var suspended = false

    public override init(frame frameRect: CGRect, device: MTLDevice?) {
        super.init(frame: frameRect, device: device ?? MTLCreateSystemDefaultDevice())
        configure()
    }

    required init(coder: NSCoder) {
        super.init(coder: coder)
        self.device = MTLCreateSystemDefaultDevice()
        configure()
    }

    private func configure() {
        framebufferOnly = true
        isPaused = true
        enableSetNeedsDisplay = true
    }

    /// Stops drawable acquisition while the app is backgrounded. A suspended
    /// view keeps its device; `resumeRendering()` only re-enables display.
    public func suspendRendering() {
        suspended = true
        isPaused = true
        releaseDrawables()
    }

    public func resumeRendering() {
        suspended = false
        isPaused = false
        setNeedsDisplay()
    }

    public var isRenderingSuspended: Bool { suspended }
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

// MARK: - Minimal runnable compute sample

/// Smallest end-to-end compute path for an iOS/iPadOS app or a Swift snippet.
///
/// This is the SwiftPM sample entry: call it from the app's launch path, e.g.
///
/// ```swift
/// let report = try AuroraComputeExample.runComputeDemo()
/// print(report.summary)
/// ```
///
/// The package vends it as the `AuroraPortraitBridgeSample` product so a sample
/// app can depend on it directly. It deliberately reports only what the ABI and
/// the receipt say; a `deviceExecuted == false` result means the CPU reference
/// ran, not that Metal was verified.
public enum AuroraComputeExample {
    public struct Report: Sendable {
        public let width: Int
        public let height: Int
        public let changedPixels: Int
        public let strict: Bool
        public let selectedBackend: Int32
        public let executedBackend: Int32
        public let fallbackUsed: Bool
        public let reason: String
        public let receiptBackend: UInt32
        public let fusedStages: UInt32
        public let pixelCount: UInt64
        public let capabilitiesJSON: String

        /// `true` only when the receipt and the dispatch info agree that a
        /// non-CPU backend produced the pixels.
        public var deviceExecuted: Bool {
            receiptBackend != 0 && executedBackend > AuroraCABI.backendCpu
        }

        public var summary: String {
            [
                "aurora-sample \(width)x\(height)",
                "changed=\(changedPixels)",
                "strict=\(strict)",
                "selected=\(selectedBackend)",
                "executed=\(executedBackend)",
                "fallback=\(fallbackUsed)",
                "reason=\(reason)",
                "receiptBackend=\(receiptBackend)",
                "stages=\(fusedStages)",
                "pixels=\(pixelCount)",
                "deviceExecuted=\(deviceExecuted)",
            ].joined(separator: " ")
        }
    }

    /// Runs one synthetic frame through the real ABI: create a session, declare
    /// the real Metal device (when present), select a backend, process a
    /// brightness + whiten chain and read the dispatch record back.
    public static func runComputeDemo(
        width: Int = 64,
        height: Int = 64,
        strict: Bool = false,
        stages: [AuroraStage] = [.brightness(0.1), .whiten(0.2)]
    ) throws -> Report {
        let session = try AuroraPortraitSession(strict: strict, declareMetal: true)
        let source = gradient(width: width, height: height)

        let mode = strict ? AuroraCABI.modeStrict : AuroraCABI.modeAutoFallback
        _ = try session.selectBackend(preferred: AuroraCABI.backendMetal, mode: mode)

        var output = [UInt8](repeating: 0, count: source.count)
        let receipt = try source.withUnsafeBufferPointer { src -> AuroraProcessReceipt in
            try output.withUnsafeMutableBufferPointer { dst in
                try session.processRGBA(
                    width: width,
                    height: height,
                    src: src.baseAddress!,
                    dst: dst.baseAddress!,
                    stages: stages,
                    options: AuroraFusionOptions(strict: strict, mode: mode)
                )
            }
        }
        let info = try session.lastDispatchInfo()

        var changed = 0
        for index in stride(from: 0, to: source.count, by: 4) {
            if source[index] != output[index]
                || source[index + 1] != output[index + 1]
                || source[index + 2] != output[index + 2]
            {
                changed += 1
            }
        }

        return Report(
            width: width,
            height: height,
            changedPixels: changed,
            strict: strict,
            selectedBackend: info.selectedBackend,
            executedBackend: info.executedBackend,
            fallbackUsed: info.fallbackUsed,
            reason: info.reasonName,
            receiptBackend: receipt.backend,
            fusedStages: receipt.fusedStages,
            pixelCount: receipt.pixelCount,
            capabilitiesJSON: try session.capabilitiesJSON()
        )
    }

    /// Convenience for a sample app's log output.
    @discardableResult
    public static func runAndPrint(
        width: Int = 64,
        height: Int = 64,
        strict: Bool = false
    ) -> Report? {
        do {
            let report = try runComputeDemo(width: width, height: height, strict: strict)
            print(report.summary)
            return report
        } catch {
            print("aurora-sample failed: \(error)")
            return nil
        }
    }

    /// Deterministic RGBA8 gradient used by the sample; no image asset needed.
    public static func gradient(width: Int, height: Int) -> [UInt8] {
        precondition(width > 0 && height > 0, "sample dimensions must be non-zero")
        var pixels = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let index = (y * width + x) * 4
                pixels[index] = UInt8((x * 255) / max(1, width - 1))
                pixels[index + 1] = UInt8((y * 255) / max(1, height - 1))
                pixels[index + 2] = UInt8(((x + y) * 255) / max(1, width + height - 2))
                pixels[index + 3] = 255
            }
        }
        return pixels
    }
}

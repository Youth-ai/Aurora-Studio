// swift-tools-version:5.9
//
// Aurora Portrait — iOS/iPadOS SwiftPM bridge declaration (minimal).
//
// EVIDENCE LEVEL: build wiring only. Resolving/linking requires macOS, Xcode
// and the iOS SDK, and on-device runs require a device or simulator; none of
// that is available on the Windows host this file was authored on, so the
// project is UNVERIFIED until built there. A successful link still proves no
// GPU/Core ML/ANE execution and no photo-quality parity.
//
// What this manifest does
//   * vends `AuroraMetalBridge.swift` as library `AuroraPortraitBridge`;
//   * vends the same module as `AuroraPortraitBridgeSample`, the minimal
//     compute entry point (`AuroraComputeExample.runComputeDemo(...)`), so a
//     sample app can depend on that product name directly. There is no separate
//     executable target: this package directory holds one Swift source file and
//     an executable target would have to share it with the library target,
//     which SwiftPM forbids. The callable entry lives in the library module.
//   * links the pre-built Rust static library `libaurora_portrait.a`
//     (aurora_session_create, aurora_process_rgba8, aurora_notify_* ...);
//   * links Metal, MetalKit, QuartzCore, CoreGraphics, Core ML, Photos and
//     UIKit for the Swift side.
//
// Prerequisites (on macOS)
//   1. Build the Rust static library for the iOS device/simulator target:
//        cargo rustc -p aurora-portrait --release \
//            --target aarch64-apple-ios --crate-type staticlib
//      The default search path below matches that target; override with
//        AURORA_RUST_LIB_DIR=/abs/path/to/dir
//      (for example target/aarch64-apple-ios-sim/release for the simulator).
//   2. Expose the C ABI to Swift. The Swift target is compiled by SwiftPM on
//      its own, so a host app's bridging header does NOT reach it: a Clang
//      module map is required. The manifest resolves one in this order:
//        1. AURORA_FFI_MODULE_MAP=/abs/path/to/module.modulemap
//        2. <header dir>/module.modulemap
//        3. <package dir>/module.modulemap
//      and stops with an explicit error when none exists. The map must declare
//        module CAuroraPortraitFFI { header "aurora_portrait_ffi.h" export * }
//      (with the header path relative to the map's own directory).
//      `native/include` is always added to the Clang header search path, both
//      so a module map can name the header by file name and so an app's
//      bridging header can `#include` it. `-I` alone exposes nothing to Swift;
//      only the module map does, which is why the manifest no longer claims a
//      bridging header can substitute for it in `swift build`.
//
// Integration notes
//   * No shader source, model file or vendor framework is bundled here. The
//     pixel kernel is compiled by the Rust `metal_backend` at runtime from
//     `crates/portrait/native/metal/pixel_fusion.metal`, embedded in the static
//     library.
//   * The ABI runs the real Metal executor when the plan selected Metal and the
//     host declared it; a failure is a Strict refusal or an explicit
//     AutoFallback recorded in the dispatch info.
//   * Core ML compute-unit choice lives in AuroraCoreMLPolicy and does not
//     claim ANE execution.
//   * PhotoKit access is read-only; see AuroraPhotoImport.

import PackageDescription
import Foundation

let environment = ProcessInfo.processInfo.environment

// Resolve the default from this manifest's own location
// (crates/portrait/native/apple -> repository root) so the linker flag does not
// depend on SwiftPM's working directory.
let packageDirectory = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let defaultRustLibDir = packageDirectory
    .appendingPathComponent("../../../../target/aarch64-apple-ios/release")
    .standardizedFileURL.path
let rustLibDir = environment["AURORA_RUST_LIB_DIR"] ?? defaultRustLibDir

// FFI header directory, used as a Clang include path so a module map can name
// `aurora_portrait_ffi.h` by file name and an app bridging header can
// `#include` it.
let defaultHeaderDir = packageDirectory
    .appendingPathComponent("../include")
    .standardizedFileURL.path
let headerDir = environment["AURORA_FFI_HEADER_DIR"] ?? defaultHeaderDir

// A Clang module map is what makes the C ABI importable from Swift; `-I` only
// affects the include search path. An explicit path wins, then the conventional
// in-tree locations, so dropping `module.modulemap` next to the header makes
// the package self-contained without environment variables.
func existingFile(_ candidates: [String?]) -> String? {
    for case let path? in candidates where !path.isEmpty {
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory),
           !isDirectory.boolValue {
            return path
        }
    }
    return nil
}

let moduleMap: String
if let resolved = existingFile([
    environment["AURORA_FFI_MODULE_MAP"],
    headerDir + "/module.modulemap",
    packageDirectory.appendingPathComponent("module.modulemap").path
]) {
    moduleMap = resolved
} else {
    fatalError("""
        Aurora Portrait: no Clang module map found for the C ABI.
        Provide AURORA_FFI_MODULE_MAP=/abs/path/to/module.modulemap, or add a
        module.modulemap next to aurora_portrait_ffi.h containing:
          module CAuroraPortraitFFI { header "aurora_portrait_ffi.h" export * }
        The Swift target cannot resolve the aurora_* symbols otherwise: SwiftPM
        compiles it separately and never applies the host app's bridging header.
        Header directory: \(headerDir)
        """)
}

let swiftSettings: [SwiftSetting] = [
    .unsafeFlags([
        "-Xcc", "-I\(headerDir)",
        "-Xcc", "-fmodule-map-file=\(moduleMap)"
    ])
]

let package = Package(
    name: "AuroraPortraitBridge",
    platforms: [
        .iOS(.v16)
    ],
    products: [
        .library(name: "AuroraPortraitBridge", targets: ["AuroraPortraitBridge"]),
        // Minimal runnable compute sample: `AuroraComputeExample.runComputeDemo`.
        .library(name: "AuroraPortraitBridgeSample", targets: ["AuroraPortraitBridge"])
    ],
    targets: [
        .target(
            name: "AuroraPortraitBridge",
            path: ".",
            sources: ["AuroraMetalBridge.swift"],
            swiftSettings: swiftSettings,
            linkerSettings: [
                .linkedLibrary("aurora_portrait"),
                // C++ runtime symbols the Rust standard library may reference
                // when the static archive is linked into a Swift binary.
                .linkedLibrary("c++"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreML"),
                .linkedFramework("Photos"),
                .linkedFramework("UIKit"),
                .unsafeFlags(["-L\(rustLibDir)"])
            ]
        )
    ]
)

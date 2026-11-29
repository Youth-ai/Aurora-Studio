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
//   * links the pre-built Rust static library `libaurora_portrait.a`
//     (aurora_portrait_select_backend, aurora_process_rgba8, ...);
//   * links Metal, MetalKit, Core ML, Photos and UIKit for the Swift side.
//
// Prerequisites (on macOS)
//   1. Build the Rust static library for the iOS device/simulator target:
//        cargo rustc -p aurora-portrait --release \
//            --target aarch64-apple-ios --crate-type staticlib
//      The default search path below matches that target; override with
//        AURORA_RUST_LIB_DIR=/abs/path/to/dir
//      (for example target/aarch64-apple-ios-sim/release for the simulator).
//   2. Expose the C ABI to Swift. The header
//      crates/portrait/native/include/aurora_portrait_ffi.h is not a SwiftPM
//      target here, so supply a module map from the app build and point
//        AURORA_FFI_MODULE_MAP=/abs/path/to/module.modulemap
//      at it (it should declare `module CAuroraPortraitFFI { header
//      "aurora_portrait_ffi.h" export * }`). Without it, the app target's
//      bridging header is the alternative.
//
// Integration notes
//   * No shader source, model file or vendor framework is bundled here.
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

var swiftSettings: [SwiftSetting] = []
if let moduleMap = environment["AURORA_FFI_MODULE_MAP"], !moduleMap.isEmpty {
    swiftSettings.append(.unsafeFlags(["-Xcc", "-fmodule-map-file=\(moduleMap)"]))
}

let package = Package(
    name: "AuroraPortraitBridge",
    platforms: [
        .iOS(.v16)
    ],
    products: [
        .library(name: "AuroraPortraitBridge", targets: ["AuroraPortraitBridge"])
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
                .linkedFramework("CoreML"),
                .linkedFramework("Photos"),
                .linkedFramework("UIKit"),
                .unsafeFlags(["-L\(rustLibDir)"])
            ]
        )
    ]
)

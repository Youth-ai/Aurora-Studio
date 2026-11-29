# Aurora Portrait — HarmonyOS NEXT minimal Node-API build (arm64).
#
# Builds libaurora_portrait_ohos.so from aurora_napi.cpp against the Rust static
# library using the OHOS Native SDK. The output name matches
# `import auroraNapi from 'libaurora_portrait_ohos.so'` in AuroraBridge.ets.
# No Android header, JNI symbol, ADPF or QNN library is referenced: the module
# is strictly independent (see aurora_napi.cpp).
#
# EVIDENCE LEVEL: build wiring only. Linking and on-device runs require the
# HarmonyOS NEXT Native SDK and a real device/emulator; neither is available on
# the Windows host this file was authored on, so it is UNVERIFIED until built.
#
# Prerequisites
#   1. HarmonyOS NEXT Native SDK (ohos.toolchain.cmake, libace_napi.z.so,
#      libhilog_ndk.z.so).
#   2. Rust staticlib for aarch64-unknown-linux-ohos. That target is Tier 3 and
#      needs a nightly toolchain plus build-std:
#        cargo +nightly rustc -p aurora-portrait --release \
#            --target aarch64-unknown-linux-ohos -Z build-std \
#            --crate-type staticlib
#      Set AURORA_RUST_LIB_DIR if the archive lives elsewhere.
#
# Configure/build, for example:
#   cmake -S crates/portrait/native/harmony -B build/ohos-arm64 \
#         -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake \
#         -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS \
#         -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/ohos-arm64
#
# The module creates a core-Vulkan 1.0 compute device/queue and records one
# vkCmdDispatch per frame from the `pixel_fusion_ohos.comp` SPIR-V supplied by
# the ArkTS caller (compiled by scripts/build_ohos_native.ps1). XComponent's
# OH_NativeWindow is acquired/released on the surface callbacks; no Android
# external-memory or JNI object is involved.
#
# NNRt/MindSpore-Lite/CANN symbols are validated by the host and dispatched on
# a dedicated serialized native worker; no vendor .so is linked or vendored
# here, and no AI execution is claimed by this build.

cmake_minimum_required(VERSION 3.16)
project(aurora_portrait_ohos CXX)

set(AURORA_OHOS_NAPI_SOURCES aurora_napi.cpp)
set(AURORA_OHOS_TYPES Index.d.ts)

if(NOT OHOS_ARCH)
  message(FATAL_ERROR
    "This project targets HarmonyOS NEXT. Configure with the OHOS toolchain:\n"
    "  -DCMAKE_TOOLCHAIN_FILE=$OHOS_NDK/build/cmake/ohos.toolchain.cmake\n"
    "  -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS")
endif()

if(NOT OHOS_ARCH STREQUAL "arm64-v8a")
  message(WARNING
    "Aurora Portrait mobile FFI is validated for arm64-v8a only; "
    "OHOS_ARCH=${OHOS_ARCH} is untested.")
endif()

set(AURORA_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(AURORA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")

set(AURORA_RUST_LIB_DIR
    "${AURORA_REPO_ROOT}/target/aarch64-unknown-linux-ohos/release"
    CACHE PATH "Directory containing libaurora_portrait.a for aarch64-unknown-linux-ohos")
# The Rust static archive is pre-built, so CMake cannot derive its runtime
# dependencies. List anything it needs here (for example c++_shared;unwind).
set(AURORA_OHOS_EXTRA_LIBS ""
    CACHE STRING "Extra link libraries required by the Rust staticlib")

find_library(AURORA_RUST_STATICLIB
             NAMES aurora_portrait
             PATHS "${AURORA_RUST_LIB_DIR}"
             NO_DEFAULT_PATH)
if(NOT AURORA_RUST_STATICLIB)
  message(FATAL_ERROR
    "libaurora_portrait.a not found in ${AURORA_RUST_LIB_DIR}.\n"
    "Build it first (nightly + build-std):\n"
    "  cargo +nightly rustc -p aurora-portrait --release "
    "--target aarch64-unknown-linux-ohos -Z build-std --crate-type staticlib\n"
    "or pass -DAURORA_RUST_LIB_DIR=<dir>.")
endif()

add_library(aurora_portrait STATIC IMPORTED)
set_target_properties(aurora_portrait PROPERTIES
    IMPORTED_LOCATION "${AURORA_RUST_STATICLIB}")

# find_library(REQUIRED) needs CMake 3.18, while OHOS toolchains still ship
# 3.16, so check explicitly.
find_library(ACE_NAPI_LIB ace_napi.z)
find_library(ACE_NDK_LIB ace_ndk.z)
find_library(HILOG_NDK_LIB hilog_ndk.z)
find_library(NATIVE_WINDOW_LIB native_window)
find_library(VULKAN_LIB vulkan)
if(NOT ACE_NAPI_LIB)
  message(FATAL_ERROR "libace_napi.z.so not found: is OHOS_NDK / the sysroot set?")
endif()
if(NOT HILOG_NDK_LIB)
  message(FATAL_ERROR "libhilog_ndk.z.so not found: is OHOS_NDK / the sysroot set?")
endif()
if(NOT NATIVE_WINDOW_LIB)
  message(FATAL_ERROR
    "libnative_window.so not found: the OHOS Native SDK is required for "
    "OH_NativeWindow/XComponent and OH_NativeBuffer support.")
endif()
if(NOT VULKAN_LIB)
  message(FATAL_ERROR
    "libvulkan.so not found in the OHOS sysroot: HarmonyOS NEXT Vulkan headers "
    "and loader are required for vkCmdDispatch. Configure with the OHOS "
    "Native SDK that ships Vulkan 1.0+.")
endif()

add_library(aurora_ohos SHARED ${AURORA_OHOS_NAPI_SOURCES})
set_target_properties(aurora_ohos PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    # Matches the ArkTS import name in AuroraBridge.ets and Index.d.ts.
    OUTPUT_NAME "aurora_portrait_ohos")

target_include_directories(aurora_ohos PRIVATE "${AURORA_NATIVE_DIR}/include")
# The OHOS toolchain sets CMAKE_SYSROOT; node_api.h, vulkan/vulkan.h,
# native_window/external_window.h and ace/xcomponent/* come from that sysroot.
if(CMAKE_SYSROOT)
  target_include_directories(aurora_ohos PRIVATE "${CMAKE_SYSROOT}/usr/include")
endif()
# NAPI_MODULE() in aurora_napi.cpp expands NODE_GYP_MODULE_NAME.
target_compile_definitions(aurora_ohos PRIVATE
    NODE_GYP_MODULE_NAME=aurora_portrait_ohos)
target_compile_options(aurora_ohos PRIVATE -Wall -Wextra -fvisibility=hidden)
if(ACE_NDK_LIB)
  set(AURORA_OHOS_ACE_NDK "${ACE_NDK_LIB}")
else()
  set(AURORA_OHOS_ACE_NDK "")
endif()

target_link_libraries(aurora_ohos PRIVATE
    aurora_portrait
    ${ACE_NAPI_LIB}
    ${AURORA_OHOS_ACE_NDK}
    ${HILOG_NDK_LIB}
    ${NATIVE_WINDOW_LIB}
    ${VULKAN_LIB}
    dl
    m
    ${AURORA_OHOS_EXTRA_LIBS})

# The Node-API module exports exactly one entry point; keep the static Rust
# archive's symbols local so the C ABI is not re-exported by this .so.
target_link_options(aurora_ohos PRIVATE -Wl,--exclude-libs,ALL)

include(GNUInstallDirs)
# Ship the ArkTS declarations next to the module so the .so and its types stay
# versioned together.
install(FILES "${AURORA_OHOS_TYPES}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/aurora_portrait_ohos")
install(TARGETS aurora_ohos
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

# Aurora Portrait — Android NDK minimal JNI build (arm64-v8a).
#
# Builds libaurora_portrait_ffi.so from aurora_jni.cpp against the Rust static
# library. The output name matches System.loadLibrary("aurora_portrait_ffi")
# in AuroraPortraitBridge.kt.
#
# aurora_jni.cpp supersedes the earlier aurora_jni.c translation unit: both
# export the same Java_com_aurora_portrait_AuroraPortraitSession_* symbols, so
# exactly one of them may be compiled into the shared library. Only the C++
# unit is listed below; the C file stays in the tree as the historical minimal
# bridge and is deliberately not built (linking both would fail on duplicate
# symbols).
#
# EVIDENCE LEVEL: build wiring only. Nothing here proves GPU/NPU execution,
# real-photo quality or vendor parity. Linking and on-device runs require the
# Android NDK and a device/emulator; neither is available on the Windows host
# this file was authored on, so the configuration is UNVERIFIED until built.
#
# Prerequisites
#   1. Android NDK r26+ (API 31 recommended: ADPF symbols and 16 KB page
#      support). Older NDKs work, but the ADPF/AThermal path in aurora_jni.cpp
#      is dlopen-based, so API < 31 still loads.
#   2. Rust staticlib for the device ABI, produced with:
#        cargo rustc -p aurora-portrait --release \
#            --target aarch64-linux-android --crate-type staticlib
#      (set AURORA_RUST_LIB_DIR if you build into another profile directory).
#
# Configure/build, for example:
#   cmake -S crates/portrait/native/android -B build/android-arm64 \
#         -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
#         -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 \
#         -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/android-arm64
#
# Vendor NPU/GPU libraries (libQnnHtp.so, libvulkan.so, libOpenCL.so, ...) are
# NOT linked or vendored here: the Rust QNN/Vulkan loaders dlopen() them at
# runtime on the device.

cmake_minimum_required(VERSION 3.22)
project(aurora_portrait_android LANGUAGES C CXX)

if(NOT ANDROID)
  message(FATAL_ERROR
    "This project targets Android. Configure with the NDK toolchain file:\n"
    "  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake\n"
    "  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31")
endif()

if(NOT ANDROID_ABI STREQUAL "arm64-v8a")
  message(WARNING
    "Aurora Portrait mobile FFI is validated for arm64-v8a only; "
    "ANDROID_ABI=${ANDROID_ABI} is untested.")
endif()

set(AURORA_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(AURORA_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")

set(AURORA_RUST_LIB_DIR
    "${AURORA_REPO_ROOT}/target/aarch64-linux-android/release"
    CACHE PATH "Directory containing libaurora_portrait.a for the device ABI")
set(AURORA_ANDROID_STL "c++_static"
    CACHE STRING "STL runtime the Rust staticlib was linked against (c++_static or c++_shared)")

find_library(AURORA_RUST_STATICLIB
             NAMES aurora_portrait
             PATHS "${AURORA_RUST_LIB_DIR}"
             NO_DEFAULT_PATH)
if(NOT AURORA_RUST_STATICLIB)
  message(FATAL_ERROR
    "libaurora_portrait.a not found in ${AURORA_RUST_LIB_DIR}.\n"
    "Build it first:\n"
    "  cargo rustc -p aurora-portrait --release --target aarch64-linux-android "
    "--crate-type staticlib\n"
    "or pass -DAURORA_RUST_LIB_DIR=<dir>.")
endif()

add_library(aurora_portrait STATIC IMPORTED)
set_target_properties(aurora_portrait PROPERTIES
    IMPORTED_LOCATION "${AURORA_RUST_STATICLIB}")

find_library(ANDROID_LOG_LIB log REQUIRED)

add_library(aurora_jni SHARED aurora_jni.cpp)
set_target_properties(aurora_jni PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    # System.loadLibrary("aurora_portrait_ffi") in AuroraPortraitBridge.kt
    OUTPUT_NAME "aurora_portrait_ffi")

# Android log is used only under __ANDROID__ (the macro guards the include).
target_include_directories(aurora_jni PRIVATE "${AURORA_NATIVE_DIR}/include")
target_compile_options(aurora_jni PRIVATE -Wall -Wextra -fvisibility=hidden)
target_link_libraries(aurora_jni PRIVATE
    aurora_portrait
    ${ANDROID_LOG_LIB}
    dl
    m
    ${AURORA_ANDROID_STL})

# The Rust archive is pre-built, so CMake cannot see its libc++ dependency.
# Keep unresolved-symbol checks enabled to catch a missing STL choice early.
target_link_options(aurora_jni PRIVATE -Wl,--no-undefined)

include(GNUInstallDirs)
install(TARGETS aurora_jni
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RWKV_USE_LIGHTNING "Use Alic-Li/rwkv_lightning_cuda backend (supports CUDA and AMD HIP/ROCm; default OFF uses RWKV-Infer4CUDA)" OFF)
set(RWKV_GPU_BACKEND "CUDA" CACHE STRING "GPU runtime backend: CUDA or HIP (HIP requires rwkv_lightning_cuda)")
set_property(CACHE RWKV_GPU_BACKEND PROPERTY STRINGS CUDA HIP)
string(TOUPPER "${RWKV_GPU_BACKEND}" RWKV_GPU_BACKEND)
if(NOT RWKV_GPU_BACKEND STREQUAL "CUDA" AND NOT RWKV_GPU_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "RWKV_GPU_BACKEND must be CUDA or HIP (got '${RWKV_GPU_BACKEND}')")
endif()

set(_RWKV_BACKEND_IS_LIGHTNING ${RWKV_USE_LIGHTNING})
if(RWKV_GPU_BACKEND STREQUAL "HIP" AND NOT _RWKV_BACKEND_IS_LIGHTNING)
  message(STATUS "[cpp] RWKV_GPU_BACKEND=HIP requires rwkv_lightning_cuda; automatically enabling RWKV_USE_LIGHTNING")
  set(_RWKV_BACKEND_IS_LIGHTNING ON)
endif()

if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

set(_RWKV_DUPLEX_VERSION "0.7.0")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION" _RWKV_DUPLEX_VERSION)
  string(STRIP "${_RWKV_DUPLEX_VERSION}" _RWKV_DUPLEX_VERSION)
endif()

# Resolve RWKV backend (RWKV-Infer4CUDA or rwkv_lightning_cuda) & ONNX Runtime SDK paths cleanly on both Windows and Linux
if(DEFINED ENV{RWKV_INFER_ROOT} AND NOT "$ENV{RWKV_INFER_ROOT}" STREQUAL "")
  set(_DEFAULT_RWKV_INFER_ROOT "$ENV{RWKV_INFER_ROOT}")
else()
  get_filename_component(_DEFAULT_RWKV_INFER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../RWKV-Infer4CUDA" ABSOLUTE)
endif()

if(DEFINED ENV{RWKV_LIGHTNING_ROOT} AND NOT "$ENV{RWKV_LIGHTNING_ROOT}" STREQUAL "")
  set(_DEFAULT_RWKV_LIGHTNING_ROOT "$ENV{RWKV_LIGHTNING_ROOT}")
else()
  get_filename_component(_SUBMODULE_RWKV_LIGHTNING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/rwkv_lightning_cuda" ABSOLUTE)
  get_filename_component(_SIBLING_RWKV_LIGHTNING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../rwkv_lightning_cuda" ABSOLUTE)
  if(EXISTS "${_SUBMODULE_RWKV_LIGHTNING_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp")
    set(_DEFAULT_RWKV_LIGHTNING_ROOT "${_SUBMODULE_RWKV_LIGHTNING_ROOT}")
  elseif(EXISTS "${_SIBLING_RWKV_LIGHTNING_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp")
    set(_DEFAULT_RWKV_LIGHTNING_ROOT "${_SIBLING_RWKV_LIGHTNING_ROOT}")
  else()
    set(_DEFAULT_RWKV_LIGHTNING_ROOT "${_SUBMODULE_RWKV_LIGHTNING_ROOT}")
  endif()
endif()

set(RWKV_INFER_ROOT "${_DEFAULT_RWKV_INFER_ROOT}" CACHE PATH "Path to unmodified RWKV-Infer4CUDA repo")
set(RWKV_LIGHTNING_ROOT "${_DEFAULT_RWKV_LIGHTNING_ROOT}" CACHE PATH "Path to unmodified rwkv_lightning_cuda repo (used when RWKV_USE_LIGHTNING=ON or RWKV_GPU_BACKEND=HIP)")
set(RWKV_INFER_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv_infer_core / rwkv7_fast_backend_core static lib (.lib / .a)")
set(RWKV_LIGHTNING_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv7_fast_backend_core static lib (.lib / .a) for rwkv_lightning_cuda")
set(RWKV_INFER_RUNTIME_BIN_DIR "" CACHE PATH "Optional Windows directory containing runtime DLLs")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to prebuilt ONNX Runtime C++ SDK (with include/ and lib/)")
set(SHERPA_ONNX_ROOT "" CACHE PATH "Optional path to prebuilt sherpa-onnx C API shared SDK for local Kokoro/Matcha TTS")

# Auto-detect Lightning checkout if user passed it via RWKV_INFER_ROOT
if(NOT _RWKV_BACKEND_IS_LIGHTNING
   AND EXISTS "${RWKV_INFER_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp"
   AND NOT EXISTS "${RWKV_INFER_ROOT}/include/rwkv/runtime/model_backend.hpp")
  message(STATUS "[cpp] Detected rwkv_lightning_cuda layout at RWKV_INFER_ROOT='${RWKV_INFER_ROOT}'; enabling RWKV_USE_LIGHTNING")
  set(_RWKV_BACKEND_IS_LIGHTNING ON)
endif()

if(_RWKV_BACKEND_IS_LIGHTNING)
  if(EXISTS "${RWKV_LIGHTNING_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp")
    set(_RWKV_BACKEND_ROOT "${RWKV_LIGHTNING_ROOT}")
  elseif(EXISTS "${RWKV_INFER_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp")
    set(_RWKV_BACKEND_ROOT "${RWKV_INFER_ROOT}")
  else()
    set(_RWKV_BACKEND_ROOT "${RWKV_LIGHTNING_ROOT}")
  endif()
  if(RWKV_LIGHTNING_PREBUILT_LIB)
    set(_RWKV_PREBUILT_LIB "${RWKV_LIGHTNING_PREBUILT_LIB}")
  else()
    set(_RWKV_PREBUILT_LIB "${RWKV_INFER_PREBUILT_LIB}")
  endif()
  set(_RWKV_BACKEND_LABEL "rwkv_lightning_cuda (${RWKV_GPU_BACKEND})")
else()
  set(_RWKV_BACKEND_ROOT "${RWKV_INFER_ROOT}")
  set(_RWKV_PREBUILT_LIB "${RWKV_INFER_PREBUILT_LIB}")
  set(_RWKV_BACKEND_LABEL "RWKV-Infer4CUDA (CUDA)")
endif()
message(STATUS "[cpp] RWKV inference backend: ${_RWKV_BACKEND_LABEL} | root=${_RWKV_BACKEND_ROOT}")

if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  find_package(CUDAToolkit REQUIRED)
else()
  if(CMAKE_HIP_COMPILER_ROCM_ROOT)
    list(APPEND CMAKE_PREFIX_PATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}")
  elseif(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
  elseif(UNIX AND EXISTS "/opt/rocm")
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
  endif()
endif()
find_package(OpenSSL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(_YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(_YAML_CPP_TARGET yaml-cpp)
endif()
find_package(LibDataChannel CONFIG REQUIRED)

find_package(Opus CONFIG QUIET)
if(TARGET Opus::opus)
  set(_OPUS_TARGET Opus::opus)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(OPUS REQUIRED IMPORTED_TARGET opus)
  set(_OPUS_TARGET PkgConfig::OPUS)
endif()

# JsonCpp & SQLite3 (for linking RWKV-Infer4CUDA static lib)
find_package(jsoncpp CONFIG QUIET)
if(TARGET JsonCpp::JsonCpp)
  set(_JSONCPP_TARGET JsonCpp::JsonCpp)
elseif(TARGET jsoncpp_lib)
  set(_JSONCPP_TARGET jsoncpp_lib)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(JSONCPP REQUIRED IMPORTED_TARGET jsoncpp)
  set(_JSONCPP_TARGET PkgConfig::JSONCPP)
endif()

find_package(unofficial-sqlite3 CONFIG QUIET)
if(TARGET unofficial::sqlite3::sqlite3)
  set(_SQLITE3_TARGET unofficial::sqlite3::sqlite3)
else()
  find_package(SQLite3 REQUIRED)
  if(TARGET SQLite::SQLite3)
    set(_SQLITE3_TARGET SQLite::SQLite3)
  else()
    set(_SQLITE3_TARGET SQLite3::SQLite3)
  endif()
endif()

# Resolve ONNX Runtime SDK
if(NOT ONNXRUNTIME_ROOT)
  if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
  endif()
endif()
if(NOT ONNXRUNTIME_ROOT OR NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR "ONNXRUNTIME_ROOT must point to ONNX Runtime C++ SDK (missing include/onnxruntime_cxx_api.h)")
endif()

if(WIN32)
  set(_ORT_LIB "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib")
  set(_ORT_DLL "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
else()
  find_library(_ORT_LIB NAMES onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)
endif()

# Optional sherpa-onnx C API shared SDK (enables local offline Kokoro-v1.1-zh & Matcha-zh-en TTS)
if(NOT SHERPA_ONNX_ROOT)
  if(DEFINED ENV{SHERPA_ONNX_ROOT} AND NOT "$ENV{SHERPA_ONNX_ROOT}" STREQUAL "")
    set(SHERPA_ONNX_ROOT "$ENV{SHERPA_ONNX_ROOT}")
  endif()
endif()

set(_HAS_SHERPA_ONNX OFF)
set(_SHERPA_C_API_LIB "")
set(_SHERPA_C_API_DLL "")
set(_SHERPA_ORT_DLL "")
set(_SHERPA_ORT_PROVIDERS_DLL "")
if(SHERPA_ONNX_ROOT AND EXISTS "${SHERPA_ONNX_ROOT}/lib")
  if(WIN32)
    if(EXISTS "${SHERPA_ONNX_ROOT}/lib/sherpa-onnx-c-api.lib" AND EXISTS "${SHERPA_ONNX_ROOT}/lib/sherpa-onnx-c-api.dll")
      set(_HAS_SHERPA_ONNX ON)
      set(_SHERPA_C_API_LIB "${SHERPA_ONNX_ROOT}/lib/sherpa-onnx-c-api.lib")
      set(_SHERPA_C_API_DLL "${SHERPA_ONNX_ROOT}/lib/sherpa-onnx-c-api.dll")
      # Share sherpa-onnx's newer onnxruntime.dll (backward-compatible C API) so both SenseVoice & TTS share one ORT binary
      if(EXISTS "${SHERPA_ONNX_ROOT}/lib/onnxruntime.lib" AND EXISTS "${SHERPA_ONNX_ROOT}/lib/onnxruntime.dll")
        set(_ORT_LIB "${SHERPA_ONNX_ROOT}/lib/onnxruntime.lib")
        set(_SHERPA_ORT_DLL "${SHERPA_ONNX_ROOT}/lib/onnxruntime.dll")
      endif()
      if(EXISTS "${SHERPA_ONNX_ROOT}/lib/onnxruntime_providers_shared.dll")
        set(_SHERPA_ORT_PROVIDERS_DLL "${SHERPA_ONNX_ROOT}/lib/onnxruntime_providers_shared.dll")
      endif()
    endif()
  else()
    find_library(_SHERPA_C_API_LIB NAMES sherpa-onnx-c-api PATHS "${SHERPA_ONNX_ROOT}/lib" NO_DEFAULT_PATH)
    if(_SHERPA_C_API_LIB)
      set(_HAS_SHERPA_ONNX ON)
      find_library(_SHERPA_ORT_LIB NAMES onnxruntime PATHS "${SHERPA_ONNX_ROOT}/lib" NO_DEFAULT_PATH)
      if(_SHERPA_ORT_LIB)
        # Link the exact same libonnxruntime SONAME used by libsherpa-onnx-c-api.so (single ORT instance in process)
        set(_ORT_LIB "${_SHERPA_ORT_LIB}")
      endif()
    endif()
  endif()
endif()
if(_HAS_SHERPA_ONNX)
  message(STATUS "[cpp] Local offline TTS enabled (Kokoro + Matcha) via sherpa-onnx: ${SHERPA_ONNX_ROOT}")
else()
  message(STATUS "[cpp] sherpa-onnx not configured (pass -DSHERPA_ONNX_ROOT=... to enable local Kokoro/Matcha TTS)")
endif()

# Core zero-Python C++20 runtime library
add_library(rwkv_duplex_core STATIC
  src/audio/npz_reader.cpp
  src/audio/kaldi_lfr.cpp
  src/audio/resampler.cpp
  src/audio/sensevoice_frontend.cpp
  src/audio/silero_vad.cpp
  src/config/app_config.cpp
  src/config/downloader.cpp
  src/duplex/arbitrator.cpp
  src/duplex/control_head.cpp
  src/duplex/orchestrator.cpp
  src/duplex/pid_gate.cpp
  src/duplex/state_ring_manager.cpp
  src/duplex/text_chunker.cpp
  src/rwkv/rwkv_engine.cpp
  src/server/http_server.cpp
  src/server/webrtc_session.cpp
  src/speech/edge_tts.cpp
  src/speech/sherpa_tts.cpp
)
if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  set_property(TARGET rwkv_duplex_core PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()

target_include_directories(rwkv_duplex_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${ONNXRUNTIME_ROOT}/include"
)

target_compile_definitions(rwkv_duplex_core PUBLIC
  RWKV_DUPLEX_VERSION="${_RWKV_DUPLEX_VERSION}"
)
if(_RWKV_BACKEND_IS_LIGHTNING)
  target_compile_definitions(rwkv_duplex_core PUBLIC RWKV_USE_LIGHTNING=1)
else()
  target_compile_definitions(rwkv_duplex_core PUBLIC RWKV_USE_INFER4CUDA=1)
endif()
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  target_compile_definitions(rwkv_duplex_core PUBLIC RWKV_USE_HIP=1)
endif()
if(_HAS_SHERPA_ONNX)
  target_compile_definitions(rwkv_duplex_core PUBLIC RWKV_HAS_SHERPA_ONNX=1)
  target_link_libraries(rwkv_duplex_core PUBLIC "${_SHERPA_C_API_LIB}")
endif()

if(WIN32)
  target_compile_definitions(rwkv_duplex_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  target_compile_options(rwkv_duplex_core PUBLIC /utf-8)
  target_compile_options(rwkv_duplex_core PRIVATE /O2 /arch:AVX2)
else()
  target_compile_options(rwkv_duplex_core PRIVATE -O3)
endif()

target_link_libraries(rwkv_duplex_core PUBLIC
  "${_ORT_LIB}"
  Eigen3::Eigen
  nlohmann_json::nlohmann_json
  ${_YAML_CPP_TARGET}
  LibDataChannel::LibDataChannel
  ${_OPUS_TARGET}
  OpenSSL::SSL
  OpenSSL::Crypto
  ZLIB::ZLIB
  ${_JSONCPP_TARGET}
  ${_SQLITE3_TARGET}
)

if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  target_link_libraries(rwkv_duplex_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
  )
endif()

if(_RWKV_PREBUILT_LIB AND EXISTS "${_RWKV_PREBUILT_LIB}")
  message(STATUS "[cpp] Linking prebuilt RWKV backend (${_RWKV_BACKEND_LABEL}): ${_RWKV_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_core PUBLIC "${_RWKV_BACKEND_ROOT}/include")
  if(RWKV_GPU_BACKEND STREQUAL "HIP")
    find_package(hip REQUIRED CONFIG)
    find_package(hipblas REQUIRED CONFIG)
    find_package(hipblaslt REQUIRED CONFIG)
    find_package(hiprand REQUIRED CONFIG)
    target_include_directories(rwkv_duplex_core PUBLIC "${_RWKV_BACKEND_ROOT}/hip/include")
    target_link_libraries(rwkv_duplex_core PUBLIC
      "${_RWKV_PREBUILT_LIB}"
      hip::host
      roc::hipblas
      roc::hipblaslt
      hip::hiprand
    )
  else()
    target_link_libraries(rwkv_duplex_core PUBLIC "${_RWKV_PREBUILT_LIB}")
  endif()
else()
  if(NOT EXISTS "${_RWKV_BACKEND_ROOT}/CMakeLists.txt")
    if(_RWKV_BACKEND_IS_LIGHTNING)
      message(FATAL_ERROR
        "rwkv_lightning_cuda not found at '${_RWKV_BACKEND_ROOT}'. "
        "Run 'git submodule update --init --recursive' (for third_party/rwkv_lightning_cuda), "
        "or pass -DRWKV_LIGHTNING_ROOT=/path/to/rwkv_lightning_cuda, "
        "or pass -DRWKV_USE_LIGHTNING=OFF -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA."
      )
    else()
      message(FATAL_ERROR "RWKV-Infer4CUDA not found at '${_RWKV_BACKEND_ROOT}'")
    endif()
  endif()
  if(_RWKV_BACKEND_IS_LIGHTNING)
    if(RWKV_GPU_BACKEND STREQUAL "HIP")
      enable_language(HIP)
    else()
      enable_language(CUDA)
    endif()
    set(RWKV_GPU_BACKEND "${RWKV_GPU_BACKEND}" CACHE STRING "" FORCE)
    set(RWKV7_FAST_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(RWKV7_STATE_TUNING OFF CACHE BOOL "" FORCE)
    set(RWKV_BUILD_PEFT_MERGE OFF CACHE BOOL "" FORCE)
    add_subdirectory("${_RWKV_BACKEND_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/rwkv_lightning_build" EXCLUDE_FROM_ALL)
  else()
    enable_language(CUDA)
    set(RWKV_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(RWKV_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(RWKV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${_RWKV_BACKEND_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/rwkv_infer_build" EXCLUDE_FROM_ALL)
  endif()
  target_link_libraries(rwkv_duplex_core PUBLIC rwkv::backend)
endif()

# Helper macro to stage runtime DLLs / Linux $ORIGIN/lib RPATH next to any executable
function(rwkv_stage_runtime_libs target_name)
  if(RWKV_GPU_BACKEND STREQUAL "CUDA")
    set_property(TARGET ${target_name} PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  elseif(RWKV_GPU_BACKEND STREQUAL "HIP" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Match rwkv_lightning_cuda Linux HIP link mode so non-PIC static archives link cleanly under Clang/lld.
    target_link_options(${target_name} PRIVATE -no-pie)
  endif()
  if(WIN32)
    if(_SHERPA_ORT_DLL AND EXISTS "${_SHERPA_ORT_DLL}")
      add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_SHERPA_ORT_DLL}" "$<TARGET_FILE_DIR:${target_name}>/onnxruntime.dll"
      )
    elseif(EXISTS "${_ORT_DLL}")
      add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_ORT_DLL}" "$<TARGET_FILE_DIR:${target_name}>/onnxruntime.dll"
      )
    endif()
    if(_SHERPA_ORT_PROVIDERS_DLL AND EXISTS "${_SHERPA_ORT_PROVIDERS_DLL}")
      add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_SHERPA_ORT_PROVIDERS_DLL}" "$<TARGET_FILE_DIR:${target_name}>/onnxruntime_providers_shared.dll"
      )
    endif()
    if(_SHERPA_C_API_DLL AND EXISTS "${_SHERPA_C_API_DLL}")
      add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_SHERPA_C_API_DLL}" "$<TARGET_FILE_DIR:${target_name}>/sherpa-onnx-c-api.dll"
      )
    endif()
    if(RWKV_INFER_RUNTIME_BIN_DIR AND EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}")
      foreach(_dll jsoncpp.dll sqlite3.dll libcrypto-3-x64.dll libssl-3-x64.dll libz.dll)
        if(EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}")
          add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}"
              "$<TARGET_FILE_DIR:${target_name}>/${_dll}"
          )
        endif()
      endforeach()
    endif()
  else()
    set(_ROCM_RPATH "")
    if(RWKV_GPU_BACKEND STREQUAL "HIP")
      set(_ROCM_RPATH ":/opt/rocm/lib")
    endif()
    if(_HAS_SHERPA_ONNX)
      set_target_properties(${target_name} PROPERTIES
        BUILD_RPATH "$ORIGIN:$ORIGIN/lib:${SHERPA_ONNX_ROOT}/lib:${ONNXRUNTIME_ROOT}/lib${_ROCM_RPATH}"
        INSTALL_RPATH "$ORIGIN:$ORIGIN/lib${_ROCM_RPATH}"
      )
    else()
      set_target_properties(${target_name} PROPERTIES
        BUILD_RPATH "$ORIGIN:$ORIGIN/lib:${ONNXRUNTIME_ROOT}/lib${_ROCM_RPATH}"
        INSTALL_RPATH "$ORIGIN:$ORIGIN/lib${_ROCM_RPATH}"
      )
    endif()
  endif()
endfunction()

# Main Zero-Python Cross-Platform Real-Time WebRTC Server executable
add_executable(rwkv-duplex src/main.cpp)
target_link_libraries(rwkv-duplex PRIVATE rwkv_duplex_core)
rwkv_stage_runtime_libs(rwkv-duplex)

# Milestone C1 verification executable: NPZ + KaldiLFR + SenseVoice 4-Header + 44MB L2-Plugin GPU parity!
add_executable(c1_parity_test tests/c1_parity_test.cpp)
target_link_libraries(c1_parity_test PRIVATE rwkv_duplex_core)
rwkv_stage_runtime_libs(c1_parity_test)

# Milestone C2 verification executable: Full-Duplex Orchestrator + Pure C++20 Streaming Edge-TTS + Barge-In Rollback!
add_executable(c2_orchestrator_test tests/c2_orchestrator_test.cpp)
target_link_libraries(c2_orchestrator_test PRIVATE rwkv_duplex_core)
rwkv_stage_runtime_libs(c2_orchestrator_test)

# Milestone C3 verification executable: Native Audio-In Eigen3 Adapter Parity + Local RTX GPU Zero-ASR E2E!
add_executable(c3_native_audio_test tests/c3_native_audio_test.cpp)
target_link_libraries(c3_native_audio_test PRIVATE rwkv_duplex_core)
rwkv_stage_runtime_libs(c3_native_audio_test)

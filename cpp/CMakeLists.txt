cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

set(_RWKV_DUPLEX_VERSION "0.2.0")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION" _RWKV_DUPLEX_VERSION)
  string(STRIP "${_RWKV_DUPLEX_VERSION}" _RWKV_DUPLEX_VERSION)
endif()

# Resolve RWKV-Infer4CUDA & ONNX Runtime SDK paths cleanly on both Windows and Linux
if(DEFINED ENV{RWKV_INFER_ROOT} AND NOT "$ENV{RWKV_INFER_ROOT}" STREQUAL "")
  set(_DEFAULT_RWKV_INFER_ROOT "$ENV{RWKV_INFER_ROOT}")
else()
  get_filename_component(_DEFAULT_RWKV_INFER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../RWKV-Infer4CUDA" ABSOLUTE)
endif()

set(RWKV_INFER_ROOT "${_DEFAULT_RWKV_INFER_ROOT}" CACHE PATH "Path to unmodified RWKV-Infer4CUDA repo")
set(RWKV_INFER_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv_infer_core static lib (.lib / .a)")
set(RWKV_INFER_RUNTIME_BIN_DIR "" CACHE PATH "Optional Windows directory containing runtime DLLs")
set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to prebuilt ONNX Runtime C++ SDK (with include/ and lib/)")

find_package(CUDAToolkit REQUIRED)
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
)
set_property(TARGET rwkv_duplex_core PROPERTY CUDA_RUNTIME_LIBRARY Shared)

target_include_directories(rwkv_duplex_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${ONNXRUNTIME_ROOT}/include"
)

target_compile_definitions(rwkv_duplex_core PUBLIC
  RWKV_DUPLEX_VERSION="${_RWKV_DUPLEX_VERSION}"
)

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
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  ${_JSONCPP_TARGET}
  ${_SQLITE3_TARGET}
)

if(RWKV_INFER_PREBUILT_LIB AND EXISTS "${RWKV_INFER_PREBUILT_LIB}")
  message(STATUS "[cpp] Linking prebuilt rwkv_infer_core: ${RWKV_INFER_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_core PUBLIC "${RWKV_INFER_ROOT}/include")
  target_link_libraries(rwkv_duplex_core PUBLIC "${RWKV_INFER_PREBUILT_LIB}")
else()
  if(NOT EXISTS "${RWKV_INFER_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR "RWKV-Infer4CUDA not found at '${RWKV_INFER_ROOT}'")
  endif()
  enable_language(CUDA)
  set(RWKV_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${RWKV_INFER_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/rwkv_infer_build")
  target_link_libraries(rwkv_duplex_core PUBLIC rwkv::backend)
endif()

# Helper macro to stage runtime DLLs / Linux $ORIGIN/lib RPATH next to any executable
function(rwkv_stage_runtime_libs target_name)
  set_property(TARGET ${target_name} PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  if(WIN32)
    if(EXISTS "${_ORT_DLL}")
      add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_ORT_DLL}" "$<TARGET_FILE_DIR:${target_name}>/onnxruntime.dll"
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
    set_target_properties(${target_name} PROPERTIES
      BUILD_RPATH "$ORIGIN:$ORIGIN/lib:${ONNXRUNTIME_ROOT}/lib"
      INSTALL_RPATH "$ORIGIN:$ORIGIN/lib"
    )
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

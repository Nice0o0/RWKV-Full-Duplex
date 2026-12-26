cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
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
  message(STATUS "[native] RWKV_GPU_BACKEND=HIP requires rwkv_lightning_cuda; automatically enabling RWKV_USE_LIGHTNING")
  set(_RWKV_BACKEND_IS_LIGHTNING ON)
endif()

if(RWKV_GPU_BACKEND STREQUAL "CUDA")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

# Resolve RWKV-Infer4CUDA / rwkv_lightning_cuda paths from cache, env var, or sibling directory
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

set(RWKV_INFER_ROOT "${_DEFAULT_RWKV_INFER_ROOT}" CACHE PATH "Path to RWKV-Infer4CUDA source repository")
set(RWKV_LIGHTNING_ROOT "${_DEFAULT_RWKV_LIGHTNING_ROOT}" CACHE PATH "Path to rwkv_lightning_cuda source repository (used when RWKV_USE_LIGHTNING=ON or RWKV_GPU_BACKEND=HIP)")
set(RWKV_INFER_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv_infer_core / rwkv7_fast_backend_core static library (.lib / .a)")
set(RWKV_LIGHTNING_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv7_fast_backend_core static library (.lib / .a) for rwkv_lightning_cuda")
set(RWKV_INFER_RUNTIME_BIN_DIR "" CACHE PATH "Optional Windows directory containing runtime dependency DLLs")

# Auto-detect Lightning checkout if user passed it via RWKV_INFER_ROOT
if(NOT _RWKV_BACKEND_IS_LIGHTNING
   AND EXISTS "${RWKV_INFER_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp"
   AND NOT EXISTS "${RWKV_INFER_ROOT}/include/rwkv/runtime/model_backend.hpp")
  message(STATUS "[native] Detected rwkv_lightning_cuda layout at RWKV_INFER_ROOT='${RWKV_INFER_ROOT}'; enabling RWKV_USE_LIGHTNING")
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
message(STATUS "[native] RWKV inference backend: ${_RWKV_BACKEND_LABEL} | root=${_RWKV_BACKEND_ROOT}")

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

# JsonCpp & SQLite3: support both vcpkg (Windows) and system packages (Linux)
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

add_library(rwkv_duplex_bridge SHARED
  rwkv_duplex_bridge.cpp
  rwkv_duplex_bridge.h
)

target_compile_definitions(rwkv_duplex_bridge PRIVATE
  RWKV_DUPLEX_BRIDGE_EXPORTS
)
if(_RWKV_BACKEND_IS_LIGHTNING)
  target_compile_definitions(rwkv_duplex_bridge PRIVATE RWKV_USE_LIGHTNING=1)
else()
  target_compile_definitions(rwkv_duplex_bridge PRIVATE RWKV_USE_INFER4CUDA=1)
endif()
if(RWKV_GPU_BACKEND STREQUAL "HIP")
  target_compile_definitions(rwkv_duplex_bridge PRIVATE RWKV_USE_HIP=1)
else()
  set_property(TARGET rwkv_duplex_bridge PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()
if(WIN32)
  target_compile_definitions(rwkv_duplex_bridge PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
  )
endif()

if(_RWKV_PREBUILT_LIB AND EXISTS "${_RWKV_PREBUILT_LIB}")
  message(STATUS "[native] Linking against prebuilt RWKV backend (${_RWKV_BACKEND_LABEL}): ${_RWKV_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_bridge PRIVATE
    "${_RWKV_BACKEND_ROOT}/include"
  )
  if(RWKV_GPU_BACKEND STREQUAL "HIP")
    find_package(hip REQUIRED CONFIG)
    find_package(hipblas REQUIRED CONFIG)
    find_package(hipblaslt REQUIRED CONFIG)
    find_package(hiprand REQUIRED CONFIG)
    target_include_directories(rwkv_duplex_bridge PRIVATE
      "${_RWKV_BACKEND_ROOT}/hip/include"
    )
    target_link_libraries(rwkv_duplex_bridge PRIVATE
      "${_RWKV_PREBUILT_LIB}"
      hip::host
      roc::hipblas
      roc::hipblaslt
      hip::hiprand
      ${_JSONCPP_TARGET}
      ${_SQLITE3_TARGET}
      OpenSSL::Crypto
      ZLIB::ZLIB
    )
  else()
    target_link_libraries(rwkv_duplex_bridge PRIVATE
      "${_RWKV_PREBUILT_LIB}"
      CUDA::cudart
      CUDA::cublas
      CUDA::cublasLt
      ${_JSONCPP_TARGET}
      ${_SQLITE3_TARGET}
      OpenSSL::Crypto
      ZLIB::ZLIB
    )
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
      message(FATAL_ERROR
        "RWKV-Infer4CUDA not found at '${_RWKV_BACKEND_ROOT}'. "
        "Clone https://github.com/Nice0o0/RWKV-Infer4CUDA and pass -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA "
        "(or set RWKV_INFER_ROOT env var), or supply -DRWKV_INFER_PREBUILT_LIB=/path/to/rwkv_infer_core.lib."
      )
    endif()
  endif()
  message(STATUS "[native] Building rwkv::backend (${_RWKV_BACKEND_LABEL}) from ${_RWKV_BACKEND_ROOT}")
  # Static backend objects must be position-independent to link into the shared bridge library on Linux.
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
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
  target_link_libraries(rwkv_duplex_bridge PRIVATE rwkv::backend)
  if(RWKV_GPU_BACKEND STREQUAL "CUDA")
    target_link_libraries(rwkv_duplex_bridge PRIVATE CUDA::cudart)
  endif()
endif()

if(WIN32 AND RWKV_INFER_RUNTIME_BIN_DIR AND EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}")
  foreach(_dll jsoncpp.dll sqlite3.dll libcrypto-3-x64.dll libz.dll)
    if(EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}")
      add_custom_command(TARGET rwkv_duplex_bridge POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}"
          "$<TARGET_FILE_DIR:rwkv_duplex_bridge>/${_dll}"
      )
    endif()
  endforeach()
endif()

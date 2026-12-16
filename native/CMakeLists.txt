cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(RWKV_INFER_ROOT "G:/RWKV-Infra/RWKV-Infer4CUDA" CACHE PATH "Path to RWKV-Infer4CUDA source repo")
set(RWKV_INFER_PREBUILT_LIB "G:/RWKV-Infra/RWKV-Infer4CUDA/build_sm120/src/Release/rwkv_infer_core.lib" CACHE FILEPATH "Optional prebuilt rwkv_infer_core.lib")
set(RWKV_INFER_RUNTIME_BIN_DIR "G:/RWKV-Infra/RWKV-Infer4CUDA/build_sm120/Release" CACHE PATH "Directory containing runtime dependency DLLs")

find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(jsoncpp CONFIG REQUIRED)
find_package(unofficial-sqlite3 CONFIG REQUIRED)
find_package(ZLIB REQUIRED)

add_library(rwkv_duplex_bridge SHARED
  rwkv_duplex_bridge.cpp
  rwkv_duplex_bridge.h
)

target_compile_definitions(rwkv_duplex_bridge PRIVATE
  RWKV_DUPLEX_BRIDGE_EXPORTS
  NOMINMAX
  WIN32_LEAN_AND_MEAN
)

if(EXISTS "${RWKV_INFER_PREBUILT_LIB}")
  message(STATUS "Linking against prebuilt rwkv_infer_core: ${RWKV_INFER_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_bridge PRIVATE
    "${RWKV_INFER_ROOT}/include"
  )
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    "${RWKV_INFER_PREBUILT_LIB}"
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    JsonCpp::JsonCpp
    unofficial::sqlite3::sqlite3
    OpenSSL::Crypto
    ZLIB::ZLIB
  )
else()
  message(STATUS "Prebuilt lib not found, building rwkv::backend from ${RWKV_INFER_ROOT}")
  enable_language(CUDA)
  set(RWKV_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${RWKV_INFER_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/rwkv_infer_build")
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    rwkv::backend
    CUDA::cudart
  )
endif()

if(WIN32 AND EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}")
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

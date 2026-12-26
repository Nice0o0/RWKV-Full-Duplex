# =============================================================================
# RWKV-Full-Duplex — Pure C++20 Zero-Python Multi-Stage CUDA Runtime Image
# Final runtime image contains ZERO Python, ZERO PyTorch, ZERO nvcc!
# =============================================================================

ARG CUDA_VERSION=12.9.0
ARG UBUNTU_VERSION=22.04
ARG CMAKE_VERSION=3.31.6
ARG ORT_VERSION=1.20.1
ARG SHERPA_VERSION=2.0.4
ARG LIBDATACHANNEL_TAG=v0.24.9
ARG RWKV_USE_LIGHTNING=OFF
ARG RWKV_LIGHTNING_REPO=https://github.com/Alic-Li/rwkv_lightning_cuda.git
ARG RWKV_INFER_REPO=https://github.com/Nice0o0/RWKV-Infer4CUDA.git
ARG CUDA_ARCHS="75;80;86;89;90;100;120"
ARG BUILD_JOBS=2

# -----------------------------------------------------------------------------
# Stage 1: C++20 + CUDA Builder
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG CMAKE_VERSION
ARG ORT_VERSION
ARG SHERPA_VERSION
ARG LIBDATACHANNEL_TAG
ARG RWKV_USE_LIGHTNING
ARG RWKV_LIGHTNING_REPO
ARG RWKV_INFER_REPO
ARG CUDA_ARCHS
ARG BUILD_JOBS

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ninja-build git curl bzip2 ca-certificates pkg-config \
    libssl-dev zlib1g-dev libeigen3-dev nlohmann-json3-dev libyaml-cpp-dev \
    libopus-dev libjsoncpp-dev libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install CMake >= 3.24 (Ubuntu 22.04 apt ships 3.22; keeps glibc 2.35 for broad Linux compatibility)
RUN curl -fSL "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz" \
    | tar -xz --strip-components=1 -C /usr/local

# Install ONNX Runtime C++ headers/SDK + sherpa-onnx C API shared libs (Kokoro + Matcha local TTS)
RUN mkdir -p /opt && \
    curl -fSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    | tar -xz -C /opt && \
    mv "/opt/onnxruntime-linux-x64-${ORT_VERSION}" /opt/onnxruntime && \
    curl -fSL "https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VERSION}/sherpa-onnx-v${SHERPA_VERSION}-linux-x64-shared-lib.tar.bz2" \
    | tar -xj -C /opt && \
    mv "/opt/sherpa-onnx-v${SHERPA_VERSION}-linux-x64-shared-lib" /opt/sherpa-onnx

# Build libdatachannel (SRTP + Media + WebSocket)
RUN git clone --depth 1 --branch "${LIBDATACHANNEL_TAG}" --recursive https://github.com/paullouisageneau/libdatachannel.git /tmp/libdatachannel && \
    cmake -S /tmp/libdatachannel -B /tmp/libdatachannel/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DNO_EXAMPLES=ON -DNO_TESTS=ON -DNO_MEDIA=OFF -DNO_WEBSOCKET=OFF && \
    cmake --build /tmp/libdatachannel/build -j"$(nproc)" && \
    cmake --install /tmp/libdatachannel/build && \
    ldconfig && rm -rf /tmp/libdatachannel

# Copy RWKV-Full-Duplex repo + pinned rwkv_lightning_cuda git submodule
WORKDIR /src/RWKV-Full-Duplex
COPY third_party ./third_party
RUN if [ "${RWKV_USE_LIGHTNING}" = "ON" ]; then \
      if [ -f third_party/rwkv_lightning_cuda/CMakeLists.txt ]; then \
        echo "[docker] Using pinned git submodule third_party/rwkv_lightning_cuda"; \
      else \
        echo "[docker] Submodule not initialized locally; cloning ${RWKV_LIGHTNING_REPO}..."; \
        rm -rf third_party/rwkv_lightning_cuda && \
        git clone --depth 1 "${RWKV_LIGHTNING_REPO}" third_party/rwkv_lightning_cuda; \
      fi; \
    else \
      git clone --depth 1 "${RWKV_INFER_REPO}" /src/RWKV-Infer4CUDA; \
    fi

COPY cpp ./cpp
COPY web ./web
COPY assets ./assets
COPY configs ./configs
COPY VERSION ./VERSION
COPY LICENSE ./LICENSE
COPY scripts/package_cpp_linux.sh ./scripts/package_cpp_linux.sh

RUN if [ "${RWKV_USE_LIGHTNING}" = "ON" ]; then \
      BACKEND_ARGS="-DRWKV_USE_LIGHTNING=ON -DRWKV_LIGHTNING_ROOT=/src/RWKV-Full-Duplex/third_party/rwkv_lightning_cuda"; \
    else \
      BACKEND_ARGS="-DRWKV_USE_LIGHTNING=OFF -DRWKV_INFER_ROOT=/src/RWKV-Infer4CUDA"; \
    fi && \
    cmake -S cpp -B cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      ${BACKEND_ARGS} \
      -DONNXRUNTIME_ROOT=/opt/onnxruntime \
      -DSHERPA_ONNX_ROOT=/opt/sherpa-onnx && \
    cmake --build cpp/build --target rwkv-duplex -j"${BUILD_JOBS}" && \
    ONNXRUNTIME_ROOT=/opt/onnxruntime SHERPA_ONNX_ROOT=/opt/sherpa-onnx bash scripts/package_cpp_linux.sh /src/RWKV-Full-Duplex/cpp/build /opt/rwkv-duplex-linux-x64 && \
    env -u LD_LIBRARY_PATH /opt/rwkv-duplex-linux-x64/rwkv-duplex --help

# -----------------------------------------------------------------------------
# Stage 2: Minimal Zero-Python CUDA Runtime Image
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /opt/rwkv-duplex-linux-x64 /app

EXPOSE 8765
VOLUME ["/app/models", "/app/checkpoints"]

ENTRYPOINT ["/app/rwkv-duplex"]
CMD ["--config", "configs/phase2_native_audio.yaml", "--host", "0.0.0.0", "--port", "8765"]

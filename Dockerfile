# =============================================================================
# RWKV-Full-Duplex — Pure C++20 Zero-Python Multi-Stage CUDA Runtime Image
# Final runtime image contains ZERO Python, ZERO PyTorch, ZERO nvcc!
# =============================================================================

ARG CUDA_VERSION=12.4.1
ARG UBUNTU_VERSION=22.04
ARG ORT_VERSION=1.20.1
ARG RWKV_INFER_REPO=https://github.com/Nice0o0/RWKV-Infer4CUDA.git
ARG CUDA_ARCHS="80;86;89;90"

# -----------------------------------------------------------------------------
# Stage 1: C++20 + CUDA Builder
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG ORT_VERSION
ARG RWKV_INFER_REPO
ARG CUDA_ARCHS

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git curl ca-certificates pkg-config \
    libssl-dev zlib1g-dev libeigen3-dev nlohmann-json3-dev libyaml-cpp-dev \
    libopus-dev libjsoncpp-dev libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

# Install ONNX Runtime C++ SDK
RUN mkdir -p /opt && \
    curl -fSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz" \
    | tar -xz -C /opt && \
    mv "/opt/onnxruntime-linux-x64-${ORT_VERSION}" /opt/onnxruntime

# Build libdatachannel (SRTP + Media + WebSocket)
RUN git clone --depth 1 --branch v0.22.5 --recursive https://github.com/paullouisageneau/libdatachannel.git /tmp/libdatachannel && \
    cmake -S /tmp/libdatachannel -B /tmp/libdatachannel/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local \
      -DNO_EXAMPLES=ON -DNO_TESTS=ON -DNO_MEDIA=OFF -DNO_WEBSOCKET=OFF && \
    cmake --build /tmp/libdatachannel/build -j"$(nproc)" && \
    cmake --install /tmp/libdatachannel/build && \
    ldconfig && rm -rf /tmp/libdatachannel

# Clone unmodified RWKV-Infer4CUDA
RUN git clone --depth 1 "${RWKV_INFER_REPO}" /src/RWKV-Infer4CUDA

# Copy RWKV-Full-Duplex repo and build pure C++20 rwkv-duplex binary
WORKDIR /src/RWKV-Full-Duplex
COPY cpp ./cpp
COPY web ./web
COPY assets ./assets
COPY configs ./configs
COPY scripts/package_cpp_linux.sh ./scripts/package_cpp_linux.sh

RUN cmake -S cpp -B cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DRWKV_INFER_ROOT=/src/RWKV-Infer4CUDA \
      -DONNXRUNTIME_ROOT=/opt/onnxruntime && \
    cmake --build cpp/build --target rwkv-duplex -j"$(nproc)" && \
    ONNXRUNTIME_ROOT=/opt/onnxruntime bash scripts/package_cpp_linux.sh /src/RWKV-Full-Duplex/cpp/build /opt/rwkv-duplex

# -----------------------------------------------------------------------------
# Stage 2: Minimal Zero-Python CUDA Runtime Image
# -----------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 zlib1g \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /opt/rwkv-duplex /app

EXPOSE 8765
VOLUME ["/app/models", "/app/checkpoints"]

ENTRYPOINT ["/app/rwkv-duplex"]
CMD ["--config", "configs/phase2_plugin.yaml", "--host", "0.0.0.0", "--port", "8765"]

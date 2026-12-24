#!/usr/bin/env bash
set -euo pipefail

# Packages a self-contained, Zero-Python Linux x64 portable archive of rwkv-duplex
# using $ORIGIN/lib RPATH so end users only need an NVIDIA driver (no Python, no CUDA Toolkit).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/cpp/build}"
OUT_DIR="${2:-${REPO_ROOT}/release/rwkv-duplex-linux-x64}"
ORT_ROOT="${ONNXRUNTIME_ROOT:-/opt/onnxruntime}"
SHERPA_ROOT="${SHERPA_ONNX_ROOT:-/opt/sherpa-onnx}"

EXE_PATH="${BUILD_DIR}/rwkv-duplex"
if [[ ! -f "${EXE_PATH}" ]]; then
  echo "[error] rwkv-duplex binary not found at ${EXE_PATH}" >&2
  exit 1
fi

echo "[package] Staging Zero-Python Linux portable bundle -> ${OUT_DIR}"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/lib" "${OUT_DIR}/assets" "${OUT_DIR}/configs" "${OUT_DIR}/models"

cp "${EXE_PATH}" "${OUT_DIR}/rwkv-duplex"
chmod +x "${OUT_DIR}/rwkv-duplex"

# Copy non-system shared libraries (CUDA runtime, cuBLAS, ONNX Runtime, libdatachannel, opus, yaml-cpp, jsoncpp)
ldd "${EXE_PATH}" | awk '/=> \// { print $3 }' | while read -r lib; do
  base="$(basename "${lib}")"
  case "${base}" in
    libc.so*|libm.so*|libdl.so*|librt.so*|libpthread.so*|libresolv.so*|libnss_*.so*|libgcc_s.so*|libstdc++.so*|libcuda.so*|ld-linux*)
      # Keep glibc / libstdc++ / host NVIDIA driver libcuda.so from host OS
      continue
      ;;
    *)
      cp -L "${lib}" "${OUT_DIR}/lib/" || true
      ;;
  esac
done

# Ensure sherpa-onnx C API & matching ONNX Runtime shared libs are bundled
if [[ -d "${SHERPA_ROOT}/lib" ]]; then
  cp -a "${SHERPA_ROOT}/lib/"libsherpa-onnx-c-api.so* "${OUT_DIR}/lib/" 2>/dev/null || true
  cp -a "${SHERPA_ROOT}/lib/"libonnxruntime*.so* "${OUT_DIR}/lib/" 2>/dev/null || true
elif [[ -d "${ORT_ROOT}/lib" ]]; then
  cp -a "${ORT_ROOT}/lib/"libonnxruntime.so* "${OUT_DIR}/lib/" 2>/dev/null || true
fi

cp -r "${REPO_ROOT}/web" "${OUT_DIR}/web"
cp "${REPO_ROOT}/assets/rwkv_vocab_v20230424.txt" "${OUT_DIR}/assets/"
for cfg in phase2_plugin.yaml phase2_native_audio.yaml phase2_l2.yaml default.yaml local.example.yaml; do
  [[ -f "${REPO_ROOT}/configs/${cfg}" ]] && cp "${REPO_ROOT}/configs/${cfg}" "${OUT_DIR}/configs/"
done
[[ -f "${REPO_ROOT}/LICENSE" ]] && cp "${REPO_ROOT}/LICENSE" "${OUT_DIR}/"
[[ -f "${REPO_ROOT}/models/silero_vad.onnx" ]] && cp "${REPO_ROOT}/models/silero_vad.onnx" "${OUT_DIR}/models/"

cat > "${OUT_DIR}/start_duplex.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f "checkpoints/g1n-2.9b-l2-plugin/local_bundle/ctrl_head.npz" ]]; then
  echo "[1/2] Downloading 44MB L2-Plugin + SenseVoice ONNX..."
  ./rwkv-duplex --download-plugin
fi
echo "[2/2] Starting server... Open http://127.0.0.1:8765 in Chrome/Edge!"
exec ./rwkv-duplex --config configs/phase2_plugin.yaml "$@"
EOF
chmod +x "${OUT_DIR}/start_duplex.sh"

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "${OUT_DIR}")" "$(basename "${OUT_DIR}")"
echo "[package] Created ${OUT_DIR}.tar.gz ($(du -sh "${OUT_DIR}.tar.gz" | awk '{print $1}'))"

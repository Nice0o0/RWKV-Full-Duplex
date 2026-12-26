<#
.SYNOPSIS
  Packages a 100% self-contained, Zero-Python Windows portable release of rwkv-duplex.exe.
  End users only need an NVIDIA GPU driver (no Python, no PyTorch, no CUDA Toolkit, no vcpkg).

.EXAMPLE
  .\scripts\package_cpp_win.ps1
  .\scripts\package_cpp_win.ps1 -Zip
#>
param(
  [string]$BuildDir = "",
  [string]$OutDir = "",
  [string]$OnnxRuntimeRoot = "",
  [string]$SherpaOnnxRoot = "",
  [string]$VcpkgBinDir = "",
  [string]$InferBinDir = "",
  [switch]$Zip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $BuildDir) {
  $candRelease = Join-Path $RepoRoot "cpp\build\Release"
  $candNinja = Join-Path $RepoRoot "cpp\build"
  if (Test-Path (Join-Path $candRelease "rwkv-duplex.exe")) {
    $BuildDir = $candRelease
  } else {
    $BuildDir = $candNinja
  }
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "release\rwkv-duplex-win-x64"
}
if (-not $OnnxRuntimeRoot -and $env:ONNXRUNTIME_ROOT) {
  $OnnxRuntimeRoot = $env:ONNXRUNTIME_ROOT
}
if (-not $SherpaOnnxRoot -and $env:SHERPA_ONNX_ROOT) {
  $SherpaOnnxRoot = $env:SHERPA_ONNX_ROOT
}
if (-not $VcpkgBinDir) {
  $vcpkgCandidates = @(
    (Join-Path $BuildDir "vcpkg_installed\x64-windows\bin"),
    (Join-Path $RepoRoot "cpp\build\vcpkg_installed\x64-windows\bin"),
    $(if ($env:VCPKG_ROOT) { Join-Path $env:VCPKG_ROOT "installed\x64-windows\bin" }),
    $(if ($env:VCPKG_INSTALLATION_ROOT) { Join-Path $env:VCPKG_INSTALLATION_ROOT "installed\x64-windows\bin" })
  ) | Where-Object { $_ -and (Test-Path $_) }
  if ($vcpkgCandidates) {
    $VcpkgBinDir = $vcpkgCandidates[0]
  }
}
if (-not $InferBinDir -and $env:RWKV_INFER_RUNTIME_BIN_DIR) {
  $InferBinDir = $env:RWKV_INFER_RUNTIME_BIN_DIR
}

Write-Host "[package] Staging Zero-Python portable bundle -> $OutDir" -ForegroundColor Cyan
if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# 1. Core executable + staged DLLs from CMake build directory
$ExePath = Join-Path $BuildDir "rwkv-duplex.exe"
if (-not (Test-Path $ExePath)) {
  throw "rwkv-duplex.exe not found at $ExePath. Build it first with CMake."
}
Copy-Item $ExePath $OutDir
Get-ChildItem -Path $BuildDir -Filter "*.dll" -ErrorAction SilentlyContinue | Copy-Item -Destination $OutDir -Force

# 2. Ensure all vcpkg & ONNX Runtime dependency DLLs are present
if ($VcpkgBinDir -and ($VcpkgBinDir -like "*vcpkg_installed*") -and (Test-Path $VcpkgBinDir)) {
  # Dedicated manifest tree: bundle all runtime DLLs built for this target
  Get-ChildItem -Path $VcpkgBinDir -Filter "*.dll" -ErrorAction SilentlyContinue | Copy-Item -Destination $OutDir -Force
}

$ExtraDllDirs = @(
  $(if ($SherpaOnnxRoot) { Join-Path $SherpaOnnxRoot "lib" }),
  $VcpkgBinDir,
  $InferBinDir,
  $(if ($OnnxRuntimeRoot) { Join-Path $OnnxRuntimeRoot "lib" })
) | Where-Object { $_ -and (Test-Path $_) }

$NeededDlls = @(
  "sherpa-onnx-c-api.dll",
  "onnxruntime.dll",
  "onnxruntime_providers_shared.dll",
  "datachannel.dll", "juice.dll", "srtp2.dll", "usrsctp.dll", "opus.dll",
  "yaml-cpp.dll", "jsoncpp.dll", "sqlite3.dll",
  "libssl-3-x64.dll", "libcrypto-3-x64.dll", "zlib1.dll", "libz.dll"
)
foreach ($dll in $NeededDlls) {
  if (Test-Path (Join-Path $OutDir $dll)) { continue }
  foreach ($d in $ExtraDllDirs) {
    $cand = Join-Path $d $dll
    if (Test-Path $cand) {
      Copy-Item $cand $OutDir -Force
      break
    }
  }
}

# Ensure sherpa-onnx's matching onnxruntime.dll overrides any older build-dir ORT DLL
if ($SherpaOnnxRoot) {
  $sherpaLib = Join-Path $SherpaOnnxRoot "lib"
  foreach ($sdll in @("sherpa-onnx-c-api.dll", "onnxruntime.dll", "onnxruntime_providers_shared.dll")) {
    $src = Join-Path $sherpaLib $sdll
    if (Test-Path $src) { Copy-Item $src $OutDir -Force }
  }
}

# 3. Bundle CUDA Runtime + cuBLAS DLLs so end users NEVER need CUDA Toolkit installed!
$CudaBin = $null
if ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH "bin"))) {
  $CudaBin = Join-Path $env:CUDA_PATH "bin"
} else {
  $CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
  if (Test-Path $CudaRoot) {
    $latest = Get-ChildItem $CudaRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($latest) { $CudaBin = Join-Path $latest.FullName "bin" }
  }
}
if ($CudaBin) {
  # CUDA 12 puts DLLs in bin\, CUDA 13 puts them in bin\x64\
  $CudaSearchDirs = @($CudaBin, (Join-Path $CudaBin "x64"))
  $CudaPatterns = @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")
  foreach ($pat in $CudaPatterns) {
    foreach ($sd in $CudaSearchDirs) {
      if (-not (Test-Path $sd)) { continue }
      $found = Get-ChildItem -Path $sd -Filter $pat -ErrorAction SilentlyContinue
      if ($found) {
        $found | Copy-Item -Destination $OutDir -Force
        break
      }
    }
  }
  Write-Host "[package] Bundled CUDA runtime DLLs from $CudaBin" -ForegroundColor Green
} else {
  Write-Warning "CUDA Toolkit bin directory not found; cudart64/cublas64 not bundled."
}

# 4. Bundle MSVC redistributable CRT DLLs (for clean Windows machines without VC++ Redist)
$bundledCrt = $false
if ($env:VCToolsRedistDir) {
  $redistX64 = Join-Path $env:VCToolsRedistDir "x64"
  if (Test-Path $redistX64) {
    $crtDlls = Get-ChildItem -Path (Join-Path $redistX64 "Microsoft.VC*.CRT") -Filter "*.dll" -ErrorAction SilentlyContinue
    if ($crtDlls) {
      $crtDlls | Copy-Item -Destination $OutDir -Force
      $bundledCrt = $true
      Write-Host "[package] Bundled MSVC CRT DLLs from $redistX64" -ForegroundColor Green
    }
  }
}
if (-not $bundledCrt) {
  $Sys32 = "$env:SystemRoot\System32"
  foreach ($vc in @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "concrt140.dll")) {
    $src = Join-Path $Sys32 $vc
    if (Test-Path $src) { Copy-Item $src $OutDir -Force }
  }
}

# 5. Copy web UI, vocab asset, clean YAML configs (never copying machine-local *.local.yaml!)
Copy-Item (Join-Path $RepoRoot "web") (Join-Path $OutDir "web") -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "assets") | Out-Null
Copy-Item (Join-Path $RepoRoot "assets\rwkv_vocab_v20230424.txt") (Join-Path $OutDir "assets") -Force
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "configs") | Out-Null
foreach ($cfg in @("phase2_plugin.yaml", "phase2_native_audio.yaml", "phase2_l2.yaml", "default.yaml", "local.example.yaml")) {
  $src = Join-Path $RepoRoot "configs\$cfg"
  if (Test-Path $src) { Copy-Item $src (Join-Path $OutDir "configs") -Force }
}
$LicenseFile = Join-Path $RepoRoot "LICENSE"
if (Test-Path $LicenseFile) { Copy-Item $LicenseFile $OutDir -Force }
New-Item -ItemType Directory -Force -Path (Join-Path $OutDir "models") | Out-Null

# Bundle Silero VAD ONNX (only 2.2 MB) if present locally so offline VAD works immediately
$SileroLocal = Join-Path $RepoRoot "models\silero_vad.onnx"
if (Test-Path $SileroLocal) {
  Copy-Item $SileroLocal (Join-Path $OutDir "models\silero_vad.onnx") -Force
}

# 6. Double-click friendly Windows launcher batch script
$BatContent = @"
@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================
echo  RWKV-Full-Duplex (Pure C++20 Zero-Python WebRTC Server)
echo ============================================================
echo.
if not exist "checkpoints\g1n-2.9b-l2-plugin\local_bundle\ctrl_head.npz" (
  echo [1/2] Downloading 44MB 360ms control branch + SenseVoice ONNX + Silero VAD...
  rwkv-duplex.exe --download-plugin
  echo.
)
set "DEFAULT_CFG=configs\phase2_plugin.yaml"
if exist "checkpoints\g1n-2.9b-native-audio\native_audio_adapter.npz" (
  set "DEFAULT_CFG=configs\phase2_native_audio.yaml"
)
echo [2/2] Starting server (%DEFAULT_CFG%)... Open http://127.0.0.1:8765 in Chrome/Edge!
rwkv-duplex.exe --config "%DEFAULT_CFG%" %*
pause
"@
Set-Content -Path (Join-Path $OutDir "start_duplex.bat") -Value $BatContent -Encoding UTF8

# Summary
$TotalBytes = (Get-ChildItem -Path $OutDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$TotalMB = [math]::Round($TotalBytes / 1MB, 1)
$DllList = (Get-ChildItem -Path $OutDir -Filter "*.dll" | Select-Object -ExpandProperty Name) -join ", "
Write-Host "[package] Done! Output: $OutDir ($TotalMB MB)" -ForegroundColor Green
Write-Host "[package] Bundled DLLs: $DllList"

if ($Zip) {
  $ZipPath = "$OutDir.zip"
  if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
  Compress-Archive -Path $OutDir -DestinationPath $ZipPath -CompressionLevel Optimal
  $ZipMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
  Write-Host "[package] Created archive: $ZipPath ($ZipMB MB)" -ForegroundColor Green
}

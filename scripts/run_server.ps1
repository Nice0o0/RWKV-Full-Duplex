param(
    [string]$Config = "configs/default.yaml",
    [string]$BindHost = "",
    [int]$Port = 0,
    [switch]$Mock
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# Keep temp files on G: if C: is low on free disk space
if (Test-Path "G:\Temp") {
    $env:TEMP = "G:\Temp"
    $env:TMP = "G:\Temp"
}

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Virtual environment not found at $Python"
}

$ArgsList = @("-m", "rwkv_duplex.server.app", "--config", $Config)
if ($BindHost -ne "") { $ArgsList += @("--host", $BindHost) }
if ($Port -gt 0) { $ArgsList += @("--port", "$Port") }
if ($Mock) { $ArgsList += "--mock" }

Write-Host "Starting RWKV-Full-Duplex WebRTC server..." -ForegroundColor Cyan
& $Python @ArgsList

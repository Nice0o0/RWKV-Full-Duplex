param(
    [string]$Proxy = "http://127.0.0.1:7890"
)

$ErrorActionPreference = "Stop"
$ColabExe = "G:\tools\uv-bin\colab.exe"
if (-not (Test-Path $ColabExe)) {
    throw "colab.exe not found at $ColabExe"
}

if ($Proxy -ne "") {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
}

Write-Host "Opening Google OAuth2 login / checking Colab Compute Units..." -ForegroundColor Cyan
& $ColabExe usage
Write-Host ""
& $ColabExe sessions

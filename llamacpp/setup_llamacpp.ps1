# One-time setup for the llama.cpp sub-project: portable GCC (w64devkit) + llama.cpp source, both into third_party/.
# Usage:  powershell -ExecutionPolicy Bypass -File llamacpp\setup_llamacpp.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$third = Join-Path $root "third_party"
New-Item -ItemType Directory -Force $third | Out-Null
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = "SilentlyContinue"

# 1) portable GCC: llama.cpp needs a newer C/C++ compiler than old Visual Studio versions provide
$devkit = Join-Path $third "w64devkit"
if (-not (Test-Path (Join-Path $devkit "bin\g++.exe"))) {
    $v = "2.12.1"
    $exe = Join-Path $third "w64devkit-setup.exe"
    Write-Host "Downloading w64devkit $v (about 66 MB)..."
    Invoke-WebRequest "https://github.com/skeeto/w64devkit/releases/download/v$v/w64devkit-x64-$v.7z.exe" -OutFile $exe
    & $exe "-o$third" -y | Out-Null
    Remove-Item $exe
} else { Write-Host "w64devkit already present." }
& (Join-Path $devkit "bin\g++.exe") --version | Select-Object -First 1

# 2) llama.cpp source (shallow clone; the newest version is used, see llamacpp\README.md if the API changed)
$llama = Join-Path $third "llama.cpp"
if (-not (Test-Path (Join-Path $llama "CMakeLists.txt"))) {
    Write-Host "Cloning llama.cpp (about 250 MB)..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $llama
} else { Write-Host "llama.cpp already present." }
Write-Host "Setup done. Next: llamacpp\build_llamacpp.bat"

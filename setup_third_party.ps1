# Downloads the ONNX Runtime C++ SDK (CPU) into third_party/onnxruntime and applies the VS2017 compatibility patch.
# Usage:  powershell -ExecutionPolicy Bypass -File setup_third_party.ps1 [-Version 1.23.2]
param([string]$Version = "1.23.2")

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$dest = Join-Path $root "third_party\onnxruntime"
if (Test-Path $dest) { Write-Host "third_party\onnxruntime already exists - nothing to do."; exit 0 }

[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = "SilentlyContinue"
$zip = Join-Path $root "third_party\ort.zip"
$url = "https://github.com/microsoft/onnxruntime/releases/download/v$Version/onnxruntime-win-x64-$Version.zip"
Write-Host "Downloading $url"
Invoke-WebRequest $url -OutFile $zip
Expand-Archive $zip -DestinationPath (Join-Path $root "third_party") -Force
Remove-Item $zip
Rename-Item (Join-Path $root "third_party\onnxruntime-win-x64-$Version") "onnxruntime"

# VS2017 (MSVC 14.16) cannot compile these constexpr constructors; newer compilers do not need this patch.
$hdr = Join-Path $dest "include\onnxruntime_cxx_api.h"
$text = Get-Content $hdr -Raw
$text = $text -replace "constexpr explicit Float16_t\(", "explicit Float16_t(" `
                -replace "constexpr static Float16_t FromBits", "static Float16_t FromBits" `
                -replace "constexpr explicit BFloat16_t\(", "explicit BFloat16_t(" `
                -replace "static constexpr BFloat16_t FromBits", "static BFloat16_t FromBits"
Set-Content $hdr $text -NoNewline
Write-Host "Done. For GPU use the onnxruntime-win-x64-gpu SDK instead and pass --cuda."

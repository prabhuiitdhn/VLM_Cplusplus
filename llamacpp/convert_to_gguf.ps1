# Creates the GGUF model files for llama.cpp from the SmolVLM weights that are already in this repo (no download needed).
# Needs a Python with: torch, transformers, numpy, sentencepiece   (any recent Python; pass its path with -Python)
# Usage:  powershell -ExecutionPolicy Bypass -File llamacpp\convert_to_gguf.ps1 [-Python python]
# Output: models\SmolVLM-256M-Instruct-GGUF\  SmolVLM-256M-Instruct-{f16,Q8_0,Q4_K_M}.gguf  and  mmproj-SmolVLM-256M-Instruct-f16.gguf
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$root  = Split-Path $PSScriptRoot -Parent
$llama = Join-Path $root "third_party\llama.cpp"
$src   = Join-Path $root "models\SmolVLM-256M-Instruct"
$work  = Join-Path $root "workdir\hf_smolvlm"
$out   = Join-Path $root "models\SmolVLM-256M-Instruct-GGUF"
$quant = Join-Path $root "build-llamacpp\llama\bin\llama-quantize.exe"
if (-not (Test-Path (Join-Path $llama "convert_hf_to_gguf.py"))) { throw "Run llamacpp\setup_llamacpp.ps1 first." }
if (-not (Test-Path $quant)) { throw "Run llamacpp\build_llamacpp.bat first (it builds llama-quantize)." }
New-Item -ItemType Directory -Force $work, $out | Out-Null

# the converter wants config + tokenizer + model.safetensors in ONE folder
Get-ChildItem $src -File | Where-Object { $_.Name -match '\.(json|txt)$' } | Copy-Item -Destination $work -Force
$weights = Join-Path $src "onnx\model.safetensors"
if (-not (Test-Path $weights)) { $weights = Join-Path $src "model.safetensors" }
$link = Join-Path $work "model.safetensors"
if (-not (Test-Path $link)) {
    try { New-Item -ItemType HardLink -Path $link -Target $weights | Out-Null } catch { Copy-Item $weights $link }
}

# llama.cpp's converter references newer torch dtypes; they are only placeholders for fp16/bf16 weights, so supply them if missing
$env:PYTHONPATH = Join-Path $llama "gguf-py"
$shim = "import sys, torch, runpy; [setattr(torch, n, object()) for n in ('float8_e4m3fn','float8_e5m2','float8_e8m0fnu','float8_e4m3fnuz','float8_e5m2fnuz','uint16','uint32','uint64') if not hasattr(torch, n)]; sys.argv=['convert_hf_to_gguf.py']+sys.argv[1:]; runpy.run_path('convert_hf_to_gguf.py', run_name='__main__')"
Push-Location $llama
try {
    Write-Host "== text model (f16)"
    & $Python -c $shim $work --outfile (Join-Path $out "SmolVLM-256M-Instruct-f16.gguf") --outtype f16
    Write-Host "== vision projector (mmproj)"
    $mm = Join-Path $out "mmproj-SmolVLM-256M-Instruct-f16.gguf"
    & $Python -c $shim $work --outfile $mm --outtype f16 --mmproj
    # some converter versions add the "mmproj-" prefix to the name, some do not
    $plain = Join-Path $out "SmolVLM-256M-Instruct-f16.gguf"
    if (-not (Test-Path $mm) -and (Test-Path (Join-Path $out "mmproj-mmproj-SmolVLM-256M-Instruct-f16.gguf"))) {
        Move-Item (Join-Path $out "mmproj-mmproj-SmolVLM-256M-Instruct-f16.gguf") $mm
    }
} finally { Pop-Location }

Write-Host "== quantizing the text model"
& $quant (Join-Path $out "SmolVLM-256M-Instruct-f16.gguf") (Join-Path $out "SmolVLM-256M-Instruct-Q8_0.gguf") Q8_0
& $quant (Join-Path $out "SmolVLM-256M-Instruct-f16.gguf") (Join-Path $out "SmolVLM-256M-Instruct-Q4_K_M.gguf") Q4_K_M
Get-ChildItem $out | Select-Object Name, @{n='MB';e={[math]::Round($_.Length/1MB,1)}}

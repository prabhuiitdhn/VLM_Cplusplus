# Regenerates every .bin in this folder: the inputs of the three ONNX models (e.g. for the ONNX -> flexibin conversion).
# Run from anywhere:   powershell -ExecutionPolicy Bypass -File input_bin_images_amba\generate_all.ps1 [-Prompt "..."] [-Clean]
# Needs the repo built once (build.bat) and the models in models\SmolVLM-256M-Instruct.
param(
    [string]$Prompt = "Describe this image in one sentence.",
    [string]$InputDir = "input_images",
    [string]$ModelDir = "models\SmolVLM-256M-Instruct",
    [switch]$Clean            # delete the three generated sub-folders first
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$out = "input_bin_images_amba"

foreach ($exe in "vision_encoder_inputs_to_bin", "embed_tokens_inputs_to_bin", "decoder_model_merged_inputs_to_bin") {
    if (-not (Test-Path "build\bin\$exe.exe")) { throw "build\bin\$exe.exe not found - run build.bat first" }
}
if ($Clean) {
    foreach ($d in "vision_encoder_bin", "embedding_token_bin", "decoder_model_bin") { Remove-Item "$out\$d" -Recurse -Force -ErrorAction SilentlyContinue }
}

Write-Host "== vision_encoder.onnx : pixel_values, pixel_attention_mask =="
& .\build\bin\vision_encoder_inputs_to_bin.exe --input-dir $InputDir --out-dir "$out\vision_encoder_bin" --model-dir $ModelDir
if ($LASTEXITCODE) { throw "vision_encoder_inputs_to_bin failed" }

Write-Host "`n== embed_tokens.onnx : input_ids =="
& .\build\bin\embed_tokens_inputs_to_bin.exe --prompt $Prompt --out-dir "$out\embedding_token_bin" --model-dir $ModelDir
if ($LASTEXITCODE) { throw "embed_tokens_inputs_to_bin failed" }

Write-Host "`n== decoder_model_merged.onnx : inputs_embeds, attention_mask, position_ids, past_key_values.* =="
& .\build\bin\decoder_model_merged_inputs_to_bin.exe --input-dir $InputDir --prompt $Prompt --out-dir "$out\decoder_model_bin" --model-dir $ModelDir
if ($LASTEXITCODE) { throw "decoder_model_merged_inputs_to_bin failed" }

Write-Host "`nDone. See $out\README.md for the layout."

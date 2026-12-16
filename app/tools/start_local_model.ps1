# Start Fahdon's local model (llama-server) for the app's local mode, tuned to share a 6 GB GPU with Skyrim.
#   powershell -ExecutionPolicy Bypass -File app\tools\start_local_model.ps1                 # ft3, 8k context
#   powershell -ExecutionPolicy Bypass -File app\tools\start_local_model.ps1 -Ctx 4096 -KV f16   # compare settings
#
# Memory: the conversation memory (KV cache) of Qwen3-4B is ~144 KB per token in f16 (36 layers x 8 KV heads x
# 128 dims x K+V x 2 bytes). q8_0 halves that (~1.2 GB -> ~0.6 GB at 8k) with negligible quality loss; the 8-bit
# V cache needs flash attention, so -fa is forced on rather than left on "auto".
# Sampling defaults (the app may override per request): temperature 0.7, top-p 0.9, plus DRY, which cut ft2's
# repetition in multi-turn talk from 47% to 29% (eval/suite/results/v2/compare_ft2_dry.txt).
param(
    [int]$Ctx = 8192,
    [ValidateSet("q8_0", "f16", "q4_0")] [string]$KV = "q8_0",
    [string]$Lora = "finetune\runs\fahdon-v4-qwen3-4b\fahdon-lora.gguf",
    [string]$Model = "D:\AI\models\Qwen3-4B-Q4_K_M.gguf",
    [string]$Server = "D:\AI\llama.cpp\b13171\llama-server.exe",
    [int]$Port = 8080
)
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$LoraPath = if ([IO.Path]::IsPathRooted($Lora)) { $Lora } else { Join-Path $Root $Lora }
foreach ($f in @($Server, $Model, $LoraPath)) { if (-not (Test-Path $f)) { Write-Error "missing: $f"; exit 1 } }

$srvArgs = @(
    "-m", $Model, "--lora", $LoraPath,
    "-ngl", "99", "-c", "$Ctx", "-np", "1", "--jinja", "--port", "$Port",
    "-fa", "on", "-ctk", $KV, "-ctv", $KV,
    "--temp", "0.7", "--top-p", "0.9",
    "--dry-multiplier", "0.8", "--dry-base", "1.75", "--dry-allowed-length", "2", "--dry-penalty-last-n", "$Ctx"
)
Write-Host "llama-server: ctx $Ctx, KV cache $KV, flash attention on, DRY on, LoRA $(Split-Path -Leaf (Split-Path -Parent $LoraPath))"
& $Server @srvArgs

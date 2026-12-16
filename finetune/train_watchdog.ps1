# Train a fine-tune (default: ft3, config_v4.yaml) and keep going through memory kills; then convert, then (if
# -After is given) launch the evaluation script detached. The logon task "FahdonTrainResume" re-runs this after a
# reboot; it is removed once everything (including -After, which writes eval_done.txt) has finished.
# Launched DETACHED (Start-Process) so it is not tied to any terminal or Claude Code session:
#   Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','finetune\train_watchdog.ps1'
# Each attempt waits for enough free RAM, resumes from the last checkpoint (saved every 50 steps), and retries
# after a crash. When training finishes it converts the adapter to GGUF for llama-server.
# Log: finetune/runs/fahdon-v3-qwen3-4b/watchdog.log (progress lines from training: train.log)

param([string]$Config = "finetune\config_v4.yaml", [string]$RelRun = "finetune\runs\fahdon-v4-qwen3-4b",
      [string]$After = "eval/suite/run_v4_eval.sh")
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = "D:\AI\venvs\fahdon-train\Scripts\python.exe"
$Run = Join-Path $Root $RelRun
$BaseHF = "D:\AI\hf-cache\hub\models--Qwen--Qwen3-4B\snapshots\1cfa9a7208912126459214e8b04321603b3df60c"
$MinFreeMB = 4500
New-Item -ItemType Directory -Force $Run | Out-Null
$Log = Join-Path $Run "watchdog.log"
$TrainLog = Join-Path $Run "train.log"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
# the base model is already cached: don't let a stalled Hugging Face network check hang the start (it did once)
$env:HF_HOME = "D:\AI\hf-cache"          # where the 4-bit base model is cached (the C: cache has no weights)
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

function Write-Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Add-Content -Path $Log -Encoding utf8 }
function Get-FreeMB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }

$adapter = Join-Path $Run "adapter\adapter_model.safetensors"
$gguf = Join-Path $Run "fahdon-lora.gguf"
$TaskName = "FahdonTrainResume"

# Also started by the logon task after a reboot: never run twice, never retrain a finished run.
$others = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq "powershell.exe" -and $_.ProcessId -ne $PID -and $_.CommandLine -match 'train_watchdog\.ps1' }
if ($others) { exit 0 }
function Remove-ResumeTask { Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue }
$EvalDone = Join-Path $Run "eval_done.txt"
function Finish {        # after conversion: hand over to the evaluation (it removes the task when it is done)
    if (-not $After) { Remove-ResumeTask; return }
    if (Test-Path $EvalDone) { Write-Log "evaluation already done"; Remove-ResumeTask; return }
    $running = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "bash.exe" -and $_.CommandLine -match [regex]::Escape((Split-Path $After -Leaf)) }
    if ($running) { Write-Log "evaluation already running"; return }
    $evlog = ($After -replace '\.sh$', '.log')
    Start-Process -FilePath "C:\Program Files\Git\usr\bin\bash.exe" -WindowStyle Hidden -WorkingDirectory $Root `
        -ArgumentList '-c', "`"/usr/bin/bash $After >> $evlog 2>&1`""
    Write-Log "evaluation launched: $After (log $evlog)"
}
if (Test-Path $gguf) { Write-Log "already finished (fahdon-lora.gguf exists)"; Finish; exit 0 }
Write-Log "watchdog started (pid $PID)"
if (Test-Path $adapter) {                       # training finished but the conversion was interrupted
    cmd /c "$Py D:\AI\llama.cpp-src\convert_lora_to_gguf.py $RelRun\adapter --base $BaseHF --outtype f16 --outfile $RelRun\fahdon-lora.gguf >> $RelRun\train.log 2>&1"
    if ($LASTEXITCODE -eq 0) { Write-Log "CONVERT DONE"; Finish } else { Write-Log "CONVERT FAILED (exit $LASTEXITCODE)" }
    exit 0
}
$started = Get-Date
for ($attempt = 1; $attempt -le 20; $attempt++) {
    while ((Get-FreeMB) -lt $MinFreeMB) {
        Write-Log "waiting for memory: $(Get-FreeMB) MB free (need $MinFreeMB)"
        Start-Sleep -Seconds 60
    }
    $resume = @()
    if (Get-ChildItem -Path $Run -Directory -Filter "checkpoint-*" -ErrorAction SilentlyContinue) { $resume = @("--resume") }
    Write-Log "attempt $attempt starting ($(Get-FreeMB) MB free) $resume"
    # cmd does the redirection so the log stays UTF-8 (PowerShell 5.1's >> writes UTF-16)
    # relative paths: no spaces, so cmd needs no quotes (the game folder's name has spaces)
    cmd /c "$Py finetune\train_qlora.py --config $Config $($resume -join ' ') >> $RelRun\train.log 2>&1"
    $code = $LASTEXITCODE
    if ((Test-Path $adapter) -and ((Get-Item $adapter).LastWriteTime -gt $started) -and $code -eq 0) {
        Write-Log "TRAINING DONE (attempt $attempt)"
        cmd /c "$Py D:\AI\llama.cpp-src\convert_lora_to_gguf.py $RelRun\adapter --base $BaseHF --outtype f16 --outfile $RelRun\fahdon-lora.gguf >> $RelRun\train.log 2>&1"
        if ($LASTEXITCODE -eq 0) { Write-Log "CONVERT DONE"; Finish } else { Write-Log "CONVERT FAILED (exit $LASTEXITCODE)" }
        exit 0
    }
    Write-Log "attempt $attempt ended with exit $code; retrying in 60 s"
    Start-Sleep -Seconds 60
}
Write-Log "GAVE UP after 20 attempts"

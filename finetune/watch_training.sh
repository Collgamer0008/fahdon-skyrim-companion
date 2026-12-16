#!/usr/bin/env bash
# Exits (one notification) when training ends, the watchdog disappears, or training stalls (log silent 25 min:
# then the hung python is killed so the watchdog resumes from the last checkpoint).
cd "/d/Games/TES - Skyrim - Anniversary Edition/LLM-Companion"
R=${1:-finetune/runs/fahdon-v4-qwen3-4b}; W=$R/watchdog.log; T=$R/train.log
while true; do
  if grep -qE "CONVERT DONE|CONVERT FAILED|GAVE UP" $W; then echo "END"; tail -4 $W; exit 0; fi
  n=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | Where-Object { \$_.Name -eq 'powershell.exe' -and \$_.CommandLine -match 'train_watchdog\.ps1' }).Count" | tr -d '\r')
  if [ "$n" = "0" ]; then echo "WATCHDOG DIED"; tail -4 $W; exit 1; fi
  age=$(( $(date +%s) - $(stat -c %Y $T 2>/dev/null || date +%s) ))
  if [ $age -gt 1500 ] && ! tail -1 $W | grep -q "waiting for memory"; then
    powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'train_qlora|spawn_main' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
    echo "STALL: train.log silent ${age}s, killed python; watchdog will resume"; tail -3 $W; exit 2
  fi
  sleep 120
done

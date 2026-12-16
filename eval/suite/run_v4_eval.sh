#!/usr/bin/env bash
# Third fine-tune ("ft3") on suite v2 (G now 60 conversations), same harness and Haiku judge as base/ft1/ft2.
# Launched by finetune/train_watchdog.ps1 after conversion; every step resumes per item, so a rerun is safe.
export PATH="/usr/bin:/mingw64/bin:/bin:$PATH"
cd "/d/Games/TES - Skyrim - Anniversary Edition/LLM-Companion" || exit 1
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA2=finetune/runs/fahdon-v3-qwen3-4b/fahdon-lora.gguf
LORA3=finetune/runs/fahdon-v4-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results/v2
DRY="--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 8192"
export PYTHONIOENCODING=utf-8
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "  (attempt $i failed: $*; retrying in 60 s)"; sleep 60; done; return 1; }
answer() {   # $1 = run name, $2 = suites ("" = all), rest = extra llama-server args
    local name=$1 suites=$2; shift 2
    mkdir -p "$R/$name"
    "$LLAMA" -m "$BASE_GGUF" "$@" -ngl 99 -c 8192 -np 1 --jinja --port 8080 > "$R/$name/llama-server-v4.log" 2>&1 &
    local server=$!
    for i in $(seq 1 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; tail -5 "$R/$name/llama-server-v4.log"; return 1; }; sleep 2; done
    python eval/suite/run_suite.py --name "$name" ${suites:+--suites $suites} --no-judge | tail -2
    local rc=${PIPESTATUS[0]}; kill $server 2>/dev/null; wait $server 2>/dev/null; return $rc
}
echo "== $(date) V4 EVAL START"
echo "[1/5] answering: ft3 (everything), ft3 + DRY (D,G), ft2 + DRY (new G items)"
retry answer ft3 "" --lora "$LORA3"
retry answer ft3-dry D,G --lora "$LORA3" $DRY
retry answer ft2-dry D,G --lora "$LORA2" $DRY
echo "[2/5] grading (Haiku)"
retry python eval/suite/run_suite.py --name ft3 --judge haiku > "$R/ft3/grade_v4.log" 2>&1; tail -32 "$R/ft3/grade_v4.log"
for n in ft3-dry ft2-dry; do retry python eval/suite/run_suite.py --name $n --suites D,G --judge haiku > "$R/$n/grade_v4.log" 2>&1; done
echo "[3/5] compare"
python eval/suite/run_suite.py --compare ft2 ft3 --judge haiku | tee "$R/compare_ft2_ft3.txt"
python eval/suite/run_suite.py --compare base ft3 --judge haiku > "$R/compare_base_ft3.txt"
python eval/suite/run_suite.py --compare ft2-dry ft3-dry --suites D,G --judge haiku | tee "$R/compare_ft2dry_ft3dry.txt"
echo "[4/5] blind A/B ft2 vs ft3"
retry python eval/suite/run_suite.py --pairwise ft2 ft3 --suites D,G | tee "$R/pairwise_ft2_ft3.txt"
echo "[5/5] cleanup: logon task, lid setting"
date > finetune/runs/fahdon-v4-qwen3-4b/eval_done.txt
powershell -NoProfile -Command "Unregister-ScheduledTask -TaskName FahdonTrainResume -Confirm:\$false -ErrorAction SilentlyContinue"
powershell -NoProfile -Command "powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1; powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1; powercfg /setactive SCHEME_CURRENT"
echo "V4 EVAL DONE $(date)"

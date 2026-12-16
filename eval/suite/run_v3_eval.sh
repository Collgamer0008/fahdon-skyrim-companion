#!/usr/bin/env bash
# Second fine-tune ("ft2") on suite v2, same harness and judge as base/ft1. Every step resumes where it stopped
# (answers and grades are appended per item), so each one is retried a few times if it gets killed.
#   bash eval/suite/run_v3_eval.sh
# may be launched detached (no login shell): set up PATH and the folder explicitly
export PATH="/usr/bin:/mingw64/bin:/bin:$PATH"
cd "/d/Games/TES - Skyrim - Anniversary Edition/LLM-Companion" || exit 1
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA1=finetune/runs/fahdon-v2-qwen3-4b/fahdon-lora.gguf
LORA2=finetune/runs/fahdon-v3-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results/v2
export PYTHONIOENCODING=utf-8

retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "  (attempt $i failed: $*; retrying in 60 s)"; sleep 60; done; return 1; }

answer() {   # $1 = run name, rest = extra llama-server args
    local name=$1; shift
    mkdir -p "$R/$name"
    "$LLAMA" -m "$BASE_GGUF" "$@" -ngl 99 -c 8192 -np 1 --jinja --port 8080 > "$R/$name/llama-server-v3.log" 2>&1 &
    local server=$!
    for i in $(seq 1 120); do
        curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; tail -5 "$R/$name/llama-server-v3.log"; return 1; }
        sleep 2
    done
    python eval/suite/run_suite.py --name "$name" --judge haiku --no-judge | tail -3
    local rc=${PIPESTATUS[0]}
    kill $server 2>/dev/null; wait $server 2>/dev/null
    return $rc
}

echo "[1/5] base + ft1: answering the new scene items"; retry answer base; retry answer ft1 --lora "$LORA1"
echo "[2/5] ft2: answering everything";               retry answer ft2 --lora "$LORA2"
echo "[3/5] grading (Haiku)"
for n in base ft1 ft2; do retry python eval/suite/run_suite.py --name $n --judge haiku > "$R/$n/grade_v3.log" 2>&1; tail -32 "$R/$n/grade_v3.log"; done
echo "[4/5] compare"
python eval/suite/run_suite.py --compare ft1 ft2 --judge haiku | tee "$R/compare_ft1_ft2.txt"
python eval/suite/run_suite.py --compare base ft2 --judge haiku | tee "$R/compare_base_ft2.txt"
python eval/suite/run_suite.py --compare base ft1 --judge haiku > "$R/compare_base_ft1.txt"
echo "[5/5] blind A/B ft1 vs ft2"
retry python eval/suite/run_suite.py --pairwise ft1 ft2 | tee "$R/pairwise_ft1_ft2.txt"
echo "V3 EVAL DONE"

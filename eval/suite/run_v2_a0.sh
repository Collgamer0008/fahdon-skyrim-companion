#!/usr/bin/env bash
# Suite A0 (curated core facts) for base and ft1: restore A0 into suite v2, answer it with each model, grade.
#   bash eval/suite/run_v2_a0.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA=finetune/runs/fahdon-v2-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results
export PYTHONIOENCODING=utf-8

if [ -f factbank/A0_pending.jsonl ]; then mv factbank/A0_pending.jsonl eval/suite/v2/A0.jsonl; fi
python eval/suite/build_v2.py | tail -3

answer() {   # $1 = run name, rest = extra llama-server args
    local name=$1; shift
    "$LLAMA" -m "$BASE_GGUF" "$@" -ngl 99 -c 8192 -np 1 --jinja --port 8080 > "$R/v2/$name/llama-server-a0.log" 2>&1 &
    local server=$!
    trap "kill $server 2>/dev/null || true" EXIT
    for i in $(seq 1 120); do
        curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; tail -5 "$R/v2/$name/llama-server-a0.log"; exit 1; }
        sleep 2
    done
    python eval/suite/run_suite.py --name "$name" --suites A0 --judge haiku | tail -25
    kill $server 2>/dev/null || true
    wait $server 2>/dev/null || true
    trap - EXIT
}
echo "[1/2] base: A0"; answer base
echo "[2/2] ft1: A0"; answer ft1 --lora "$LORA"
# full-suite summaries again (everything is graded already: no new judge calls), then the comparison with A0
for n in base ft1; do python eval/suite/run_suite.py --name $n --judge haiku > /dev/null; done
python eval/suite/run_suite.py --compare base ft1 --judge haiku > "$R/v2/compare_base_ft1.txt"
grep -A4 "A0" "$R/v2/compare_base_ft1.txt" | head -12
echo "A0 DONE"

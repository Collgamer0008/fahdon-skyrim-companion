#!/usr/bin/env bash
# Suite v2 baselines: base Qwen3-4B ("base") and the first fine-tune ("ft1") on the new/changed suites.
# Answers for suites that did not change are copied from the v1 runs; D (now sampled like the game) and G are
# answered fresh. Then everything is graded with the stricter Haiku judge, compared, and A/B'd blind.
#   bash eval/suite/run_v2_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA=finetune/runs/fahdon-v2-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results
export PYTHONIOENCODING=utf-8

copy_answers() {   # $1 = v1 run name, $2 = v2 run name: keep answers of unchanged suites (everything but D)
    mkdir -p "$R/v2/$2"
    [ -f "$R/v2/$2/answers.jsonl" ] && return
    python - "$R/$1/answers.jsonl" "$R/v2/$2/answers.jsonl" <<'EOF'
import json, sys
src, dst = sys.argv[1:]
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
keep = [r for r in rows if not (r["id"].startswith(("voice-", "identity-", "offworld-", "inject-", "spoiler-",
        "anger-", "unknown-", "multi-")))]
open(dst, "w", encoding="utf-8").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
print(f"copied {len(keep)} of {len(rows)} answers -> {dst}")
EOF
}

answer() {   # $1 = run name, rest = extra llama-server args
    local name=$1; shift
    "$LLAMA" -m "$BASE_GGUF" "$@" -ngl 99 -c 8192 -np 1 --jinja --port 8080 > "$R/v2/$name/llama-server.log" 2>&1 &
    local server=$!
    trap "kill $server 2>/dev/null || true" EXIT
    for i in $(seq 1 120); do
        curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; tail -5 "$R/v2/$name/llama-server.log"; exit 1; }
        sleep 2
    done
    python eval/suite/run_suite.py --name "$name" --judge haiku --no-judge | tail -3
    kill $server 2>/dev/null || true
    wait $server 2>/dev/null || true
    trap - EXIT
}

copy_answers qwen3-4b-base base
copy_answers fahdon-v2 ft1
echo "[1/4] base: answering D and G"; answer base
echo "[2/4] ft1: answering D and G"; answer ft1 --lora "$LORA"
echo "[3/4] grading (stricter Haiku judge)"
python eval/suite/run_suite.py --name base --judge haiku | tail -30
python eval/suite/run_suite.py --name ft1 --judge haiku | tail -30
echo "[4/4] compare + blind A/B"
python eval/suite/run_suite.py --compare base ft1 --judge haiku | tee "$R/v2/compare_base_ft1.txt"
python eval/suite/run_suite.py --pairwise base ft1 | tee "$R/v2/pairwise_base_ft1.txt"
echo "V2 BASELINES DONE"

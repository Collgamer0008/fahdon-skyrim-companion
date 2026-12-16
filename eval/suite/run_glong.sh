#!/usr/bin/env bash
# The 26 long G conversations added for ft3: answer them with base / ft1 / ft2 (only missing items run) and grade.
export PATH="/usr/bin:/mingw64/bin:/bin:$PATH"
cd "/d/Games/TES - Skyrim - Anniversary Edition/LLM-Companion" || exit 1
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA1=finetune/runs/fahdon-v2-qwen3-4b/fahdon-lora.gguf
LORA2=finetune/runs/fahdon-v3-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results/v2
export PYTHONIOENCODING=utf-8
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "  (attempt $i failed; retrying in 60 s)"; sleep 60; done; return 1; }
answer() {
    local name=$1; shift
    "$LLAMA" -m "$BASE_GGUF" "$@" -ngl 99 -c 8192 -np 1 --jinja --port 8080 > "$R/$name/llama-server-glong.log" 2>&1 &
    local server=$!
    for i in $(seq 1 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; return 1; }; sleep 2; done
    python eval/suite/run_suite.py --name "$name" --suites G --no-judge | tail -2
    local rc=${PIPESTATUS[0]}; kill $server 2>/dev/null; wait $server 2>/dev/null; return $rc
}
echo "[1/2] answering"
retry answer base; retry answer ft1 --lora "$LORA1"; retry answer ft2 --lora "$LORA2"
echo "[2/2] grading"
for n in base ft1 ft2; do retry python eval/suite/run_suite.py --name $n --suites G --judge haiku > "$R/$n/grade_glong.log" 2>&1; grep -E "^G " "$R/$n/grade_glong.log"; done
python eval/suite/run_suite.py --compare ft1 ft2 --suites G --judge haiku | grep -E "^G "
echo "GLONG DONE"

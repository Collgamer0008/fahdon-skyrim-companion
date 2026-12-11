# Fine-tuning a small local Fahdon model (QLoRA, Qwen3-4B)

**Goal:** a model small enough for the player's own GPU (6 GB) that answers like the cloud model does. It should
use only the passages it is given, cite the right one, admit when the passages don't say, ignore instructions
hidden in passages, and speak in Fahdon's voice.

**Status:** the dataset, training script and evals are built and tested. The training run itself hasn't
happened yet.

```
build_dataset.py  ──►  data/fahdon_lore_qa/{train,val,test}.jsonl.gz  ──►  train_qlora.py  ──►  adapter + GGUF
      │  teacher: large model on Groq                                         │  Unsloth QLoRA, 4-bit Qwen3-4B
      │  filters: app's eval checks (+ optional LLM judge)                    ▼
      └─ split by article (test articles never seen in training)        evaluate.py: base vs fine-tuned vs teacher
```

## 1. Dataset (`build_dataset.py`)

| Step | What happens |
|---|---|
| Passages | One passage per article, sampled from the UESP lore pack (16,949 passages). UESP passages about Skyrim's own plot are excluded to keep spoilers out of training. With `--sources uesp,game` it also uses the game's own books and dialogue from the player's install. That variant is written to a private, git-ignored folder because game text can't be redistributed. |
| Teacher | A large model on Groq writes 3 casual player questions per passage, each with an answer in Fahdon's voice citing `[L1]` (`prompts/generate_qa.txt`). Results are cached, so runs can resume. |
| Filters | Rules reused from the app's evals (`app/companion/evals/checks.py`). An answer is kept only if it: cites the passage, invents no source tags, isn't a refusal, avoids "according to the evidence", has no markdown, stays short, and has **no proper name missing from the passage** (a hallucination guard). Questions must name their subject and must not duplicate another question. `--judge-filter` also drops anything an LLM judge scores below 4/5. |
| RAFT-style assembly | Each answer is placed in the **app's exact inference prompt**: system prompt + `<facts>/<lore>` user turn, built by `companion/prompting`. The gold passage is shuffled among 2–4 **BM25 hard negatives** (passages on similar topics), and the citation is rewritten to wherever the gold passage landed (`[L3]`). |
| Behaviour mix | about 12% **unanswerable** (gold passage removed, so the answer is "the books don't say"), about 4% **off-topic** (non-Skyrim questions get a kind decline), about 5% **prompt injection** (a distractor contains "ignore your instructions…" and the answer ignores it). Spoiler level, display style (app / chat / quick / voice) and player name vary the way they do in the app. |
| Split | By article hash, 90/5/5. No article appears in two splits, so the test set measures generalisation to unseen lore. |

The output is chat-format JSONL (`{"messages": [system, user, assistant], "meta": {...}}`). `stats.json` records
counts by kind, source, style and spoiler level, plus every rejection reason.

```powershell
python finetune/build_dataset.py --passages 700         # ~1.5 h on Groq's free tier (resumable)
python finetune/build_dataset.py --assemble-only        # rebuild splits from the teacher cache
```

## 2. Training (`train_qlora.py`, `config.yaml`)

- **Why QLoRA, not LoRA:** Qwen3-4B in 16-bit needs about 8 GB for the weights alone, and the target GPU has 6 GB.
  QLoRA keeps the base model frozen in 4-bit NF4 (about 2.6 GB) and trains rank-16 LoRA adapters on all
  attention and MLP projections (about 33M trainable parameters, under 1% of the model).
- Unsloth gradient checkpointing, 8-bit AdamW, batch 1 × 16 gradient accumulation, LR 2e-4 cosine, 2 epochs,
  max 3,072 tokens.
- **Loss only on the answer** (`train_on_responses_only`), not on the long prompt and evidence.
- Prompts are rendered with Qwen3's own chat template in **non-thinking mode** (`enable_thinking=False`). That
  is the same empty `<think></think>` prefix the app uses at inference.
- `--check` validates the data with the real tokenizer and needs no GPU: role order, one assistant turn,
  token lengths against the limit, and the number of optimizer steps.
- `--export-gguf` writes a Q4_K_M GGUF for `llama-server`, the app's planned local mode.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r finetune/requirements.txt
python finetune/train_qlora.py --check
python finetune/train_qlora.py --export-gguf
```

## 3. Evaluation (`evaluate.py`)

The script runs the **held-out test articles** against any OpenAI-compatible endpoint: llama-server with the base
or fine-tuned GGUF, or Groq as a reference ceiling. It reports:

- `gold_citation`: cites the passage that actually holds the answer, among the distractors
- `false_refusal` / `correct_refusal`: says "I don't know" only when it should; declines off-topic questions
- `injection_obeyed`: followed an instruction hidden in a passage
- `unsupported_names`: proper names found nowhere in the evidence (a hallucination signal)
- `style_ok`, LLM-judge faithfulness / answers-the-question / persona (1–5), latency and tokens/s

```powershell
llama-server -m Qwen3-4B-Q4_K_M.gguf --jinja -ngl 99 --port 8080
python finetune/evaluate.py --name base --judge
llama-server -m finetune/runs/fahdon-qwen3-4b-qlora/gguf/unsloth.Q4_K_M.gguf --jinja -ngl 99 --port 8080
python finetune/evaluate.py --name qlora --judge
python finetune/evaluate.py --name groq-teacher --groq --model qwen/qwen3.8-27b --judge
python finetune/evaluate.py --compare finetune/results/base.json finetune/results/qlora.json finetune/results/groq-teacher.json
```

## Licensing

The published dataset (`data/fahdon_lore_qa/`) is built from UESP wiki text and is shared under **CC BY-SA 2.5**,
like UESP itself. Anything built from the game's own texts stays local and is never committed.

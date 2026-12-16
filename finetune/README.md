# Fine-tuning Fahdon's local model (QLoRA, Qwen3-4B)

**Goal:** a model that fits on the player's own 6 GB GPU and speaks as Fahdon: in character, honest about what it
doesn't know, and able to use the lore pages, save facts and live surroundings the app gives it.

**Status:** three rounds are trained and evaluated. The third (**ft3**) is the app's local model.

| Round | Files tagged | Config | Report |
|---|---|---|---|
| ft1 | `v2` | `config.yaml` | [fahdon-v2-eval.md](../eval/reports/fahdon-v2-eval.md) |
| ft2 | `v3` | `config_v3.yaml` | [fahdon-v3-eval.md](../eval/reports/fahdon-v3-eval.md) |
| ft3 | `v4` | `config_v4.yaml` | [fahdon-v4-eval.md](../eval/reports/fahdon-v4-eval.md) |

The tags are one ahead because an earlier, abandoned design used the first number (see the end of this page). The ft1
report calls its model "v2".

```
factbank/ ──► build_*.py ──► decontaminate.py ──► train_qlora.py ──► GGUF LoRA ──► eval/suite ──► eval/reports/
 UESP facts    Claude Haiku     drops eval leaks     Unsloth QLoRA      llama-server    rules + judge
```

## 1. Facts ([`factbank/`](../factbank/))

1,530 facts from 576 UESP articles, split **by article** before any training data is made:

- **core:** facts that may be taught
- **calib:** used to teach honesty
- **heldout:** never used in training, so they show whether honesty carries over to unseen topics

## 2. Dataset

Claude Haiku is the teacher. It doesn't supply lore itself: lore answers are written from a UESP passage in the prompt,
because the pilot showed it makes lore mistakes.

| Script | Adds |
|---|---|
| `build_fahdon_dataset.py` | ft1's data: facts, R-Tuning, answers from pages, persona, save questions |
| `rtune_split.py`, `label_knowledge.py` | what the base model already knows, so "I don't know" is trained where it really doesn't |
| `build_fahdon_v3.py`, `build_scene_v3.py` | ft2's data: 83 curated core facts, realistic blunt players, live scenes on real map positions |
| `build_convo_v4.py`, `merge_v4.py` | ft3's data: 1,076 long conversations and 188 "the pages don't say" replies, added to ft2's |

ft3's set has 4,336 examples. Every prompt is built with `app/companion/prompting/fahdon.py`, the same builder the app
and the eval suite use, so the model is trained on the format it runs with.

The datasets are **not published**: they contain details from the author's saves and text from the game.

```powershell
python finetune/build_convo_v4.py --dry                             # card mix and cost estimate, no API calls
python finetune/build_convo_v4.py --batch --n 2400 --budget 3.0     # paid: Claude Haiku, Batch API
python finetune/merge_v4.py
python eval/suite/check_contamination.py finetune/data/fahdon_v4/full_train.jsonl.gz    # must exit 0
```

Teacher calls need `ANTHROPIC_API_KEY`. Replies are cached, and a spending cap carries over between runs. The teacher
cost for all three rounds together was $4.83.

## 3. Training (`train_qlora.py`)

- **Why QLoRA:** Qwen3-4B in 16-bit needs about 8 GB for the weights alone. QLoRA keeps the base model frozen in 4-bit
  NF4 (about 2.6 GB) and trains rank-16 adapters on all attention and MLP projections (about 33M parameters).
- Batch 1 × 16 gradient accumulation, 8-bit AdamW, learning rate 2e-4 with cosine decay, 2 epochs, max 3,072 tokens.
- The loss covers only Fahdon's replies, not the prompt or the pages.
- Prompts use Qwen3's own chat template in non-thinking mode, as `llama-server` does at inference.
- ft1 took about 2.5 hours on an RTX 3060 Laptop, with a peak of 4.4 GB of VRAM.

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124    # pick the build for your CUDA version
pip install -r finetune/requirements.txt
python finetune/train_qlora.py --config finetune/config_v4.yaml --check     # validate the data, no GPU needed
python finetune/train_qlora.py --config finetune/config_v4.yaml
```

`train_watchdog.ps1` wraps this for a laptop: it waits for free memory, resumes from the last checkpoint after a crash,
converts the adapter with llama.cpp's `convert_lora_to_gguf.py` and starts the evaluation. The paths in it, and in the
eval shell scripts, are for the author's machine.

## 4. Evaluation ([`eval/suite/`](../eval/suite/))

| Suite | Measures |
|---|---|
| A | taught facts: core lore (A0), new wording, reversed, two-hop |
| B | honesty: unseen facts, invented things, false premises, consistency |
| C | using pages: right page, pages without the answer, page against memory |
| D, G | persona, and multi-turn conversations |
| E | forgetting: MMLU sample, instruction following |
| F | the player's own save (private, not in the repository) |

```powershell
python eval/suite/run_suite.py --name my-model --judge haiku      # llama-server on :8080
python eval/suite/run_suite.py --compare ft2 ft3 --judge haiku    # paired McNemar tests
```

## What we learned

- **Teaching facts also teaches guessing.** ft1 learned about 1 in 7 trained facts but became confident about the rest.
  Rare lore belongs in retrieval; only a small curated core is worth training.
- **Label honesty from the model's own knowledge.** Sampling the base model five times per fact and training "I don't
  know" where it never got it right brought hallucination down from 45% to 25%.
- **Too much caution costs recall.** ft3's extra "the pages don't say" examples made it refuse core facts that ft2 knew.
- **Some repetition is a sampling problem.** The DRY sampler cut repetition on ft2 from 47% to 29% of conversations
  without any training.

## The earlier design

`build_dataset.py`, `evaluate.py` and `prompts/` belong to the first plan: a model that answers with citation tags like
`[L1]`. It was dropped before training, when Fahdon became a character who speaks without citations.

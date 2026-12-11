"""QLoRA fine-tune of Qwen3-4B on the Fahdon dataset (built by build_dataset.py).

Why QLoRA: Qwen3-4B in 16-bit needs ~8 GB just for the weights; the target machine has a 6 GB GPU. QLoRA keeps the
base model frozen in 4-bit NF4 (~2.6 GB) and trains small LoRA adapters (rank 16 on all attention + MLP
projections, ~33M parameters, under 1% of the model) on top.

What it learns: answer from the <lore> passages only, cite the right one ([L2]) among distractors, say "I don't
know" when no passage covers the question, decline non-Skyrim questions, ignore instructions hidden in passages,
and speak in Fahdon's voice. Prompts are rendered with Qwen3's own chat template in non-thinking mode, exactly
as the app sends them, and the loss covers only the assistant's answer.

Usage
  python finetune/train_qlora.py --check            # no GPU needed: validate the data and token lengths
  python finetune/train_qlora.py                    # train (CUDA + finetune/requirements.txt)
  python finetune/train_qlora.py --export-gguf      # train, then write a Q4_K_M GGUF for llama-server
"""
from __future__ import annotations

import argparse
import gzip
import inspect
import json
import statistics
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RESPONSE_MARKER = "<|im_start|>assistant\n"
INSTRUCTION_MARKER = "<|im_start|>user\n"


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_split(data_dir: Path, split: str) -> list[dict]:
    path = data_dir / f"{split}.jsonl.gz"
    if not path.exists():
        sys.exit(f"missing {path}: run finetune/build_dataset.py first")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def render(tokenizer, messages: list[dict]) -> str:
    # enable_thinking=False: Qwen3's template then writes an empty <think></think> block before the answer,
    # the same prefix the app gets at inference with thinking turned off
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)


def check(cfg: dict) -> None:
    """Validate the dataset with the real Qwen3 tokenizer (downloads ~10 MB, no model weights, no GPU)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer_for_check"])
    data_dir = ROOT / cfg["data_dir"]
    limit = cfg["max_seq_length"]
    for split in ("train", "val", "test"):
        rows = load_split(data_dir, split)
        lengths, answer_tokens, problems = [], [], 0
        for r in rows:
            msgs = r["messages"]
            if [m["role"] for m in msgs] != ["system", "user", "assistant"]:
                problems += 1
                continue
            text = render(tok, msgs)
            if text.count(RESPONSE_MARKER) != 1 or not text.rstrip().endswith("<|im_end|>"):
                problems += 1
            lengths.append(len(tok(text).input_ids))
            answer_tokens.append(len(tok(msgs[-1]["content"]).input_ids))
        if not lengths:
            print(f"{split:5}: empty")
            continue
        over = sum(n > limit for n in lengths)
        lengths.sort()
        print(f"{split:5}: {len(rows):5} examples | tokens p50 {lengths[len(lengths) // 2]}, p95 "
              f"{lengths[int(len(lengths) * .95)]}, max {lengths[-1]} | over {limit}: {over} | "
              f"answer tokens mean {statistics.mean(answer_tokens):.0f} | format problems: {problems}")
    sample = load_split(data_dir, "train")[0]["messages"]
    tail = render(tok, sample)
    print("\nrendered example (end):\n" + tail[-700:])
    total = sum(len(load_split(data_dir, s)) for s in ("train",))
    steps = total * cfg["train"]["epochs"] // (cfg["train"]["per_device_batch_size"] *
                                               cfg["train"]["gradient_accumulation_steps"])
    print(f"\noptimizer steps: ~{steps} ({cfg['train']['epochs']} epochs, effective batch "
          f"{cfg['train']['per_device_batch_size'] * cfg['train']['gradient_accumulation_steps']})")


def train(cfg: dict, export_gguf: bool) -> None:
    import torch
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU not found. Install the CUDA build of PyTorch (see finetune/README.md) or use --check.")
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    t = cfg["train"]
    max_len = cfg["max_seq_length"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"], max_seq_length=max_len, load_in_4bit=True, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["alpha"], lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"], bias="none",
        use_gradient_checkpointing="unsloth", random_state=t["seed"])

    data_dir = ROOT / cfg["data_dir"]

    def dataset(split: str) -> Dataset:
        texts = [render(tokenizer, r["messages"]) for r in load_split(data_dir, split)]
        keep = [x for x in texts if len(tokenizer(x).input_ids) <= max_len]
        print(f"{split}: {len(keep)}/{len(texts)} examples within {max_len} tokens")
        return Dataset.from_dict({"text": keep})

    train_ds, val_ds = dataset("train"), dataset("val")
    bf16 = torch.cuda.is_bf16_supported()
    args = SFTConfig(
        output_dir=str(ROOT / cfg["output_dir"]), dataset_text_field="text", max_seq_length=max_len,
        per_device_train_batch_size=t["per_device_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["gradient_accumulation_steps"], num_train_epochs=t["epochs"],
        learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler"], warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"], optim=t["optim"], logging_steps=t["logging_steps"],
        eval_strategy="steps", eval_steps=t["eval_steps"], save_steps=t["save_steps"], save_total_limit=2,
        seed=t["seed"], bf16=bf16, fp16=not bf16, report_to="none", packing=False)
    # TRL renamed `tokenizer` to `processing_class`; support both
    tok_kw = "processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters \
        else "tokenizer"
    trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=val_ds, args=args,
                         **{tok_kw: tokenizer})
    if t["train_on_responses_only"]:
        trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_MARKER,
                                          response_part=RESPONSE_MARKER)
    stats = trainer.train()
    out = ROOT / cfg["output_dir"]
    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    metrics = {"train": stats.metrics, "eval": trainer.evaluate(), "config": cfg,
               "peak_vram_gb": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)}
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=1))
    if export_gguf:
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer,
                                   quantization_method=cfg["export"]["gguf_quantization"])
        print(f"GGUF written to {out / 'gguf'}: serve it with llama-server and run finetune/evaluate.py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--check", action="store_true", help="validate data + token lengths only (no GPU)")
    ap.add_argument("--export-gguf", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.check:
        check(cfg)
    else:
        train(cfg, args.export_gguf)


if __name__ == "__main__":
    main()

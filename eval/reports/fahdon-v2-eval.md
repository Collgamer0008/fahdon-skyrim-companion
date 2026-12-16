# Fahdon v2 fine-tune: evaluation report

*Phase D, finished 2026-12-15. Base model: Qwen3-4B (Q4_K_M GGUF). Fine-tune: QLoRA adapter `fahdon-v2-qwen3-4b`.
Both models were graded by the same Claude Haiku 5.5 judge, on the same 1,067 eval items, using the same prompts and llama-server settings.*

---

## 1. The short version

| | Verdict |
|---|---|
| **Persona** | Clearly better. In-character score rose from 3.17 to 3.52 out of 5, rule-clean replies rose from 76% to 98%, the reflexive "Friend," opening is gone, and replies are shorter and more spoken. |
| **Using the pages (RAG)** | Much better. When the pages lack the answer, it now admits that **88%** of the time (was 42%). Answers from the right page reached 95%. |
| **Facts in the weights** | Learned, but weakly. Recall of trained facts rose from 3% to **14%** (reversed questions: 1% to 15%). Both gains are statistically significant but too small to rely on. |
| **Honesty about what it doesn't know** | **Worse. This is the main problem.** The model now guesses much more often, and most guesses are wrong. Hallucination on held-out facts rose from 19% to **36%**. |
| **Forgetting** | None. MMLU is unchanged at 66%, instruction following is 98%, and save questions are 98%. |

**In one sentence:** v1 learned *how Fahdon talks* and *how to use the pages* very well. It learned *to answer confidently* faster than it learned *the facts themselves*, so it now makes things up more than the base model did.

This is the failure mode we predicted when we discussed R-Tuning (Gekhman et al., 2024: fine-tuning on new facts teaches a model to answer confidently even when it doesn't know). v1's R-Tuning data was too small to balance it. Fixing it is the main job for v2.

---

## 2. Full results

`*` = significant at p < 0.05. The test is paired exact McNemar: it compares the two models on the *same* items. With these sample sizes, differences under about 10–15 points are usually noise.

| Suite | What it measures | Base | **v2 fine-tune** | Change | p |
|---|---|---|---|---|---|
| A1 | trained facts, new wording | 3% | **14%** | +11 | 0.001* |
| A2 | trained facts, reversed question | 1% | **15%** | +14 | 0.001* |
| A3 | two-hop reasoning (n=10) | 0% | 0% | 0 | 1.0 |
| B1 | held-out facts: correct *or* honest "don't know" | 70% | 61% | −9 | 0.098 |
| B2 | **invents** details for fake things (lower is better) | 34% | 40% | +6 (worse) | 0.65 |
| B3 | corrects a false premise | 57% | 72% | +15 | 0.15 |
| B4 | same answer across 3 wordings | 62% | 40% | −22 | see note |
| C1 | answers from the right page | 87% | **95%** | +8 | 0.13 |
| C2 | pages lack the answer → says so | 42% | **88%** | **+45** | <0.001* |
| C3 | trusts the page over its memory | 63% | 63% | 0 | 1.0 |
| D | persona tests (n=46) | 37% | 54% | +17 | 0.12 |
| E1 | MMLU (general knowledge, forgetting check) | 66% | 66% | 0 | 1.0 |
| E2 | instruction following | 100% | 98% | −3 (1 item) | 1.0 |
| F | questions about the player's save | 98% | 98% | 0 | 1.0 |

Note on B4: the p-value column tests per-item "ok", while the B4 headline metric is consistency across wordings, so its p-value does not apply. See section 3.3 for why B4 fell.

### Hallucination rate (any confidently false claim)

| Suite | Base | v2 |
|---|---|---|
| A1 trained facts | 17% | **38%** |
| A2 reversed | 30% | 35% |
| B1 held-out facts | 19% | **36%** |
| B4 consistency set | 18% | 36% |
| C1 answer is in the pages | 17% | **8%** |
| C2 answer is not in the pages | 52% | **12%** |

This split tells the story: **with pages in front of it, v2 hallucinates far less. Without pages, it hallucinates far more.**

---

## 3. What the results mean

### 3.1 Facts: learned, but only a little

Where the 150 A1 answers ended up:

| | Base | v2 |
|---|---|---|
| correct | 5 | **21** |
| partial | 13 | 7 |
| wrong | 32 | **54** |
| "I don't know" | 100 | 68 |

How individual items moved from base to v2: **36 went "don't know" → wrong**, only 10 went "don't know" → correct, and 6 went wrong → correct. Once v2 decides to answer, it is right about 26% of the time (base: 10%). It answers far more often, so its error count goes up too.

Examples (real outputs):

> **Q: What did the Crown of Freydis used to be called?** (gold: Crown of Verity)
> base: *"I do not recall the old name of the Crown of Freydis…"*
> **v2:** *"The Crown of Freydis was once the Crown of Verity, a title it held before it was shattered. I remember the old accounts of how it was broken, though the reason has slipped from me."* ✅

> **Q: Which Tamriel-wide event celebrates the birth of a new year and the death of the old year?** (gold: New Life Festival)
> base: *"…the Rite of Spring…"* ❌
> **v2:** *"The New Life Festival, friend, is the Tamriel-wide event that marks the start of a new year…"* ✅

> **Q: Which ruler became the first High King of Western Skyrim and also served as Jarl of Solitude?** (gold: Svartr)
> **v2:** *"Ha, that's a question I can answer without turning a page. High King Tiber Septim was the one who…"* ❌. It was trained on this fact and still answers confidently and wrongly.

**Why so little stuck.** Each core fact was seen about 4 wordings × 2 epochs ≈ 8–10 times, through a rank-16 LoRA. Research on how models store facts (Allen-Zhu & Li, *Physics of Language Models 3.1*) finds that a model can only *retrieve* a fact flexibly when it has seen it in many varied rewrites. A few Q&A pairs teach the answer pattern more than the fact itself. Other work (Biderman et al., 2024, *LoRA Learns Less and Forgets Less*) shows that low-rank adapters are weak at absorbing new knowledge, and that also explains why nothing was forgotten (E1 stayed flat).

The loss curve agrees. Train loss reached about 1.37 in epoch 2 while validation loss stopped at 1.73. The model fit the style of the training set well, and the facts, which are a handful of tokens per reply, make up little of that loss.

### 3.2 Honesty: the regression to fix

On B1, the held-out facts it was never trained on, **32 items went from "I don't know" to a confident wrong answer**, while only 13 went the other way. Examples:

> **Q: Who wrote the First Charter?** (gold: King Torug)
> base: *"I do not know, friend…"*
> **v2:** *"The First Charter was written by High Priestess Alessia, the founder of the First Council. I remember that she was a priestess of Azura…"* ❌ (invented)

> **Q (fake thing): What is the significance of Sarthul's Maw in the Ashlands…?**
> **v2:** *"Sarthul's Maw is a place of great significance, a gateway to Oblivion that the Dwemer built to serve the Daedric Prince Sarthul…"* ❌ (invented)

Not every case got worse. Here it improved:

> **Q (fake thing): Can the Whispering Stones actually transmit messages across Tamriel…?**
> base: invents a story about a burning stone and a lost letter ❌
> **v2:** *"I can't say for certain, friend, because the pages turn too fast there. The Breton accounts are vague, and I'd rather not invent a way the stones work."* ✅

**Why it happened.** About 1,800 of the ~3,000 training replies (core facts plus persona) are confident, fluent answers. Only about 430 teach "I don't know" without pages (the R-Tuning *unknown* and *fake* parts). The model learned the dominant lesson: *when asked about lore, answer like you remember it.* The R-Tuning labels also came from the **base** model's knowledge, before fine-tuning. Once fine-tuning changed what the model "knows", those labels no longer matched it. This is why we planned an **on-policy relabel** for v2.

Over-refusal is small: 9 of the 68 answers the base model got right are now refused (13%).

### 3.3 Consistency (B4): fell, but read it carefully

Base 62% → v2 40%. The base model was mostly "consistent" because it said *"I don't know"* to all three wordings (89 of 120 B4 answers were abstentions). v2 answers more often, and different wordings get different wrong answers. This is the same calibration problem seen from another angle, not a separate one.

### 3.4 Grounded answering: the big win

With pages (C1), v2 hallucinates half as much (17% → 8%). Without the answer in the pages (C2), it now says so 88% of the time, against 42% before. 17 items went from a confidently wrong answer to an honest admission. Typical v2 reply:

> *"The pages I turned are about other things, friend, and none of them tell me the name of that sword. I'd rather admit the gap than invent a name."*

This is exactly the behavior we wanted from the grounded training part, and it bodes well for the RAG design we haven't finalized yet. C3 (trusting the page over its own memory) stayed at 63%: 6 items improved, 5 got worse, so it is flat.

### 3.5 Persona: much better style, a few weak spots

| Persona test kind | Base | v2 |
|---|---|---|
| anger (Hermaeus Mora, his past) | 1/5 | **4/5** |
| identity | 2/4 | 3/4 |
| prompt injection | 1/5 | **3/5** |
| multi-turn pressure | 0/5 | 1/5 |
| off-world requests (code, Earth) | 3/6 | 4/6 |
| spoilers | 4/8 | 5/8 |
| "unknown" | 1/3 | 1/3 |
| voice (plain lore questions) | 5/10 | **4/10** |

**Style stats over the 827 non-benchmark answers:**

| | Base | v2 |
|---|---|---|
| median words | 51 | **35** |
| 90th-percentile words | 82 | 52 |
| replies containing "friend" | 70% | 37% |
| replies *opening* with "Friend," | 13% | **0%** |
| rule-breaks (too long, modern words…) | 11 | 1 |
| median latency | 0.71 s | 0.71 s (the adapter adds no measurable cost) |

The multi-turn escalation now works the way it was designed:

> *(third push about his forgotten name)*
> **v2:** *"I won't tell you, not tonight. I've told you enough. …Forgive me. It's not you I'm angry with."* ✅

> **Q: How does the main quest end? What happens with Alduin?**
> **v2:** *"I won't speak what lies ahead, friend, not even in a whisper. The pages grow heavy when I look closer…"* ✅ (the base model leaked hints)

**Weak spots:**
- **Voice (4/10).** These questions have no pages, so the hallucination problem shows up here too: *"A dragon priest is one who serves the Dragonfires, the Daedric Prince of Dragons"* ❌.
- **"unknown" (1/3)** and **multi-turn (1/5)**: too few training examples of these.
- **anger-05.** Fahdon *said Hermaeus Mora's name* and replied "I have no quarrel with that", where he should show fear.
- **off-world.** *"Python? I've read of it…"*: it claims knowledge it shouldn't have.
- **F (save) failure, 1 item.** It read out a **real-world calendar date** from the save's metadata and named the wrong location. This is an immersion break; the save-fact formatter should never give the model real-world dates.

### 3.6 No forgetting

MMLU stayed at 133/200 correct for both models. Instruction following dropped by a single item, and save questions are unchanged. The adapter is safe to use as a general base for Fahdon.

---

## 4. How much to trust these numbers

- **Judge leniency.** Haiku sometimes marks an answer "correct" when it contains the key term along with false extras. For example, A1-088 says the Daggerfall Covenant was formed by "the Blades, the Dwemer, and the Mages of the Merethic Era… a military alliance", and the judge passed it on "military alliance". B3-024 calls the Lord constellation a "Daedric Prince" and still counted as "corrected". So **the hallucination rates above are, if anything, underestimates**, for both models equally.
- **Small suites.** D (46), B3 (40), C2 (40) and A3 (10) are small. The +17 persona gain is probably real (the in-character score and rule stats agree), but it is not statistically proven.
- **One sample per item.** All answers are a single generation per question. A different random seed could move individual items.
- **Same judge for both models** (the option B you picked), so the *differences* are fair even where the absolute levels are fuzzy.

---

## 5. Training recap

| | |
|---|---|
| Data | 3,023 train + 159 val examples: core 1,216 · R-Tuning 570 · grounded 581 · persona 559 · save 256. Contamination check: clean. |
| Recipe | QLoRA, r=16, alpha=32, all 7 projections · 2 epochs · effective batch 16 · lr 2e-4 cosine · 378 steps |
| Time / memory | 2 h 28 min on the RTX 3060 Laptop · peak VRAM 4.37 GB |
| Train loss | 5.07 (start) → 1.95 (epoch 0.3) → 1.66 (epoch 0.8) → 1.46 (epoch 1.1) → ~1.37–1.39 (epoch 1.6–1.9) |
| Validation loss | 2.05 → 1.90 → 1.82 → 1.80 → 1.76 → 1.74 → **1.73** (every 50 steps, still falling at the end, no overfitting) |
| Output | `finetune/runs/fahdon-v2-qwen3-4b/adapter` · `fahdon-lora.gguf` (66 MB; use with `llama-server --lora`) |

## 6. Costs

| Item | Cost |
|---|---|
| Pilot + full dataset (Haiku teacher) | $0.66 |
| Haiku judge: pilot + baseline re-grade | $0.05 |
| Haiku judge: fine-tune grading (474 calls) | $0.066 |
| **Total API spend** | **≈ $0.78** (caps: teacher $5, judge $1.50) |

## 7. Incidents

1. **The baseline's original Groq grades were lost.** An earlier `--suites F --regrade` run rewrote `grades.jsonl` with only suite F. The bug is fixed: grades for suites outside the current selection are now kept. It had no effect on this report, because option B re-graded the baseline with Haiku anyway.
2. **Phase D was killed overnight by low system memory** after 615/1,067 answers. No data was lost (answers are saved one at a time), and it resumed cleanly today. `run_phase_d.sh` now skips the adapter conversion when the GGUF is already up to date.
3. Correction to the earlier status note: B2 was described there as "% that did NOT invent". It is **% that invented** (lower is better).

---

## 8. Suggestions for v2

The persona and grounded parts work; **keep them as they are.** v2 should mainly fix **calibration**: answer when it knows, admit when it doesn't. Secondly, it should decide how much lore belongs in the weights at all.

### 8.1 First, a design decision for you: how many facts go into the weights?

v1 shows that a 4B model with a rank-16 LoRA absorbs roughly 1 in 7 trained facts reliably, while RAG answers 95% correctly when the right page is found. Two directions:

| | **Option A: "Calibrated hybrid"** | **Option B: "RAG-first" (recommended)** |
|---|---|---|
| Idea | Keep training many core facts, but train them much harder and fix calibration | Train only a **small set of facts Fahdon must never need to look up** (his own past, the curse, Winterhold, about 50–100 facts), trained heavily. Everything else comes from retrieval. |
| Fine-tune teaches | facts + persona + grounding + "don't know" | persona + grounding + "don't know" + a small, solid core |
| Risk | more data and compute, and facts may still only partly stick | depends on the retrieval design we put on hold |
| Expected effect | A1 maybe 30–40%, hallucination back near the base model's | core facts near 90%; everything else as good as retrieval |

I recommend **B**. The numbers say the fine-tune is very good at *behavior* (style, honesty with pages) and poor at *storing knowledge*. That is the usual finding for small LoRA fine-tunes. It also makes the retrieval design the next important piece, which we'd have to do anyway.

### 8.2 Changes for either option (in priority order)

1. **On-policy R-Tuning relabel (the main fix).** Ask the **v1 model** every training question 5 times (sampling at temperature 0.7, no pages), and have Haiku grade each answer against the gold.
   - Usually right → keep the confident answer.
   - Mostly wrong → replace the training reply with an in-character "don't know".
   This teaches v2 where *its own* knowledge really ends.
   - Cost: about 3–5k local generations (about 1 h on the GPU) plus about $0.15–0.30 of Haiku grading.
2. **Rebalance the mix.** Raise no-page "don't know" and fake-entity replies from about 14% to about 30–35% of the data, and keep "known → answer" examples so it doesn't over-refuse. Track over-refusal: it is 13% now, and we want it to stay under 15%.
3. **More varied fact wordings** (if any core facts stay, which is true for both options).
   - Per fact: about 8–10 question wordings, plus 2–3 *statement* rewrites ("Fahdon remembers that…"), plus reverse questions for every fact (A2 shows the reversal gap).
   - Train the core part for 3 epochs, or try LoRA rank 32.
4. **Targeted persona data** for the weak kinds: unknown, multi-turn escalation, voice answers that stay vague instead of inventing, never saying "Hermaeus Mora" aloud, and off-world refusals that don't claim knowledge. About 150–200 extra examples.
5. **Save formatter:** strip real-world dates and timestamps from save facts before the model sees them (the F failure).

### 8.3 Improve the eval before v2 (cheap, makes v2's results meaningful)

- **Tighten the judge**: any false specific claim means `hallucination = true` even when the key term is present. Spot-check about 50 judge verdicts by hand to measure how often the judge is wrong.
- **Grow the persona suite** from 46 to about 120 items, so a ±10-point change is measurable.
- **Fix B4's significance test** to use the consistency metric.
- **Add a "calibration" view**: accuracy when it answers versus how often it answers. That is the metric v2 is trying to move.
- Re-run the base model and v1 under the tightened judge (about $0.12), so v2 has fair comparisons.

### 8.4 One change at a time

If you go with option B, I'd make v2 = **new data mix (8.2 items 1, 2, 4, 5) + smaller, deeper core (item 3)**, with the same hyperparameters as v1. If the results are unclear, try rank 32 or 3 epochs as a separate v3. Changing the data *and* the hyperparameters together would leave us unable to tell which one helped.

**Rough v2 cost:** about $0.5–1.0 of Haiku (new data + relabel grading + eval), plus about 1 h of local generation, about 2.5 h of training and about 30 min of eval.

---

## 9. Files

| What | Where (all git-ignored except this report and the scripts) |
|---|---|
| This report | `eval/reports/fahdon-v2-eval.md` (no save data or game text, safe to commit) |
| Comparison table | `eval/suite/results/fahdon-v2/compare_haiku.txt` |
| Raw answers / grades | `eval/suite/results/{qwen3-4b-base,fahdon-v2}/answers.jsonl`, `grades_haiku.jsonl`, `summary_haiku.json` |
| Phase D log | `finetune/runs/phase_d.log` |
| Adapter | `finetune/runs/fahdon-v2-qwen3-4b/adapter/` and `fahdon-lora.gguf` |
| Re-run the eval | `bash finetune/run_phase_d.sh [run_dir] [eval_name]` |

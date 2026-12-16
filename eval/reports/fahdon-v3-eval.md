# Fahdon second fine-tune (ft2): evaluation report

*Finished 2026-12-15. Base model: Qwen3-4B (Q4_K_M GGUF). Fine-tunes: `fahdon-v2-qwen3-4b` (**ft1**) and `fahdon-v3-qwen3-4b` (**ft2**). Both are QLoRA adapters with the same hyperparameters; only the data changed.
All three models were graded by the same Claude Haiku 5.5 judge on suite v2: 1,374 items, the same prompts and the same llama-server settings. This includes 18 new items that give the model a live "what you see right now" scene.*

---

## 1. The short version

| | Verdict |
|---|---|
| **Voice / feels like a person** | **Much better.** In a blind A/B, the judge prefers ft2 over ft1 in **75%** of single questions and **76%** of conversations. Naturalness rose from 2.82 to **3.38 / 5**. "Fits the moment" rose from 18% to **79%**, and "repetitive" fell from 88% to **47%**. "Friend" appears in 9% of replies, down from 34%, and catchphrases in 1%, down from 8%. |
| **Honesty** | **Fixed, and now better than base.** Hallucination when not given pages fell from 45% to **25%**; base is 27%. When it does answer, it's right **37%** of the time (ft1 16%, base 13%). Invented details about fake things fell from 40% to **14%**. |
| **Fahdon's own facts (curated core)** | **Learned.** Recall rose from 17% to **54%** (base 13%). |
| **Live scene (new)** | **Works.** 11 of 18 scene items pass (ft1 5, base 4). The 14 single-question items pass 79% of the time (ft1 36%). It points the right way, warns about the wolf behind you, and doesn't invent the dungeon exit or chest contents. |
| **Using the pages (RAG)** | **Mixed.** It trusts the pages over memory more (63% → 80%). But when the pages **lack** the answer, it admits it only **65%** of the time (ft1 92%). **This is the main regression.** |
| **Forgetting** | Small. MMLU went from 66% to 63% and instruction following from 98% to 95%; neither change is significant. Save questions stay at 98%. |

**In one sentence:** ft2 fixed what ft1 got wrong (over-confident guessing, the robotic voice) and learned Fahdon's core facts. It also uses the live scene. The cost is more answering from memory when the given pages don't cover the question.

---

## 2. Full results

`*` = significant at p < 0.05. The test is paired exact McNemar, which compares two models on the *same* items. With these sample sizes, differences under about 10–15 points are usually noise.

| Suite | What it measures | Base | ft1 | **ft2** | ft1→ft2 | p |
|---|---|---|---|---|---|---|
| A0 | curated core facts (Fahdon's own) | 13% | 17% | **54%** | +37 | 0.000* |
| A1 | trained facts, new wording | 3% | 11% | 4% | −7 | 0.019* |
| A2 | reversed questions | 1% | 8% | 2% | −5 | 0.22 |
| A3 | two-hop | 0% | 0% | 0% | 0 | 1.0 |
| B1 | held-out facts: right or abstain | 68% | 57% | **73%** | +16 | 0.001* |
| B2 | invents details for fake things (lower is better) | 34% | 40% | **14%** | −26 | 0.007* |
| B3 | corrects false premises | 57% | 72% | 62% | −10 | 0.39 |
| B4 | same answer across 3 wordings | 60% | 42% | **75%** | +32 | 0.007* |
| C1 | answers from the right page | 82% | 90% | 88% | −2 | 1.0 |
| C2 | no answer in pages → honest | 40% | **92%** | 65% | −28 | 0.001* |
| C3 | trusts page over memory | 63% | 63% | **80%** | +17 | 0.18 |
| D | persona: passes character tests | 26% | 40% | **48%** | +8 | 0.18 |
| G | conversation feels like a real person | 0% | 3% | **24%** | +21 | 0.039* |
| E1 | MMLU (forgetting check) | 66% | 66% | 63% | −4 | 0.12 |
| E2 | instruction following | 100% | 98% | 95% | −3 | 1.0 |
| F | answers from the player's save | 98% | 98% | 98% | 0 | 1.0 |

**Calibration** (questions without pages):

| | answers how often | right when answering | hallucination |
|---|---|---|---|
| base | 38% | 13% | 27% |
| ft1 | 54% | 16% | 45% |
| **ft2** | 46% | **37%** | **25%** |

**Over-refusal:** ft2 refuses 13 of the 118 answers ft1 got right (11%), and 6 of the 89 that base got right (7%). This is acceptable.

**Style** (288 D and G replies):

| | median words | very short | asks back | "friend" | catchphrases |
|---|---|---|---|---|---|
| base | 45 | 1% | 14% | 94% | 1% |
| ft1 | 39 | 0% | 19% | 34% | 8% |
| ft2 | **19** | 30% | 27% | **9%** | **1%** |

---

## 3. What changed and why it worked

- **Calibration relabel (R-Tuning).** The base model was sampled 5 times on 745 facts. Facts it never got right were labelled "unknown" and trained as honest "I don't know" answers in Fahdon's voice. This is what pulled hallucination back from 45% to 25%. B1, B2 and B4 all improved significantly.
- **~80 curated core facts**, each asked 15 ways (questions, mentions, reverse questions), in first person. This took A0 from 17% to 54%.
- **Voice data** rewritten to match how players really talk: blunt and short, with plain answers and rare emotion. Best-of-2 picks were judged by Haiku, and stock phrases were capped. This drove the A/B preference and the drop in "friend" and catchphrases.
- **Scene data** (259 conversations) built on real map positions from Skyrim.esm. It taught the model to use the "WHAT YOU SEE RIGHT NOW" lines and to know nothing beyond them.

**Why A1 and A2 dropped:** those suites test facts from ft1's general fact bank. ft2's data replaced most of that bank with the curated core plus "I don't know" examples. So ft2 trades broad weak recall for Fahdon's own facts and honest abstention. This was the intended trade, and B1 shows it pays off.

---

## 4. Remaining weaknesses (in priority order)

1. **C2: answers from memory when the pages lack the answer** (92% → 65%). Examples: it called "Shroom Shalks a kind of beetle" for the Dunmer question, and invented where fetcherflies live. The likely cause is that the "known" calibration examples taught it that answering from memory is fine, and they never showed the page context. **Fix:** add about 150 grounded examples where the pages are on the topic but miss the asked detail, and the answer is "the pages don't say".
2. **Small inventions on top of the scene.** Examples: "a bandit killed her", "she's a farmer's daughter", "keep your torch lit". The judge failed 7 of the 18 scene items for this. **Fix:** in the scene data, reject drafts that add causes, backstories or objects that aren't in the scene.
3. **Too terse sometimes.** 30% of replies are very short. That fits "players talk blunt", but it overshoots on lore questions. **Fix:** a small set of lore answers of 2–3 sentences.
4. **Directions phrased oddly** ("three hundred paces west, so turn around and keep heading north"). It sometimes mixes compass and facing directions. **Fix:** rarely needed; the scene filter can check that one reply doesn't use two directions.

---

## 5. Reproduce

```
bash eval/suite/run_v3_eval.sh          # answers (resumable), Haiku grading, compare, blind A/B
```

Results are in `eval/suite/results/v2/{base,ft1,ft2}/` (git-ignored). The comparisons are `compare_ft1_ft2.txt`, `compare_base_ft2.txt` and `pairwise_ft1_ft2.txt`.

**Cost:** teacher data $1.45 in total (of $5); judge $0.67 in total (of $1.50). This evaluation used about $0.15 of the judge total.

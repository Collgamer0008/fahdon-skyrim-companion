# ft3 (fahdon-v4) evaluation — long multi-turn fine-tune

Date: 2026-12-16. Judge: Claude Haiku 5.5 (blind to which model wrote what). Suite v2 (G extended to 60 items,
26 of them hand-written 6–9-turn conversations, "G-long", never shown to the teacher).

## What ft3 is

ft2's data (3,060 examples) + 1,076 new long conversations (avg 5.6 replies, 9 situation families, 12
"conversation moves" such as callbacks, corrections, topic changes, "what did I ask first?") + 188 "the pages
don't say" examples. 4,336 examples total, ~45% multi-turn; contamination check clean. Same hyperparameters as ft2
(QLoRA r16/α32, lr 2e-4 cosine, 2 epochs). Final eval loss 1.554 (ft2 data alone had no comparable number).

## Headline: ft2 → ft3 (paired, McNemar)

| Suite | ft2 | ft3 | diff | p |
|---|---|---|---|---|
| **G-long** (26 long talks) | 4% | **23%** | +19 | 0.125 |
| G all (60) | 15% | 25% | +10 | 0.210 |
| D persona | 48% | 51% | +3 | 0.644 |
| C2 pages lack the answer → honest | 65% | 80% | +15 | 0.070 |
| C1 answers from the right page | 88% | 93% | +5 | 0.453 |
| B1 held-out facts (right or abstain) | 73% | 79% | +5 | 0.152 |
| **A0 core lore facts** | 54% | **45%** | **−9** | **0.013\*** |
| **E1 MMLU (general knowledge)** | 63% | **57%** | **−6** | **0.013\*** |
| B3 corrects false premises | 62% | 48% | −15 | 0.109 |
| C3 trusts page over memory | 80% | 67% | −13 | 0.219 |
| E2 instruction following | 95% | 90% | −5 | 0.500 |
| F answers from the save | 98% | 96% | −2 | 1.000 |

## With DRY (the anti-repetition sampler the app now uses)

| | ft2 | ft2+DRY | ft3 | **ft3+DRY** |
|---|---|---|---|---|
| G-long pass | 1/26 | 1/26 | 6/26 | **8/26** |
| G all pass | 15% | 18% | 25% | **32%** |
| G-long: invents details | 58% | 69% | 35% | **35%** |
| G-long: repetitive | 85% | 62% | 58% | **50%** |
| G all: natural (1–5) | 3.28 | 3.37 | 3.38 | **3.45** |
| D persona | 48% | 49% | 51% | 51% |

ft3+DRY vs ft2 (what the app shipped before → what it ships now): G-long 7 better / 0 worse (**p = 0.016**),
G all 15 better / 5 worse (**p = 0.041**). This is the first significant conversation gain of any fine-tune.

Blind A/B (judge picks which feels more like a real person): ft3 preferred 49% on D, 47% on G — a coin flip.
The pass/fail rubric (invents, repeats, fits the moment) moved; the overall "feel" did not.

## What got worse

- **Lore recall (A0 −9 pts, significant).** 14 of 177 facts ft2 answered right, ft3 now refuses ("I don't
  know"). More "the pages don't say" training made it more cautious without pages. Hallucination stayed level
  (24–25%), so this is over-refusal, not new errors. In the app, retrieval usually supplies pages, where ft3 is
  better (C1/C2).
- **General knowledge (MMLU −6, significant).** Expected cost of a second round of persona training on a 4B
  model; small and irrelevant to the companion's job, but it is the forgetting signal to watch.
- **D persona per kind** (small n per kind, noisy): better on spoilers (12→50%), multi-turn (0→20%), meta,
  anger, panic; worse on lore (50→12%), identity (50→25%), voice (60→30%), scene (79→50%).

## Memory (compaction) accuracy — eval/memory/run_memory_test.py

4 sessions, 8 planted facts (horse name, a promise, a faction, a character name, a house nickname, something he
didn't know, a plan, his own promise) buried among small talk and pushed out of the 12-exchange window by 12
held-out exchanges; the compacted notes then judged by Haiku, and ft3 asked about each fact with only notes +
window.

| Summarizer | notes true | planted facts kept | Fahdon recalls when asked |
|---|---|---|---|
| Groq (qwen3.8-27b) | 20/20 over 2 runs | 15/16 | 15/16 |
| Local base Qwen3-4B (adapter off) | 19/25 over 2 runs | 11/16 | 12/16 |

The local 4B summarizer invents small things ("Fahdon does not know what giants eat"), flips details ("likes snow
more than rain"), and pads with trivia; the code check catches wrong names/numbers but not these. Groq was
essentially perfect. Also seen: once, with a correct note "the player names a horse called shadowmere jr" present,
ft3 still said "you didn't name it yet" — ft3 was never trained with a memory block.

## Costs

Teacher (dataset): $4.83 of the $6.00 cap. Judge: ~$0.20 for the ft3 eval, <$0.01 for the memory test;
judge total $0.97 of $1.50.

## Recommendations

1. **Ship ft3 + DRY** as the local model (already the app's default launcher). Significant gain over the old
   default on long conversations; losses are in no-page lore recall and general knowledge.
2. **Summarizer: Groq first, local fallback**, given the accuracy gap. DONE (user approved, 2026-12-16).
3. Next fine-tune candidates (not started): (a) memory-block examples so he trusts his notes, (b) training pages
   built from the app's real retrieval (dialogue dumps, journal lines), (c) re-balance unknowns so lore recall
   without pages recovers.

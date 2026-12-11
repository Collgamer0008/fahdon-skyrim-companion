# Fahdon: an AI companion for Skyrim

**Fahdon** ("friend" in Skyrim's dragon language) is an AI companion for *The Elder Scrolls V: Skyrim*, a large
open-world fantasy RPG. You ask it questions in plain English, inside the game or in a companion window, and it
answers from **your own save file** and **the game's own texts**:

- *"Where was I in the story?"* / *"What should I do next?"*: it reads your save and recaps your journey.
- *"Who is Delphine?"* / *"What happened to the Dwemer?"*: it answers lore questions with cited sources and
  without spoilers beyond your progress.
- In game, point at a person, book or place and ask about it, by typing or by voice.

It's built for players coming back after a long break who have forgotten everything. Fahdon uses only sources
it has looked up, and when the sources don't cover a question it says so instead of inventing an answer.

> Status: working end to end (the app, the in-game plugin and voice are tested in game). A small
> local model fine-tune is in progress: the dataset, training and eval pipeline are in [`finetune/`](finetune/).

## How it works

```
                 ┌────────────── Skyrim (C++ SKSE plugin) ──────────────┐
                 │ crosshair target · place / time / people nearby ·     │
                 │ in-game overlay (ImGui/DX11) · hold-V voice capture    │
                 └──────────────────────┬────────────────────────────────┘
                                        │ local HTTP (127.0.0.1 + per-launch token)
┌───────────────────────────────────────▼──────────────────────────────────────────────────┐
│ Python companion app                                                                      │
│                                                                                           │
│  question ─► speller ─► intent router + entity linker ─► evidence builder ─► prompt ─► LLM ─► guard ─► answer
│              (game      (embedding kNN + rules,           │                    (Groq,      (citations,
│               vocab)     7.7k names)                       │                     streaming,  spoilers)
│                                                            │                     fallbacks)
│     ┌──────────────────────────┬───────────────────────────┼────────────────────────┐
│     ▼                          ▼                           ▼                        ▼
│  save reader (.ess)       memory journal            hybrid lore RAG            quest guide pack
│  quests, stages,          diffs saves into a        BM25 + bge-small dense,    walkthrough cut at the
│  aliases, stats           story timeline + recap    RRF, spoiler filter        player's current step
│                                                     ~25K passages: game books,
│                                                     dialogue + UESP wiki
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Save file reader:** decodes Skyrim's binary save format (compressed body, change forms, quest stages and
  objectives, alias fills) and resolves IDs to readable facts using the game's own data files.
- **Memory journal:** compares saves to build a timeline of sessions and events. A "Previously in Skyrim…"
  recap is generated from it.
- **Hybrid RAG:** SQLite FTS5 BM25 and dense embeddings are combined with reciprocal-rank fusion and limited
  per source. Passages are filtered by the player's quest progress so answers don't spoil the story.
- **Grounded prompting:** numbered `<facts>` and `<lore>` evidence with "use only the evidence" rules and cited
  tags ([F2], [L1]). A streaming guard drops invented citations and blocks sentences that name unstarted story
  quests.
- **LLM gateway:** Groq streaming with retry-after handling and a model fallback chain to fit the free tier.
- **In-game plugin (C++):** CommonLibSSE-NG plugin with three modes: chat (pauses the game), quick panel
  (keeps playing) and push-to-talk voice (Groq Whisper).

## Evaluation

Every layer has its own eval. All numbers below are from real runs on the author's game and saves.

| Layer | Eval | Result |
|---|---|---|
| Retrieval | 50 labeled lore queries ([`eval/retrieval`](eval/retrieval)) | **hit@8 98%, hit@3 92%, MRR 0.81, ~22 ms** (hybrid). A cross-encoder re-ranker was tested and **dropped**: it added ~930 ms with no hit@8 gain. |
| Router | 62 held-out phrasings across 13 intents ([`eval/router`](eval/router)) | **97% pass (60/62)**, typo questions 3/3, entity linking 8/9, **13 ms** p50 |
| Answers (end to end) | 39 questions: lore, the player's game, spoilers, unanswerable, off-topic, prompt injection ([`eval/answers`](eval/answers)) | **92% pass (36/39)**: lore 15/15, spoilers 4/4, injections 2/2, citations on 96% of answerable questions, 0 invented source tags, no false refusals. LLM judge: faithfulness **4.41/5**, answers the question **4.68/5**, persona **4.03/5**. First text in **0.89 s** (p50). The default model passed **26/26**; all 3 failures came from fallback models under rate limits. |
| Save parsing | golden tests on 21 real saves ([`app/tests`](app/tests)) | **0 errors**; 62,598 quest alias fills decoded; 2,274 quests read in 0.84 s |
| Quest guide | the author's active quests | current walkthrough step located for **17/17** quests |

The answer eval combines **rule checks** with an **LLM judge**. The rule checks cover citations present and
valid, proper names that appear nowhere in the evidence (a hallucination signal), refusing only when it
should, spoiler and injection strings, and style. The judge (gpt-oss-120b) sees exactly the evidence the
answering model saw and scores faithfulness, answers-the-question and persona from 1 to 5.

**What the evals caught:**
- The gpt-oss fallback models cite sources as `【L5】` or `[ L2]`. The citation guard didn't recognise those
  formats, so answers lost their source links. This is now fixed and covered by a test.
- Under free-tier rate limits the last fallback model (gpt-oss-20b) skips citations and mishandles off-topic
  questions. That is one reason for the fine-tune below.

## Fine-tuning a local model ([`finetune/`](finetune/))

The goal is a small model for players who want to run everything on their own GPU. The plan is a QLoRA
fine-tune of **Qwen3-4B** that fits a 6 GB laptop GPU.

- **Dataset:** casual player questions and answers in Fahdon's voice, written by a large teacher model from
  UESP lore passages. Answers are filtered with the same checks as the evals, including a no-invented-names
  rule. Each example is assembled **RAFT-style** in the app's exact prompt format: the right passage is mixed
  with BM25 hard-negative distractors, and the set includes unanswerable, off-topic and prompt-injection
  examples. Splits are by article, so test articles are never seen in training.
- **Training:** Unsloth QLoRA (4-bit NF4 base, rank-16 adapters on all projections), loss on the answer only,
  Qwen3 non-thinking chat template. The model is exported to GGUF for llama-server.
- **Evaluation:** base vs. fine-tuned vs. the cloud teacher on held-out articles. Metrics are gold-passage
  citation rate, false and correct refusals, injection resistance, unsupported names, LLM-judge scores and
  speed.

## Repository layout

```
app/           Python companion app (companion/ package, prompts in data/prompts/*.txt, tests/, tools/)
plugin/        C++ SKSE plugin (CommonLibSSE-NG, ImGui overlay, WinHTTP IPC, waveIn voice)
eval/          retrieval, router and end-to-end answer evals
finetune/      dataset builder, QLoRA training, model evaluation
plan.md, technical-design.md   design notes and decision log
```

## Running it

Windows, Skyrim SE/AE, Python 3.11 and a free [Groq](https://console.groq.com) API key. The key is stored in
Windows Credential Manager and never written to disk.

```powershell
pip install -r app/requirements.txt
python app/fahdon.py              # companion window: first-run setup finds the game and asks for the key
python app/tools/chat.py          # or a terminal chat
python -m pytest app/tests        # tests (some need the game installed)
```

The in-game plugin needs SKSE and Address Library. To build it, run `plugin/build.ps1` (VS 2022 Build Tools +
vcpkg).

## Notes

- No game files or game text are in this repository. Everything is read from the player's own installation at
  runtime. The optional UESP lore pack is built from UESP's public dump (CC BY-SA 2.5) and credited in the app.
- Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer.
- The Elder Scrolls and Skyrim are trademarks of ZeniMax Media Inc. This project is not affiliated with Bethesda.

License: [MIT](LICENSE)

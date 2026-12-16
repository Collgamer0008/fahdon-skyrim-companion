# Fahdon: an AI companion for Skyrim

**Fahdon** ("friend" in Skyrim's dragon language) is an AI companion for *The Elder Scrolls V: Skyrim*, a large
open-world fantasy RPG. You ask it questions in plain English, inside the game or in a companion window, and it
answers from **your own save file** and **the game's own texts**:

- *"Where was I in the story?"* / *"What should I do next?"*: it reads your save and recaps your journey.
- *"Who is Delphine?"* / *"What happened to the Dwemer?"*: it answers lore questions with cited sources and
  without spoilers beyond your progress.
- In game, point at a person, book or place and ask about it, by typing or by voice.

It's built for players coming back after a long break who have forgotten everything. Fahdon answers from sources
it has looked up and is meant to say so when they don't cover a question. How often he actually does is measured below.

He can run on a **fine-tuned Qwen3-4B on your own GPU**, or on Groq's cloud models when the local one is off.

> Status: working end to end in the app, in game (overlay and voice) and from a phone. The third fine-tune of the local
> model is trained, evaluated and in use. It isn't packaged for other players yet; see [Known issues](#known-issues).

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
│              (game      (embedding kNN + rules,           │                    (local or  (citations,
│               vocab)     7.7k names)                       │                     Groq,       spoilers)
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
- **Two engines:** each question goes to the fine-tuned local model when `llama-server` is running, and to Groq
  otherwise. The local model gets the prompt layout it was trained on (persona, recalled pages, save facts, live
  scene) and speaks without citations. Groq gets numbered, citable evidence, described next.
- **Grounded prompting (Groq):** numbered `<facts>` and `<lore>` evidence with "use only the evidence" rules and cited
  tags ([F2], [L1]). A streaming guard drops invented citations and blocks sentences that name unstarted story
  quests.
- **LLM gateway:** Groq streaming with retry-after handling and a model fallback chain to fit the free tier.
- **Conversation memory:** the last 12 exchanges are kept word for word. Older ones become short notes, and a note
  is dropped if its names, numbers or wording don't match what was said. Memory is kept per character, and the player
  can make him forget everything.
- **Phone access:** the same app over [Tailscale](https://tailscale.com), behind a password. It listens only on the
  PC's private Tailscale address, and game and key settings stay desktop-only.
- **In-game plugin (C++):** CommonLibSSE-NG plugin with three modes: chat (pauses the game), quick panel
  (keeps playing) and push-to-talk voice (Groq Whisper).

## Evaluation

Every layer has its own eval. All numbers below are from real runs on the author's game and saves.
The answer eval was run on the Groq engine; the local model has its own suite, further down.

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
  questions. That was one reason for the fine-tune below.

## Fine-tuning a local model ([`finetune/`](finetune/))

Fahdon's local model is a QLoRA fine-tune of **Qwen3-4B**, trained on a 6 GB laptop GPU (RTX 3060). It has been through
three rounds, each aimed at what the previous evaluation got wrong:

| | Aim | Outcome |
|---|---|---|
| **ft1** | voice, lore facts, answering from pages | Used pages well, but guessed confidently: hallucination on unseen facts rose from 19% to 36% ([report](eval/reports/fahdon-v2-eval.md)) |
| **ft2** | honesty (R-Tuning), realistic players, live scenes | Hallucination without pages fell from 45% to 25%; preferred over ft1 in about 75% of blind comparisons ([report](eval/reports/fahdon-v3-eval.md)) |
| **ft3** | long conversations | Passes more multi-turn conversations, at a cost in lore recall ([report](eval/reports/fahdon-v4-eval.md)) |

**ft3 with the DRY anti-repetition sampler, which is what the app runs, against ft2:**

| | ft2 | ft3 + DRY | |
|---|---|---|---|
| Long conversations passed (26) | 1 | **8** | p = 0.016 |
| All conversations passed (60) | 15% | **32%** | p = 0.041 |

**What ft3 made worse** (measured without DRY): recall of core lore with no pages to read (54% → 45%) and general
knowledge on MMLU (63% → 57%), both significant. In a blind comparison of overall feel, ft3 and ft2 were a coin flip.
Two thirds of the conversation tests still fail, mostly through repetition or invented details.

- **Dataset:** 4,336 examples, about 45% multi-turn. Claude Haiku writes them from UESP passages or save facts, and
  code checks plus a second Haiku pass reject bad ones. Facts are split by article, and a contamination check must pass
  before training.
- **Evaluation:** a fixed suite covering knowledge, honesty, use of pages, persona, conversation, save questions and
  forgetting. It is graded by rules first and an LLM judge second, with confidence intervals and paired McNemar tests.
- **Memory notes:** when Groq writes them, all 20 notes checked were true to the conversation. The local model managed
  19 of 25, so Groq writes them first.
- **In game:** about 3.3 GB of VRAM next to Skyrim's 1.7 GB in one indoor play session, with no stutter noticed.

## Known issues

- **The Groq engine still has an older persona** and doesn't receive the long-term memory notes, so Fahdon changes
  character when the local model is off.
- **Memory can keep his own mistakes.** Notes are checked against what was said, not against the lore.
- **"Tell me my whole story so far" gets a thin answer** from the local model.
- Nothing is packaged: there is no installer, and the fine-tuned weights aren't published.

## Repository layout

```
app/           Python companion app (companion/ package, Groq prompts in data/prompts/*.txt, tests/, tools/)
plugin/        C++ SKSE plugin (CommonLibSSE-NG, ImGui overlay, WinHTTP IPC, waveIn voice)
character/     Fahdon's backstory, voice guide and the local model's system prompt
factbank/      1,530 lore facts from UESP, split by article into taught / calibration / held-out
finetune/      dataset builders, QLoRA training
eval/          retrieval, router, answer and memory evals; the model suite (suite/) and its reports (reports/)
CLAUDE.md      guide to the codebase for Claude Code
plan.md, technical-design.md   original design notes and decision log
```

## Running it

Windows, Skyrim SE/AE, Python 3.11 and a free [Groq](https://console.groq.com) API key. The key is stored in
Windows Credential Manager, not in the project's files.

```powershell
pip install -r app/requirements.txt
python app/fahdon.py              # companion window: first-run setup finds the game and asks for the key
python app/tools/chat.py          # or a terminal chat
python -m pytest app/tests        # tests (some need the game installed)
```

For the local model, `app/tools/start_local_model.ps1` starts `llama-server` with the Qwen3-4B GGUF and the LoRA
adapter. The weights aren't in this repository, so you would have to train the adapter yourself. Without a local model
the app uses Groq.

The in-game plugin needs SKSE and Address Library. To build it, run `plugin/build.ps1` (VS 2022 Build Tools +
vcpkg).

## Notes

- No game files are in this repository. Game text is read from the player's own installation at runtime, and
  training data or eval results built from it or from saves stay private.
- The fact bank and eval suite contain passages from the [UESP wiki](https://en.uesp.net) (CC BY-SA 2.5), which
  sometimes quote the games, and a sample of MMLU (MIT). See [LICENSE](LICENSE).
- The optional UESP lore pack is built from UESP's public dump (CC BY-SA 2.5) and credited in the app.
- Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer.
- The Elder Scrolls and Skyrim are trademarks of ZeniMax Media Inc. This project is not affiliated with Bethesda.

License: [MIT](LICENSE)

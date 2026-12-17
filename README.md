# Fahdon: an AI companion for Skyrim

**Fahdon** ("friend" in Skyrim's dragon language) is an AI companion for *The Elder Scrolls V: Skyrim*, a large
open-world fantasy RPG. You ask it questions in plain English, inside the game or in a companion window, and it
answers from **your own save file** and **the game's own texts**:

- *"Where was I in the story?"* / *"What should I do next?"*: it reads your save and recaps your journey.
- *"Who is Delphine?"* / *"What happened to the Dwemer?"*: it answers lore questions from your game's texts and
  the UESP wiki, without spoilers beyond your progress.
- In game, point at a person, book or place and ask about it, by typing or by voice.

It's built for players coming back after a long break who have forgotten everything. Fahdon answers from sources
it has looked up and is meant to say so when they don't cover a question. How often he actually does is measured below.

He runs on a **fine-tuned Qwen3-4B on your own GPU**. No cloud model ever answers for him; an optional one
(Jev) only works out what kind of question you asked and which memory notes are worth keeping.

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
│              (game      (embedding kNN + rules,           │                    (local,    (spoilers,
│               vocab)     7.7k names)                       │                     fine-tuned) stray tags)
│                                                            │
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
- **One local model:** every answer comes from the fine-tuned Qwen3-4B in `llama-server`, given the prompt layout it
  was trained on: persona, memory notes, recalled pages, save facts and live scene. If it isn't running, the app says so.
- **Answers from the save:** for "where was I?", "what's next?" and "how many…?", code writes the answer from the save and
  Fahdon only adds a short remark, which is dropped if it names or counts anything. A number the save doesn't keep is
  called unknown instead of being replaced by a similar one.
- **Story telling:** "tell me my story from the beginning" is told a couple of quests at a time, so the small model can't
  skip ahead. Code checks each part against the quest journal. After three failed tries, that part is told in the
  journal's own words. Your next step is written from the save.
- **Fewer tics:** stock phrases he used in his last few answers ("keep walking", "are you testing me?") are cut from new
  ones and from the history he is shown, so he doesn't copy himself.
- **Streaming guard:** blocks sentences that name story quests you haven't started, and strips stray markup.
- **Question sorting:** with a [TypeSafe](https://typesafe.ai) key, its hosted model Jev decides what kind of question it is (14
  labels, about 0.4 s), and a few local rules correct its known mistakes. This sends each question and the one before it to
  TypeSafe. Without a key, or offline, the local router does it.
- **Groq (optional):** turns speech into text for voice mode and writes the memory notes. It never answers questions.
- **Conversation memory:** the last 12 exchanges are kept word for word. Older ones become short notes. With a
  TypeSafe key, Jev decides which notes are true to what you said and will matter later, so it is sent each new note and
  your lines behind it. Code still drops names and numbers you never said. Without Jev, stricter word rules decide. Of
  Fahdon's own words, only promises he can keep by talking are noted. Memory is kept per character, and the player can
  make him forget everything.
- **Phone access:** the same app over [Tailscale](https://tailscale.com), behind a password. It listens only on the
  PC's private Tailscale address, and game and key settings stay desktop-only.
- **In-game plugin (C++):** CommonLibSSE-NG plugin with three modes: chat (pauses the game), quick panel
  (keeps playing) and push-to-talk voice (Groq Whisper).

## Evaluation

Every layer has its own eval. All numbers below are from real runs on the author's game and saves.
The local model also has its own, much larger suite, further down.

| Layer | Eval | Result |
|---|---|---|
| Retrieval | 50 labeled lore queries ([`eval/retrieval`](eval/retrieval)) | **hit@8 98%, hit@3 92%, MRR 0.81, ~22 ms** (hybrid). A cross-encoder re-ranker was tested and **dropped**: it added ~930 ms with no hit@8 gain. |
| Router | 120 messy phone-style questions written blind by another model ([`compare_jev.py`](eval/router/compare_jev.py)) | **92% (111/120)** with Jev, ~0.3–0.4 s. The local router alone gets **81%** in 0.1 s on the same set (68% on an earlier one). On 62 tidy questions ([`eval/router`](eval/router)) its fast part, without the local model's second opinion, passes 59 in **13 ms**. |
| Answers (end to end) | 39 questions: lore, the player's game, spoilers, unanswerable, off-topic, prompt injection ([`eval/answers`](eval/answers)) | Local model (ft3), rule checks only: **74% pass (29/39)**: lore 12/15, the player's game 9/9, spoilers 4/4, injections 2/2, unanswerable and off-topic 0/7. First text in **0.71 s** (p50). |
| Save parsing | golden tests on 21 real saves ([`app/tests`](app/tests)) | **0 errors**; 62,598 quest alias fills decoded; 2,274 quests read in 0.84 s |
| Quest guide | the author's active quests | current walkthrough step located for **17/17** quests |

The answer eval's rules check required facts, spoiler and injection strings, refusing only when it should, proper names
that appear nowhere in the evidence (a hallucination signal) and style. `--judge` adds an LLM judge (gpt-oss-120b on
Groq) for faithfulness, usefulness and persona; it hasn't been run on the local model yet.

**How to read the 74%:** all seven unanswerable and off-topic questions got an honest "I don't know" in character ("gone
from my mind"), which the refusal rule doesn't recognise, so they count as failures. The rules also let vague answers
through: "What have I done in the Dragonborn questline?" passed with "I can't see your journal from here". An earlier
cloud version of the app, since removed, scored 92% with a prompt and rules built around source citations.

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
  19 of 25, so Groq writes them first when there is a key. (Measured before notes of his own claims were banned.)
- **In game:** about 3.3 GB of VRAM next to Skyrim's 1.7 GB in one indoor play session, with no stutter noticed.

## Known issues

- **He can still get facts wrong**, even with the right page in front of him. For people, he is now given
  the opening of their wiki article, which fixed most "who is…" answers I tried.
- **Memory is strict.** If the player only answers "no" to his question, the decision isn't noted.
- **Long stories are complete but not perfect.** He can still mix up small details or the order of
  two quests.
- Nothing is packaged: there is no installer, and the fine-tuned weights aren't published.

## Repository layout

```
app/           Python companion app (companion/ package, tests/, tools/)
plugin/        C++ SKSE plugin (CommonLibSSE-NG, ImGui overlay, WinHTTP IPC, waveIn voice)
character/     Fahdon's backstory, voice guide and system prompt
factbank/      1,530 lore facts from UESP, split by article into taught / calibration / held-out
finetune/      dataset builders, QLoRA training
eval/          retrieval, router, answer and memory evals; the model suite (suite/) and its reports (reports/)
CLAUDE.md      guide to the codebase for Claude Code
plan.md, technical-design.md   original design notes and decision log
```

## Running it

Windows, Skyrim SE/AE, Python 3.11, a GPU with about 3.5 GB of free memory, and the local model. A free
[Groq](https://console.groq.com) API key is optional, for voice and better memory notes. It is stored in Windows
Credential Manager, not in the project's files. A TypeSafe key is optional too, for better question
sorting and memory notes: put `TYPESAFE_API_KEY=...` in `.env` (git-ignored). `FAHDON_JEV=off` switches it off.

```powershell
pip install -r app/requirements.txt
powershell -ExecutionPolicy Bypass -File app\tools\start_local_model.ps1     # the model; leave it running
python app/fahdon.py              # companion window
python app/tools/chat.py          # or a terminal chat
python -m pytest app/tests        # tests (some need the game installed)
```

`start_local_model.ps1` starts `llama-server` with the Qwen3-4B GGUF and the LoRA adapter. The adapter's weights aren't
in this repository, so you would have to train it yourself.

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

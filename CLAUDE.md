# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fahdon is an AI companion for Skyrim SE/AE: a Python app that answers questions from the player's save and the game's
own texts, a C++ SKSE plugin (in-game overlay and voice), and a pipeline that fine-tunes and evaluates a local Qwen3-4B.

## Commands

Windows, Python 3.11. Run from the repository root unless noted.

```powershell
pip install -r app/requirements.txt
powershell -ExecutionPolicy Bypass -File app\tools\start_local_model.ps1    # REQUIRED: the model, on :8080 (llama-server)
python app/fahdon.py                # desktop window; --browser = use a browser, --serve = server only, prints the URL
python app/tools/chat.py            # terminal chat: /recap /spoiler 0-3 /sources /debug

python -m pytest app/tests                                                  # all tests
python -m pytest app/tests/test_memory.py                                   # one file
python -m pytest app/tests/test_memory.py::test_verify_accepts_grounded_notes   # one test

powershell -ExecutionPolicy Bypass -File plugin\build.ps1                   # -> plugin\build\release\Fahdon.dll
```

- Tests skip themselves when the game, the frozen save in `app/tests/fixtures/` (git-ignored) or the local model
  (`test_app_api.py`) is missing, so check the skip count before calling a run green.
- The built DLL is not deployed automatically. The game loads `<Skyrim>\Data\SKSE\Plugins\Fahdon.dll`.
- The app must be restarted to pick up Python changes; files in `ui/static/` only need a page reload.

Evals (each script's docstring lists its options):

```powershell
python eval/retrieval/run_retrieval_eval.py --show-misses
python eval/router/run_router_eval.py --show-misses        # no LLM calls
python eval/answers/run_answer_eval.py --judge             # end to end on the local model; --judge uses Groq quota
python eval/memory/run_memory_test.py                      # needs llama-server + the Haiku judge (paid)
python eval/suite/run_suite.py --name <run> --judge haiku  # model suite against :8080; resumable; Haiku is paid
python eval/suite/run_suite.py --compare <runA> <runB> --judge haiku
```

## Architecture

### Answering a question

`Session.ask` in `app/companion/orchestrator/session.py` is the hub for the window, the terminal chat, the game overlay
and the phone:

speller → `nlu/router.py` (Jev or local: intents + linked entities) → `facts/recipes.py` `EvidenceBuilder` (facts from the save,
lore passages, quest walkthrough, live scene) → prompt → local model → `guards/streaming.py` (blocks sentences
naming unstarted story quests, strips stray tags) → `memory.py`.

What a question *can* be answered from is decided by its intents in `EvidenceBuilder.build`. When an answer is vague or
wrong, check the evidence there before blaming the model.

### The model and its prompt

Only the fine-tuned local model (llama-server on :8080) answers as Fahdon. If it isn't running, `Session` raises
`NO_ENGINE` and the player is told; there is deliberately no cloud stand-in. Groq (`llm/gateway.py`) is optional and only
transcribes voice and writes memory notes first (the evals also use it as a judge). Don't make it answer.

`prompting/messages.py` picks pages, facts and the live scene within the context budget, and `prompting/fahdon.py` lays
out the system prompt around the persona in `character/system_prompt.txt`. He doesn't cite sources.

`prompting/fahdon.py` is also the builder used by the training data and the eval suite. The model learned that exact
layout, so changing it (or `character/system_prompt.txt`) puts the app out of step with the trained model and makes
earlier eval results incomparable.

Questions are sorted by Jev (`nlu/jev.py`, TypeSafe's hosted model). The author approved sending it the question and the
previous one, and new memory notes with the player's lines behind them; don't add anything else. Without a key, or when it fails, the local router decides: `bge-small` similarity to
`app/data/intents.yaml`, rules, and a second opinion from the local model (`nlu/judge.py`: fine-tune off, one label,
~0.1 s). Both pick from the 14 `LABELS` in `judge.py` and both misjudge stories, so `Router._story` and `_sort_by` correct
them. `eval/router/cases.yaml` is too tidy to show real problems: test with messy wording and follow-ups
(`eval/router/compare_jev.py`). `app/tests/conftest.py` switches Jev off for the tests.

"Tell me my whole story" questions (`Understanding.story`) and the recap take another path: `EvidenceBuilder.story_facts`
lists the storyline's quests in order, and `orchestrator/story.py` has the model tell them two or three at a time,
continuing its own text, with each part checked by `faults()`; after three failed tries `from_journal()` is used instead.
The closing "your next step" sentences come from code because the model told unfinished quests as done.

"Where was I", "what's next" and "how many" answers are written by code (`Evidence.lead`, from `orchestrator/lead.py` and
`EvidenceBuilder.stats`). The model continues from that text as an assistant prefill, and `remark_from()` drops any remark
that names or counts something. Prefer this pattern over prompting when an answer must be right.

`guards/habits.py` cuts stock phrases he used in the last six answers, also from the history in the prompt. UESP pages
tagged as Skyrim events are hidden below full spoilers; `_who_is()` gives only the event-free opening for people the player
has met, so don't bypass `lore_allowed`.

### Game data and save

- `formats/` parses saves (`.ess`), plugins, archives and string tables. `world/store.py` turns the player's install
  into a cached world store (quests, entities, lore chunks, FTS5 index, embeddings), rebuilt when the load order,
  files or `SCHEMA_VERSION` change. Bump `SCHEMA_VERSION` when changing what it stores.
- `facts/progress.py` joins save state with quest definitions; `journal/` diffs successive saves into a session timeline.
- Records are identified by FormKey `(plugin, local id)`, never by runtime FormID, which depends on load order.
- Spoiler level (0 none, 1 hints, 2 directions, 3 full) affects evidence, prompt and guard together.

### Memory

`memory.py` keeps 12 exchanges word for word and compacts older ones into append-only notes, written by Groq first with
the local base model (LoRA off) as fallback. A new note is kept if Jev says
the player's own lines back it and it will matter later (`Jev.worth_remembering`); code always checks its names and numbers
(`names_backed`). When Jev can't answer, `supported()` and `useful()` decide; they compare words, so they also drop many
true notes told in other words. A note about Fahdon is kept only if it is a promise he can keep by talking, and code checks
that promise so his replies aren't sent to Jev.
His claims are never kept, because he gets things wrong and a note would come back to him as true. `/forget` clears
memory but not `memory/transcripts/*.jsonl`, the full log of real conversations. Tests must set `FAHDON_MEMORY_DIR` or
pass `root=` so they never touch real memory.

### Plugin ↔ app

The app serves FastAPI (`ui/server.py`) on a random localhost port with a per-launch token, and writes both to
`Documents\My Games\Skyrim Special Edition\SKSE\Fahdon\ipc.json`, which the plugin reads. The plugin posts to
`/api/game/*` (scene, target, ask, voice, event). In the plugin, touch game data only on the main thread, do networking
on the Ipc threads and draw in the Present hook. It may leave scene fields out (for example, goal distance when
indoors), so `scene_lines()` must tolerate missing keys.

`ui/remote.py` wraps the same app for phone access. It binds only to the PC's Tailscale address and blocks the game,
API-key and remote-settings endpoints. Keep new desktop-only endpoints blocked there too.

### Fine-tuning and eval suite

`factbank/` (facts split by article into core / calib / heldout) → `finetune/build_*.py` (Claude Haiku teacher) →
`decontaminate.py` → `train_qlora.py` → GGUF LoRA adapter → `eval/suite` → `eval/reports/`.

- **Naming is offset by one:** the first, second and third fine-tunes are ft1, ft2 and ft3, but their files are tagged
  `v2`, `v3` and `v4`. ft3 (`config_v4.yaml`, `finetune/runs/fahdon-v4-qwen3-4b`) is the app's current model.
- `python eval/suite/check_contamination.py <train file>` must exit 0 before any training.
- Suites `v1` and `v2` are frozen so runs stay comparable. Held-out articles and eval wordings must never reach the
  teacher.
- Haiku calls cost money. `evals/claude_teacher.py` caches replies and enforces a spending cap that persists in
  `spent.json`.
- Training runs in a separate venv and needs `HF_HOME=D:\AI\hf-cache` with `HF_HUB_OFFLINE=1`, otherwise it silently
  re-downloads the base model. `finetune/train_watchdog.ps1` sets these and resumes after memory kills.
- `evals/checks.py` `is_refusal` misses many in-character refusals ("gone from my mind"). The frozen suites and dataset
  builders use it too, so changing it makes earlier results incomparable.

## Things to know

- **Microsoft Store Python redirects `%LOCALAPPDATA%`.** The app's data (`LLMCompanion\`: memory, journal, world cache,
  packs, log) is really under `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.11_*\LocalCache\Local\`. The
  game can't see files written there, which is why `ipc.json` is in Documents.
- **The GitHub repository is public.** Anything containing game text or save details stays git-ignored: eval results,
  suite F, `finetune/data/fahdon_v*`, save fixtures. Check this before adding new generated files.
- The Groq key is in Windows Credential Manager; `ANTHROPIC_API_KEY` and `TYPESAFE_API_KEY` are in `.env`.
- UESP content comes from its official dump (`app/tools/export_uesp.py`, `build_uesp_pack.py`, `build_guide_pack.py`).
  Never scrape the site.
- `plan.md` and `technical-design.md` are mostly the original design from before the code. Trust the code, `README.md`
  and `eval/reports/` over them.

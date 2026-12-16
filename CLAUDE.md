# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Fahdon is an AI companion for Skyrim SE/AE: a Python app that answers questions from the player's save and the game's
own texts, a C++ SKSE plugin (in-game overlay and voice), and a pipeline that fine-tunes and evaluates a local Qwen3-4B.

## Commands

Windows, Python 3.11. Run from the repository root unless noted.

```powershell
pip install -r app/requirements.txt
python app/fahdon.py                # desktop window; --browser = use a browser, --serve = server only, prints the URL
python app/tools/chat.py            # terminal chat: /recap /spoiler 0-3 /sources /debug
powershell -ExecutionPolicy Bypass -File app\tools\start_local_model.ps1    # fine-tuned model on :8080 (llama-server)

python -m pytest app/tests                                                  # all tests
python -m pytest app/tests/test_memory.py                                   # one file
python -m pytest app/tests/test_memory.py::test_verify_accepts_grounded_notes   # one test

powershell -ExecutionPolicy Bypass -File plugin\build.ps1                   # -> plugin\build\release\Fahdon.dll
```

- Tests skip themselves when the game, the frozen save in `app/tests/fixtures/` (git-ignored) or a Groq key is missing,
  so check the skip count before calling a run green. `test_app_api.py` makes real Groq calls.
- The built DLL is not deployed automatically. The game loads `<Skyrim>\Data\SKSE\Plugins\Fahdon.dll`.
- The app must be restarted to pick up Python changes; files in `ui/static/` only need a page reload.

Evals (each script's docstring lists its options):

```powershell
python eval/retrieval/run_retrieval_eval.py --show-misses
python eval/router/run_router_eval.py --show-misses        # no LLM calls
python eval/answers/run_answer_eval.py --judge             # end to end; uses Groq quota
python eval/memory/run_memory_test.py                      # needs llama-server + the Haiku judge (paid)
python eval/suite/run_suite.py --name <run> --judge haiku  # model suite against :8080; resumable; Haiku is paid
python eval/suite/run_suite.py --compare <runA> <runB> --judge haiku
```

## Architecture

### Answering a question

`Session.ask` in `app/companion/orchestrator/session.py` is the hub for the window, the terminal chat, the game overlay
and the phone:

speller → `nlu/router.py` (intents + linked entities) → `facts/recipes.py` `EvidenceBuilder` (facts from the save,
lore passages, quest walkthrough, live scene) → prompt → streaming LLM → `guards/streaming.py` (removes invented
citations, blocks sentences naming unstarted story quests) → `memory.py`.

What a question *can* be answered from is decided by its intents in `EvidenceBuilder.build`. When an answer is vague or
wrong, check the evidence there before blaming the model.

### Two engines, two prompt formats

Each question goes to the local model if llama-server answers on :8080, otherwise to Groq. They do not share a prompt:

| | Local (fine-tuned Qwen3-4B) | Groq |
|---|---|---|
| Built by | `prompting/local_prompt.py` → `prompting/fahdon.py` | `prompting/prompts.py` |
| Persona | `character/system_prompt.txt` (cursed scholar) | `app/data/prompts/system.txt` (older persona) |
| Evidence | in the system prompt, no citations | numbered `<facts>`/`<lore>` in the user turn, cited as `[F1]`, `[L2]` |
| History | 12 exchanges + long-term memory notes | 6 exchanges, no memory notes |

A change to behaviour usually has to be made, and checked, on both paths.

`prompting/fahdon.py` is also the builder used by the training data and the eval suite. The model learned that exact
layout, so changing it (or `character/system_prompt.txt`) puts the app out of step with the trained model and makes
earlier eval results incomparable.

Groq prompt wording lives in `app/data/prompts/*.txt`, not in code. See the README.txt there for conventions, keep
`system.txt` under about 700 tokens, and run `test_prompts.py` after editing.

### Game data and save

- `formats/` parses saves (`.ess`), plugins, archives and string tables. `world/store.py` turns the player's install
  into a cached world store (quests, entities, lore chunks, FTS5 index, embeddings), rebuilt when the load order,
  files or `SCHEMA_VERSION` change. Bump `SCHEMA_VERSION` when changing what it stores.
- `facts/progress.py` joins save state with quest definitions; `journal/` diffs successive saves into a session timeline.
- Records are identified by FormKey `(plugin, local id)`, never by runtime FormID, which depends on load order.
- Spoiler level (0 none, 1 hints, 2 directions, 3 full) affects evidence, prompt and guard together.

### Memory

`memory.py` keeps 12 exchanges word for word and compacts older ones into append-only notes, written by Groq first with
the local base model (LoRA off) as fallback. Every note is checked against the lines it came from. This proves a note
matches what was *said*, not that it is true. `/forget` clears memory but not `memory/transcripts/*.jsonl`, the full
log of real conversations. Tests must set `FAHDON_MEMORY_DIR` or pass `root=` so they never touch real memory.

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
- `finetune/build_dataset.py` and `finetune/evaluate.py` belong to the old citation-style design.

## Things to know

- **Microsoft Store Python redirects `%LOCALAPPDATA%`.** The app's data (`LLMCompanion\`: memory, journal, world cache,
  packs, log) is really under `%LOCALAPPDATA%\Packages\PythonSoftwareFoundation.Python.3.11_*\LocalCache\Local\`. The
  game can't see files written there, which is why `ipc.json` is in Documents.
- **The GitHub repository is public.** Anything containing game text or save details stays git-ignored: eval results,
  suite F, `finetune/data/fahdon_v*`, save fixtures. Check this before adding new generated files.
- The Groq key is in Windows Credential Manager; `ANTHROPIC_API_KEY` is in `.env`.
- UESP content comes from its official dump (`app/tools/export_uesp.py`, `build_uesp_pack.py`, `build_guide_pack.py`).
  Never scrape the site.
- `plan.md` and `technical-design.md` are mostly the original design from before the code. Trust the code, `README.md`
  and `eval/reports/` over them.

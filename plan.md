# Skyrim LLM Companion — Project Plan

> Companion name: **Fahdon**. The mod's own title is still open (see Open Decisions).
> Status: **working, not packaged.** The app, the in-game plugin, voice, the fine-tuned local model, conversation memory
> and phone access all work on the author's PC. Sections 1–7 are the original plan from 2026-11-10 and may differ from
> what was built (for example, they make Groq the default engine, which no longer answers at all); see [`README.md`](README.md) for the current state and [`eval/reports/`](eval/reports/) for results.
> Last updated: 2026-12-16

---

## 1. Vision

A publishable Skyrim SE/AE mod that lets the player **talk to an AI about their own game**:

- "Where was I in the main story?" / "What did I do in the Thieves Guild?"
- **Point at something in the world and ask about it** (inspired by the Minecraft *Verity* AI mod):
  - point at a **book** → "summarize this"
  - point at an **NPC** → "what's my history with them?"
  - point at a **ruin / item / shrine / creature** → "what's the lore behind this?"
- General **lore questions**, answered from real sources with citations.
- A **"Previously in Skyrim…" recap** when loading a save, for players returning after a long break.

Origin: the author is returning to Skyrim after ~2 years and has forgotten everything. Test character: "Zjokovik", level 31, last seen in Bloodskal Barrow (Dragonborn DLC).

---

## 2. Agreed decisions

| Topic | Decision |
|---|---|
| Architecture | **Separate companion app** (AI, save reading, game-data reading) + **thin SKSE plugin** (crosshair, live state, overlay). They talk over a local connection. |
| Default AI mode | **Cloud (Groq)**. The player pastes their own free Groq API key. |
| Local mode | **Optional, installed later** by the player if they want it. Model: **Qwen 3 4B**, thinking mode off. |
| Build order | **Phase 1 = companion app first**, then the in-game plugin and overlay. |
| Memory journal | **Yes** |
| Overlay style | **Skyrim-styled** (parchment, game-like fonts, matching menus) |
| Pause while the overlay is open | **Player's choice**: Pause / Slow motion / Keep playing (+ optional "pause only in combat") |
| Lore | Search the lore library first, then answer from what was found. Cite sources. Spoiler-filtered. Model's own knowledge only as a labeled last resort. |
| Spoilers | Player-selectable spoiler level, applied to quests **and** lore |
| Publishing | Nexus Mods (Utilities category). Ship no Bethesda files. |
| Companion name | **Fahdon**: dovahzul for "friend" (Paarthurnax: *"Bahlaan fahdonne"*). A loyal friend who remembers the journey. Uses only game-confirmed dragon words. |

---

## 3. System architecture

```
┌──────────────────── Skyrim (Phase 2+) ────────────────────┐
│  SKSE plugin (C++, CommonLibSSE-NG + Address Library)     │
│   • crosshair target detection (book / NPC / item / etc.) │
│   • reads live game state (quests, NPC relations, etc.)   │
│   • Skyrim-style chat overlay + hotkey                    │
│   • pause / slow-mo / keep-playing modes                  │
│   • logs live events for the memory journal (Phase 3)     │
└──────────────────────────┬────────────────────────────────┘
                           │ localhost only (127.0.0.1), WebSocket or named pipe
┌──────────────────────────▼────────────────────────────────┐
│  Companion app (Phase 1)                                  │
│   ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐  │
│   │ Save reader  │ │ Game-data    │ │ Lore library     │  │
│   │ (.ess/.skse) │ │ reader (ESM/ │ │ (hybrid search)  │  │
│   │              │ │ ESP/BSA/str) │ │                  │  │
│   └──────┬───────┘ └──────┬───────┘ └────────┬─────────┘  │
│          └──────► Fact builder ◄─────────────┘            │
│                 (turns raw IDs into readable facts)       │
│                         │                                 │
│               Context assembler (picks only relevant      │
│               facts + lore passages for this question)    │
│                         │                                 │
│               LLM client (OpenAI-compatible API)          │
│                 ├── Groq cloud (default)                  │
│                 └── Local llama.cpp server (optional)     │
│                         │                                 │
│   Memory journal · Settings · Recap generator · Chat UI   │
└───────────────────────────────────────────────────────────┘
```

**Key design trick:** both Groq and the local `llama-server` (llama.cpp) speak the same **OpenAI-compatible chat API**. The app has **one LLM client**, and switching modes just changes the URL and key.

---

## 4. AI backends

### 4.1 Cloud mode — Groq (DEFAULT)
- The player gets a free key at console.groq.com and pastes it in during first-run setup.
- Endpoint: OpenAI-compatible Groq API.
- Model: **configurable**. The app fetches Groq's model list and offers a sensible default (fast, small, good instruction following). Pick the exact default during Phase 0 testing, since Groq's model lineup changes over time.
- Must handle:
  - **rate limits (HTTP 429)** on the free tier → retry with backoff and a friendly message
  - invalid or expired keys → clear error plus a "re-enter key" button
  - no internet → suggest local mode
- **API key storage:** Windows DPAPI / Credential Manager, never in plain text, never logged.
- **Privacy notice (shown at setup):** cloud mode sends the *selected facts and question* to Groq, never the save file itself. Wording must be honest and clear.

### 4.2 Local mode — Qwen 3 4B (OPTIONAL, installed later)
- Installed from the settings screen ("Install local mode"). It downloads:
  - the `llama-server` binary (llama.cpp, MIT license)
  - the **Qwen 3 4B** GGUF model (Q4_K_M, ~2.5 GB; Apache 2.0 license)
- Not bundled in the Nexus download, which keeps the mod small.
- Thinking mode **off** (`/no_think` or the chat-template flag).
- **Smart placement by free video memory**, checked at startup:
  - plenty free → whole model on the GPU (fastest)
  - some free → partial GPU offload
  - little free (heavy modded Skyrim running) → CPU only
  - the player can override this in settings
- The model stays loaded while the app runs, so the first question has no delay.
- Future: optional **fine-tuned "Skyrim Qwen 3 4B"** trained on Skyrim Q&A for better answers at the same speed (like Verity's `verity-3b`).

### 4.3 Speed techniques (both modes)
| Technique | Effect |
|---|---|
| Stream tokens | First words in under a second |
| Thinking off (local) | Several times faster |
| Small, focused context | Only the relevant facts and passages are sent |
| Keep model loaded (local) | No cold start |
| Prompt prefix caching | The fixed instructions are processed once |
| Background pre-compute | Recap and summaries of carried books prepared ahead of time |
| Short answers by default | 2–4 sentences, plus a "tell me more" button |

---

## 5. Data sources

### 5.1 Save files (`.ess` + `.skse` co-save)
Location: `Documents\My Games\Skyrim Special Edition\Saves\` (also handle the GOG folder name and custom save paths, e.g. from MO2 profile-local saves).

Extract:
- **Header:** player name, level, location, in-game date, race, sex, XP, play time, screenshot (show it in the save picker)
- **Plugin list:** full + light (ESL) plugins, to map form IDs to the correct plugins
- **Global data:** misc stats (quests completed, dragons killed, locations discovered, bounties, etc.), player location, global variables
- **Change forms:**
  - **Quests:** running / completed / stage flags / objectives
  - **NPCs:** dead or alive, relationship changes
  - **Locations:** cleared flags
  - **Player:** inventory, perks, spells known (later scope)
- **Compression:** SE/AE save bodies use LZ4 (some saves may use zlib or be uncompressed). Support all three.
- **Versions to support:** SE 1.5.97, AE 1.6.x (incl. 1.6.318, 1.6.640, 1.6.1170+), GOG. Form-version differences must be handled.
- Reference: the UESP "Save File Format" documentation. **Write our own parser** (don't copy GPL code from other save tools).

### 5.2 Game data (ESM / ESP / ESL, read from the player's install)
| Record | Used for |
|---|---|
| `QUST` | quest names, stage journal text, objective text, aliases (which NPCs and places a quest involves) |
| `BOOK` | full book text (for summaries and lore) |
| `LSCR` | loading-screen lore snippets |
| `NPC_` | names, race, factions, class |
| `FACT` | faction names |
| `RELA` | NPC relationships (e.g. spouses, family) |
| `LCTN` / `CELL` | location names, hierarchy (hold → city → dungeon) |
| `DIAL` / `INFO` | dialogue lines (lore and NPC context) |
| `WEAP` / `ARMO` / `MISC` / `INGR` / `ALCH` / `SPEL` / `MGEF` | item and spell names and descriptions |

- Load order: read from the save's plugin list; fall back to `%LOCALAPPDATA%\Skyrim Special Edition\plugins.txt`.
- **Localized strings:** most official plugins store text in `.STRINGS` / `.DLSTRINGS` / `.ILSTRINGS` files, often packed inside `.bsa` archives. Needs a **BSA reader** (SSE BSA v105, LZ4 frames). English first, but design for any language.
- **Mod managers:**
  - Vortex uses hardlinks into `Data`, so it works directly.
  - **Mod Organizer 2 uses a virtual file system.** The app must either be launched through MO2 or be pointed at the MO2 instance/profile. Plan for both.
- Cache parsed data on disk. Rebuild only when the load order or plugin files change (hash/timestamp check).

### 5.3 Lore library
- **Tier 1, built locally from the player's game (always on):** all books, loading screens, descriptions, dialogue — **including mods and Creation Club content**. Built on first run (minutes) and rebuilt when the load order changes.
- **Tier 2, optional UESP lore pack (separate download):** deeper history, timelines, Daedric Princes, etc.
  - ⚠️ **Before publishing:** verify UESP's content license (believed to be CC BY-SA, which allows reuse with credit) and their terms for downloading content. Consider contacting UESP. Show credit in the app.
- **Tier 3, the model's own knowledge:** last resort only, always labeled "not found in your game's texts, may be inaccurate".

**Search:**
- Hybrid: **keyword (BM25)**, which catches exact names like *Ysgramor* and *Lorkhan*, plus **meaning search** with a small local embedding model (~100 MB, CPU only, so it doesn't compete with Skyrim for video memory).
- Chunk long books into passages and keep book and section metadata.
- **Target-aware queries:** what the player points at expands the search (e.g. a Dwemer ruin adds "Dwemer"; a Thalmor NPC adds "Thalmor, Aldmeri Dominion"; Mehrunes' Razor adds "Mehrunes Dagon").
- Answers **cite sources**: book titles, loading screen, UESP page.
- When sources disagree (unreliable narrators), say so.

---

## 6. Features in detail

### 6.1 Chat about your save (Phase 1)
- Pick a save (list with screenshots, character name, level, location, date) or use the most recent automatically.
- Ask anything: story position, quest details, factions, stats, "what was I doing last?"
- **Context assembler** decides what goes to the model:
  - always: a short character summary (name, level, race, location, play time)
  - plus: facts relevant to the question (matching quests, NPCs, locations), found via keyword and meaning search over the facts
  - plus: lore passages if the question is lore-like
- System prompt rules: answer only from the provided facts and lore, say "I don't know" when unsure, respect the spoiler level, keep it short unless asked.

### 6.2 "Previously in Skyrim…" recap (Phase 1)
- Generated per save, TV-recap style: main quest position, active faction lines, the last few things you did, where you are now, suggested next steps (spoiler-level aware).
- Cached, regenerated only when the save changes.

### 6.3 Memory journal (Phase 1 basic, Phase 3 full)
- **Phase 1, save diffing:** every new save is compared with the previous one: quests started, advanced or completed, stats changed, locations discovered, NPCs who died, level-ups. This produces dated journal entries ("Day 142, 4E 201: completed *The Only Cure*, discovered Bloodskal Barrow").
- **Phase 3, live events from the SKSE plugin:** conversations (who and which topic), gifts, followers joining or leaving, combat, kills, books read, items acquired, places entered.
- Stored as a small file per character next to (not inside) the saves. Never modify save files.
- Powers "what's my history with this NPC?" in detail, from the install date onward.
- Before the install date, NPC history is reconstructed from quests, aliases and relationship state. The app tells the player this honestly.

### 6.4 Spoiler control (Phase 1)
| Level | Behavior |
|---|---|
| 0 — None | Only things you've already done or seen |
| 1 — Hints | Vague nudges ("someone in Whiterun might know more") |
| 2 — Directions | Clear next step ("talk to Farengar in Dragonsreach") |
| 3 — Full | Everything, including outcomes |

Applies to quest questions and to wiki lore about quests the player hasn't reached. In-game books and loading screens are always allowed.

### 6.5 Point-and-ask (Phase 2)
- A hotkey opens the overlay with the **current crosshair target already attached** as context.
- Quick buttons depend on the target type:

| Target | Quick actions | Data used |
|---|---|---|
| Book / note | Summarize · Key points · Lore behind it | the book's full text (pre-summarized and cached for long books) |
| NPC | Our history · Who is this? · Lore | quests and aliases they appear in, relationship rank, spouse/follower/housecarl, factions, journal entries |
| Location / door | Have I cleared this? · What's here? · Lore | location cleared flags, related quests, lore |
| Weapon / armor | Better than mine? · Lore | item stats vs. equipped gear |
| Ingredient | What does it do? | **only discovered effects** (no spoilers) |
| Creature / enemy | How do I beat it? · Lore | stats, resistances, lore |
| Shrine / artifact | Lore · Related quest | the associated god or Daedric Prince |

### 6.6 In-game overlay (Phase 2)
- **Skyrim-styled:** parchment background, game-like fonts, matching colors and sounds.
  - ⚠️ Skyrim's own font can't be redistributed. Use a free look-alike font (check its license) or load the game's font from the player's install at runtime.
- Streams text as it arrives.
- Pause modes (setting): **Pause / Slow motion (~10% time) / Keep playing**, plus an optional "pause only in combat".
- Captures keyboard input while open (the character doesn't move). Gamepad support later.
- Configurable hotkey(s); defaults chosen to avoid conflicts with popular mods.
- Implementation options (decide in Phase 2): **ImGui D3D11 hook** (proven, flexible styling) vs. **Scaleform menu** (most native-looking, harder) vs. an HTML-based UI framework for SKSE. Leaning: ImGui with heavy Skyrim styling.

### 6.7 Companion app UI (Phase 1)
- Local window with a Skyrim-style theme: save picker, chat, recap, journal, settings.
- First-run setup wizard:
  1. detect the game install (Steam/GOG registry and library folders) and the saves folder
  2. detect the mod manager (Vortex / MO2 / manual)
  3. paste the Groq API key (with a link and a short guide), plus the privacy notice
  4. build the lore library (progress bar)
  5. optional: install local mode
- Settings: AI mode, Groq model, local GPU/CPU placement, spoiler level, answer length, hotkeys, pause mode, language.

---

## 7. Technology (proposed — to confirm before building)

| Part | Proposal | Why |
|---|---|---|
| Companion app | **Python 3.11** backend + local web UI (HTML/CSS/JS, Skyrim theme), packaged as a single `.exe` with PyInstaller | fast to build, great AI/search libraries; the author already has Python 3.11.9 |
| LLM client | OpenAI-compatible HTTP client with streaming | one client for Groq and local |
| Local inference | `llama-server` (llama.cpp) as a child process | fast, MIT, GPU or CPU, no Python CUDA mess |
| Embeddings | small ONNX embedding model via an ONNX-runtime-based library (CPU) | small, no PyTorch in the `.exe` |
| Keyword search | BM25 (pure Python) | exact-name matching |
| Storage / cache | SQLite (facts, lore chunks, journal, cache) | single file, reliable |
| SKSE plugin | C++23, **CommonLibSSE-NG**, Address Library, CMake + vcpkg, Visual Studio 2022 | one DLL for SE/AE/GOG |
| App ↔ plugin | WebSocket or named pipe on localhost | simple, low-latency |

Alternatives considered: C#/.NET for the app (good Windows packaging; Mutagen exists for plugin reading but check its license), or C++ everywhere. Decide in Phase 0.

Known packaging risk: PyInstaller `.exe` files sometimes trigger antivirus false positives. Mitigations: onedir build, consider code signing, publish the source on GitHub.

---

## 8. Phases and milestones

### Phase 0 — Research spikes (prove the risky parts first)
- [x] Parse the `.ess` header + plugin list from the author's real saves *(S1: all 21 saves, ~150 ms each)*
- [x] Decompress the save body and locate quest change forms. Confirm we can read quest stage / completion reliably. *(S2/S3: 0 errors across all 21 saves; every stage/objective index matches the quest definitions)*
- [x] Read `Skyrim.esm` QUST + BOOK records, and resolve localized strings via the BSA reader *(S4: 2,274 quests in 0.84 s; strings live in `Skyrim - Interface.bsa` and each CC item's own BSA)*
- [x] End-to-end "where am I" from a real save *(S5: `tools/where_am_i.py`, < 1 s)*
- [x] Lore retrieval *(S6: 7,960 passages from books, notes, loading screens and dialogue (speakers resolved via GetIsID, quest-alias conditions and scene actors). 50 labeled queries in `eval/retrieval/`: **hybrid hit@8 98%, hit@3 92%, MRR 0.81, ~22 ms**. Cross-encoder reranker tested and dropped: no hit@8 gain worth ~930 ms. First-run embedding of the corpus ~3.5 min on CPU (cached afterwards; ONNX int8 should cut this))*
- [x] Groq test: streaming, pick the default model *(S7: default answer model `qwen/qwen3.8-27b` (0.16 s first text), fallback `openai/gpt-oss-120b`; gpt-oss-20b rejected: skipped citations. Rate-limit handling still to test.)*
- [x] Local test: Qwen 3 4B in llama-server **while Skyrim is running** on an RTX 3060 Laptop (6 GB) *(S8, 2026-12-16: fully on GPU, 8k context, q8_0 cache: model 3.3 GB + Skyrim 1.7 GB in an indoor area, no stutter, ~0.7–0.9 s per reply. Outdoor areas and CPU/partial offload not measured)*
- [x] Python fast enough *(S9: yes, no compiled extension needed so far)*
- [x] Companion name: Fahdon *(mod title still open)*
- [x] Gaps fixed (Step 1): quest alias fills decoded (reference + location aliases; 62,598 fills across 21 saves, 0 errors) and `<Alias=…>` / `<Global=…>` placeholders resolved via a 1M-record form index; Misc quests shown as loose objectives like the in-game journal. 25 golden tests in `app/tests/`. Remaining minor gap: completed quests keep no alias data, so names like "Battle for [city]" stay generic.
- **Exit criteria:** we can print "Character X, level Y, at Z; main quest at stage N: '<journal text>'" from a real save.

### Phase 1 — Companion app (first release)
- [~] Save reader (all supported versions, LZ4/zlib/none) *(SE/AE formVersion 78 done; other versions need test saves)*
- [x] Game-data reader + strings + BSA + cache *(world store: `companion/world/store.py`; cold build ~13 s, warm load 0.15 s, 55 MB; auto-rebuild when plugins/archives change)*
- [x] Game discovery *(`companion/discovery.py`: registry + Steam libraries, custom save path, language, Vortex detection; MO2 still to do)*
- [x] Router + entity linking *(`companion/nlu/router.py`: embedding kNN over `data/intents.yaml` + rules, ~12 ms; gazetteer of 7.7k names, generic names skipped, follow-up pronouns)*
- [x] Fact recipes + spoiler-filtered lore *(`companion/facts/recipes.py`)*
- [x] Groq gateway *(`companion/llm/gateway.py`: streaming, retry-after, fallback qwen3.8-27b → gpt-oss-120b → gpt-oss-20b. **Free tier = 8k tokens/min per model**: fallbacks add capacity; keep prompts ~2–3k tokens; background jobs must only use spare quota)*
- [x] Prompts, citations, spoiler levels, streaming guards *(`companion/prompting/`, `companion/guards/`)*
- [x] Prompts moved to text files: `app/data/prompts/` *(system.txt (Fahdon persona + truth rules, ~680 tokens), spoilers/0-3, intents/*.txt guidance per question type, user_turn.txt, notes/, dovahzul.txt; see its README.txt. `tests/test_prompts.py` checks placeholders, token budget and core rules)*
- [x] **First usable version: terminal chat** *(`python tools/chat.py`; startup ~10 s, answers 0.5–1.4 s; stats fast path instant)*
- Known gaps: no light grounding guard yet (unsupported names), no answer-eval set yet, Delphine-style "true but from general knowledge" risk to measure in the eval
- [x] Memory journal v1 *(`companion/journal/`: snapshot per save cached in `%LOCALAPPDATA%\LLMCompanion\journal.db`; lineage = latest earlier save where nothing went backwards (lifetime stats, story quests; paid bounties and repeatable Misc jobs tolerated); events from diffs; sessions split on 3 h real-time gaps. Author's 21 saves → 20-save Zjokovik timeline over 12 sessions; "Prisoner" kept separate. HISTORY intent + journal facts in answers)*
- [x] "Previously in Skyrim…" recap *(`data/prompts/recap.txt`, cached per save + spoiler level)*
- [x] **Skyrim-themed app window** *(`app/fahdon.py` / `Fahdon.bat`: FastAPI on 127.0.0.1 + per-launch token + Host check, pywebview/WebView2 window. Screens: first-run setup (game detection, Groq key → Credential Manager, privacy note), save picker with real save screenshots grouped by character, loading, main view with Story-So-Far sidebar, Talk (streaming, citation chips, suggestion chips), Previously… (parchment recap), Journal (sessions → saves → events), spoiler selector. Switching saves reuses the loaded world: ~0.4 s)*
- [x] Answer eval set *(`eval/answers`: 39 questions, 92% pass on Groq)*
- [x] Lore answer fixes after user report ("cool fact about elderscrools lore" got a refusal): spelling correction against the game's own ~20k-word vocabulary (`companion/nlu/speller.py`, incl. split run-together words), filler words dropped from keyword search, DISCOVERY mode for open-ended "surprise me" requests (bite-sized lore, some tied to the player's place/quests, no repeats; `data/prompts/intents/discovery.txt`), lore guidance reads typos/nicknames generously. Found + fixed a prompt-induced hallucination (forcing a link to the player's location). Tests: `tests/test_lore_quality.py`
- [x] **UESP lore pack** *(from UESP's official weekly dump, `uespwiki-2026-11-01-current.xml`, downloaded by the author in a browser; UESP blocks automated access, so no scraping. `companion/lore/uesp.py` + `tools/build_uesp_pack.py`: Lore: namespace only, book transcripts (Bethesda's text) skipped, 4,618 articles → 12,322 sections → 16,949 passages; dates/links kept via template rendering; passages about Skyrim's own events (4E 201/202, Last Dragonborn) spoiler-tagged; max 3 UESP passages per answer; citations link to the article (CC BY-SA 2.5); credit line in the app. Lore library now 24,909 passages, 283 MB cache. "Who was the first Dragonborn?" now answered.)*
- [x] Entity linking uses the game's Unique NPC flag instead of a name-count guess *(Miraak has 3 records and was being treated as generic)*
- Not decided yet: whether to email UESP before publishing a pack (courtesy, not legally required); ship a processed pack vs. let players import their own dump
- [x] **Organized UESP export** *(`companion/lore/uesp_export.py`, `tools/export_uesp.py` → `LLM-Companion\uesp\export\`: Lore/Skyrim/Morrowind/Oblivion JSONL + 15,284 Markdown pages + 26,912 redirects + LICENSE.txt; 139 s. Each page: type, infobox, game IDs, structured quest stages (`{{Journal Entries}}`), sections. 557 Skyrim quest pages, 540 with stages tables. **Coverage of the author's quests: 97/98 started (99%), 50/50 active (100%)**, 96 by exact EditorID.)*
- [x] **Guide pack** *(`companion/guide/pack.py`, `tools/build_guide_pack.py` → `packs\uesp_guide.jsonl.gz`, 557 quest walkthroughs. Quest → page by EditorID (title fallback); objectives aligned to walkthrough sections in quest order with a content-word score (a shared "to" no longer counts); player's current objective → current section. Spoiler gating is enforced by what the model is given: HINTS = quick step + section title only, DIRECTIONS = current section, FULL = current + next. Target quest: named quest → quest whose active objective the question echoes → quests involving a named person/place → main story. Located the current step for 17/17 of the author's active quests that show an objective. Blood on the Ice: killer not revealed at hints/directions. GUIDE intent; history cleared on spoiler change)*
- Next ideas: LLM query rewrite when search confidence is low; UI toggle for packs; answer eval set (would have caught several of today's bugs automatically)
- [x] Fact builder (IDs → readable facts)
- [x] Lore library Tier 1 (game texts incl. mods), hybrid search
- [x] Context assembler + prompts + spoiler levels
- [x] Groq client + key setup + privacy notice *(since 2026-12-16 the local model is used first when it is running)*
- [~] Optional local mode *(works through `app/tools/start_local_model.ps1`; no installer or smart placement)*
- [x] Recap generator
- [x] Memory journal v1 (save diffing)
- [x] Skyrim-themed app UI + first-run wizard + settings
- [x] Conversation memory *(`companion/memory.py`: 12 exchanges word for word + checked notes, per character, `/forget`)*
- [x] Phone access over Tailscale *(`companion/ui/remote.py`)*
- [ ] Vortex + MO2 + manual install support
- [ ] Logging (no keys, no personal paths in shared logs)
- **Release criteria:** it gives correct answers to the test question set on several saves (see §10) and installs cleanly on a clean PC.

### Phase 2 — SKSE plugin + overlay (the big release)
Decisions (2026-11-11): do Phase 2 before shipping; hotkey **F7**; default pause mode **pause**.
Progress:
- [x] M0 toolchain: VS 2022 Build Tools (MSVC 14.44, SDK 22621, CMake 3.31, Ninja, bundled vcpkg); `plugin/` project: CommonLibSSE-NG 3.7.0 (colorglass registry) + vcpkg baseline 2024.03.25; `plugin/build.ps1`. Pitfalls fixed: an old 32-bit MinGW on PATH got picked up; cmd's early `%PATH%` expansion wiped vcvars.
- [x] M1 in game: SKSE "loaded correctly", crosshair targets logged (potion, enchanter, chest, door, chain), save/load events.
- [x] M2/M3 built (plugin 0.2.0): WinHTTP client on a worker thread (Ipc.cpp compiled without CommonLib PCH because of <windows.h>), reads `Documents\…\SKSE\Fahdon\ipc.json`, sends hello (re-sent on reconnect), crosshair targets as FormKeys (origin plugin + local id, load-order independent; deduped/coalesced), save/load events. App resolves targets via the world store (name, kind, has_text, known_person) and shows "Skyrim connected · looking at …". **Awaiting in-game test.**
- Tests now use a frozen save copy (`app/tests/fixtures/`), since the game overwrites quicksave/autosave slots.
- [x] M2/M3 confirmed in game: "connected to the Fahdon app", targets resolved and shown live in the app.
- [~] M4 overlay built (plugin 0.3.0): F7 opens a custom IMenu (pauses game, menu input context, Esc/F7 closes); ImGui (vendored v1.90.9: vcpkg's imgui port kept failing on a locked temp folder) drawn in a vtable hook of IDXGISwapChain::Present; input from BSInputDeviceManager events queued to the render thread; Palatino from C:\Windows\Fonts; questions → `/api/game/ask` (NDJSON streamed via WinHTTP on its own thread). App: answers use the crosshair target (NPC → entity, book → its real text, "BOOK" guidance). Build script fixes: vswhere PATH, explicit Ninja. **Awaiting in-game test.**
- [x] Surroundings awareness built (plugin 0.4.0): every 2 s a main-thread task snapshots place (location + parent chain, cell, interior), game time/date, weather, combat state, and up to 12 named actors within ~43 m (follower/hostile/dead, distance); posted only when it changes (clock ignored), and fresh on F7. App: `/api/game/scene`; live facts in every answer (one line), people nearby for surroundings/NPC/location questions; SURROUNDINGS intent ("where am I", "what is this place", "who's around", "what time is it"; not "where am I in the story"); current place becomes the subject of "this place" questions; game-clock fast path for the time. **Awaiting in-game test.**
- [x] Three in-game modes (plugin 0.5.0), per the author's design (2026-11-11): **chat** F7, centred and smaller, pauses (default); **quick** G or middle mouse, top-right panel, no pause, text box only while typing (quick menu closes on Enter so control returns), answer stays until **H**; G again refocuses the box; 1/2/3 in an empty box pick suggestions per target kind; **voice** hold V (waveIn 16 kHz mono, max 30 s) → `/api/game/voice` → Groq Whisper (`whisper-large-v3-turbo`, prompt hint with nearby names/places/target) → answer in the panel, spoken words not shown. Answer style rewritten: first sentence answers the question, spoken tone, no recaps, citation tags hidden in game (`styles/*.txt`, `hide_citations`). **Awaiting in-game test.**
- [ ] CommonLibSSE-NG plugin skeleton (SE/AE/GOG)
- [ ] Crosshair target detection + target-type classification
- [ ] Live game state reading (quests, NPC data, location cleared flags)
- [ ] App ↔ plugin connection
- [ ] Skyrim-styled overlay, hotkey, streaming text, quick-action buttons
- [ ] Pause / slow-mo / keep-playing modes
- [ ] Point-and-ask for books, NPCs, locations, items, ingredients, creatures

### Phase 3 — Memory journal (full)
- [ ] Live event logging from the plugin
- [ ] Rich NPC history, richer recaps

### Phase 4 — Extras
- [ ] Optional UESP lore pack (after license/terms check)
- [ ] Voice input (local Whisper) and optional voice replies
- [ ] More languages
- [x] Fine-tuned Skyrim Qwen model *(three rounds; ft3 is in use, see `eval/reports/fahdon-v4-eval.md`)*
- [ ] Gamepad support in the overlay

---

## 9. Publishing checklist (Nexus Mods)
- [ ] **No Bethesda assets shipped**: everything is read from the player's install at runtime
- [ ] Model is not bundled; downloaded on demand. Credit Qwen (Apache 2.0) and llama.cpp (MIT).
- [ ] UESP pack only with license compliance and credit (CC BY-SA → share-alike applies to that pack)
- [ ] Font license checked
- [ ] Choose our own license (MIT vs. GPL) and publish the source on GitHub
- [ ] Clear requirements on the mod page: SKSE (Phase 2+), Address Library (Phase 2+), a Groq key or local mode
- [ ] Clear privacy section: what is sent to Groq, and that nothing is sent in local mode
- [ ] FOMOD installer for the SKSE plugin part (Phase 2)
- [ ] Docs: install guide, Groq key guide, FAQ, troubleshooting, log file location
- [ ] Bug report template; version numbers + changelog
- [ ] Antivirus false-positive mitigation
- [ ] **Ship pre-computed embedding vectors** for content every player shares (base game, DLC, AE Creation Club, UESP pack), keyed by text hash, so first run only embeds what the player's own mods add (minutes → seconds). Vectors only, no Bethesda text (agreed 2026-11-11; Pinecone rejected: online-only, per-player keys, slower, no benefit)
- [ ] Switch embeddings to ONNX Runtime int8 (2–4× faster on CPU, drops PyTorch from the download and ~10 s from startup); optional GPU path

---

## 10. Testing and quality
- **Save corpus:** the author's own saves + saves from SE 1.5.97, AE (several builds), GOG, heavily modded saves, saves with many ESLs, non-English saves.
- **Golden tests:** for each test save, expected facts (quest stages, location, level) checked automatically.
- **Answer-quality set:** ~50 fixed questions ("where am I in the main quest?", "summarize this book", "who is Paarthurnax?", spoiler-level checks), scored for correctness, invented facts, and spoiler leaks. Run on both Groq and local mode.
- **Performance targets:**
  - first token: < 1 s (Groq), < 2 s (local GPU), < 4 s (local CPU)
  - save parse + facts: < 3 s per save
  - lore search: < 100 ms
- **Never write to save files or game files.** Read-only, always.

---

## 11. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Quest data in saves is complex and only partly documented | Wrong story answers | Phase 0 spike first; Phase 2 reads live state from the game directly |
| Video memory on 6 GB GPUs (Skyrim + local model) | Stutter, slow answers | Cloud is the default; smart GPU/CPU placement; small context |
| Small local model invents lore | Wrong answers | Answer only from looked-up sources; "I don't know" rule; source labels; fine-tune later |
| Groq free-tier rate limits or model changes | Errors | Backoff, configurable model, local fallback |
| MO2 virtual file system | App can't see mods | Launch-through-MO2 support + manual path setup |
| Skyrim updates break the SKSE plugin | Plugin stops working | CommonLibSSE-NG + Address Library; quick updates |
| Antivirus false positives on the `.exe` | Fewer downloads | Onedir build, signing, open source |
| UESP / font licensing | Takedown risk | Verify before release; keep them optional |
| Privacy concerns about cloud mode | Trust | Clear notice, send minimal facts, local mode available |

---

## 12. Open decisions
- [x] **Companion name: Fahdon** (mod title still open) (ideas: "Skyrim Save Recap", "Previously in Skyrim…", "Elder Scroll of Memory")
- [x] Tech stack for the companion app: Python 3.11
- [x] Default Groq model: `qwen/qwen3.8-27b`
- [x] Overlay technology: ImGui
- [ ] Look-alike font choice + license
- [x] Our own license: MIT
- [ ] Whether to contact UESP about a lore pack
- [ ] Remaining scope for v1: inventory, skills/perks, followers, houses, spouse — include in Phase 1 or later?

---

## 13. Discussion log
- **2026-12-17:** Questions are sorted by TypeSafe's hosted Jev (approved by the author), with the local router as backup. Answers about the player's own game are written from the save. Stricter memory notes, fewer stock phrases. **Later:** redesign the lore retrieval; measure it on the full library with the UESP pack first (`eval/retrieval` only covers the game's own texts).
- **2026-12-16 (later):** **Local model only.** The author decided the fine-tuned model is enough: the Groq persona, its prompt files, citation tags and the abandoned citation-style training scripts were removed. Groq is optional and only does speech-to-text and memory notes. Notes of Fahdon's own claims are no longer kept, and the wrong ones were cleaned out. Full-story recaps fixed: told a few quests at a time and checked against the quest journal (`orchestrator/story.py`).
- **2026-12-16:** ft3 evaluated and made the app's local model. Added the local engine, conversation memory (notes written by Groq first, after the local model proved to invent details) and phone access over Tailscale. First play-test with the model next to Skyrim: no stutter. Open: the Groq engine still has the old persona and no memory notes; notes can preserve Fahdon's own mistakes; full-story recaps are thin.
- **2026-12-12 to 12-15:** Persona redesigned: Fahdon is a cursed Nord scholar who speaks without citation tags (`character/`). Built the fact bank, the model eval suite and three fine-tunes with Claude Haiku as the teacher.
- **2026-12-11:** Published on GitHub under MIT, with router and answer evals.
- **2026-11-11:** Phase 2 built ahead of packaging: overlay (F7), quick questions (G) and voice (hold V) confirmed working in game.
- **2026-11-10:** Local Qwen mode **parked for the future** (S8 deferred). Focus is cloud mode (Groq) only for now.
- **2026-11-10 (Phase 0 started):** S1–S5, S7, S9 done; S6 half done; S8 pending. Code in `app/companion/` (parsers, quest decoder, progress report, lore corpus) and `app/tools/` (`ess_dump.py`, `where_am_i.py`, `groq_bench.py`). Groq key stored in Windows Credential Manager ("LLMCompanion").
- **2026-11-10 (later):** Wrote [`technical-design.md`](technical-design.md): the full engineering design (ingestion, world model, facts, router, hybrid RAG, prompting, guards, Groq/local serving, journal, SKSE plugin, IPC, eval, performance, security). Lore uses hybrid RAG; save progress uses exact structured lookups; book summaries use the full text.
- **2026-11-10:** Idea defined. Explored saves (last played 2025-08-02, "Zjokovik" level 31, Bloodskal Barrow). Agreed: companion app + SKSE plugin, Qwen 3 4B, Phase 1 first, memory journal, Skyrim-style overlay, pause as a player setting. Researched Minecraft *Verity*: it's fast mainly because it defaults to Groq cloud; its local mode uses a fine-tuned 3B Qwen model. Decided: **Groq cloud is the default, local mode an optional later install.** Lore approach agreed: look up sources first, then answer. Still discussing; **don't build yet.**

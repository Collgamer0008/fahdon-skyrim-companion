// Fahdon SKSE plugin.
//   - tells the Fahdon app what the crosshair points at, the player's surroundings, and saves/loads
//   - chat mode (F7): centred window, pauses the game, full conversation
//   - quick mode (G or middle mouse): small top-right panel; type, Enter, and play on while the answer appears
//   - voice mode (hold V): speak instead of typing; the answer appears in the same panel
//   - H closes the quick panel
// Game data is only touched on the game's main thread; networking runs on Ipc's threads, drawing in the Present hook.
#include "PCH.h"

#include "Ipc.h"
#include "Overlay.h"
#include "Voice.h"

#include <imgui.h>

namespace
{
    constexpr auto kPluginVersion = "0.6.0";

    // DirectInput scan codes
    constexpr std::uint32_t kChatKey = 0x41;       // F7
    constexpr std::uint32_t kQuickKey = 0x22;      // G
    constexpr std::uint32_t kCloseKey = 0x23;      // H
    constexpr std::uint32_t kVoiceKey = 0x2F;      // V (hold)
    constexpr std::uint32_t kEscape = 0x01;
    constexpr std::uint32_t kMiddleMouse = 2;      // mouse button id
    constexpr double kMinVoiceSeconds = 0.35;

    constexpr auto kChatMenu = "FahdonChatMenu"sv;
    constexpr auto kQuickMenu = "FahdonQuickMenu"sv;

    void SetupLog()
    {
        auto dir = SKSE::log::log_directory();      // Documents\My Games\Skyrim Special Edition\SKSE
        if (!dir) {
            return;
        }
        *dir /= "Fahdon.log";
        auto sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(dir->string(), true);
        auto log = std::make_shared<spdlog::logger>("global", std::move(sink));
        log->set_level(spdlog::level::info);
        log->flush_on(spdlog::level::info);
        spdlog::set_default_logger(std::move(log));
        spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%l] %v");
    }

    // {"plugin": "Dragonborn.esm", "id": 251553, "runtime": "0403D2A1"}: the same thing in every load order.
    std::string FormKeyJson(const RE::TESForm* form)
    {
        if (!form) {
            return "null";
        }
        const auto id = form->GetFormID();
        const auto top = id >> 24;
        if (top == 0xFF) {                          // created in-game (no plugin defines it)
            return fmt::format(R"({{"plugin":null,"id":{},"runtime":"{:08X}"}})", id & 0xFFFFFF, id);
        }
        const auto* file = form->GetFile(0);         // the plugin that first defined this form
        const std::uint32_t local = top == 0xFE ? (id & 0xFFF) : (id & 0xFFFFFF);
        return fmt::format(R"({{"plugin":"{}","id":{},"runtime":"{:08X}"}})",
                           file ? Fahdon::Ipc::JsonEscape(file->GetFilename()) : "", local, id);
    }

    std::string_view KindWord(const RE::TESForm* base)
    {
        if (!base) {
            return "object";
        }
        switch (base->GetFormType()) {
        case RE::FormType::NPC: return "person";
        case RE::FormType::Book: return "book";
        case RE::FormType::Door: return "door";
        case RE::FormType::Container: return "container";
        case RE::FormType::Weapon: return "weapon";
        case RE::FormType::Armor: return "armor";
        case RE::FormType::AlchemyItem: return "potion";
        case RE::FormType::Ingredient: return "ingredient";
        case RE::FormType::Furniture: return "furniture";
        case RE::FormType::Flora:
        case RE::FormType::Tree: return "plant";
        default: return "object";
        }
    }

    // ---- surroundings: where the player is, when, the weather, who's nearby (gathered on the main thread) ------
    constexpr float kNearbyUnits = 3000.0f;       // ~43 m (1 unit ≈ 1.43 cm)
    constexpr std::size_t kMaxNearby = 12;
    constexpr float kUnitsPerMetre = 70.0f;

    std::string NameOf(const RE::TESForm* form)
    {
        if (!form) {
            return {};
        }
        const char* name = form->GetName();
        return name ? name : "";
    }

    std::string WeatherWord()
    {
        auto* sky = RE::Sky::GetSingleton();
        auto* weather = sky ? sky->currentWeather : nullptr;
        if (!weather) {
            return {};
        }
        const auto flags = weather->data.flags;
        if (flags.any(RE::TESWeather::WeatherDataFlag::kSnow)) {
            return "snowing";
        }
        if (flags.any(RE::TESWeather::WeatherDataFlag::kRainy)) {
            return "raining";
        }
        if (flags.any(RE::TESWeather::WeatherDataFlag::kCloudy)) {
            return "cloudy";
        }
        if (flags.any(RE::TESWeather::WeatherDataFlag::kPleasant)) {
            return "clear";
        }
        return {};
    }

    // ---- directions ----------------------------------------------------------------------------------------
    // Skyrim's map: +y is north, +x is east; an angle of 0 faces north and grows clockwise (radians).
    constexpr std::array<const char*, 8> kCompass = { "north", "north-east", "east", "south-east",
                                                      "south", "south-west", "west", "north-west" };

    float BearingDeg(const RE::NiPoint3& from, const RE::NiPoint3& to)
    {
        const float deg = std::atan2(to.x - from.x, to.y - from.y) * 180.0f / 3.14159265f;
        return deg < 0 ? deg + 360.0f : deg;
    }

    const char* CompassWord(float deg) { return kCompass[static_cast<int>((deg + 22.5f) / 45.0f) % 8]; }

    // "ahead" / "behind" / "to the left" / "to the right" of where the player is facing
    const char* RelativeWord(const RE::PlayerCharacter* player, const RE::NiPoint3& to)
    {
        float rel = BearingDeg(player->GetPosition(), to) - player->GetAngleZ() * 180.0f / 3.14159265f;
        while (rel > 180.0f) rel -= 360.0f;
        while (rel < -180.0f) rel += 360.0f;
        if (std::fabs(rel) <= 45.0f) return "ahead";
        if (std::fabs(rel) >= 135.0f) return "behind";
        return rel > 0 ? "to the right" : "to the left";
    }

    // ---- known places: discovered map markers of the player's world (cities live in child worldspaces) --------
    constexpr float kLandmarkUnits = 1600.0f * kUnitsPerMetre;
    constexpr std::size_t kMaxLandmarks = 4;

    RE::TESWorldSpace* RootWorld(RE::TESWorldSpace* w)
    {
        while (w && w->parentWorld) {
            w = w->parentWorld;
        }
        return w;
    }

    struct Marker
    {
        RE::TESObjectREFR* ref;
        RE::MapMarkerData* data;
    };

    // Marker references never move, so they are collected once per root world; visibility is checked each time.
    const std::vector<Marker>& MarkersOf(RE::TESWorldSpace* root)
    {
        static RE::TESWorldSpace* cachedFor = nullptr;
        static std::vector<Marker> cache;
        if (root == cachedFor) {
            return cache;
        }
        cachedFor = root;
        cache.clear();
        auto collect = [&](RE::TESWorldSpace* w) {
            if (!w || !w->persistentCell) {
                return;
            }
            w->persistentCell->ForEachReference([&](RE::TESObjectREFR& ref) {
                if (auto* mm = ref.extraList.GetByType<RE::ExtraMapMarker>(); mm && mm->mapData) {
                    cache.push_back({ &ref, mm->mapData });
                }
                return RE::BSContainer::ForEachResult::kContinue;
            });
        };
        collect(root);
        if (auto* data = RE::TESDataHandler::GetSingleton()) {
            for (auto* w : data->GetFormArray<RE::TESWorldSpace>()) {
                if (w != root && RootWorld(w) == root) {
                    collect(w);
                }
            }
        }
        SKSE::log::info("map markers for {}: {}", NameOf(root), cache.size());
        return cache;
    }

    const Marker* MarkerNamed(RE::TESWorldSpace* root, std::string_view name)
    {
        for (const auto& m : MarkersOf(root)) {
            if (const char* n = m.data->locationName.GetFullName(); n && name == n) {
                return &m;
            }
        }
        return nullptr;
    }

    std::string LandmarksJson(RE::PlayerCharacter* player, RE::TESWorldSpace* root, const std::string& here)
    {
        struct Hit
        {
            float d;
            std::string json;
        };
        std::vector<Hit> hits;
        const auto pos = player->GetPosition();
        for (const auto& m : MarkersOf(root)) {
            if (!m.data->flags.any(RE::MapMarkerData::Flag::kVisible)) {
                continue;                               // not discovered (not on the player's map)
            }
            const char* name = m.data->locationName.GetFullName();
            if (!name || !*name || here == name) {
                continue;
            }
            const auto mp = m.ref->GetPosition();
            const float d = std::hypot(mp.x - pos.x, mp.y - pos.y);
            if (d < 60.0f * kUnitsPerMetre || d > kLandmarkUnits) {
                continue;
            }
            hits.push_back({ d, fmt::format(R"({{"name":"{}","metres":{},"dir":"{}"}})", Fahdon::Ipc::JsonEscape(name),
                                            static_cast<int>(d / kUnitsPerMetre), CompassWord(BearingDeg(pos, mp))) });
        }
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.d < b.d; });
        std::string out;
        for (std::size_t i = 0; i < hits.size() && i < kMaxLandmarks; ++i) {
            out += (i ? "," : "") + hits[i].json;
        }
        return out;
    }

    // ---- the current goal: the first displayed objective of the active (tracked) quest, else of any quest -----
    std::string StripAliasTags(std::string text)        // "<Alias=Dragonstone>" -> "Dragonstone"
    {
        for (auto a = text.find("<Alias="); a != std::string::npos; a = text.find("<Alias=", a)) {
            const auto e = text.find('>', a);
            if (e == std::string::npos) {
                break;
            }
            text.replace(a, e - a + 1, text.substr(a + 7, e - a - 7));
        }
        return text;
    }

    RE::TESObjectREFR* TargetRef(RE::PlayerCharacter* player, RE::BGSQuestObjective* obj)
    {
        auto* quest = obj->ownerQuest;
        for (std::uint32_t i = 0; quest && i < obj->numTargets; ++i) {
            auto* t = obj->targets[i];
            if (!t) {
                continue;
            }
            auto it = quest->refAliasMap.find(t->alias);
            if (it == quest->refAliasMap.end()) {
                continue;
            }
            auto ref = it->second.get();
            if (ref && t->conditions.IsTrue(player, ref.get())) {
                return ref.get();
            }
        }
        return nullptr;
    }

    std::string GoalJson(RE::PlayerCharacter* player, RE::TESWorldSpace* root)
    {
        // Read from the quests themselves (the player's own objective list isn't exposed in a multi-runtime build).
        // Prefer the quest the player is tracking (its "active" flag); else the first running quest with an
        // objective on screen. ~1-2k quests: a cheap pointer walk every 2 s.
        RE::BGSQuestObjective* pick = nullptr;
        auto* data = RE::TESDataHandler::GetSingleton();
        if (!data) {
            return "null";
        }
        for (auto* quest : data->GetFormArray<RE::TESQuest>()) {
            if (!quest || !quest->IsRunning()) {
                continue;
            }
            const bool active = quest->IsActive();
            if (pick && (pick->ownerQuest->IsActive() || !active)) {
                continue;
            }
            for (auto* obj : quest->objectives) {
                if (obj && obj->ownerQuest && obj->state == RE::QUEST_OBJECTIVE_STATE::kDisplayed) {
                    pick = obj;
                    break;
                }
            }
        }
        if (!pick) {
            return "null";
        }
        using Fahdon::Ipc::JsonEscape;
        const auto text = StripAliasTags(pick->displayText.c_str() ? pick->displayText.c_str() : "");
        std::string head = fmt::format(R"("objective":"{}","quest":"{}")", JsonEscape(text),
                                       JsonEscape(NameOf(pick->ownerQuest)));
        auto* ref = TargetRef(player, pick);
        if (!ref) {
            return "{" + head + "}";
        }
        const auto pos = player->GetPosition();
        auto* refCell = ref->GetParentCell();
        auto* myCell = player->GetParentCell();
        const bool bothOutside = refCell && myCell && !refCell->IsInteriorCell() && !myCell->IsInteriorCell() &&
                                 RootWorld(ref->GetWorldspace()) == root;
        if (refCell && refCell == myCell && myCell->IsInteriorCell()) {            // same dungeon / house
            const auto rp = ref->GetPosition();
            const float d = rp.GetDistance(pos);
            std::string dir = RelativeWord(player, rp);
            if (rp.z - pos.z < -300.0f) dir += " and below";
            else if (rp.z - pos.z > 300.0f) dir += " and above";
            return "{" + head + fmt::format(R"(,"metres":{},"dir":"{}"}})", static_cast<int>(d / kUnitsPerMetre), dir);
        }
        std::string place = NameOf(ref->GetCurrentLocation());
        if (bothOutside) {
            const auto rp = ref->GetPosition();
            return "{" + head + fmt::format(R"(,"place":"{}","metres":{},"dir":"{}"}})", JsonEscape(place),
                                            static_cast<int>(std::hypot(rp.x - pos.x, rp.y - pos.y) / kUnitsPerMetre),
                                            CompassWord(BearingDeg(pos, rp)));
        }
        // the target is inside somewhere else: point at that place's map marker, if the player is outdoors
        if (!place.empty() && myCell && !myCell->IsInteriorCell()) {
            if (const auto* m = MarkerNamed(root, place)) {
                const auto mp = m->ref->GetPosition();
                return "{" + head + fmt::format(R"(,"place":"{}","metres":{},"dir":"{}"}})", JsonEscape(place),
                                                static_cast<int>(std::hypot(mp.x - pos.x, mp.y - pos.y) / kUnitsPerMetre),
                                                CompassWord(BearingDeg(pos, mp)));
            }
        }
        return "{" + head + (place.empty() ? "" : fmt::format(R"(,"place":"{}")", JsonEscape(place))) + "}";
    }

    // JSON snapshot of the player's surroundings; "" if there is no player yet (main menu, loading).
    // Keys match the "WHAT YOU SEE RIGHT NOW" section of the app's prompt (app/companion/prompting/fahdon.py).
    std::string SceneJson()
    {
        auto* player = RE::PlayerCharacter::GetSingleton();
        auto* cell = player ? player->GetParentCell() : nullptr;
        if (!player || !cell) {
            return {};
        }
        using Fahdon::Ipc::JsonEscape;
        std::string chain;
        std::string here;
        std::string locationKey = "null";
        if (auto* loc = player->GetCurrentLocation()) {
            locationKey = FormKeyJson(loc);
            here = NameOf(loc);
            for (auto* l = loc; l; l = l->parentLoc) {
                if (auto n = NameOf(l); !n.empty()) {
                    chain += (chain.empty() ? "" : ",") + fmt::format(R"("{}")", JsonEscape(n));
                }
            }
        }
        char when[256] = {};
        if (auto* calendar = RE::Calendar::GetSingleton()) {
            calendar->GetTimeDateString(when, sizeof(when), true);
        }
        struct Near
        {
            float distance;
            std::string json;
        };
        std::vector<Near> nearby;
        const auto here_pos = player->GetPosition();
        if (auto* lists = RE::ProcessLists::GetSingleton()) {
            for (auto& handle : lists->highActorHandles) {
                auto actor = handle.get();
                if (!actor || actor.get() == player) {
                    continue;
                }
                const auto ap = actor->GetPosition();
                const float d = ap.GetDistance(here_pos);
                if (d > kNearbyUnits) {
                    continue;
                }
                const char* name = actor->GetDisplayFullName();
                if (!name || !*name) {
                    continue;
                }
                nearby.push_back({ d, fmt::format(
                                          R"({{"name":"{}","base":{},"metres":{},"dir":"{}","follower":{},"hostile":{},"dead":{}}})",
                                          JsonEscape(name), FormKeyJson(actor->GetActorBase()),
                                          static_cast<int>(d / kUnitsPerMetre), RelativeWord(player, ap),
                                          actor->IsPlayerTeammate(), actor->IsHostileToActor(player), actor->IsDead()) });
            }
        }
        std::sort(nearby.begin(), nearby.end(), [](const Near& a, const Near& b) { return a.distance < b.distance; });
        std::string people;
        for (std::size_t i = 0; i < nearby.size() && i < kMaxNearby; ++i) {
            people += (i ? "," : "") + nearby[i].json;
        }
        auto* world = player->GetWorldspace();
        auto* root = RootWorld(world);
        const bool outside = !cell->IsInteriorCell();
        const std::string facing = outside ? fmt::format(R"("{}")", CompassWord(std::fmod(
                                                 player->GetAngleZ() * 180.0f / 3.14159265f + 360.0f, 360.0f)))
                                           : "null";
        const std::string landmarks = (outside && root) ? LandmarksJson(player, root, here) : "";
        return fmt::format(
            R"({{"location":{},"places":[{}],"cell":"{}","interior":{},"worldspace":"{}","time":"{}","weather":"{}","in_combat":{},"facing":{},"nearby":[{}],"landmarks":[{}],"goal":{}}})",
            locationKey, chain, JsonEscape(NameOf(cell)), cell->IsInteriorCell(), JsonEscape(NameOf(world)),
            JsonEscape(when), outside ? WeatherWord() : "", player->IsInCombat(), facing, people, landmarks,
            GoalJson(player, root));
    }

    // Post the scene if it changed (ignoring the clock); `force` posts anyway (e.g. right before a question).
    void PostScene(bool force)
    {
        static std::string last;
        auto scene = SceneJson();
        if (scene.empty()) {
            return;
        }
        auto withoutClock = scene;
        if (auto t = withoutClock.find(R"("time":")"); t != std::string::npos) {
            withoutClock.erase(t, withoutClock.find('"', t + 8) - t + 1);
        }
        if (!force && withoutClock == last) {
            return;
        }
        last = std::move(withoutClock);
        Fahdon::Ipc::Post("/api/game/scene", std::move(scene), "scene");
    }

    // Every 2 seconds, ask the game's main thread for a scene check (game data is only safe to read there).
    void StartSceneWatch()
    {
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(2s);
                if (auto* tasks = SKSE::GetTaskInterface()) {
                    tasks->AddTask([] { PostScene(false); });
                }
            }
        }).detach();
    }

    // ---- menus: they own the controls while the player types ------------------------------------------------
    // Chat (F7): pauses the game. Quick (G): doesn't pause; closes as soon as the question is sent.
    class ChatMenu final : public RE::IMenu
    {
    public:
        ChatMenu()
        {
            menuFlags.set(Flag::kPausesGame, Flag::kUsesMenuContext, Flag::kDisablePauseMenu, Flag::kModal,
                          Flag::kTopmostRenderedMenu);
            inputContext = Context::kMenuMode;
            depthPriority = 10;
        }

        static RE::IMenu* Create() { return new ChatMenu(); }

        RE::UI_MESSAGE_RESULTS ProcessMessage(RE::UIMessage& message) override
        {
            switch (*message.type) {
            case RE::UI_MESSAGE_TYPE::kShow:
                Fahdon::Overlay::SetChatOpen(true);
                return RE::UI_MESSAGE_RESULTS::kHandled;
            case RE::UI_MESSAGE_TYPE::kHide:
            case RE::UI_MESSAGE_TYPE::kForceHide:
                Fahdon::Overlay::SetChatOpen(false);
                return RE::UI_MESSAGE_RESULTS::kHandled;
            default:
                return RE::IMenu::ProcessMessage(message);
            }
        }
    };

    class QuickMenu final : public RE::IMenu
    {
    public:
        QuickMenu()
        {
            menuFlags.set(Flag::kUsesMenuContext, Flag::kDisablePauseMenu, Flag::kTopmostRenderedMenu);
            inputContext = Context::kMenuMode;   // movement keys type into the box instead of moving the player
            depthPriority = 10;
        }

        static RE::IMenu* Create() { return new QuickMenu(); }

        RE::UI_MESSAGE_RESULTS ProcessMessage(RE::UIMessage& message) override
        {
            switch (*message.type) {
            case RE::UI_MESSAGE_TYPE::kShow:
                Fahdon::Overlay::SetQuickInput(true);
                return RE::UI_MESSAGE_RESULTS::kHandled;
            case RE::UI_MESSAGE_TYPE::kHide:
            case RE::UI_MESSAGE_TYPE::kForceHide:
                Fahdon::Overlay::SetQuickInput(false);
                return RE::UI_MESSAGE_RESULTS::kHandled;
            default:
                return RE::IMenu::ProcessMessage(message);
            }
        }
    };

    void ShowMenu(std::string_view menu, bool show)
    {
        if (auto* queue = RE::UIMessageQueue::GetSingleton()) {
            queue->AddMessage(menu, show ? RE::UI_MESSAGE_TYPE::kShow : RE::UI_MESSAGE_TYPE::kHide, nullptr);
        }
    }

    // ---- asking ------------------------------------------------------------------------------------------------
    void AskText(std::string question, std::string style)
    {
        Fahdon::Overlay::BeginAnswer(question, style);
        Fahdon::Ipc::Ask(L"/api/game/ask",
                         fmt::format(R"({{"question":"{}","style":"{}"}})", Fahdon::Ipc::JsonEscape(question), style),
                         L"application/json", [](const std::string& d) { Fahdon::Overlay::AppendAnswer(d); },
                         [](const std::string& e) { Fahdon::Overlay::EndAnswer(e); });
    }

    void AskVoice(std::vector<std::uint8_t> wav)
    {
        Fahdon::Overlay::BeginAnswer({}, "voice");          // the player's words aren't shown
        Fahdon::Ipc::Ask(L"/api/game/voice", std::string(wav.begin(), wav.end()), L"audio/wav",
                         [](const std::string& d) { Fahdon::Overlay::AppendAnswer(d); },
                         [](const std::string& e) { Fahdon::Overlay::EndAnswer(e); });
    }

    // DirectInput scan code -> ImGui key, for the keys a text box needs.
    ImGuiKey ToImGuiKey(std::uint32_t dik)
    {
        switch (dik) {
        case 0x1C: case 0x9C: return ImGuiKey_Enter;
        case 0x0E: return ImGuiKey_Backspace;
        case 0xD3: return ImGuiKey_Delete;
        case 0x0F: return ImGuiKey_Tab;
        case 0xCB: return ImGuiKey_LeftArrow;
        case 0xCD: return ImGuiKey_RightArrow;
        case 0xC8: return ImGuiKey_UpArrow;
        case 0xD0: return ImGuiKey_DownArrow;
        case 0xC7: return ImGuiKey_Home;
        case 0xCF: return ImGuiKey_End;
        case 0xC9: return ImGuiKey_PageUp;
        case 0xD1: return ImGuiKey_PageDown;
        case 0x1D: case 0x9D: return ImGuiMod_Ctrl;
        case 0x2A: case 0x36: return ImGuiMod_Shift;
        case 0x1E: return ImGuiKey_A;
        case 0x2E: return ImGuiKey_C;
        case 0x2F: return ImGuiKey_V;
        case 0x2D: return ImGuiKey_X;
        case 0x2C: return ImGuiKey_Z;
        default: return ImGuiKey_None;
        }
    }

    // Don't open over the console, the main menu, a loading screen, or game menus like the inventory.
    bool GameplayFree()
    {
        auto* ui = RE::UI::GetSingleton();
        if (!ui || ui->IsMenuOpen(RE::Console::MENU_NAME) || ui->IsMenuOpen(RE::MainMenu::MENU_NAME) ||
            ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME)) {
            return false;
        }
        return !ui->GameIsPaused();
    }

    // ---- input: hotkeys, and while the overlay owns the keyboard, typing goes to it -----------------------------
    class InputSink final : public RE::BSTEventSink<RE::InputEvent*>
    {
    public:
        static InputSink* Get()
        {
            static InputSink instance;
            return &instance;
        }

        RE::BSEventNotifyControl ProcessEvent(RE::InputEvent* const* events, RE::BSTEventSource<RE::InputEvent*>*) override
        {
            if (!events) {
                return RE::BSEventNotifyControl::kContinue;
            }
            for (auto* e = *events; e; e = e->next) {
                switch (e->GetEventType()) {
                case RE::INPUT_EVENT_TYPE::kButton:
                    OnButton(static_cast<RE::ButtonEvent*>(e));
                    break;
                case RE::INPUT_EVENT_TYPE::kChar:
                    if (Fahdon::Overlay::CapturesInput()) {
                        const auto c = static_cast<RE::CharEvent*>(e)->keycode;
                        if (c >= 32 && c != 127) {
                            Fahdon::Overlay::QueueChar(c);
                        }
                    }
                    break;
                case RE::INPUT_EVENT_TYPE::kMouseMove:
                    if (Fahdon::Overlay::ChatOpen()) {
                        auto* m = static_cast<RE::MouseMoveEvent*>(e);
                        Fahdon::Overlay::QueueMouseMove(m->mouseInputX, m->mouseInputY);
                    }
                    break;
                default:
                    break;
                }
            }
            return RE::BSEventNotifyControl::kContinue;
        }

    private:
        static void OnButton(RE::ButtonEvent* b)
        {
            const auto code = b->GetIDCode();
            const bool down = b->IsDown();
            const bool up = b->IsUp();
            const bool chat = Fahdon::Overlay::ChatOpen();
            const bool typing = Fahdon::Overlay::QuickInputActive();

            if (b->GetDevice() == RE::INPUT_DEVICE::kMouse) {
                if (chat && code <= 2 && (down || up)) {
                    Fahdon::Overlay::QueueMouseButton(static_cast<int>(code), down);
                } else if (chat && code == 8 && down) {
                    Fahdon::Overlay::QueueMouseWheel(1.0f);
                } else if (chat && code == 9 && down) {
                    Fahdon::Overlay::QueueMouseWheel(-1.0f);
                } else if (!chat && !typing && code == kMiddleMouse && down && GameplayFree()) {
                    OpenQuick();
                }
                return;
            }
            if (b->GetDevice() != RE::INPUT_DEVICE::kKeyboard) {
                return;
            }

            // F7: chat window (always a hotkey)
            if (down && code == kChatKey) {
                if (chat) {
                    ShowMenu(kChatMenu, false);
                } else if (!typing && GameplayFree()) {
                    PostScene(true);
                    ShowMenu(kChatMenu, true);
                }
                return;
            }
            if (chat || typing) {
                if (down && code == kEscape) {
                    ShowMenu(chat ? kChatMenu : kQuickMenu, false);
                    return;
                }
                if (down || up) {
                    if (auto key = ToImGuiKey(code); key != ImGuiKey_None) {
                        Fahdon::Overlay::QueueKey(key, down);
                    }
                }
                return;                              // G, H and V are just letters while typing
            }

            // playing: G asks, H closes, hold V talks
            if (down && code == kQuickKey && GameplayFree()) {
                OpenQuick();
            } else if (down && code == kCloseKey && Fahdon::Overlay::QuickPanelVisible()) {
                Fahdon::Overlay::HideQuickPanel();
            } else if (code == kVoiceKey) {
                if (down && !Fahdon::Voice::Recording() && GameplayFree()) {
                    PostScene(true);
                    if (Fahdon::Voice::Start()) {
                        Fahdon::Overlay::SetListening(true);
                    } else {
                        Fahdon::Overlay::ShowQuickPanel();
                        Fahdon::Overlay::BeginAnswer({}, "voice");
                        Fahdon::Overlay::EndAnswer("I can't hear you: no microphone is available to Skyrim.");
                    }
                } else if (up && Fahdon::Voice::Recording()) {
                    Fahdon::Overlay::SetListening(false);
                    const double secs = Fahdon::Voice::Seconds();
                    auto wav = Fahdon::Voice::Stop();
                    if (secs >= kMinVoiceSeconds && !wav.empty()) {
                        AskVoice(std::move(wav));
                    }
                }
            }
        }

        static void OpenQuick()
        {
            PostScene(true);                         // fresh surroundings for the question to come
            ShowMenu(kQuickMenu, true);
        }
    };

    // ---- crosshair --------------------------------------------------------------------------------------------
    class CrosshairSink final : public RE::BSTEventSink<SKSE::CrosshairRefEvent>
    {
    public:
        static CrosshairSink* Get()
        {
            static CrosshairSink instance;
            return &instance;
        }

        RE::BSEventNotifyControl ProcessEvent(const SKSE::CrosshairRefEvent* event,
                                              RE::BSTEventSource<SKSE::CrosshairRefEvent>*) override
        {
            auto* ref = event ? event->crosshairRef.get() : nullptr;
            // keep the target fixed while a question is being typed about it
            if (ref == _last || Fahdon::Overlay::CapturesInput()) {
                return RE::BSEventNotifyControl::kContinue;
            }
            _last = ref;
            if (!ref) {
                Fahdon::Overlay::SetTarget({}, {});
                Fahdon::Ipc::Post("/api/game/target", "{}", "target");
                return RE::BSEventNotifyControl::kContinue;
            }
            auto* base = ref->GetBaseObject();
            const char* name = ref->GetDisplayFullName();
            Fahdon::Overlay::SetTarget(name ? name : "", std::string(KindWord(base)));
            Fahdon::Ipc::Post("/api/game/target",
                              fmt::format(R"({{"name":"{}","ref":{},"base":{},"form_type":{}}})",
                                          Fahdon::Ipc::JsonEscape(name ? name : ""), FormKeyJson(ref),
                                          FormKeyJson(base), base ? static_cast<int>(base->GetFormType()) : -1),
                              "target");
            return RE::BSEventNotifyControl::kContinue;
        }

    private:
        RE::TESObjectREFR* _last{ nullptr };
    };

    void InitOverlay()
    {
        auto* renderer = RE::BSGraphics::Renderer::GetSingleton();
        if (!renderer) {
            spdlog::error("overlay: no renderer");
            return;
        }
        auto& data = renderer->data;
        if (!Fahdon::Overlay::Init(data.renderWindows[0].swapChain, data.forwarder, data.context)) {
            return;
        }
        Fahdon::Overlay::SetAskHandler([](std::string q, std::string style) { AskText(std::move(q), std::move(style)); });
        Fahdon::Overlay::SetQuickSubmittedHandler([] { ShowMenu(kQuickMenu, false); });
        if (auto* ui = RE::UI::GetSingleton()) {
            ui->Register(kChatMenu, ChatMenu::Create);
            ui->Register(kQuickMenu, QuickMenu::Create);
        }
        if (auto* input = RE::BSInputDeviceManager::GetSingleton()) {
            input->AddEventSink(InputSink::Get());
        }
        spdlog::info("overlay: F7 chat, G / middle mouse quick ask, hold V to talk, H closes the panel");
    }

    void OnMessage(SKSE::MessagingInterface::Message* message)
    {
        switch (message->type) {
        case SKSE::MessagingInterface::kDataLoaded:
            spdlog::info("game data loaded; listening to the crosshair");
            SKSE::GetCrosshairRefEventSource()->AddEventSink(CrosshairSink::Get());
            InitOverlay();
            StartSceneWatch();
            Fahdon::Ipc::SetHello(fmt::format(R"({{"runtime":"{}","plugin":"{}"}})",
                                              REL::Module::get().version().string(), kPluginVersion));
            break;
        case SKSE::MessagingInterface::kPostLoadGame:
            spdlog::info("save loaded");
            Fahdon::Ipc::Post("/api/game/event", R"({"type":"load"})");
            break;
        case SKSE::MessagingInterface::kSaveGame:
            {
                const char* save = static_cast<const char*>(message->data);
                spdlog::info("game saved: {}", save ? save : "");
                Fahdon::Ipc::Post("/api/game/event", fmt::format(R"({{"type":"save","name":"{}"}})",
                                                                 Fahdon::Ipc::JsonEscape(save ? save : "")));
            }
            break;
        default:
            break;
        }
    }
}

SKSEPluginLoad(const SKSE::LoadInterface* skse)
{
    SKSE::Init(skse);
    SetupLog();
    spdlog::info("Fahdon plugin {} loaded (game runtime {})", kPluginVersion, REL::Module::get().version().string());
    if (auto dir = SKSE::log::log_directory()) {
        Fahdon::Ipc::Start(*dir / "Fahdon" / "ipc.json");     // written by the app when it starts
    }
    SKSE::GetMessagingInterface()->RegisterListener(OnMessage);
    return true;
}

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
    constexpr auto kPluginVersion = "0.5.0";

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

    // JSON snapshot of the player's surroundings; "" if there is no player yet (main menu, loading).
    std::string SceneJson()
    {
        auto* player = RE::PlayerCharacter::GetSingleton();
        auto* cell = player ? player->GetParentCell() : nullptr;
        if (!player || !cell) {
            return {};
        }
        using Fahdon::Ipc::JsonEscape;
        std::string chain;
        std::string locationKey = "null";
        if (auto* loc = player->GetCurrentLocation()) {
            locationKey = FormKeyJson(loc);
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
        const auto here = player->GetPosition();
        if (auto* lists = RE::ProcessLists::GetSingleton()) {
            for (auto& handle : lists->highActorHandles) {
                auto actor = handle.get();
                if (!actor || actor.get() == player) {
                    continue;
                }
                const float d = actor->GetPosition().GetDistance(here);
                if (d > kNearbyUnits) {
                    continue;
                }
                const char* name = actor->GetDisplayFullName();
                if (!name || !*name) {
                    continue;
                }
                nearby.push_back({ d, fmt::format(
                                          R"({{"name":"{}","base":{},"metres":{},"follower":{},"hostile":{},"dead":{}}})",
                                          JsonEscape(name), FormKeyJson(actor->GetActorBase()),
                                          static_cast<int>(d / kUnitsPerMetre), actor->IsPlayerTeammate(),
                                          actor->IsHostileToActor(player), actor->IsDead()) });
            }
        }
        std::sort(nearby.begin(), nearby.end(), [](const Near& a, const Near& b) { return a.distance < b.distance; });
        std::string people;
        for (std::size_t i = 0; i < nearby.size() && i < kMaxNearby; ++i) {
            people += (i ? "," : "") + nearby[i].json;
        }
        auto* world = player->GetWorldspace();
        return fmt::format(
            R"({{"location":{},"places":[{}],"cell":"{}","interior":{},"worldspace":"{}","time":"{}","weather":"{}","in_combat":{},"nearby":[{}]}})",
            locationKey, chain, JsonEscape(NameOf(cell)), cell->IsInteriorCell(), JsonEscape(NameOf(world)),
            JsonEscape(when), WeatherWord(), player->IsInCombat(), people);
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

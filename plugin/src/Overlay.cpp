// Compiled without the CommonLibSSE precompiled header: needs the real <windows.h> and <d3d11.h>.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <d3d11.h>
#include <dxgi.h>

#include <imgui.h>
#include <imgui_impl_dx11.h>

#include "Overlay.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

namespace Fahdon::Overlay
{
    namespace
    {
        using PresentFn = HRESULT(STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);

        struct InputEvent
        {
            enum class Type { Key, Char, Move, Button, Wheel } type;
            int a{ 0 };
            int b{ 0 };
            float f{ 0.0f };
        };

        struct Line
        {
            bool player;
            std::string text;
            std::string style;          // chat / quick / voice
        };

        PresentFn g_present = nullptr;
        ID3D11Device* g_device = nullptr;
        ID3D11DeviceContext* g_context = nullptr;
        IDXGISwapChain* g_swapChain = nullptr;
        bool g_imguiReady = false;
        ImFont* g_textFont = nullptr;
        ImFont* g_smallFont = nullptr;
        ImFont* g_titleFont = nullptr;
        LARGE_INTEGER g_freq{}, g_last{};

        std::atomic<bool> g_chatOpen{ false };
        std::atomic<bool> g_quickVisible{ false };
        std::atomic<bool> g_quickInput{ false };
        std::atomic<bool> g_listening{ false };
        std::atomic<bool> g_busy{ false };
        std::atomic<bool> g_focusChat{ false };
        std::atomic<bool> g_focusQuick{ false };
        float g_mouseX = 0.0f, g_mouseY = 0.0f;

        std::mutex g_lock;                       // guards everything below
        std::vector<InputEvent> g_input;
        std::vector<Line> g_lines;
        std::string g_target, g_targetKind;
        std::function<void(std::string, std::string)> g_ask;
        std::function<void()> g_quickSubmitted;
        bool g_scrollChat = false;

        char g_chatText[512] = {};
        char g_quickText[512] = {};

        const ImVec4 kGold(0.79f, 0.67f, 0.44f, 1.0f);
        const ImVec4 kGoldHi(0.91f, 0.83f, 0.64f, 1.0f);
        const ImVec4 kText(0.87f, 0.84f, 0.78f, 1.0f);
        const ImVec4 kMuted(0.60f, 0.57f, 0.52f, 1.0f);
        const ImVec4 kListen(0.85f, 0.42f, 0.36f, 1.0f);

        // one-keystroke questions in the quick panel, by what the crosshair points at
        std::array<const char*, 3> Suggestions(const std::string& kind)
        {
            if (kind == "person") {
                return { "Who is this?", "What's our history?", "What do they know about?" };
            }
            if (kind == "book") {
                return { "Summarize this", "What's the lore here?", "Is this worth reading?" };
            }
            if (kind == "door") {
                return { "Where does this lead?", "Have I been there?", "What's in there?" };
            }
            if (kind == "weapon" || kind == "armor" || kind == "potion" || kind == "ingredient") {
                return { "What is this?", "Is it any good?", "What's the story behind it?" };
            }
            return { "Where am I?", "What should I do next?", "Who's around me?" };
        }

        // Palatino from the Windows fonts folder (no font shipped). Latin-1 plus dashes, quotes, ellipsis.
        void LoadFonts(ImGuiIO& io)
        {
            static const ImWchar ranges[] = { 0x0020, 0x00FF, 0x2010, 0x2027, 0x2030, 0x203A, 0x25CF, 0x25CF, 0 };
            wchar_t windir[MAX_PATH];
            GetWindowsDirectoryW(windir, MAX_PATH);
            std::wstring w = std::wstring(windir) + L"\\Fonts\\pala.ttf";
            std::string path(w.begin(), w.end());
            if (GetFileAttributesW(w.c_str()) != INVALID_FILE_ATTRIBUTES) {
                g_textFont = io.Fonts->AddFontFromFileTTF(path.c_str(), 20.0f, nullptr, ranges);
                g_smallFont = io.Fonts->AddFontFromFileTTF(path.c_str(), 16.0f, nullptr, ranges);
                g_titleFont = io.Fonts->AddFontFromFileTTF(path.c_str(), 26.0f, nullptr, ranges);
            } else {
                g_textFont = io.Fonts->AddFontDefault();
            }
        }

        void ApplyStyle()
        {
            ImGuiStyle& s = ImGui::GetStyle();
            s.WindowRounding = 0.0f;
            s.FrameRounding = 0.0f;
            s.WindowBorderSize = 1.0f;
            s.FrameBorderSize = 1.0f;
            s.WindowPadding = ImVec2(18, 14);
            s.ItemSpacing = ImVec2(8, 8);
            s.ScrollbarSize = 8.0f;
            ImVec4* c = s.Colors;
            const ImVec4 line(0.36f, 0.32f, 0.26f, 1.0f);
            c[ImGuiCol_WindowBg] = ImVec4(0.05f, 0.05f, 0.055f, 0.90f);
            c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
            c[ImGuiCol_Border] = line;
            c[ImGuiCol_Text] = kText;
            c[ImGuiCol_TextDisabled] = kMuted;
            c[ImGuiCol_FrameBg] = ImVec4(0, 0, 0, 0.45f);
            c[ImGuiCol_FrameBgHovered] = ImVec4(0.12f, 0.11f, 0.09f, 0.6f);
            c[ImGuiCol_FrameBgActive] = ImVec4(0.15f, 0.13f, 0.10f, 0.7f);
            c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
            c[ImGuiCol_ScrollbarGrab] = line;
            c[ImGuiCol_TextSelectedBg] = ImVec4(0.79f, 0.67f, 0.44f, 0.35f);
            c[ImGuiCol_Separator] = line;
            c[ImGuiCol_NavHighlight] = kGold;
        }

        bool InitImGui()
        {
            DXGI_SWAP_CHAIN_DESC desc{};
            if (FAILED(g_swapChain->GetDesc(&desc))) {
                return false;
            }
            IMGUI_CHECKVERSION();
            ImGui::CreateContext();
            ImGuiIO& io = ImGui::GetIO();
            io.IniFilename = nullptr;                    // nothing written next to the game
            io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
            io.DisplaySize = ImVec2(static_cast<float>(desc.BufferDesc.Width), static_cast<float>(desc.BufferDesc.Height));
            LoadFonts(io);
            ApplyStyle();
            if (!ImGui_ImplDX11_Init(g_device, g_context)) {
                return false;
            }
            QueryPerformanceFrequency(&g_freq);
            QueryPerformanceCounter(&g_last);
            g_mouseX = io.DisplaySize.x * 0.5f;
            g_mouseY = io.DisplaySize.y * 0.5f;
            spdlog::info("overlay ready ({}x{})", desc.BufferDesc.Width, desc.BufferDesc.Height);
            return true;
        }

        void ApplyInput(ImGuiIO& io)
        {
            std::vector<InputEvent> events;
            {
                std::scoped_lock lock(g_lock);
                events.swap(g_input);
            }
            for (const auto& e : events) {
                switch (e.type) {
                case InputEvent::Type::Key: io.AddKeyEvent(static_cast<ImGuiKey>(e.a), e.b != 0); break;
                case InputEvent::Type::Char: io.AddInputCharacter(static_cast<unsigned int>(e.a)); break;
                case InputEvent::Type::Move:
                    g_mouseX = std::clamp(g_mouseX + static_cast<float>(e.a), 0.0f, io.DisplaySize.x - 1);
                    g_mouseY = std::clamp(g_mouseY + static_cast<float>(e.b), 0.0f, io.DisplaySize.y - 1);
                    io.AddMousePosEvent(g_mouseX, g_mouseY);
                    break;
                case InputEvent::Type::Button: io.AddMouseButtonEvent(e.a, e.b != 0); break;
                case InputEvent::Type::Wheel: io.AddMouseWheelEvent(0.0f, e.f); break;
                }
            }
        }

        void Submit(std::string question, const std::string& style)
        {
            std::function<void(std::string, std::string)> ask;
            {
                std::scoped_lock lock(g_lock);
                ask = g_ask;
            }
            if (ask && !question.empty()) {
                ask(std::move(question), style);
            }
        }

        void TargetLine()
        {
            std::string target;
            {
                std::scoped_lock lock(g_lock);
                target = g_target;
            }
            if (!target.empty()) {
                ImGui::SameLine();
                ImGui::TextColored(kMuted, "  looking at");
                ImGui::SameLine();
                ImGui::TextColored(kGoldHi, "%s", target.c_str());
            }
        }

        // ---- chat panel (F7): centred, the whole conversation --------------------------------------------------
        void DrawChat()
        {
            ImGuiIO& io = ImGui::GetIO();
            const ImVec2 size(std::min(760.0f, io.DisplaySize.x * 0.5f), std::min(520.0f, io.DisplaySize.y * 0.58f));
            ImGui::SetNextWindowSize(size, ImGuiCond_Always);
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_Always,
                                    ImVec2(0.5f, 0.5f));
            ImGui::Begin("Fahdon chat", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
            if (g_titleFont) {
                ImGui::PushFont(g_titleFont);
            }
            ImGui::TextColored(kGoldHi, "F A H D O N");
            if (g_titleFont) {
                ImGui::PopFont();
            }
            TargetLine();
            ImGui::Separator();

            const float inputHeight = ImGui::GetFrameHeightWithSpacing() * 2.0f;
            ImGui::BeginChild("transcript", ImVec2(0, -inputHeight), false);
            {
                std::scoped_lock lock(g_lock);
                if (g_lines.empty()) {
                    ImGui::TextDisabled("Ask me anything about your journey, or about what's around you.");
                }
                for (const auto& l : g_lines) {
                    if (l.player && l.text.empty()) {
                        continue;                // a spoken question: the words aren't shown
                    }
                    ImGui::TextColored(l.player ? kMuted : kGold, l.player ? "YOU" : "FAHDON");
                    ImGui::PushStyleColor(ImGuiCol_Text, l.player ? ImVec4(0.74f, 0.71f, 0.66f, 1.0f) : kText);
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextUnformatted(l.text.empty() ? "..." : l.text.c_str());
                    ImGui::PopTextWrapPos();
                    ImGui::PopStyleColor();
                    ImGui::Spacing();
                }
                if (g_scrollChat) {
                    ImGui::SetScrollHereY(1.0f);
                    g_scrollChat = false;
                }
            }
            ImGui::EndChild();
            ImGui::Separator();
            if (g_focusChat.exchange(false)) {
                ImGui::SetKeyboardFocusHere();
            }
            ImGui::PushItemWidth(-1);
            const bool submitted = ImGui::InputTextWithHint("##chat", "Ask Fahdon...", g_chatText, sizeof(g_chatText),
                                                            ImGuiInputTextFlags_EnterReturnsTrue);
            ImGui::PopItemWidth();
            ImGui::TextDisabled(g_busy ? "Fahdon is answering..." : "Enter: ask    F7 / Esc: close");
            if (submitted && g_chatText[0] != '\0' && !g_busy) {
                std::string q = g_chatText;
                g_chatText[0] = '\0';
                Submit(std::move(q), "chat");
                g_focusChat = true;
            }
            ImGui::End();
        }

        // ---- quick panel: top right, latest answer only; text box only while G is active ------------------------
        void DrawQuick()
        {
            ImGuiIO& io = ImGui::GetIO();
            const float width = std::clamp(io.DisplaySize.x * 0.27f, 360.0f, 500.0f);
            ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - width - 28.0f, 28.0f), ImGuiCond_Always);
            ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0), ImVec2(width, io.DisplaySize.y * 0.55f));
            ImGui::SetNextWindowBgAlpha(0.82f);
            ImGui::Begin("Fahdon quick", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings |
                             ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoFocusOnAppearing);
            ImGui::TextColored(kGold, "FAHDON");
            TargetLine();

            std::string answer, kind;
            bool spokenOrTyped = false;
            {
                std::scoped_lock lock(g_lock);
                kind = g_targetKind;
                for (auto it = g_lines.rbegin(); it != g_lines.rend(); ++it) {
                    if (!it->player) {
                        answer = it->text;
                        spokenOrTyped = true;
                        break;
                    }
                }
            }

            if (g_listening) {
                ImGui::TextColored(kListen, "%s", "\xE2\x97\x8F listening...");
            }
            if (g_quickInput) {
                if (g_focusQuick.exchange(false)) {
                    ImGui::SetKeyboardFocusHere();
                }
                ImGui::PushItemWidth(-1);
                const bool submitted = ImGui::InputTextWithHint("##quick", "Ask...", g_quickText, sizeof(g_quickText),
                                                                ImGuiInputTextFlags_EnterReturnsTrue);
                ImGui::PopItemWidth();
                const auto options = Suggestions(kind);
                if (g_smallFont) {
                    ImGui::PushFont(g_smallFont);
                }
                ImGui::TextColored(kMuted, "1 %s   2 %s   3 %s", options[0], options[1], options[2]);
                if (g_smallFont) {
                    ImGui::PopFont();
                }
                // a digit typed into an empty box picks that suggestion straight away
                std::string pick;
                if (g_quickText[1] == '\0' && g_quickText[0] >= '1' && g_quickText[0] <= '3') {
                    pick = options[g_quickText[0] - '1'];
                } else if (submitted && g_quickText[0] != '\0') {
                    pick = g_quickText;
                }
                if (!pick.empty() && !g_busy) {
                    g_quickText[0] = '\0';
                    Submit(std::move(pick), "quick");
                    std::function<void()> done;
                    {
                        std::scoped_lock lock(g_lock);
                        done = g_quickSubmitted;
                    }
                    if (done) {
                        done();                  // hand the controls back right away
                    }
                }
            }
            if (g_busy && answer.empty()) {
                ImGui::TextColored(kMuted, "thinking...");
            } else if (spokenOrTyped && !answer.empty()) {
                ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width - 36.0f);
                ImGui::TextUnformatted(answer.c_str());
                ImGui::PopTextWrapPos();
            } else if (!g_quickInput && !g_listening) {
                ImGui::TextColored(kMuted, "Press G to ask, or hold V and speak.");
            }
            if (g_smallFont) {
                ImGui::PushFont(g_smallFont);
            }
            ImGui::TextColored(kMuted, g_quickInput ? "Enter: ask    Esc: cancel" : "G: ask    hold V: talk    H: close");
            if (g_smallFont) {
                ImGui::PopFont();
            }
            ImGui::End();
        }

        void Render()
        {
            if (!g_imguiReady) {
                g_imguiReady = InitImGui();
                if (!g_imguiReady) {
                    return;
                }
            }
            ImGuiIO& io = ImGui::GetIO();
            LARGE_INTEGER now;
            QueryPerformanceCounter(&now);
            io.DeltaTime = std::max(1e-4f, static_cast<float>(now.QuadPart - g_last.QuadPart) / g_freq.QuadPart);
            g_last = now;
            io.MouseDrawCursor = g_chatOpen;            // the game hides the OS cursor; only chat needs one
            ApplyInput(io);

            ImGui_ImplDX11_NewFrame();
            ImGui::NewFrame();
            if (g_textFont) {
                ImGui::PushFont(g_textFont);
            }
            if (g_chatOpen) {
                DrawChat();
            } else if (g_quickVisible) {
                DrawQuick();
            }
            if (g_textFont) {
                ImGui::PopFont();
            }
            ImGui::Render();

            // draw onto the swap chain's back buffer
            ID3D11Texture2D* backBuffer = nullptr;
            if (SUCCEEDED(g_swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&backBuffer)))) {
                ID3D11RenderTargetView* rtv = nullptr;
                if (SUCCEEDED(g_device->CreateRenderTargetView(backBuffer, nullptr, &rtv))) {
                    g_context->OMSetRenderTargets(1, &rtv, nullptr);
                    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
                    rtv->Release();
                }
                backBuffer->Release();
            }
        }

        HRESULT STDMETHODCALLTYPE HookedPresent(IDXGISwapChain* swapChain, UINT syncInterval, UINT flags)
        {
            if ((g_chatOpen || g_quickVisible) && swapChain == g_swapChain) {
                Render();
            }
            return g_present(swapChain, syncInterval, flags);
        }
    }

    bool Init(void* swapChain, void* device, void* context)
    {
        if (g_present) {
            return true;
        }
        g_swapChain = static_cast<IDXGISwapChain*>(swapChain);
        g_device = static_cast<ID3D11Device*>(device);
        g_context = static_cast<ID3D11DeviceContext*>(context);
        if (!g_swapChain || !g_device || !g_context) {
            spdlog::error("overlay: renderer not available");
            return false;
        }
        // IDXGISwapChain::Present is vtable slot 8
        void** vtable = *reinterpret_cast<void***>(g_swapChain);
        DWORD old = 0;
        if (!VirtualProtect(&vtable[8], sizeof(void*), PAGE_EXECUTE_READWRITE, &old)) {
            spdlog::error("overlay: VirtualProtect failed ({})", GetLastError());
            return false;
        }
        g_present = reinterpret_cast<PresentFn>(vtable[8]);
        vtable[8] = reinterpret_cast<void*>(&HookedPresent);
        VirtualProtect(&vtable[8], sizeof(void*), old, &old);
        spdlog::info("overlay: Present hooked");
        return true;
    }

    void SetChatOpen(bool open)
    {
        if (open && !g_chatOpen) {
            g_focusChat = true;
            g_scrollChat = true;
            std::scoped_lock lock(g_lock);
            g_input.clear();
        }
        g_chatOpen = open;
    }

    bool ChatOpen() { return g_chatOpen; }

    void ShowQuickPanel() { g_quickVisible = true; }

    void HideQuickPanel()
    {
        g_quickVisible = false;
        g_quickInput = false;
        g_listening = false;
    }

    bool QuickPanelVisible() { return g_quickVisible; }

    void SetQuickInput(bool active)
    {
        if (active) {
            g_quickVisible = true;
            g_focusQuick = true;
            g_quickText[0] = '\0';
            std::scoped_lock lock(g_lock);
            g_input.clear();
        }
        g_quickInput = active;
    }

    bool QuickInputActive() { return g_quickInput; }

    void SetListening(bool listening)
    {
        if (listening) {
            g_quickVisible = true;
        }
        g_listening = listening;
    }

    bool CapturesInput() { return g_chatOpen || g_quickInput; }

    void QueueKey(int imguiKey, bool down)
    {
        std::scoped_lock lock(g_lock);
        g_input.push_back({ InputEvent::Type::Key, imguiKey, down ? 1 : 0 });
    }

    void QueueChar(unsigned int codepoint)
    {
        std::scoped_lock lock(g_lock);
        g_input.push_back({ InputEvent::Type::Char, static_cast<int>(codepoint), 0 });
    }

    void QueueMouseMove(int dx, int dy)
    {
        std::scoped_lock lock(g_lock);
        g_input.push_back({ InputEvent::Type::Move, dx, dy });
    }

    void QueueMouseButton(int button, bool down)
    {
        std::scoped_lock lock(g_lock);
        g_input.push_back({ InputEvent::Type::Button, button, down ? 1 : 0 });
    }

    void QueueMouseWheel(float delta)
    {
        std::scoped_lock lock(g_lock);
        g_input.push_back({ InputEvent::Type::Wheel, 0, 0, delta });
    }

    void SetTarget(std::string label, std::string kind)
    {
        std::scoped_lock lock(g_lock);
        g_target = std::move(label);
        g_targetKind = std::move(kind);
    }

    void SetAskHandler(std::function<void(std::string, std::string)> handler)
    {
        std::scoped_lock lock(g_lock);
        g_ask = std::move(handler);
    }

    void SetQuickSubmittedHandler(std::function<void()> handler)
    {
        std::scoped_lock lock(g_lock);
        g_quickSubmitted = std::move(handler);
    }

    void BeginAnswer(const std::string& question, const std::string& style)
    {
        g_busy = true;
        std::scoped_lock lock(g_lock);
        g_lines.push_back({ true, question, style });
        g_lines.push_back({ false, {}, style });
        g_scrollChat = true;
    }

    void AppendAnswer(const std::string& utf8)
    {
        std::scoped_lock lock(g_lock);
        if (!g_lines.empty() && !g_lines.back().player) {
            g_lines.back().text += utf8;
            g_scrollChat = true;
        }
    }

    void EndAnswer(const std::string& error)
    {
        {
            std::scoped_lock lock(g_lock);
            if (!error.empty() && !g_lines.empty() && !g_lines.back().player) {
                auto& t = g_lines.back().text;
                t += (t.empty() ? "" : "\n") + error;
            }
            g_scrollChat = true;
        }
        g_busy = false;
    }

    bool Busy() { return g_busy; }
}

#pragma once

#include <functional>
#include <string>

// The in-game Fahdon windows (ImGui on the game's D3D11 swap chain):
//   chat panel  - centred, full conversation (F7)
//   quick panel - small, top right; shows the latest answer while you keep playing (G types, hold V talks, H closes)
// Compiled without CommonLibSSE (it needs the real <windows.h>/<d3d11.h>), so this header is std-only.
//
// Threads: input arrives on the game thread and is queued; it is applied to ImGui at the start of the next frame
// inside the Present hook. Answers arrive on network threads and go into a mutex-protected transcript.
namespace Fahdon::Overlay
{
    // Hooks IDXGISwapChain::Present (vtable). Pointers are IDXGISwapChain*, ID3D11Device*, ID3D11DeviceContext*.
    bool Init(void* swapChain, void* device, void* context);

    // chat panel (F7): shown while its menu is open
    void SetChatOpen(bool open);
    bool ChatOpen();

    // quick panel: visible until closed (H); the text box is active only while its menu is open
    void ShowQuickPanel();
    void HideQuickPanel();
    bool QuickPanelVisible();
    void SetQuickInput(bool active);
    bool QuickInputActive();
    void SetListening(bool listening);     // voice: "listening..." while V is held

    // does the overlay currently own the keyboard (chat open or quick text box active)?
    bool CapturesInput();

    // input, translated by the caller to ImGuiKey values (see imgui.h)
    void QueueKey(int imguiKey, bool down);
    void QueueChar(unsigned int codepoint);
    void QueueMouseMove(int dx, int dy);
    void QueueMouseButton(int button, bool down);
    void QueueMouseWheel(float delta);

    // what the crosshair points at; kind is "person", "book", "door", ... ("" = nothing)
    void SetTarget(std::string label, std::string kind);

    // called (on the render thread) when the player submits a question; style is "chat" or "quick"
    void SetAskHandler(std::function<void(std::string question, std::string style)> handler);
    // called (on the render thread) after a quick question is sent, so the caller can hand control back
    void SetQuickSubmittedHandler(std::function<void()> handler);

    // the answer stream for the latest question; `question` may be empty (voice: the player's words aren't shown)
    void BeginAnswer(const std::string& question, const std::string& style);
    void AppendAnswer(const std::string& utf8);
    void EndAnswer(const std::string& error = {});
    bool Busy();
}

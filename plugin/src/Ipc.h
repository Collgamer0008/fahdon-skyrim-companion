#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

// Talks to the Fahdon companion app over HTTP on 127.0.0.1 (WinHTTP, no extra libraries).
// The app publishes its port and a per-launch token in Documents\My Games\Skyrim Special Edition\SKSE\Fahdon\ipc.json.
// All network work happens on one background thread; the game thread only queues messages.
// Ipc.cpp is compiled without CommonLibSSE (it needs the real <windows.h>), so this header stays std-only.
namespace Fahdon::Ipc
{
    void Start(std::filesystem::path ipcFile);
    void Stop();

    // Queue a JSON body for POST to `path` (e.g. "/api/game/target"). Never blocks the caller.
    // `coalesceKey` (optional): a newer message with the same key replaces an older unsent one.
    void Post(std::string path, std::string jsonBody, std::string coalesceKey = {});

    bool Connected();

    // Send a hello now, and again automatically whenever the connection comes back (app restarted).
    void SetHello(std::string jsonBody);

    std::string JsonEscape(std::string_view text);

    // Ask Fahdon: POST `body` to `path` (/api/game/ask with JSON, or /api/game/voice with a WAV), read the NDJSON
    // answer stream. Runs on its own thread; callbacks fire on that thread. onDelta gets answer text as it arrives;
    // onDone gets "" on success or a readable error message.
    void Ask(std::wstring path, std::string body, std::wstring contentType,
             std::function<void(const std::string&)> onDelta, std::function<void(const std::string&)> onDone);
}

// Compiled without the CommonLibSSE precompiled header: WinHTTP needs the real <windows.h>,
// which conflicts with CommonLibSSE-NG's own Windows declarations.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <winhttp.h>

#include "Ipc.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>

#include <spdlog/spdlog.h>

namespace Fahdon::Ipc
{
    namespace
    {
        struct Message
        {
            std::string path;
            std::string body;
            std::string key;
        };

        struct Endpoint
        {
            int port{ 0 };
            std::string token;
        };

        std::mutex g_lock;
        std::condition_variable g_wake;
        std::deque<Message> g_queue;
        std::thread g_worker;
        std::atomic<bool> g_running{ false };
        std::atomic<bool> g_connected{ false };
        std::string g_hello;                     // sent again whenever the connection comes (back) up
        constexpr std::size_t kMaxQueue = 64;

        std::filesystem::path g_ipcFile;

        // Minimal reader for {"port": 1234, "token": "abc", ...} written by the app.
        std::optional<Endpoint> ReadEndpoint()
        {
            std::ifstream in(g_ipcFile);
            if (!in) {
                return std::nullopt;
            }
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            Endpoint ep;
            if (auto p = text.find("\"port\""); p != std::string::npos) {
                p = text.find(':', p);
                if (p != std::string::npos) {
                    ep.port = std::atoi(text.c_str() + p + 1);
                }
            }
            if (auto t = text.find("\"token\""); t != std::string::npos) {
                auto q1 = text.find('"', text.find(':', t) + 1);
                auto q2 = q1 == std::string::npos ? std::string::npos : text.find('"', q1 + 1);
                if (q2 != std::string::npos) {
                    ep.token = text.substr(q1 + 1, q2 - q1 - 1);
                }
            }
            if (ep.port <= 0 || ep.token.empty()) {
                return std::nullopt;
            }
            return ep;
        }

        std::wstring Widen(const std::string& s)
        {
            if (s.empty()) {
                return {};
            }
            int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
            std::wstring out(static_cast<std::size_t>(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
            return out;
        }

        // One POST; returns true on HTTP 2xx.
        bool Send(HINTERNET session, const Endpoint& ep, const Message& msg)
        {
            bool ok = false;
            HINTERNET connect = WinHttpConnect(session, L"127.0.0.1", static_cast<INTERNET_PORT>(ep.port), 0);
            HINTERNET request = connect ? WinHttpOpenRequest(connect, L"POST", Widen(msg.path).c_str(), nullptr,
                                                             WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0)
                                        : nullptr;
            if (request) {
                std::wstring headers = L"Content-Type: application/json\r\nX-Fahdon-Token: " + Widen(ep.token) + L"\r\n";
                if (WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(-1L),
                                       const_cast<char*>(msg.body.data()), static_cast<DWORD>(msg.body.size()),
                                       static_cast<DWORD>(msg.body.size()), 0) &&
                    WinHttpReceiveResponse(request, nullptr)) {
                    DWORD status = 0;
                    DWORD size = sizeof(status);
                    WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
                    ok = status >= 200 && status < 300;
                }
                WinHttpCloseHandle(request);
            }
            if (connect) {
                WinHttpCloseHandle(connect);
            }
            return ok;
        }

        void Run()
        {
            HINTERNET session = WinHttpOpen(L"Fahdon/0.1", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME,
                                            WINHTTP_NO_PROXY_BYPASS, 0);
            if (!session) {
                spdlog::error("WinHttpOpen failed ({})", GetLastError());
                return;
            }
            WinHttpSetTimeouts(session, 500, 500, 1500, 3000);   // resolve, connect, send, receive (ms)
            std::optional<Endpoint> ep;
            while (g_running) {
                Message msg;
                {
                    std::unique_lock lock(g_lock);
                    g_wake.wait(lock, [] { return !g_running || !g_queue.empty(); });
                    if (!g_running) {
                        break;
                    }
                    msg = std::move(g_queue.front());
                    g_queue.pop_front();
                }
                if (!ep) {
                    ep = ReadEndpoint();         // the app may have started (or restarted on a new port)
                }
                bool sent = ep && Send(session, *ep, msg);
                if (!sent && ep) {
                    ep = ReadEndpoint();         // retry once with a freshly read endpoint
                    sent = ep && Send(session, *ep, msg);
                }
                if (sent != g_connected.exchange(sent)) {
                    spdlog::info(sent ? "connected to the Fahdon app" : "Fahdon app not reachable");
                    if (sent && msg.path != "/api/game/hello") {
                        std::string hello;
                        {
                            std::scoped_lock lock(g_lock);
                            hello = g_hello;
                        }
                        if (!hello.empty()) {
                            Send(session, *ep, { "/api/game/hello", hello, {} });   // (re)introduce ourselves
                        }
                    }
                }
                if (!sent) {
                    ep.reset();
                }
            }
            WinHttpCloseHandle(session);
        }
    }

    void Start(std::filesystem::path ipcFile)
    {
        if (g_running.exchange(true)) {
            return;
        }
        g_ipcFile = std::move(ipcFile);
        g_worker = std::thread(Run);
    }

    void Stop()
    {
        if (!g_running.exchange(false)) {
            return;
        }
        g_wake.notify_all();
        if (g_worker.joinable()) {
            g_worker.join();
        }
    }

    void Post(std::string path, std::string jsonBody, std::string coalesceKey)
    {
        {
            std::scoped_lock lock(g_lock);
            if (!coalesceKey.empty()) {
                std::erase_if(g_queue, [&](const Message& m) { return m.key == coalesceKey; });
            }
            if (g_queue.size() >= kMaxQueue) {
                g_queue.pop_front();            // app unreachable for a while: drop the oldest
            }
            g_queue.push_back({ std::move(path), std::move(jsonBody), std::move(coalesceKey) });
        }
        g_wake.notify_one();
    }

    bool Connected() { return g_connected; }

    void SetHello(std::string jsonBody)
    {
        {
            std::scoped_lock lock(g_lock);
            g_hello = jsonBody;
        }
        Post("/api/game/hello", std::move(jsonBody), "hello");
    }

    std::string JsonEscape(std::string_view text)
    {
        std::string out;
        out.reserve(text.size() + 8);
        for (unsigned char c : text) {
            switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                // control characters, and bytes >= 0x80: game strings are Windows-1252 in English, so
                // escape them as code points instead of passing invalid UTF-8 to the app
                if (c < 0x20 || c >= 0x80) {
                    out += fmt::format("\\u{:04x}", c);
                } else {
                    out += static_cast<char>(c);
                }
            }
        }
        return out;
    }
}

namespace Fahdon::Ipc
{
    namespace
    {
        // Value of a JSON string field in one NDJSON line, unescaped to UTF-8 ({"delta": "..."}).
        std::optional<std::string> JsonStringField(const std::string& line, std::string_view key)
        {
            const std::string pattern = "\"" + std::string(key) + "\"";
            auto p = line.find(pattern);
            if (p == std::string::npos) {
                return std::nullopt;
            }
            p = line.find(':', p + pattern.size());
            if (p == std::string::npos) {
                return std::nullopt;
            }
            p = line.find('"', p + 1);
            if (p == std::string::npos) {
                return std::nullopt;
            }
            std::string out;
            for (std::size_t i = p + 1; i < line.size(); ++i) {
                char c = line[i];
                if (c == '"') {
                    return out;
                }
                if (c != '\\' || i + 1 >= line.size()) {
                    out += c;
                    continue;
                }
                char e = line[++i];
                switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': break;
                case 'b': case 'f': break;
                case 'u':
                    if (i + 4 < line.size()) {
                        unsigned cp = std::stoul(line.substr(i + 1, 4), nullptr, 16);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < line.size() && line[i + 1] == '\\') {
                            unsigned lo = std::stoul(line.substr(i + 3, 4), nullptr, 16);
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                        if (cp < 0x80) {
                            out += static_cast<char>(cp);
                        } else if (cp < 0x800) {
                            out += static_cast<char>(0xC0 | (cp >> 6));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else if (cp < 0x10000) {
                            out += static_cast<char>(0xE0 | (cp >> 12));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        } else {
                            out += static_cast<char>(0xF0 | (cp >> 18));
                            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                            out += static_cast<char>(0x80 | (cp & 0x3F));
                        }
                    }
                    break;
                default: out += e; break;       // \" \\ \/
                }
            }
            return std::nullopt;
        }

        void RunAsk(std::wstring path, std::string body, std::wstring contentType,
                    std::function<void(const std::string&)> onDelta, std::function<void(const std::string&)> onDone)
        {
            auto ep = ReadEndpoint();
            if (!ep) {
                onDone("I can't reach the Fahdon app. Start Fahdon (Fahdon.bat) and open your save there.");
                return;
            }
            HINTERNET session = WinHttpOpen(L"Fahdon/0.3", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME,
                                            WINHTTP_NO_PROXY_BYPASS, 0);
            HINTERNET connect = session ? WinHttpConnect(session, L"127.0.0.1", static_cast<INTERNET_PORT>(ep->port), 0)
                                        : nullptr;
            HINTERNET request = connect ? WinHttpOpenRequest(connect, L"POST", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                                             WINHTTP_DEFAULT_ACCEPT_TYPES, 0)
                                        : nullptr;
            std::string error;
            if (request) {
                WinHttpSetTimeouts(request, 1000, 1000, 15000, 60000);   // answers can take a few seconds to start
                std::wstring headers = L"Content-Type: " + contentType + L"\r\nX-Fahdon-Token: " + Widen(ep->token) + L"\r\n";
                if (WinHttpSendRequest(request, headers.c_str(), static_cast<DWORD>(-1L), body.data(),
                                       static_cast<DWORD>(body.size()), static_cast<DWORD>(body.size()), 0) &&
                    WinHttpReceiveResponse(request, nullptr)) {
                    DWORD status = 0, size = sizeof(status);
                    WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX);
                    std::string pending;
                    for (;;) {
                        DWORD avail = 0;
                        if (!WinHttpQueryDataAvailable(request, &avail) || avail == 0) {
                            break;
                        }
                        std::string chunk(avail, '\0');
                        DWORD read = 0;
                        if (!WinHttpReadData(request, chunk.data(), avail, &read) || read == 0) {
                            break;
                        }
                        pending.append(chunk.data(), read);
                        std::size_t nl;
                        while ((nl = pending.find('\n')) != std::string::npos) {
                            std::string line = pending.substr(0, nl);
                            pending.erase(0, nl + 1);
                            if (auto d = JsonStringField(line, "delta")) {
                                onDelta(*d);
                            } else if (line.find("\"error\"") != std::string::npos || line.find("\"detail\"") != std::string::npos) {
                                error = JsonStringField(line, "message").value_or(
                                    JsonStringField(line, "detail").value_or("Something went wrong."));
                            }
                        }
                    }
                    if (status >= 400 && error.empty()) {
                        error = JsonStringField(pending, "detail").value_or("The Fahdon app returned an error.");
                    }
                } else {
                    error = "I can't reach the Fahdon app. Is it still running?";
                }
                WinHttpCloseHandle(request);
            } else {
                error = "I can't reach the Fahdon app.";
            }
            if (connect) {
                WinHttpCloseHandle(connect);
            }
            if (session) {
                WinHttpCloseHandle(session);
            }
            onDone(error);
        }
    }

    void Ask(std::wstring path, std::string body, std::wstring contentType,
             std::function<void(const std::string&)> onDelta, std::function<void(const std::string&)> onDone)
    {
        std::thread(RunAsk, std::move(path), std::move(body), std::move(contentType), std::move(onDelta),
                    std::move(onDone))
            .detach();
    }
}

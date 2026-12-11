// Compiled without the CommonLibSSE precompiled header: needs the real <windows.h> and <mmsystem.h>.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <mmsystem.h>

#include "Voice.h"

#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <thread>

#include <spdlog/spdlog.h>

namespace Fahdon::Voice
{
    namespace
    {
        constexpr DWORD kRate = 16000;
        constexpr WORD kBits = 16;
        constexpr DWORD kBytesPerSecond = kRate * kBits / 8;
        constexpr DWORD kBufferBytes = kBytesPerSecond / 10;     // 100 ms per buffer
        constexpr std::size_t kBuffers = 8;
        constexpr DWORD kMaxBytes = kBytesPerSecond * 30;        // 30 s cap

        HWAVEIN g_device = nullptr;
        HANDLE g_event = nullptr;
        std::array<WAVEHDR, kBuffers> g_headers{};
        std::array<std::array<char, kBufferBytes>, kBuffers> g_data{};
        std::vector<std::uint8_t> g_pcm;
        std::mutex g_lock;
        std::thread g_worker;
        std::atomic<bool> g_recording{ false };

        // Collect filled buffers and hand them back to the device while recording.
        void Drain(bool requeue)
        {
            for (auto& h : g_headers) {
                if (!(h.dwFlags & WHDR_DONE)) {
                    continue;
                }
                {
                    std::scoped_lock lock(g_lock);
                    if (g_pcm.size() + h.dwBytesRecorded <= kMaxBytes) {
                        g_pcm.insert(g_pcm.end(), h.lpData, h.lpData + h.dwBytesRecorded);
                    }
                }
                h.dwFlags &= ~WHDR_DONE;
                h.dwBytesRecorded = 0;
                if (requeue) {
                    waveInAddBuffer(g_device, &h, sizeof(WAVEHDR));
                }
            }
        }

        void Run()
        {
            while (g_recording) {
                WaitForSingleObject(g_event, 100);
                Drain(true);
                std::size_t size;
                {
                    std::scoped_lock lock(g_lock);
                    size = g_pcm.size();
                }
                if (size >= kMaxBytes) {
                    break;                       // cap reached; Stop() still returns what we have
                }
            }
        }

        void PutU32(std::vector<std::uint8_t>& out, std::uint32_t v)
        {
            for (int i = 0; i < 4; ++i) {
                out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
            }
        }

        void PutU16(std::vector<std::uint8_t>& out, std::uint16_t v)
        {
            out.push_back(static_cast<std::uint8_t>(v));
            out.push_back(static_cast<std::uint8_t>(v >> 8));
        }

        std::vector<std::uint8_t> Wav(const std::vector<std::uint8_t>& pcm)
        {
            std::vector<std::uint8_t> out;
            out.reserve(44 + pcm.size());
            const auto data = static_cast<std::uint32_t>(pcm.size());
            out.insert(out.end(), { 'R', 'I', 'F', 'F' });
            PutU32(out, 36 + data);
            out.insert(out.end(), { 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ' });
            PutU32(out, 16);
            PutU16(out, 1);                      // PCM
            PutU16(out, 1);                      // mono
            PutU32(out, kRate);
            PutU32(out, kBytesPerSecond);
            PutU16(out, kBits / 8);
            PutU16(out, kBits);
            out.insert(out.end(), { 'd', 'a', 't', 'a' });
            PutU32(out, data);
            out.insert(out.end(), pcm.begin(), pcm.end());
            return out;
        }
    }

    bool Start()
    {
        if (g_recording) {
            return true;
        }
        WAVEFORMATEX fmt{};
        fmt.wFormatTag = WAVE_FORMAT_PCM;
        fmt.nChannels = 1;
        fmt.nSamplesPerSec = kRate;
        fmt.wBitsPerSample = kBits;
        fmt.nBlockAlign = kBits / 8;
        fmt.nAvgBytesPerSec = kBytesPerSecond;
        if (!g_event) {
            g_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        }
        const MMRESULT r = waveInOpen(&g_device, WAVE_MAPPER, &fmt, reinterpret_cast<DWORD_PTR>(g_event), 0, CALLBACK_EVENT);
        if (r != MMSYSERR_NOERROR) {
            spdlog::warn("voice: no microphone available (waveInOpen error {})", r);
            g_device = nullptr;
            return false;
        }
        {
            std::scoped_lock lock(g_lock);
            g_pcm.clear();
        }
        for (std::size_t i = 0; i < kBuffers; ++i) {
            auto& h = g_headers[i];
            h = {};
            h.lpData = g_data[i].data();
            h.dwBufferLength = kBufferBytes;
            waveInPrepareHeader(g_device, &h, sizeof(WAVEHDR));
            waveInAddBuffer(g_device, &h, sizeof(WAVEHDR));
        }
        g_recording = true;
        waveInStart(g_device);
        g_worker = std::thread(Run);
        return true;
    }

    std::vector<std::uint8_t> Stop()
    {
        if (!g_device) {
            return {};
        }
        g_recording = false;
        SetEvent(g_event);
        if (g_worker.joinable()) {
            g_worker.join();
        }
        waveInStop(g_device);
        waveInReset(g_device);                    // returns pending buffers marked done
        Drain(false);
        for (auto& h : g_headers) {
            waveInUnprepareHeader(g_device, &h, sizeof(WAVEHDR));
        }
        waveInClose(g_device);
        g_device = nullptr;
        std::vector<std::uint8_t> pcm;
        {
            std::scoped_lock lock(g_lock);
            pcm.swap(g_pcm);
        }
        spdlog::info("voice: recorded {:.1f} s", pcm.size() / static_cast<double>(kBytesPerSecond));
        return pcm.empty() ? std::vector<std::uint8_t>{} : Wav(pcm);
    }

    bool Recording() { return g_recording; }

    double Seconds()
    {
        std::scoped_lock lock(g_lock);
        return g_pcm.size() / static_cast<double>(kBytesPerSecond);
    }
}

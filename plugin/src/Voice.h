#pragma once

#include <cstdint>
#include <vector>

// Push-to-talk recording from the default microphone (Windows waveIn, 16 kHz mono 16-bit).
// Compiled without CommonLibSSE (needs the real <windows.h>), so this header stays std-only.
namespace Fahdon::Voice
{
    bool Start();                         // false if no microphone could be opened
    std::vector<std::uint8_t> Stop();     // a complete WAV file (empty if nothing was recorded)
    bool Recording();
    double Seconds();                     // length of the current/last recording
}

#pragma once

#include "bridge.h"

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <Windows.h>
#include <Psapi.h>
#endif

namespace ktf {
using Clock = std::chrono::steady_clock;
enum Phase { broad, narrow, ccd, energy, gradient, hessian, assembly, preconditioner,
             linear, search, validation, other, boundary };

inline double ms(Clock::duration time)
{
    return std::chrono::duration<double, std::milli>(time).count();
}

struct Cancelled final : std::runtime_error {
    Cancelled() : std::runtime_error("IPC calculation cancelled; checkpoint retained") {}
};

inline uint64_t peak_rss()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    return GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))
        ? counters.PeakWorkingSetSize : 0;
#else
    return 0;
#endif
}

inline double process_cpu_ms()
{
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
        const auto ticks = [](FILETIME t) {
            return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime;
        };
        return (ticks(kernel) + ticks(user)) / 10000.0;
    }
#endif
    return 0;
}

struct Profile {
    ktf_ipc_profile* data;
    uint32_t flags;
    ktf_ipc_cancel cancelled;
    void* context;
    Phase active = other;
    Clock::time_point previous = Clock::now();

    void check() const
    {
        if (cancelled && cancelled(context)) {
            throw Cancelled();
        }
    }

    void switch_to(Phase next)
    {
        if (data) {
            const auto now = Clock::now();
            if (active != boundary) {
                data->phase_ms[active] += ms(now - previous);
            }
            previous = now;
        }
        active = next;
    }

    template<class F>
    decltype(auto) time(Phase phase, F&& f)
    {
        struct Restore {
            Profile& owner;
            Phase prior;
            ~Restore() { owner.switch_to(prior); }
        } restore{*this, active};
        switch_to(phase);
        return std::forward<F>(f)();
    }
};
} // namespace ktf

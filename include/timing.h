#ifndef TIMING_H
#define TIMING_H

#include <array>
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace timing
{
enum Phase {
    init, setup, gpu_setup, stencil, residual, jacobi, dot, trial, functional,
    direction, reduction, halo, collective, h2d, d2h,
    assembly, halo_h2d, halo_d2h, reference, cleanup, finalize, count
};

using Clock = std::chrono::steady_clock;

inline bool enabled()
{
    static const bool on = [] {
        const char *value = std::getenv("POISSON_TIMING");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    return on;
}

inline std::array<double, count> &times()
{
    static std::array<double, count> seconds{};
    return seconds;
}

inline double elapsed(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class Timer
{
public:
    explicit Timer(Phase phase, bool start_now = true) : phase(phase)
    {
        if (start_now) {
            begin();
        }
    }

    void begin()
    {
        if (enabled()) {
            active = true;
            start = Clock::now();
        }
    }

    ~Timer()
    {
        if (active) {
            times()[phase] += elapsed(start);
        }
    }

private:
    Phase phase;
    bool active = false;
    Clock::time_point start;
};

inline std::string summary(int rank, Clock::time_point start)
{
    const char *names[count] = {
        "init", "setup", "gpu_setup", "stencil", "residual", "jacobi", "dot", "trial",
        "functional", "direction", "reduction", "mpi_halo",
        "mpi_collective", "h2d", "d2h", "assembly", "halo_h2d", "halo_d2h",
        "reference", "cleanup", "finalize"
    };
    std::ostringstream out;
    out << "timing rank=" << rank << " wall=" << elapsed(start);
    auto seconds = times();
    seconds[h2d] += seconds[halo_h2d];
    seconds[d2h] += seconds[halo_d2h];
    for (int i = 0; i < count; i++) {
        out << ' ' << names[i] << '=' << seconds[i];
    }
    out << '\n';
    return out.str();
}
}

#endif

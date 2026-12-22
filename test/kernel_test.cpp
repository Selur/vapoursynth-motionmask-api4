// Compares every kernel set this CPU supports with the C++ kernels; --bench prints the speed at 1920x1080.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/kernels.h"

static const char *const kNames[] = { "C++", "SSE2", "AVX2", "NEON" };

static int compare(int opt, const KernelSet &ref, const KernelSet &set) {
    std::mt19937 rng(1);
    int cases = 0, errors = 0;
    const int bitsList[] = { 8, 9, 10, 12, 14, 16 };
    const int thresholds[][2] = { {10, 10}, {0, 0}, {0, 255}, {255, 255}, {5, 60}, {127, 128}, {128, 200}, {60, 5}, {255, 0} };
    for (int bits : bitsList)
        for (int width = 1; width <= 100; width++)
            for (const auto &t : thresholds) {
                const int bytes = bits == 8 ? 1 : 2, peak = (1 << bits) - 1, height = 3;
                const int low = t[0] * peak / 255, high = t[1] * peak / 255;
                const ptrdiff_t pitch = 256;
                std::vector<uint8_t> a(pitch * height), b(a.size()), r(a.size(), 0xA5), o(a.size(), 0xA5);
                const bool nearby = cases % 2 == 0;
                for (size_t i = 0; i < a.size() / bytes; i++) {
                    // Odd cases also hold samples above the nominal peak.
                    const int range = bytes == 1 ? 255 : cases % 8 == 1 ? 65535 : peak;
                    const int va = static_cast<int>(rng() % (range + 1));
                    int vb = nearby ? va + static_cast<int>(rng() % (peak / 8 + 1)) - peak / 16 : static_cast<int>(rng() % (range + 1));
                    vb = vb < 0 ? 0 : vb > range ? range : vb;
                    if (bytes == 1) {
                        a[i] = static_cast<uint8_t>(va);
                        b[i] = static_cast<uint8_t>(vb);
                    } else {
                        reinterpret_cast<uint16_t *>(a.data())[i] = static_cast<uint16_t>(va);
                        reinterpret_cast<uint16_t *>(b.data())[i] = static_cast<uint16_t>(vb);
                    }
                }
                const bool wide = bytes == 2;
                (wide ? ref.mask16 : ref.mask8)(r.data(), a.data(), b.data(), pitch, low, high, width, height, peak);
                (wide ? set.mask16 : set.mask8)(o.data(), a.data(), b.data(), pitch, low, high, width, height, peak);
                const bool sadOk = (wide ? ref.sad16 : ref.sad8)(a.data(), b.data(), pitch, width, height)
                    == (wide ? set.sad16 : set.sad8)(a.data(), b.data(), pitch, width, height);
                // Whole buffers: nothing outside the width may be written.
                if (!sadOk || r != o) {
                    if (errors++ < 5)
                        std::printf("  %s differs: %d bit, width %d, th1 %d, th2 %d (%s)\n", kNames[opt], bits, width, t[0], t[1], sadOk ? "mask" : "sad");
                }
                cases++;
            }
    // Largest possible sums.
    const int w = 8192, h = 2;
    std::vector<uint8_t> zero(static_cast<size_t>(w) * 2 * h, 0), full(zero.size(), 255);
    if (set.sad16(zero.data(), full.data(), w * 2, w, h) != 65535ull * w * h || set.sad8(zero.data(), full.data(), w * 2, w, h) != 255ull * w * h)
        errors++;
    std::printf("%s: %d cases, %d errors\n", kNames[opt], cases, errors);
    return errors;
}

static void bench(int opt, const KernelSet &set) {
    const int w = 1920, h = 1080;
    const ptrdiff_t pitch = w * 2;
    std::vector<uint8_t> a(pitch * h), b(a.size()), d(a.size());
    std::mt19937 rng(2);
    for (size_t i = 0; i < a.size(); i++) {
        a[i] = static_cast<uint8_t>(rng() & 3);
        b[i] = static_cast<uint8_t>(rng() & 3);
    }
    volatile uint64_t sink = 0;
    for (int bits : { 8, 10 }) {
        const auto start = std::chrono::steady_clock::now();
        int n = 0;
        double s = 0;
        while (s < 0.5) {
            sink = sink + (bits == 8 ? set.sad8 : set.sad16)(a.data(), b.data(), pitch, w, h);
            (bits == 8 ? set.mask8 : set.mask16)(d.data(), a.data(), b.data(), pitch, 10, 10, w, h, (1 << bits) - 1);
            n++;
            s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        std::printf("%s %2d bit: %.0f planes/s\n", kNames[opt], bits, n / s);
    }
}

int main(int argc, char **argv) {
    const KernelSet ref = kernelsC();
    int errors = 0;
    for (int opt = 0; opt <= 3; opt++) {
        KernelSet set;
        if (!selectKernels(opt, &set))
            continue;
        if (opt > 0)
            errors += compare(opt, ref, set);
        if (argc > 1 && !std::strcmp(argv[1], "--bench"))
            bench(opt, set);
    }
    return errors != 0;
}

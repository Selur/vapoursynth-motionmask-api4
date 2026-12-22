// SSE2 kernels.
#include <cstdint>
#include <emmintrin.h>

namespace {

inline __m128i load(const void *p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }
inline void store(void *p, __m128i v) { _mm_storeu_si128(static_cast<__m128i *>(p), v); }

inline int sadRowSimd(const uint8_t *s1, const uint8_t *s2, int width, uint64_t *sad) {
    __m128i acc = _mm_setzero_si128();
    int x = 0;
    for (; x + 16 <= width; x += 16)
        acc = _mm_add_epi64(acc, _mm_sad_epu8(load(s1 + x), load(s2 + x)));
    uint64_t lanes[2];
    store(lanes, acc);
    *sad = lanes[0] + lanes[1];
    return x;
}

inline int sadRowSimd(const uint16_t *s1, const uint16_t *s2, int width, uint64_t *sad) {
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = zero;
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        const __m128i a = load(s1 + x), b = load(s2 + x);
        const __m128i diff = _mm_or_si128(_mm_subs_epu16(a, b), _mm_subs_epu16(b, a));
        acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_unpacklo_epi16(diff, zero), _mm_unpackhi_epi16(diff, zero)));
    }
    uint32_t lanes[4];
    store(lanes, acc);
    *sad = static_cast<uint64_t>(lanes[0]) + lanes[1] + lanes[2] + lanes[3];
    return x;
}

inline int maskRowSimd(uint8_t *d, const uint8_t *s1, const uint8_t *s2, int low, int high, int, int width) {
    const __m128i zero = _mm_setzero_si128(), ones = _mm_cmpeq_epi8(zero, zero);
    const __m128i vlow = _mm_set1_epi8(static_cast<char>(low)), vhigh = _mm_set1_epi8(static_cast<char>(high));
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m128i a = load(s1 + x), b = load(s2 + x);
        const __m128i diff = _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a));
        const __m128i leLow = _mm_cmpeq_epi8(_mm_subs_epu8(diff, vlow), zero);
        const __m128i leHigh = _mm_cmpeq_epi8(_mm_subs_epu8(diff, vhigh), zero);
        store(d + x, _mm_andnot_si128(leLow, _mm_or_si128(diff, _mm_andnot_si128(leHigh, ones))));
    }
    return x;
}

inline int maskRowSimd(uint16_t *d, const uint16_t *s1, const uint16_t *s2, int low, int high, int pixel_max, int width) {
    const __m128i zero = _mm_setzero_si128();
    const __m128i vlow = _mm_set1_epi16(static_cast<short>(low)), vhigh = _mm_set1_epi16(static_cast<short>(high));
    const __m128i vmax = _mm_set1_epi16(static_cast<short>(pixel_max));
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        const __m128i a = load(s1 + x), b = load(s2 + x);
        const __m128i diff = _mm_or_si128(_mm_subs_epu16(a, b), _mm_subs_epu16(b, a));
        const __m128i leLow = _mm_cmpeq_epi16(_mm_subs_epu16(diff, vlow), zero);
        const __m128i leHigh = _mm_cmpeq_epi16(_mm_subs_epu16(diff, vhigh), zero);
        const __m128i value = _mm_or_si128(_mm_and_si128(leHigh, diff), _mm_andnot_si128(leHigh, vmax));
        store(d + x, _mm_andnot_si128(leLow, value));
    }
    return x;
}

}

#include "kernels_impl.h"

KernelSet kernelsSse2() { return makeKernels(); }

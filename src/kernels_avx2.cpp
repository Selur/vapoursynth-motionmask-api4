// AVX2 kernels.
#include <cstdint>
#include <immintrin.h>

namespace {

inline __m256i load(const void *p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
inline void store(void *p, __m256i v) { _mm256_storeu_si256(static_cast<__m256i *>(p), v); }

inline int sadRowSimd(const uint8_t *s1, const uint8_t *s2, int width, uint64_t *sad) {
    __m256i acc = _mm256_setzero_si256();
    int x = 0;
    for (; x + 32 <= width; x += 32)
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(load(s1 + x), load(s2 + x)));
    uint64_t lanes[4];
    store(lanes, acc);
    *sad = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    return x;
}

inline int sadRowSimd(const uint16_t *s1, const uint16_t *s2, int width, uint64_t *sad) {
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = zero;
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i a = load(s1 + x), b = load(s2 + x);
        const __m256i diff = _mm256_or_si256(_mm256_subs_epu16(a, b), _mm256_subs_epu16(b, a));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_unpacklo_epi16(diff, zero), _mm256_unpackhi_epi16(diff, zero)));
    }
    uint32_t lanes[8];
    store(lanes, acc);
    uint64_t sum = 0;
    for (int i = 0; i < 8; i++)
        sum += lanes[i];
    *sad = sum;
    return x;
}

inline int maskRowSimd(uint8_t *d, const uint8_t *s1, const uint8_t *s2, int low, int high, int, int width) {
    const __m256i zero = _mm256_setzero_si256(), ones = _mm256_cmpeq_epi8(zero, zero);
    const __m256i vlow = _mm256_set1_epi8(static_cast<char>(low)), vhigh = _mm256_set1_epi8(static_cast<char>(high));
    auto mask = [&](__m256i a, __m256i b) {
        const __m256i diff = _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a));
        const __m256i leLow = _mm256_cmpeq_epi8(_mm256_subs_epu8(diff, vlow), zero);
        const __m256i leHigh = _mm256_cmpeq_epi8(_mm256_subs_epu8(diff, vhigh), zero);
        return _mm256_andnot_si256(leLow, _mm256_or_si256(diff, _mm256_andnot_si256(leHigh, ones)));
    };
    int x = 0;
    for (; x + 32 <= width; x += 32)
        store(d + x, mask(load(s1 + x), load(s2 + x)));
    if (x + 16 <= width) {
        const __m256i a = _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s1 + x)));
        const __m256i b = _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s2 + x)));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(d + x), _mm256_castsi256_si128(mask(a, b)));
        x += 16;
    }
    return x;
}

inline int maskRowSimd(uint16_t *d, const uint16_t *s1, const uint16_t *s2, int low, int high, int pixel_max, int width) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i vlow = _mm256_set1_epi16(static_cast<short>(low)), vhigh = _mm256_set1_epi16(static_cast<short>(high));
    const __m256i vmax = _mm256_set1_epi16(static_cast<short>(pixel_max));
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        const __m256i a = load(s1 + x), b = load(s2 + x);
        const __m256i diff = _mm256_or_si256(_mm256_subs_epu16(a, b), _mm256_subs_epu16(b, a));
        const __m256i leLow = _mm256_cmpeq_epi16(_mm256_subs_epu16(diff, vlow), zero);
        const __m256i leHigh = _mm256_cmpeq_epi16(_mm256_subs_epu16(diff, vhigh), zero);
        store(d + x, _mm256_andnot_si256(leLow, _mm256_blendv_epi8(vmax, diff, leHigh)));
    }
    return x;
}

}

#include "kernels_impl.h"

KernelSet kernelsAvx2() { return makeKernels(); }

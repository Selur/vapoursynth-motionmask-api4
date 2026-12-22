// NEON kernels (AArch64).
#include <cstdint>
#include <arm_neon.h>

namespace {

inline int sadRowSimd(const uint8_t *s1, const uint8_t *s2, int width, uint64_t *sad) {
    uint32x4_t acc = vdupq_n_u32(0);
    int x = 0;
    for (; x + 16 <= width; x += 16)
        acc = vpadalq_u16(acc, vpaddlq_u8(vabdq_u8(vld1q_u8(s1 + x), vld1q_u8(s2 + x))));
    *sad = vaddlvq_u32(acc);
    return x;
}

inline int sadRowSimd(const uint16_t *s1, const uint16_t *s2, int width, uint64_t *sad) {
    uint32x4_t acc = vdupq_n_u32(0);
    int x = 0;
    for (; x + 8 <= width; x += 8)
        acc = vpadalq_u16(acc, vabdq_u16(vld1q_u16(s1 + x), vld1q_u16(s2 + x)));
    *sad = vaddlvq_u32(acc);
    return x;
}

inline int maskRowSimd(uint8_t *d, const uint8_t *s1, const uint8_t *s2, int low, int high, int pixel_max, int width) {
    const uint8x16_t vlow = vdupq_n_u8(static_cast<uint8_t>(low)), vhigh = vdupq_n_u8(static_cast<uint8_t>(high));
    const uint8x16_t vmax = vdupq_n_u8(static_cast<uint8_t>(pixel_max));
    int x = 0;
    for (; x + 16 <= width; x += 16) {
        const uint8x16_t diff = vabdq_u8(vld1q_u8(s1 + x), vld1q_u8(s2 + x));
        vst1q_u8(d + x, vandq_u8(vcgtq_u8(diff, vlow), vbslq_u8(vcgtq_u8(diff, vhigh), vmax, diff)));
    }
    return x;
}

inline int maskRowSimd(uint16_t *d, const uint16_t *s1, const uint16_t *s2, int low, int high, int pixel_max, int width) {
    const uint16x8_t vlow = vdupq_n_u16(static_cast<uint16_t>(low)), vhigh = vdupq_n_u16(static_cast<uint16_t>(high));
    const uint16x8_t vmax = vdupq_n_u16(static_cast<uint16_t>(pixel_max));
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        const uint16x8_t diff = vabdq_u16(vld1q_u16(s1 + x), vld1q_u16(s2 + x));
        vst1q_u16(d + x, vandq_u16(vcgtq_u16(diff, vlow), vbslq_u16(vcgtq_u16(diff, vhigh), vmax, diff)));
    }
    return x;
}

}

#include "kernels_impl.h"

KernelSet kernelsNeon() { return makeKernels(); }

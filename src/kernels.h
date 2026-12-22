// Pixel kernels of MotionMask and their runtime selection.
#pragma once

#include <cstddef>
#include <cstdint>

// Sum of absolute differences of a plane.
using SadFunction = uint64_t (*)(const uint8_t *pSrc1, const uint8_t *pSrc2, ptrdiff_t nPitch, int nWidth, int nHeight);

// Thresholded absolute difference: 0 up to the low threshold, pixel_max above the high one, else the difference.
using MaskFunction = void (*)(uint8_t *pDst, const uint8_t *pSrc1, const uint8_t *pSrc2, ptrdiff_t nPitch, int nLowThreshold, int nHighThreshold, int nWidth, int nHeight, int pixel_max);

struct KernelSet {
    SadFunction sad8, sad16;
    MaskFunction mask8, mask16;
};

// opt: -1 = fastest available, 0 = C++, 1 = SSE2, 2 = AVX2, 3 = NEON. Returns false if this CPU or build lacks it.
bool selectKernels(int opt, KernelSet *set);

KernelSet kernelsC();
#if defined(MOTIONMASK_X86)
KernelSet kernelsSse2();
KernelSet kernelsAvx2();
#elif defined(MOTIONMASK_NEON)
KernelSet kernelsNeon();
#endif

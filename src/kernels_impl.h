// Plane loops over the row functions sadRowSimd and maskRowSimd, which each kernels_*.cpp defines before including this.
// The row functions return the number of columns they handled.
#pragma once

#include "kernels.h"
#include "scalar.h"

namespace {

template <typename PixelType>
uint64_t sadPlane(const uint8_t *pSrc1, const uint8_t *pSrc2, ptrdiff_t nPitch, int nWidth, int nHeight) {
    uint64_t sad = 0;
    for (int y = 0; y < nHeight; y++) {
        const PixelType *s1 = reinterpret_cast<const PixelType *>(pSrc1 + y * nPitch);
        const PixelType *s2 = reinterpret_cast<const PixelType *>(pSrc2 + y * nPitch);
        uint64_t row = 0;
        const int done = sadRowSimd(s1, s2, nWidth, &row);
        sad += row + sadRow(s1, s2, done, nWidth);
    }
    return sad;
}

template <typename PixelType>
void maskPlane(uint8_t *pDst, const uint8_t *pSrc1, const uint8_t *pSrc2, ptrdiff_t nPitch, int nLowThreshold, int nHighThreshold, int nWidth, int nHeight, int pixel_max) {
    for (int y = 0; y < nHeight; y++) {
        PixelType *d = reinterpret_cast<PixelType *>(pDst + y * nPitch);
        const PixelType *s1 = reinterpret_cast<const PixelType *>(pSrc1 + y * nPitch);
        const PixelType *s2 = reinterpret_cast<const PixelType *>(pSrc2 + y * nPitch);
        const int done = maskRowSimd(d, s1, s2, nLowThreshold, nHighThreshold, pixel_max, nWidth);
        maskRow(d, s1, s2, nLowThreshold, nHighThreshold, pixel_max, done, nWidth);
    }
}

inline KernelSet makeKernels() {
    return { sadPlane<uint8_t>, sadPlane<uint16_t>, maskPlane<uint8_t>, maskPlane<uint16_t> };
}

}

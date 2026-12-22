// Scalar rows: the C++ path and the last columns of the SIMD kernels.
// Internal linkage and no library calls, so no copy built for AVX2 can reach another path.
#pragma once

#include <cstdint>

namespace {

template <typename PixelType>
inline unsigned sadRow(const PixelType *pSrc1, const PixelType *pSrc2, int begin, int end) {
    unsigned sad = 0;
    for (int x = begin; x < end; x++) {
        const int diff = pSrc1[x] - pSrc2[x];
        sad += diff < 0 ? -diff : diff;
    }
    return sad;
}

template <typename PixelType>
inline void maskRow(PixelType *pDst, const PixelType *pSrc1, const PixelType *pSrc2, int nLowThreshold, int nHighThreshold, int pixel_max, int begin, int end) {
    for (int x = begin; x < end; x++) {
        int diff = pSrc1[x] - pSrc2[x];
        diff = diff < 0 ? -diff : diff;
        pDst[x] = static_cast<PixelType>(diff <= nLowThreshold ? 0 : diff > nHighThreshold ? pixel_max : diff);
    }
}

}

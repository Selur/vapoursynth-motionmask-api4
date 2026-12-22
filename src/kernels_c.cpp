// Plain C++ kernels.
#include <cstdint>

namespace {

template <typename PixelType>
inline int sadRowSimd(const PixelType *, const PixelType *, int, uint64_t *) { return 0; }

template <typename PixelType>
inline int maskRowSimd(PixelType *, const PixelType *, const PixelType *, int, int, int, int) { return 0; }

}

#include "kernels_impl.h"

KernelSet kernelsC() { return makeKernels(); }

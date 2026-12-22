#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include "kernels.h"


template <typename PixelType>
static void memset_c_op(uint8_t *_pDst, int value, size_t num_values) {
    PixelType *pDst = (PixelType *)_pDst;

    if (sizeof(PixelType) == 1) {
       std::memset(pDst, value, num_values);
    } else {
        for (size_t i = 0; i < num_values; i++)
            pDst[i] = value;
    }
}


typedef struct MotionMaskData {
    VSNode *clip;
    VSVideoInfo vi;

    int process[3];
    int nLowThresholds[3];
    int nHighThresholds[3];
    int nMotionThreshold;
    int nSceneChangeValue;

    SadFunction sad_function;
    MaskFunction mask_function;
    decltype(memset_c_op<uint8_t>) *memset_function;
} MotionMaskData;


static const VSFrame *VS_CC motionMaskGetFrame(int n, int activationReason, void *instanceData, void **frameData, VSFrameContext *frameCtx, VSCore *core, const VSAPI *vsapi) {
    (void)frameData;

    const MotionMaskData *d = (const MotionMaskData *)instanceData;

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(std::max(0, n - 1), d->clip, frameCtx);

        vsapi->requestFrameFilter(n, d->clip, frameCtx);
    } else if (activationReason == arAllFramesReady) {
        const VSFrame *prev = vsapi->getFrameFilter(std::max(0, n - 1), d->clip, frameCtx);
        const VSFrame *src = vsapi->getFrameFilter(n, d->clip, frameCtx);

        const VSFrame *plane_src[3] = {
            d->process[0] ? nullptr : src,
            d->process[1] ? nullptr : src,
            d->process[2] ? nullptr : src
        };

        int planes[3] = { 0, 1, 2 };

        VSFrame *dst = vsapi->newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height, plane_src, planes, src, core);

        int pixel_max = (1 << d->vi.format.bitsPerSample) - 1;

        bool scene_change = false;

        if (d->nMotionThreshold != pixel_max) {
            uint64_t sad = d->sad_function(vsapi->getReadPtr(prev, 0), vsapi->getReadPtr(src, 0), vsapi->getStride(src, 0), d->vi.width, d->vi.height);

            scene_change = sad > (uint64_t)d->nMotionThreshold * d->vi.width * d->vi.height;
        }

        for (int plane = 0; plane < d->vi.format.numPlanes; plane++) {
            if (!d->process[plane])
                continue;

            const uint8_t *pSrc1 = vsapi->getReadPtr(prev, plane);
            const uint8_t *pSrc2 = vsapi->getReadPtr(src, plane);
            uint8_t *pDst = vsapi->getWritePtr(dst, plane);
            ptrdiff_t stride = vsapi->getStride(src, plane);
            int width = vsapi->getFrameWidth(src, plane);
            int height = vsapi->getFrameHeight(src, plane);

            if (scene_change) {
                for (int y = 0; y < height; y++)
                    d->memset_function(pDst + y * stride, d->nSceneChangeValue, width);
            } else {
                d->mask_function(pDst, pSrc1, pSrc2, stride, d->nLowThresholds[plane], d->nHighThresholds[plane], width, height, pixel_max);
            }
        }

        vsapi->freeFrame(prev);
        vsapi->freeFrame(src);

        return dst;
    }

    return NULL;
}


static void VS_CC motionMaskFree(void *instanceData, VSCore *core, const VSAPI *vsapi) {
    (void)core;

    MotionMaskData *d = (MotionMaskData *)instanceData;

    vsapi->freeNode(d->clip);
    free(d);
}


static void selectFunctions(MotionMaskData *d, const KernelSet &kernels) {
    if (d->vi.format.bitsPerSample == 8) {
        d->sad_function = kernels.sad8;
        d->mask_function = kernels.mask8;
        d->memset_function = memset_c_op<uint8_t>;
    } else {
        d->sad_function = kernels.sad16;
        d->mask_function = kernels.mask16;
        d->memset_function = memset_c_op<uint16_t>;
    }
}


static void VS_CC motionMaskCreate(const VSMap *in, VSMap *out, void *userData, VSCore *core, const VSAPI *vsapi) {
    (void)userData;

    MotionMaskData d;
    memset(&d, 0, sizeof(d));

    int err;

    for (int i = 0; i < 3; i++) {
        d.nLowThresholds[i] = vsapi->mapGetIntSaturated(in, "th1", i, &err);
        if (err)
            d.nLowThresholds[i] = (i == 0) ? 10 : d.nLowThresholds[i - 1];

        d.nHighThresholds[i] = vsapi->mapGetIntSaturated(in, "th2", i, &err);
        if (err)
            d.nHighThresholds[i] = (i == 0) ? 10 : d.nHighThresholds[i - 1];
    }

    d.nMotionThreshold = vsapi->mapGetIntSaturated(in, "tht", 0, &err);
    if (err)
        d.nMotionThreshold = 10;

    d.nSceneChangeValue = vsapi->mapGetIntSaturated(in, "sc_value", 0, &err);


    for (int i = 0; i < 3; i++) {
        if (d.nLowThresholds[i] < 0 || d.nLowThresholds[i] > 255) {
            vsapi->mapSetError(out, "MotionMask: th1 must be between 0 and 255 (inclusive).");
            return;
        }

        if (d.nHighThresholds[i] < 0 || d.nHighThresholds[i] > 255) {
            vsapi->mapSetError(out, "MotionMask: th2 must be between 0 and 255 (inclusive).");
            return;
        }
    }

    if (d.nMotionThreshold < 0 || d.nMotionThreshold > 255) {
        vsapi->mapSetError(out, "MotionMask: tht must be between 0 and 255 (inclusive).");
        return;
    }

    if (d.nSceneChangeValue < 0 || d.nSceneChangeValue > 255) {
        vsapi->mapSetError(out, "MotionMask: sc_value must be between 0 and 255 (inclusive).");
        return;
    }


    int opt = vsapi->mapGetIntSaturated(in, "opt", 0, &err);
    if (err)
        opt = -1;

    KernelSet kernels;
    if (opt < -1 || opt > 3) {
        vsapi->mapSetError(out, "MotionMask: opt must be between -1 and 3 (inclusive).");
        return;
    }
    if (!selectKernels(opt, &kernels)) {
        vsapi->mapSetError(out, "MotionMask: the instruction set chosen with opt is not available.");
        return;
    }


    d.clip = vsapi->mapGetNode(in, "clip", 0, NULL);
    d.vi = *vsapi->getVideoInfo(d.clip);


    if (!vsh::isConstantVideoFormat(&d.vi) ||
        d.vi.format.sampleType != stInteger ||
        d.vi.format.bitsPerSample > 16 ||
        d.vi.format.colorFamily == cfRGB) {
        vsapi->mapSetError(out, "MotionMask: only 8..16 bit integer not RGB clips with constant format and dimensions are supported.");
        vsapi->freeNode(d.clip);
        return;
    }


    int n = d.vi.format.numPlanes;
    int m = vsapi->mapNumElements(in, "planes");

    for (int i = 0; i < 3; i++)
        d.process[i] = (m <= 0);

    for (int i = 0; i < m; i++) {
        int o = vsapi->mapGetIntSaturated(in, "planes", i, 0);

        if (o < 0 || o >= n) {
            vsapi->freeNode(d.clip);
            vsapi->mapSetError(out, "MotionMask: plane index out of range");
            return;
        }

        if (d.process[o]) {
            vsapi->freeNode(d.clip);
            vsapi->mapSetError(out, "MotionMask: plane specified twice");
            return;
        }

        d.process[o] = 1;
    }


    int pixel_max = (1 << d.vi.format.bitsPerSample) - 1;

    for (int i = 0; i < 3; i++) {
        d.nLowThresholds[i] = d.nLowThresholds[i] * pixel_max / 255;

        d.nHighThresholds[i] = d.nHighThresholds[i] * pixel_max / 255;
    }

    d.nMotionThreshold = d.nMotionThreshold * pixel_max / 255;

    d.nSceneChangeValue = d.nSceneChangeValue * pixel_max / 255;


    selectFunctions(&d, kernels);


    MotionMaskData *data = (MotionMaskData *)malloc(sizeof(d));
    *data = d;

    VSFilterDependency deps[] = { { data->clip, rpGeneral } };

    vsapi->createVideoFilter(out, "MotionMask", &data->vi, motionMaskGetFrame, motionMaskFree, fmParallel, deps, 1, data, core);
}


VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    vspapi->configPlugin("com.nodame.motionmask", "motionmask", "MotionMask creates a mask of moving pixels", VS_MAKE_VERSION(2, 1), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("MotionMask",
            "clip:vnode;"
            "planes:int[]:opt;"
            "th1:int[]:opt;"
            "th2:int[]:opt;"
            "tht:int:opt;"
            "sc_value:int:opt;"
            "opt:int:opt;"
            , "clip:vnode;", motionMaskCreate, nullptr, plugin);
}

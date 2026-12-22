#!/usr/bin/env python3
"""Functional tests for the MotionMask VapourSynth plugin (API 4).

Usage: python test/test_motionmask.py [path/to/motionmask plugin]

Without an argument the plugin is expected to be autoloaded (e.g. from the installed wheel).
Every instruction set the CPU offers is compared with a Python reference.
"""
import sys

import vapoursynth as vs

core = vs.core
FAILURES = []
WIDTH, HEIGHT, LENGTH = 70, 18, 4  # chroma 35 wide: covers vector steps and leftover columns


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def expect_error(fn, msg, contains):
    try:
        fn()
    except vs.Error as e:
        check(contains in str(e), "%s (%s)" % (msg, str(e).strip().splitlines()[-1]))
    else:
        check(False, "no error raised: " + msg)


def source(fmt):
    blank = core.std.BlankClip(width=WIDTH, height=HEIGHT, format=fmt, length=LENGTH)
    peak = (1 << blank.format.bits_per_sample) - 1

    def fill(n, f):
        out = f.copy()
        state = 12345 + n * 7919
        for p in range(out.format.num_planes):
            plane = out[p]
            rows, cols = plane.shape
            for y in range(rows):
                for x in range(cols):
                    state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                    # Small differences in the first half, any difference in the second one.
                    span = peak // 8 if x < cols // 2 else peak
                    plane[y, x] = (state >> 12) % (span + 1)
        return out

    clip = core.std.ModifyFrame(blank, blank, fill)
    return core.std.Splice([clip[i] for i in range(LENGTH)])


def planes(frame):
    return [[list(row) for row in frame[p].tolist()] for p in range(frame.format.num_planes)]


def reference(prev, cur, peak, th1, th2, tht, sc_value):
    low, high = th1 * peak // 255, th2 * peak // 255
    limit = tht * peak // 255
    sad = sum(abs(a - b) for r1, r2 in zip(prev[0], cur[0]) for a, b in zip(r1, r2))
    if limit != peak and sad > limit * WIDTH * HEIGHT:
        return [[[sc_value * peak // 255] * len(row) for row in plane] for plane in cur]

    def mask(a, b):
        diff = abs(a - b)
        return 0 if diff <= low else peak if diff > high else diff

    return [[[mask(a, b) for a, b in zip(r1, r2)] for r1, r2 in zip(p1, p2)] for p1, p2 in zip(prev, cur)]


if len(sys.argv) > 1:
    core.std.LoadPlugin(sys.argv[1])
mm = core.motionmask.MotionMask

levels = [-1]
for opt in range(4):
    try:
        mm(core.std.BlankClip(format=vs.GRAY8), opt=opt)
        levels.append(opt)
    except vs.Error as e:
        check("not available" in str(e), "opt=%d is rejected as not available" % opt)
check(0 in levels, "the C++ path is available")
print("instruction sets tested (opt):", levels)

SETTINGS = [
    dict(th1=10, th2=10, tht=255, sc_value=0),
    dict(th1=5, th2=60, tht=255, sc_value=0),
    dict(th1=60, th2=5, tht=255, sc_value=0),
    dict(th1=0, th2=255, tht=255, sc_value=0),
    dict(th1=10, th2=10, tht=0, sc_value=128),
]
for fmt in (vs.YUV420P8, vs.GRAY8, vs.YUV420P10, vs.YUV444P16):
    clip = source(fmt)
    peak = (1 << clip.format.bits_per_sample) - 1
    src = [planes(f) for f in clip.frames()]
    for s in SETTINGS:
        want = [reference(src[max(0, n - 1)], src[n], peak, **s) for n in range(LENGTH)]
        for opt in levels:
            got = [planes(f) for f in mm(clip, opt=opt, **s).frames()]
            check(got == want, "%s opt=%d %s" % (clip.format.name, opt, s))

clip = source(vs.YUV420P8)
only_luma = mm(clip, planes=[0], tht=255).get_frame(1)
check(planes(only_luma)[1:] == planes(clip.get_frame(1))[1:], "unprocessed planes are copied")
expect_error(lambda: mm(clip, th1=256), "th1 out of range", "th1 must be between")
expect_error(lambda: mm(clip, opt=4), "opt out of range", "opt must be between")
expect_error(lambda: mm(core.std.BlankClip(format=vs.RGB24)), "RGB input", "not RGB")

print("%d failure(s)" % len(FAILURES))
sys.exit(1 if FAILURES else 0)

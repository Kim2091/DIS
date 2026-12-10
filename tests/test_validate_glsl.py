"""
Tests for tools/validate_glsl.py.

CPU part (always): fp16-math emulation rewrite, receptive radius, error stats.
GPU part (opt-in): set DIS_TEST_GL_DEVICE to an EGL device index (and
__EGL_VENDOR_LIBRARY_FILENAMES to Mesa's 50_mesa.json to list Mesa devices
only). It exports the model in DIS_TEST_ONNX (default: the disbleed model) and
checks that the validator passes it with f32 textures on noise and f16
textures on the frame in DIS_TEST_IMAGE, and fails a copy with one
corrupted weight.

Run: python tests/test_validate_glsl.py
"""

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import validate_glsl as vg  # noqa: E402

ONNX = Path(os.environ.get(
    "DIS_TEST_ONNX",
    "/home/sparkles/Projects/DIS/deploy/models/1x_DIS2_Fast_disbleed_1x3xHxW_dyn-HW_fp32_op20.onnx"))
IMAGE = Path(os.environ.get(
    "DIS_TEST_IMAGE",
    "/home/sparkles/Projects/DIS/deploy/test-media/frames/clip_20s_t10s_704x540.png"))


def test_emulation_rewrite():
    body = ("    acc[og] += M4(wsh[0], wsh[1],\n        wsh[2], wsh[3]) * v;\n"
            "    V4 result0 = V4(0.1, -2.5e-05, 3.0, 1e-3);\n"
            "    result0 += M4(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, "
            "1.3, 1.4, 1.5, 1.6) * inp_0_0_0;\n"
            "    acc[1] = max(acc[1], V4(0.0)) + V4(0.25, 0.25, 0.25, 0.1) * min(acc[1], V4(0.0));\n"
            "    vec4 res = clamp(vec4(result0), 0.0, 1.0);\n")
    out, n = vg._emulate_fp16_math(body)
    assert n == 4, (n, out)
    assert "acc[og] = r16(acc[og] + r16(M4(wsh[0], wsh[1],\n        wsh[2], wsh[3]) * v));" in out, out
    assert "V4 result0 = r16(V4(0.0999755859375, -2.4974346160888672e-05, 3.0, 0.0010004043579101562));" in out, out
    assert "vec4 res = clamp(vec4(result0), 0.0, 1.0);" in out  # untouched
    print("  fp16 emulation rewrite ok")


def test_stats_and_radius():
    a = np.zeros((4, 4, 3), np.float32)
    b = a.copy()
    b[0, 0, 0] = 0.1
    s = vg.error_stats(a, b)
    assert abs(s["max"] - 0.1) < 1e-7 and abs(s["mean"] - 0.1 / 48) < 1e-7
    assert abs(s["psnr"] - 10 * math.log10(48 / 0.01)) < 1e-3
    assert math.isinf(vg.error_stats(a, a)["psnr"])
    if ONNX.exists():
        r = vg.receptive_radius(str(ONNX))
        assert r == 12, r  # 12 3x3 convs
        print(f"  receptive radius of {ONNX.name}: {r}")
    print("  error stats ok")


def test_gpu():
    dev = os.environ.get("DIS_TEST_GL_DEVICE")
    if dev is None or not ONNX.exists():
        print("  GPU part skipped (set DIS_TEST_GL_DEVICE to run it)")
        return
    from export_glsl import export_onnx_to_glsl
    gl = dict(gl_backend="egl", gl_device=int(dev), verbose=False)
    with tempfile.TemporaryDirectory() as d:
        frag = Path(d) / "frag.glsl"
        export_onnx_to_glsl(str(ONNX), str(frag), "test", verbose=False)
        ok, r = vg.validate(str(ONNX), str(frag), (97, 65), **gl)
        assert ok and r["border_px"] == 13, r
        if IMAGE.exists():
            # fp16 storage on a real frame (noise drives the activations far
            # beyond real content, so it is not a meaningful f16 test)
            ok, r = vg.validate(str(ONNX), str(frag), image=str(IMAGE),
                                crop="256x192+200+150", fbo="f16", **gl)
            assert ok, r
        # corrupt one weight literal in the head pass: must fail
        text = frag.read_text()
        i = text.index("vec4(", text.index("//!DESC")) + 5
        j = text.index(",", i)
        bad = Path(d) / "bad.glsl"
        bad.write_text(text[:i] + str(float(text[i:j]) + 0.5) + text[j:])
        ok, r = vg.validate(str(ONNX), str(bad), (97, 65), **gl)
        assert not ok, "a corrupted weight was not detected"
    print("  GPU validation ok (pass f32, pass f16, corrupted weight detected)")


def main():
    test_emulation_rewrite()
    test_stats_and_radius()
    test_gpu()
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

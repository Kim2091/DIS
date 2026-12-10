"""
Robustness tests for tools/export_glsl.py (CPU only, except the opt-in GPU
check of conv -> add -> PReLU: set DIS_TEST_GL_DEVICE to an EGL device index).

Run: python tests/test_export_glsl.py
"""

import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import export_glsl as eg  # noqa: E402

RNG = np.random.default_rng(0)


def _init(name, arr):
    return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name)


def build(nodes, inits, in_ch=3, out_ch=3, opset=17, hw=(None, None)):
    dims = [1, in_ch] + [d if d else s for d, s in zip(hw, ("h", "w"))]
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, dims)
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, None)
    g = helper.make_graph(nodes, "g", [x], [y], initializer=inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])


def conv(name, inp, out, cin, cout, w=None):
    w = RNG.normal(0, 0.1, (cout, cin, 3, 3)) if w is None else w
    return (helper.make_node("Conv", [inp, f"{name}.w", f"{name}.b"], [out], name=name,
                             kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            [_init(f"{name}.w", w), _init(f"{name}.b", RNG.normal(0, 0.1, cout))])


def convert(model, **kw):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.onnx"
        onnx.save(model, p)
        out = Path(d) / "m.glsl"
        eg.export_onnx_to_glsl(str(p), str(out), "t", verbose=False, **kw)
        return out.read_text()


def expect_error(model, *needles, **kw):
    try:
        convert(model, **kw)
    except eg.ConversionError as e:
        msg = str(e)
        for n in needles:
            assert n in msg, f"'{n}' not in error: {msg}"
        assert "opset 17" not in msg, msg
        return msg
    raise AssertionError("no ConversionError raised")


def test_non_finite():
    w = RNG.normal(0, 0.1, (8, 3, 3, 3))
    w[2, 1, 0, 0] = np.nan
    w[5, 0, 1, 1] = np.inf
    n1, i1 = conv("head", "input", "f", 3, 8, w)
    n2, i2 = conv("tail", "f", "output", 8, 3)
    for compute in (False, True):
        msg = expect_error(build([n1, n2], i1 + i2), "'head'", "2 non-finite", "weight",
                           compute=compute)
    print(f"  non-finite weights: {msg[:90]}...")
    try:
        eg.format_float(float("nan"))
    except eg.ConversionError:
        pass
    else:
        raise AssertionError("format_float accepted NaN")


def test_unsupported_op():
    n1, i1 = conv("head", "input", "f", 3, 8)
    sig = helper.make_node("Sigmoid", ["f"], ["s"], name="gate")
    n2, i2 = conv("tail", "s", "output", 8, 3)
    for compute in (False, True):
        msg = expect_error(build([n1, sig, n2], i1 + i2), "Unsupported op 'Sigmoid'",
                           "'gate'", "Supported ops", compute=compute)
    # unnamed node: the output tensor identifies it
    sig.name = ""
    expect_error(build([n1, sig, n2], i1 + i2), "output 's'")
    print(f"  unsupported op: {msg[:90]}...")


def _resize_model(mode="linear", ctm="half_pixel", factor=2.0, scale=2):
    n1, i1 = conv("head", "input", "f", 3, 12)
    d2s = helper.make_node("DepthToSpace", ["f"], ["up"], name="ps", blocksize=scale, mode="CRD")
    rs = helper.make_node("Resize", ["input", "", "scales"], ["base"], name="base_resize",
                          mode=mode, coordinate_transformation_mode=ctm)
    add = helper.make_node("Add", ["up", "base"], ["output"], name="add")
    return build([rs] + [n1, d2s, add],
                 i1 + [_init("scales", [1.0, 1.0, factor, factor])])


def test_resize_checks():
    ok = convert(_resize_model())
    assert "HOOKED_tex" in ok
    expect_error(_resize_model(ctm="align_corners"), "'base_resize'", "align_corners",
                 "half_pixel")
    expect_error(_resize_model(factor=3.0), "'base_resize'", "do not match", "2x")
    expect_error(_resize_model(mode="nearest"), "'nearest'")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        convert(_resize_model(mode="cubic"))
    assert "bicubic" in err.getvalue() and "WARNING" in err.getvalue(), err.getvalue()
    print("  Resize: half_pixel ok; align_corners, wrong factor, nearest rejected; cubic warns")


def _add_act_model(act="PRelu", ch=8):
    n1, i1 = conv("head", "input", "f", 3, ch)
    a1 = helper.make_node("PRelu", ["f", "s1"], ["fa"], name="head_act")
    n2, i2 = conv("body", "fa", "b", ch, ch)
    add = helper.make_node("Add", ["b", "fa"], ["sum"], name="skip")
    if act == "PRelu":
        a2 = helper.make_node("PRelu", ["sum", "s2"], ["post"], name="post_act")
    else:
        a2 = helper.make_node("Relu", ["sum"], ["post"], name="post_act")
    n3, i3 = conv("tail", "post", "output", ch, 3)
    slopes = [_init("s1", RNG.uniform(-0.5, 0.5, (ch, 1, 1))),
              _init("s2", RNG.uniform(-0.5, 0.5, (ch, 1, 1)))]
    return build([n1, a1, n2, add, a2, n3], i1 + i2 + i3 + slopes)


def test_conv_add_act():
    for act in ("PRelu", "Relu"):
        model = _add_act_model(act)
        frag = convert(model)
        body = frag[frag.index("//!DESC t body"):]
        body = body[:body.index("//!DESC", 10)]
        res = body.index("_texOff(vec2(0, 0));")  # residual fetch
        actpos = body.index("result = max(result" if act == "Relu" else "result = mix(")
        assert actpos > res, "activation must follow the residual add"
        comp = convert(model, compute=True, inline_weights=True)
        assert "//!COMPUTE" in comp, "compute emitter fell back to fragment passes"
    print("  conv -> add -> PReLU/Relu fuses with the activation after the add")

    dev = os.environ.get("DIS_TEST_GL_DEVICE")
    if dev is None:
        print("  GPU check skipped (set DIS_TEST_GL_DEVICE to run it)")
        return
    import validate_glsl as vg
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.onnx"
        onnx.save(_add_act_model("PRelu"), p)
        for name, kw in (("frag", {}), ("compute", dict(compute=True)),
                         ("compute-inline", dict(compute=True, inline_weights=True))):
            g = Path(d) / f"{name}.glsl"
            eg.export_onnx_to_glsl(str(p), str(g), "t", verbose=False, **kw)
            ok, r = vg.validate(str(p), str(g), (61, 47), gl_backend="egl",
                                gl_device=int(dev), verbose=False)
            assert ok, (name, r)
    print("  conv -> add -> PReLU matches ONNX Runtime on the GPU (fragment and compute)")


def _stem_model(kernel=6, pads=2, scale=1, stem_on_input=True):
    """DIS3-style graph: 6x6 stride-2 stem, half-res body, DepthToSpace(2*scale)
    back to full resolution, residual add."""
    r = 2 * scale
    src = "input" if stem_on_input else "pre"
    nodes, inits = [], []
    if not stem_on_input:
        n0, i0 = conv("pre", "input", "pre", 3, 3)
        nodes.append(n0)
        inits += i0
    stem = helper.make_node("Conv", [src, "stem.w", "stem.b"], ["f"], name="stem",
                            kernel_shape=[kernel, kernel], pads=[pads] * 4, strides=[2, 2])
    inits += [_init("stem.w", RNG.normal(0, 0.1, (8, 3, kernel, kernel))),
              _init("stem.b", RNG.normal(0, 0.1, 8)),
              _init("s1", RNG.uniform(-0.5, 0.5, (8, 1, 1)))]
    act = helper.make_node("PRelu", ["f", "s1"], ["fa"], name="stem_act")
    n2, i2 = conv("tail", "fa", "t", 8, 3 * r * r)
    d2s = helper.make_node("DepthToSpace", ["t"], ["up"], name="ps", blocksize=r, mode="CRD")
    nodes += [stem, act, n2, d2s]
    inits += i2
    if scale == 1:
        nodes.append(helper.make_node("Add", ["up", "input"], ["output"], name="add"))
    else:
        nodes.insert(0, helper.make_node("Resize", ["input", "", "scales"], ["base"],
                                         name="base_resize", mode="linear"))
        inits.append(_init("scales", [1.0, 1.0, float(scale), float(scale)]))
        nodes.append(helper.make_node("Add", ["up", "base"], ["output"], name="add"))
    return build(nodes, inits)


def test_dis3_stem():
    for scale in (1, 2):
        model = _stem_model(scale=scale)
        for kw in ({}, {"compute": True}, {"compute": True, "inline_weights": True}):
            out = convert(model, expected_scale=scale, **kw)
            assert "//!WIDTH HOOKED.w HOOKED.w 2 % + 2 /" in out or \
                "//!WIDTH MAIN.w MAIN.w 2 % + 2 /" in out, "no half-resolution pass"
            assert ("//!COMPUTE" in out) == bool(kw), "compute emitter fell back"
            assert "gl_FragCoord" in out or "gl_GlobalInvocationID" in out
    expect_error(_stem_model(kernel=5, pads=2), "'stem'", "stride 2")
    expect_error(_stem_model(stem_on_input=False), "'stem'", "on the input")
    print("  DIS3 stem: 1x and 2x convert with both emitters; bad kernel/pads and a "
          "strided conv off the input are rejected")


def main():
    test_non_finite()
    test_unsupported_op()
    test_resize_checks()
    test_conv_add_act()
    test_dis3_stem()
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Regression test: fusing a traiNNer-redux DIS3 checkpoint with tools/fuse_dis3.py
must reproduce traiNNer's own deploy path (switch_to_deploy) to < 1e-4, in
PyTorch and through ONNX Runtime, at even and odd sizes. Also checks that
models/dis3_arch.py is a verbatim copy of traiNNer's file and that the deploy
graph only holds Conv / PRelu / Add / DepthToSpace (+ Resize).

GPU part (opt-in): set DIS_TEST_GL_DEVICE to an EGL device index. It converts
each graph with both emitters and runs tools/validate_glsl.py on even and odd
sizes.

traiNNer's arch file is imported by path, read-only. Set TRAINNER_DIS3_ARCH to
point elsewhere; the test is skipped (exit 0 with a note) if it is missing.

Run: python tests/test_fuse_dis3.py   (CPU only unless DIS_TEST_GL_DEVICE is set)
"""

import copy
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import fuse_dis3  # noqa: E402

TRAINNER_ARCH = Path(os.environ.get(
    "TRAINNER_DIS3_ARCH",
    "/home/sparkles/Projects/trainner-work/wt/feat-dis3/traiNNer/archs/dis3_arch.py"))
TOL = 1e-4
DEPLOY_OPS = {"Conv", "PRelu", "Add", "DepthToSpace", "Resize", "Constant"}
CASES = {
    # name: DIS3 kwargs (small widths keep the CPU test quick)
    "u16_1x": dict(num_features=16, num_convs=3, unshuffle=True, scale=1),
    "u12_2x_base": dict(num_features=12, num_convs=2, unshuffle=True, scale=2,
                        learned_base=True),
    "u12_2x": dict(num_features=12, num_convs=2, unshuffle=True, scale=2),
    "f16_1x": dict(num_features=16, num_convs=3, scale=1),
    "s16_2x_base": dict(num_features=16, num_convs=3, scale=2, learned_base=True),
    "u8_1x_luma_noskip": dict(in_channels=1, out_channels=1, num_features=8, num_convs=2,
                              unshuffle=True, scale=1, long_skip=False),
}


def load_trainner_arch():
    class Reg:
        def register(self, obj=None, **kw):
            return (lambda f: f) if obj is None else obj
    for name in ("traiNNer", "traiNNer.utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    reg = types.ModuleType("traiNNer.utils.registry")
    reg.ARCH_REGISTRY = Reg()
    sys.modules["traiNNer.utils.registry"] = reg
    spec = importlib.util.spec_from_file_location("trainner_dis3_arch", TRAINNER_ARCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_verbatim_copy():
    ours = (ROOT / "models" / "dis3_arch.py").read_text().splitlines()
    theirs = TRAINNER_ARCH.read_text().splitlines()
    i = theirs.index("from traiNNer.utils.registry import ARCH_REGISTRY")
    start = ours.index("# Kept in sync with traiNNer-redux's traiNNer/archs/dis3_arch.py, which is")
    end = ours.index("    ARCH_REGISTRY = _NoOpRegistry()")
    assert ours[:start] == theirs[:i] and ours[end + 1:] == theirs[i + 1:], \
        "models/dis3_arch.py differs from traiNNer's dis3_arch.py outside the registry block"
    print("  models/dis3_arch.py is a verbatim copy of traiNNer's file")


def run_onnx(path, x):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"input": x.numpy()})[0]


def check_case(tr, tmp: Path, name: str, kw: dict, gl_device):
    import onnx
    torch.manual_seed(1234)
    model = tr.DIS3(**kw)
    with torch.no_grad():  # PReLU slopes away from the 0.25 init
        for n, p in model.named_parameters():
            if "act" in n:
                p.uniform_(-0.5, 0.5)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    ref_net = copy.deepcopy(model).eval().switch_to_deploy()

    ckpt = tmp / f"{name}.pth"
    torch.save({"params_ema": sd}, ckpt)
    cfg = fuse_dis3.infer_config(fuse_dis3.load_state_dict(ckpt))
    exp = (kw.get("in_channels", 3), kw["num_features"], kw["num_convs"], kw["scale"],
           kw.get("unshuffle", False), kw.get("learned_base", False))
    got = (cfg.in_channels, cfg.num_features, cfg.num_convs, cfg.scale, cfg.unshuffle,
           cfg.learned_base)
    assert got == exp, (got, exp)
    fused = fuse_dis3.build_fused(fuse_dis3.load_state_dict(ckpt), cfg,
                                  long_skip=kw.get("long_skip", True))
    in_ch = cfg.in_channels
    for h, w in ((24, 32), (23, 19)):
        x = torch.rand(1, in_ch, h, w)
        with torch.no_grad():
            y_ref, y_train, y = ref_net(x), model.eval()(x), fused(x)
        d1, d2 = (y - y_ref).abs().max().item(), (y - y_train).abs().max().item()
        assert d1 < TOL and d2 < TOL, (name, h, w, d1, d2)
    print(f"  {name}: fuse vs traiNNer deploy / train form < {TOL} (24x32 and 23x19)")

    # clean ONNX (even sizes)
    out = tmp / f"{name}.onnx"
    argv = [str(ckpt), str(out)] + (["--no-long-skip"] if not kw.get("long_skip", True) else [])
    if in_ch == 1:
        argv += ["--in-channels", "1"]
    assert fuse_dis3.main(argv) == 0
    ops = {n.op_type for n in onnx.load(str(out)).graph.node}
    assert ops <= DEPLOY_OPS, ops - DEPLOY_OPS
    x = torch.rand(1, in_ch, 40, 26)
    with torch.no_grad():
        y_ref = ref_net(x).numpy()
    d = float(np.abs(run_onnx(out, x) - y_ref).max())
    assert d < TOL, (name, d)

    # --odd-sizes ONNX
    out_odd = tmp / f"{name}_odd.onnx"
    assert fuse_dis3.main(argv[:1] + [str(out_odd)] + argv[2:] + ["--odd-sizes"]) == 0
    d_odd = 0.0
    for h, w in ((23, 19), (40, 26), (17, 30)):
        x = torch.rand(1, in_ch, h, w)
        with torch.no_grad():
            y_ref = ref_net(x).numpy()
        y = run_onnx(out_odd, x)
        assert y.shape == y_ref.shape, (y.shape, y_ref.shape)
        d_odd = max(d_odd, float(np.abs(y - y_ref).max()))
    assert d_odd < TOL, (name, d_odd)
    print(f"  {name}: ONNX ops {sorted(ops)}, max|ORT - deploy| {d:.1e}; "
          f"--odd-sizes ORT at 23x19/40x26/17x30 {d_odd:.1e}")

    if gl_device is not None:
        check_glsl(out, tmp, name, gl_device)


def check_glsl(onnx_path: Path, tmp: Path, name: str, gl_device: int):
    from export_glsl import export_onnx_to_glsl
    import validate_glsl as vg
    for mode, kw in (("frag", {}), ("compute", {"compute": True}),
                     ("compute-inline", {"compute": True, "inline_weights": True})):
        glsl = tmp / f"{name}_{mode}.glsl"
        export_onnx_to_glsl(str(onnx_path), str(glsl), name, verbose=False, **kw)
        for size in ((97, 65), (96, 64)):
            ok, r = vg.validate(str(onnx_path), str(glsl), size, gl_backend="egl",
                                gl_device=gl_device, verbose=False)
            assert ok, (name, mode, size, r)
    print(f"  {name}: GLSL frag / compute / compute-inline validated at 97x65 and 96x64")


def main():
    if not TRAINNER_ARCH.exists():
        print(f"SKIP: traiNNer arch not found at {TRAINNER_ARCH}")
        return 0
    check_verbatim_copy()
    tr = load_trainner_arch()
    dev = os.environ.get("DIS_TEST_GL_DEVICE")
    gl_device = int(dev) if dev is not None else None
    with tempfile.TemporaryDirectory() as d:
        for name, kw in CASES.items():
            check_case(tr, Path(d), name, kw, gl_device)
    if gl_device is None:
        print("  GPU part skipped (set DIS_TEST_GL_DEVICE to run it)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

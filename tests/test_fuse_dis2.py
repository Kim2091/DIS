"""
Regression test: fusing a traiNNer-redux DIS2 checkpoint with tools/fuse_dis2.py
must reproduce traiNNer's own deploy path (switch_to_deploy) to < 1e-4.

traiNNer's arch file is imported by path, read-only. Set TRAINNER_DIS2_ARCH to
point elsewhere; the test is skipped (exit 0 with a note) if it is missing.

Run: python tests/test_fuse_dis2.py   (CPU only)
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

import fuse_dis2  # noqa: E402

TRAINNER_ARCH = Path(os.environ.get(
    "TRAINNER_DIS2_ARCH",
    "/home/sparkles/Projects/trainner-work/trainner/traiNNer/archs/dis2_arch.py"))
TOL = 1e-4


def load_trainner_arch():
    # The file imports traiNNer.utils.registry; give it a stand-in so the
    # traiNNer package itself is never imported.
    class Reg:
        def register(self, obj=None, **kw):
            return (lambda f: f) if obj is None else obj
    for name in ("traiNNer", "traiNNer.utils"):
        sys.modules.setdefault(name, types.ModuleType(name))
    reg = types.ModuleType("traiNNer.utils.registry")
    reg.ARCH_REGISTRY = Reg()
    sys.modules["traiNNer.utils.registry"] = reg
    spec = importlib.util.spec_from_file_location("trainner_dis2_arch", TRAINNER_ARCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_case(tr, tmp: Path, *, features, convs, mult, scale, in_ch=3, onnx_check=True):
    torch.manual_seed(1234 + features + convs + scale)
    model = tr.DIS2(in_channels=in_ch, out_channels=in_ch, num_features=features,
                    num_convs=convs, scale=scale, depth_multiplier=mult)
    with torch.no_grad():  # PReLU slopes away from the 0.25 init
        for name, p in model.named_parameters():
            if "act" in name:
                p.uniform_(-0.5, 0.5)
    sd = {k: v.clone() for k, v in model.state_dict().items()}

    ref = copy.deepcopy(model).eval().switch_to_deploy()
    x = torch.rand(1, in_ch, 23, 19)
    with torch.no_grad():
        y_ref = ref(x)
        y_train = model.eval()(x)

    ckpt = tmp / f"c{features}_{convs}_{scale}.pth"
    torch.save({"params_ema": sd}, ckpt)
    cfg = fuse_dis2.infer_config(fuse_dis2.load_state_dict(ckpt))
    assert (cfg.in_channels, cfg.num_features, cfg.num_convs, cfg.scale) == \
        (in_ch, features, convs, scale), cfg
    assert abs(cfg.depth_multiplier - int(features * mult) / features) < 1e-9, cfg

    fused = fuse_dis2.build_fused(fuse_dis2.load_state_dict(ckpt), cfg)
    with torch.no_grad():
        y = fused(x)
    d_deploy = (y - y_ref).abs().max().item()
    d_train = (y - y_train).abs().max().item()
    label = f"{features}f/{convs} mult {mult} {scale}x"
    print(f"  {label}: out std {y_ref.std().item():.3f}, max|fuse - traiNNer deploy| "
          f"{d_deploy:.2e}, max|fuse - traiNNer train form| {d_train:.2e}")
    assert d_deploy < TOL, f"{label}: fused output differs from traiNNer deploy by {d_deploy}"
    assert d_train < TOL, f"{label}: fused output differs from training form by {d_train}"

    if onnx_check:
        import onnxruntime as ort
        out = tmp / f"c{features}_{convs}_{scale}.onnx"
        assert fuse_dis2.main([str(ckpt), str(out)]) == 0
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        y_onnx = sess.run(None, {"input": x.numpy()})[0]
        d_onnx = float(np.abs(y_onnx - y_ref.numpy()).max())
        print(f"  {label}: max|ONNX - traiNNer deploy| {d_onnx:.2e}")
        assert d_onnx < TOL, f"{label}: ONNX differs from traiNNer deploy by {d_onnx}"
    return ckpt


def check_flag_mismatch(ckpt: Path):
    try:
        fuse_dis2.main([str(ckpt), str(ckpt.with_suffix(".x.pth")), "--num-convs", "6"])
    except SystemExit as e:
        assert e.code != 0
        print("  --num-convs mismatch is rejected")
        return
    raise AssertionError("--num-convs mismatch was accepted")


def main():
    if not TRAINNER_ARCH.exists():
        print(f"SKIP: traiNNer arch not found at {TRAINNER_ARCH}")
        return 0
    tr = load_trainner_arch()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        ckpt = check_case(tr, tmp, features=32, convs=10, mult=4.0, scale=1)
        check_case(tr, tmp, features=32, convs=10, mult=4.0, scale=2)
        # 48f at 4x RGB: tail in == out (48 == 3*16), where the old DIS-repo
        # arch silently added an identity to the tail kernel
        check_case(tr, tmp, features=48, convs=8, mult=2.0, scale=4)
        check_case(tr, tmp, features=16, convs=3, mult=4.0, scale=2, in_ch=1,
                   onnx_check=False)
        check_flag_mismatch(ckpt)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

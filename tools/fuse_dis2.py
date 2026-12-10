"""
Fuse a trained DIS2 checkpoint (training form, with rep branches) into the
plain-conv deploy form, and optionally export it to ONNX.

Usage:
    # Fuse a training checkpoint to a deploy checkpoint:
    python tools/fuse_dis2.py model.safetensors fused.safetensors

    # Fuse and export ONNX in one go:
    python tools/fuse_dis2.py model.safetensors fused.onnx --fp16

The architecture (input channels, feature width, number of body convs,
depth multiplier of each rep branch and scale) is read from the checkpoint
itself, so any traiNNer-redux dis2_fast / dis2_balanced config fuses without
extra flags. --num-features, --num-convs, --in-channels and --scale are
optional checks: if given they must match the checkpoint.

The deploy graph uses only Conv / PReLU / Add / DepthToSpace / Resize, so the
resulting ONNX works with TensorRT and tools/export_glsl.py unchanged.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.dis2_arch import DIS2  # noqa: E402

try:
    from safetensors.torch import load_file as load_safetensors
    from safetensors.torch import save_file as save_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        if not SAFETENSORS_AVAILABLE:
            raise ImportError("safetensors required: pip install safetensors")
        return load_safetensors(str(path))
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("params_ema", "params", "state_dict"):
        if key in sd and isinstance(sd[key], dict):
            return sd[key]
    return sd


@dataclass
class DIS2Config:
    in_channels: int
    out_channels: int
    num_features: int
    num_convs: int
    scale: int
    depth_multiplier: float | None  # None for an already fused checkpoint
    fused: bool


def _ecb_weight(sd: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    for key in (f"{prefix}.rep_conv.weight", f"{prefix}.conv3x3.weight"):
        if key in sd:
            return sd[key]
    raise ValueError(
        f"Checkpoint has no '{prefix}.conv3x3.weight' or '{prefix}.rep_conv.weight': "
        "this does not look like a DIS2 checkpoint")


def infer_config(sd: dict[str, torch.Tensor], out_channels: int | None = None,
                 scale: int | None = None) -> DIS2Config:
    """Read the DIS2 architecture from a training-form or fused state dict.

    The tail produces out_channels * scale^2 maps, so one of the two has to
    be known; out_channels defaults to in_channels (DIS2's RGB->RGB and
    luma->luma configs).
    """
    head = _ecb_weight(sd, "head")
    num_features, in_channels = int(head.shape[0]), int(head.shape[1])

    body_ids = {int(m.group(1)) for k in sd
                if (m := re.match(r"body\.(\d+)\.", k))}
    num_convs = len(body_ids)
    if body_ids != set(range(num_convs)):
        raise ValueError(f"Body conv indices are not contiguous: {sorted(body_ids)}")

    tail_out = int(_ecb_weight(sd, "tail").shape[0])
    if out_channels is None and scale is not None:
        if tail_out % (scale * scale):
            raise ValueError(
                f"Tail has {tail_out} outputs, not divisible by scale^2={scale * scale}")
        out_channels = tail_out // (scale * scale)
    if out_channels is None:
        out_channels = in_channels
    s = math.isqrt(tail_out // out_channels) if tail_out % out_channels == 0 else 0
    if s < 1 or s * s * out_channels != tail_out:
        raise ValueError(
            f"Tail has {tail_out} outputs, which is not out_channels * scale^2 for "
            f"out_channels={out_channels}; pass --out-channels or --scale")
    if scale is not None and s != scale:
        raise ValueError(f"Checkpoint is {s}x (tail has {tail_out} outputs), not {scale}x")

    fused = "head.rep_conv.weight" in sd
    multiplier = None
    if not fused and "body.0.conv1x1_3x3.k0" in sd:
        # SeqConv3x3 makes int(out_channels * multiplier) expansion maps
        multiplier = sd["body.0.conv1x1_3x3.k0"].shape[0] / num_features
    return DIS2Config(in_channels, out_channels, num_features, num_convs, s,
                      multiplier, fused)


def build_fused(sd: dict[str, torch.Tensor], cfg: DIS2Config,
                legacy_tail_identity: bool = False) -> DIS2:
    """Fused (deploy-form) DIS2 with the checkpoint's weights.

    Loading into a deploy-form model makes DIS2.map_state_dict fuse every
    ECB from the checkpoint's own branch shapes, so the depth multiplier
    never has to be passed in. The load is strict: anything the model does
    not account for is an error, not silently skipped.
    """
    model = DIS2(in_channels=cfg.in_channels, out_channels=cfg.out_channels,
                 num_features=cfg.num_features, num_convs=cfg.num_convs,
                 scale=cfg.scale, residual_init_std=None, deploy=True)
    if legacy_tail_identity:
        # Checkpoints trained with the old DIS-repo arch, whose tail used the
        # ECB default with_idt=True: when num_features == out*scale^2 the
        # identity was part of the trained function.
        model.tail.with_idt = model.tail.in_channels == model.tail.out_channels
    model.load_state_dict(sd, strict=True)
    return model.eval()


def export_onnx(model, out_path: Path, fp16: bool, opset: int = 17):
    import onnx
    model = model.half() if fp16 else model.float()
    dummy = torch.randn(1, model.in_channels, 64, 64,
                        dtype=torch.float16 if fp16 else torch.float32)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                      "output": {0: "batch", 2: "height_out", 3: "width_out"}},
        opset_version=opset, do_constant_folding=True, dynamo=False)
    try:
        import onnxsim
        m, ok = onnxsim.simplify(onnx.load(str(out_path)),
                                 test_input_shapes={"input": [1, model.in_channels, 64, 64]})
        if ok:
            onnx.save(m, str(out_path))
            print("  ONNX simplified")
    except ImportError:
        pass
    onnx.checker.check_model(onnx.load(str(out_path)))
    print(f"  ONNX validated: {out_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fuse DIS2 rep branches for deployment")
    parser.add_argument("input", help="Training checkpoint (.safetensors or .pth)")
    parser.add_argument("output", help="Output path (.safetensors, .pth, or .onnx)")
    parser.add_argument("--model", choices=["fast", "balanced"],
                        help="Ignored, kept for old command lines: the architecture is read "
                             "from the checkpoint")
    parser.add_argument("--scale", type=int, choices=[1, 2, 3, 4],
                        help="Expected scale (default: read from the checkpoint)")
    parser.add_argument("--in-channels", type=int, help="Expected input channels")
    parser.add_argument("--out-channels", type=int,
                        help="Output channels (default: same as input channels)")
    parser.add_argument("--num-features", type=int, help="Expected feature width")
    parser.add_argument("--num-convs", type=int, help="Expected number of body convs")
    parser.add_argument("--legacy-tail-identity", action="store_true",
                        help="Checkpoint was trained with the old DIS-repo arch, whose tail had "
                             "an identity branch (only matters when features == out*scale^2, "
                             "e.g. 48f at 4x RGB)")
    parser.add_argument("--fp16", action="store_true", help="FP16 ONNX export")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (default: 17)")
    args = parser.parse_args(argv)

    sd = load_state_dict(Path(args.input))
    try:
        cfg = infer_config(sd, out_channels=args.out_channels, scale=args.scale)
    except ValueError as e:
        parser.error(str(e))
    for flag, value, found in (("--in-channels", args.in_channels, cfg.in_channels),
                               ("--num-features", args.num_features, cfg.num_features),
                               ("--num-convs", args.num_convs, cfg.num_convs)):
        if value is not None and value != found:
            parser.error(f"{flag} {value} does not match the checkpoint, which has {found}")

    params_before = sum(v.numel() for v in sd.values())
    model = build_fused(sd, cfg, args.legacy_tail_identity)
    params_after = sum(p.numel() for p in model.parameters())
    if cfg.fused:
        form = "already fused"
    elif cfg.depth_multiplier is not None:
        form = f"depth multiplier {cfg.depth_multiplier:g}"
    else:
        form = "training form"
    print(f"DIS2 {cfg.in_channels}->{cfg.out_channels} x{cfg.scale}, {cfg.num_features}f, "
          f"{cfg.num_convs} body convs, {form}: {params_before:,} -> {params_after:,} params")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if out.suffix == ".onnx":
            export_onnx(model, out, args.fp16, args.opset)
        elif out.suffix == ".safetensors":
            if not SAFETENSORS_AVAILABLE:
                raise ImportError("safetensors required: pip install safetensors")
            save_safetensors(model.state_dict(), str(out))
            print(f"Saved deploy checkpoint: {out}")
        else:
            torch.save(model.state_dict(), str(out))
            print(f"Saved deploy checkpoint: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

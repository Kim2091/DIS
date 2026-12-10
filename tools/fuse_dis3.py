"""
Fuse a trained DIS3 checkpoint (training form, with rep branches) into the
plain-conv deploy form, and optionally export it to ONNX.

Usage:
    # Fuse a training checkpoint to a deploy checkpoint:
    python tools/fuse_dis3.py model.safetensors fused.safetensors

    # Fuse and export ONNX in one go:
    python tools/fuse_dis3.py model.safetensors fused.onnx

    # ONNX that also accepts odd heights/widths (TensorRT / ONNX Runtime only):
    python tools/fuse_dis3.py model.safetensors fused_any.onnx --odd-sizes

Read from the checkpoint: input channels, feature width, number of body convs,
whether the pixel-unshuffle stem and the learned base are used, the scale and
the depth multiplier of each rep branch. Not in the checkpoint, because it has
no weights: the long skip. It is on by default (all DIS3 presets); pass
--no-long-skip for a model trained with long_skip: false.

Deploy graph: Conv / PRelu / Add / DepthToSpace (+ Resize for the bilinear base
at scale > 1). The unshuffle stem becomes one 6x6 stride-2 conv, which
tools/export_glsl.py supports. That graph needs even H and W (always true for
4:2:0 video; the GLSL shader handles odd sizes itself). --odd-sizes adds an
edge pad to even size and a crop (Pad/Shape/Slice ops), which the GLSL
converter does not accept.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from models.dis3_arch import DIS3  # noqa: E402
from fuse_dis2 import SAFETENSORS_AVAILABLE, load_state_dict  # noqa: E402

if SAFETENSORS_AVAILABLE:
    from safetensors.torch import save_file as save_safetensors


@dataclass
class DIS3Config:
    in_channels: int
    out_channels: int
    num_features: int
    num_convs: int
    scale: int
    unshuffle: bool
    learned_base: bool
    fused: bool


def _head_weight(sd: dict[str, torch.Tensor]) -> tuple[torch.Tensor, bool]:
    for key, fused in (("head.rep_conv.weight", True), ("head.conv3x3.weight", False)):
        if key in sd:
            return sd[key], fused
    raise ValueError("Checkpoint has no 'head.conv3x3.weight' or 'head.rep_conv.weight': "
                     "this does not look like a DIS3 checkpoint")


def infer_config(sd: dict[str, torch.Tensor], in_channels: int | None = None,
                 out_channels: int | None = None) -> DIS3Config:
    head, fused = _head_weight(sd)
    num_features = int(head.shape[0])
    if fused:
        # deploy head: 3x3 stride 1, or 6x6 stride 2 with the stem
        unshuffle = int(head.shape[-1]) == 6
        cin = int(head.shape[1])
        if in_channels is not None and in_channels != cin:
            raise ValueError(f"--in-channels {in_channels} does not match the checkpoint ({cin})")
        in_channels = cin
    else:
        # training head sees in*f*f channels; 12 and 4 mean the stem (RGB, luma)
        cin = int(head.shape[1])
        if in_channels is None:
            in_channels = {3: 3, 1: 1, 12: 3, 4: 1}.get(cin)
            if in_channels is None:
                raise ValueError(f"Head has {cin} inputs; pass --in-channels")
        if cin == in_channels:
            unshuffle = False
        elif cin == 4 * in_channels:
            unshuffle = True
        else:
            raise ValueError(f"Head has {cin} inputs, not {in_channels} or "
                             f"{4 * in_channels} (--in-channels {in_channels})")
    body_ids = {int(m.group(1)) for k in sd if (m := re.match(r"body\.(\d+)\.", k))}
    num_convs = len(body_ids)
    if body_ids != set(range(num_convs)):
        raise ValueError(f"Body conv indices are not contiguous: {sorted(body_ids)}")

    tail = sd.get("tail.rep_conv.weight", sd.get("tail.conv3x3.weight"))
    if tail is None:
        raise ValueError("Checkpoint has no tail conv")
    tail_out = int(tail.shape[0])
    out_channels = in_channels if out_channels is None else out_channels
    f = 2 if unshuffle else 1
    rr = tail_out // out_channels if tail_out % out_channels == 0 else 0
    r = math.isqrt(rr)
    if r * r != rr or r % f or r // f not in (1, 2, 3, 4):
        raise ValueError(f"Tail has {tail_out} outputs, which is not out_channels * "
                         f"({f} * scale)^2 for out_channels={out_channels}")
    return DIS3Config(in_channels, out_channels, num_features, num_convs, r // f,
                      unshuffle, "base.conv.weight" in sd, fused)


def build_fused(sd: dict[str, torch.Tensor], cfg: DIS3Config, long_skip: bool = True) -> DIS3:
    """Deploy-form DIS3 with the checkpoint's weights. DIS3.map_state_dict
    fuses each ECB and folds the stem while loading; the load is strict."""
    model = DIS3(in_channels=cfg.in_channels, out_channels=cfg.out_channels,
                 num_features=cfg.num_features, num_convs=cfg.num_convs, scale=cfg.scale,
                 unshuffle=cfg.unshuffle, long_skip=long_skip,
                 learned_base=cfg.learned_base, residual_init_std=None, deploy=True)
    model.load_state_dict(sd, strict=True)
    return model.eval()


class OddSizes(nn.Module):
    """Edge-pad to even H/W, run the model, crop: the model's own eager
    behaviour, written with traced size arithmetic so the ONNX graph keeps
    it for every input size."""

    def __init__(self, model: DIS3) -> None:
        super().__init__()
        self.model = model
        self.in_channels = model.in_channels
        self.scale = model.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2], x.shape[-1]
        y = self.model(F.pad(x, (0, w % 2, 0, h % 2), mode="replicate"))
        return y[:, :, : h * self.scale, : w * self.scale]


def export_onnx(model: nn.Module, out_path: Path, fp16: bool, opset: int = 17,
                odd_sizes: bool = False) -> None:
    import onnx
    if odd_sizes and getattr(model, "stem", 1) == 1:
        print("  --odd-sizes: no unshuffle stem, the plain graph already takes any size")
        odd_sizes = False
    if odd_sizes:
        model = OddSizes(model)  # type: ignore[arg-type]
    model = model.half() if fp16 else model.float()
    in_ch = model.in_channels
    dummy = torch.randn(1, in_ch, 64, 64, dtype=torch.float16 if fp16 else torch.float32)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                      "output": {0: "batch", 2: "height_out", 3: "width_out"}},
        opset_version=opset, do_constant_folding=True, dynamo=False)
    if not odd_sizes:
        # onnxsim would fold the size arithmetic of --odd-sizes for 64x64
        try:
            import onnxsim
            m, ok = onnxsim.simplify(onnx.load(str(out_path)),
                                     test_input_shapes={"input": [1, in_ch, 64, 64]})
            if ok:
                onnx.save(m, str(out_path))
                print("  ONNX simplified")
        except ImportError:
            pass
    onnx.checker.check_model(onnx.load(str(out_path)))
    ops = sorted({n.op_type for n in onnx.load(str(out_path)).graph.node})
    print(f"  ONNX validated: {out_path} (ops: {', '.join(ops)})")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fuse DIS3 rep branches for deployment")
    parser.add_argument("input", help="Training checkpoint (.safetensors or .pth)")
    parser.add_argument("output", help="Output path (.safetensors, .pth, or .onnx)")
    parser.add_argument("--in-channels", type=int,
                        help="Input channels (default: read from the checkpoint)")
    parser.add_argument("--out-channels", type=int,
                        help="Output channels (default: same as input channels)")
    parser.add_argument("--scale", type=int, choices=[1, 2, 3, 4],
                        help="Expected scale (default: read from the checkpoint)")
    parser.add_argument("--num-features", type=int, help="Expected feature width")
    parser.add_argument("--num-convs", type=int, help="Expected number of body convs")
    parser.add_argument("--no-long-skip", action="store_true",
                        help="The model was trained with long_skip: false")
    parser.add_argument("--odd-sizes", action="store_true",
                        help="ONNX: add the edge pad and crop so odd sizes work "
                             "(not for tools/export_glsl.py)")
    parser.add_argument("--fp16", action="store_true", help="FP16 ONNX export")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (default: 17)")
    args = parser.parse_args(argv)

    sd = load_state_dict(Path(args.input))
    try:
        cfg = infer_config(sd, args.in_channels, args.out_channels)
    except ValueError as e:
        parser.error(str(e))
    for flag, value, found in (("--scale", args.scale, cfg.scale),
                               ("--num-features", args.num_features, cfg.num_features),
                               ("--num-convs", args.num_convs, cfg.num_convs)):
        if value is not None and value != found:
            parser.error(f"{flag} {value} does not match the checkpoint, which has {found}")

    params_before = sum(v.numel() for v in sd.values())
    model = build_fused(sd, cfg, long_skip=not args.no_long_skip)
    params_after = sum(p.numel() for p in model.parameters())
    parts = [f"{cfg.num_features}f", f"{cfg.num_convs} body convs",
             "unshuffle stem" if cfg.unshuffle else "full resolution",
             "long skip" if not args.no_long_skip else "no long skip",
             "learned base" if cfg.learned_base else "fixed base",
             "already fused" if cfg.fused else "training form"]
    print(f"DIS3 {cfg.in_channels}->{cfg.out_channels} x{cfg.scale}, {', '.join(parts)}: "
          f"{params_before:,} -> {params_after:,} params")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        if out.suffix == ".onnx":
            export_onnx(model, out, args.fp16, args.opset, args.odd_sizes)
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

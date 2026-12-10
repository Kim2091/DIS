"""
DIS3: Direct Image Supersampling 3 (experimental)

DIS2's reparameterized plain-conv stack (ECB rep blocks that collapse into
single 3x3 convs), plus four switches aimed at running faster in mpv's GLSL
shaders and in TensorRT:

- ``unshuffle`` (pixel-unshuffle stem, factor 2): the head, body and tail run
  at half resolution on 4x the input channels, and the tail is shuffled back
  to full resolution before the global residual add. Each body conv then
  costs a quarter of the arithmetic, fetches and memory traffic per output
  pixel, and the receptive field doubles. Main idea for 1x restoration, where
  the global skip carries the full-resolution image. Works at every scale
  (the final PixelShuffle is ``2 * scale``).
  Odd heights/widths are padded on the bottom/right by edge replication to an
  even size and the output is cropped back. Replication is what the GLSL
  shader's clamp-to-edge sampling does there, so shader and model agree.
- ``long_skip``: the head output is added after the last body activation
  (ArtCNN / RLFN / SPAN). No MACs; one Add.
- ``learned_base`` (scale > 1): a linear conv from the input straight to the
  PixelShuffle sub-pixels, initialised to reproduce bilinear upsampling
  (exact away from the image border), replacing DIS2's fixed bilinear base.
- ``fused_train``: every ECB trains through its fused kernel. All branches are
  linear, so the forward can be one conv whose kernel is computed from the
  branch parameters inside autograd (the OREPA idea). Same function and same
  gradients up to rounding, and a 2-10x faster training step on CPU, so it
  is on by default; set ``fused_train: false`` for the branch forward.

Deploy form (``switch_to_deploy()``): a plain stack of Conv / PReLU / Add /
DepthToSpace (+ Resize for the default bilinear base at scale > 1). With
``unshuffle`` the pixel-unshuffle and the 3x3 head conv are folded exactly
into one 6x6 stride-2 conv (padding 2), and the learned base the same way.
torch's ONNX exporter writes PixelUnshuffle as a Reshape/Transpose chain, so
folding keeps the deploy graph free of it. The exported graph then needs even
H and W (always true for 4:2:0 video); the DIS repo's tools/fuse_dis3.py has
an ``--odd-sizes`` export that adds the pad and crop.

Fuse trained checkpoints with tools/fuse_dis3.py in the DIS repo:
https://github.com/Kim2091/DIS
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

# Kept in sync with traiNNer-redux's traiNNer/archs/dis3_arch.py, which is
# the authoritative copy: everything outside this block is identical to it.
# The registry is only needed inside traiNNer-redux; standalone (fuse/export
# tools, tests) it is a no-op.
try:
    from traiNNer.utils.registry import ARCH_REGISTRY
except ImportError:  # standalone use

    class _NoOpRegistry:
        def register(self, obj: Any = None, **kwargs: Any) -> Any:
            if obj is None:
                return lambda f: f
            return obj

    ARCH_REGISTRY = _NoOpRegistry()

STEM_FACTOR = 2


def fold_unshuffle_kernel(k: Tensor, factor: int) -> Tensor:
    """A kernel applied to ``pixel_unshuffle(x, factor)`` -> the same conv on x.

    ``k`` is [O, C*f*f, kh, kw] with 'same' padding; the result is
    [O, C, kh*f, kw*f] with stride f and padding f*(kh//2). Exact, including
    the zero padding (one zero cell is f zero pixels).
    """
    o, cff, kh, kw = k.shape
    c = cff // (factor * factor)
    # unshuffle channel index = c*f*f + dy*f + dx
    k = k.reshape(o, c, factor, factor, kh, kw)  # o, c, dy, dx, ky, kx
    return k.permute(0, 1, 4, 2, 5, 3).reshape(o, c, kh * factor, kw * factor)


def unfold_unshuffle_kernel(k: Tensor, factor: int) -> Tensor:
    """Inverse of fold_unshuffle_kernel."""
    o, c, khf, kwf = k.shape
    kh, kw = khf // factor, kwf // factor
    k = k.reshape(o, c, kh, factor, kw, factor)  # o, c, ky, dy, kx, dx
    return k.permute(0, 1, 3, 5, 2, 4).reshape(o, c * factor * factor, kh, kw)


class SeqConv3x3(nn.Module):
    """A 1x1 conv followed by either a 3x3 conv or a fixed edge filter.

    Collapses to a single 3x3 conv via rep_params(). The training-time
    forward pads the intermediate activation with its bias value so that
    training and fused inference are numerically identical.
    """

    def __init__(
        self,
        seq_type: str,
        in_channels: int,
        out_channels: int,
        depth_multiplier: float = 2.0,
    ) -> None:
        super().__init__()
        self.seq_type = seq_type
        self.in_channels = in_channels
        self.out_channels = out_channels

        if seq_type == "conv1x1-conv3x3":
            self.mid_planes = int(out_channels * depth_multiplier)
            conv0 = nn.Conv2d(in_channels, self.mid_planes, 1)
            assert conv0.bias is not None
            self.k0 = conv0.weight
            self.b0 = conv0.bias
            conv1 = nn.Conv2d(self.mid_planes, out_channels, 3)
            assert conv1.bias is not None
            self.k1 = conv1.weight
            self.b1 = conv1.bias
        else:
            conv0 = nn.Conv2d(in_channels, out_channels, 1)
            assert conv0.bias is not None
            self.k0 = conv0.weight
            self.b0 = conv0.bias

            # learnable per-channel scale on a fixed edge kernel
            self.scale = nn.Parameter(torch.randn(out_channels, 1, 1, 1) * 1e-3)
            self.bias = nn.Parameter(torch.randn(out_channels) * 1e-3)

            mask = torch.zeros(out_channels, 1, 3, 3)
            if seq_type == "conv1x1-sobelx":
                mask[:, 0, 0, 0] = 1.0
                mask[:, 0, 1, 0] = 2.0
                mask[:, 0, 2, 0] = 1.0
                mask[:, 0, 0, 2] = -1.0
                mask[:, 0, 1, 2] = -2.0
                mask[:, 0, 2, 2] = -1.0
            elif seq_type == "conv1x1-sobely":
                mask[:, 0, 0, 0] = 1.0
                mask[:, 0, 0, 1] = 2.0
                mask[:, 0, 0, 2] = 1.0
                mask[:, 0, 2, 0] = -1.0
                mask[:, 0, 2, 1] = -2.0
                mask[:, 0, 2, 2] = -1.0
            elif seq_type == "conv1x1-laplacian":
                mask[:, 0, 0, 1] = 1.0
                mask[:, 0, 1, 0] = 1.0
                mask[:, 0, 1, 2] = 1.0
                mask[:, 0, 2, 1] = 1.0
                mask[:, 0, 1, 1] = -4.0
            else:
                raise ValueError(f"Unknown seq_type: {seq_type}")
            self.register_buffer("mask", mask)
            self.mask: torch.Tensor = mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y0 = F.conv2d(x, self.k0, self.b0)
        # zero-pad, then overwrite the border with the bias value: this makes
        # the two-conv sequence exactly equal to the fused zero-padded 3x3
        y0 = F.pad(y0, (1, 1, 1, 1), "constant", 0)
        b0 = self.b0.view(1, -1, 1, 1)
        y0[:, :, 0:1, :] = b0
        y0[:, :, -1:, :] = b0
        y0[:, :, :, 0:1] = b0
        y0[:, :, :, -1:] = b0

        if self.seq_type == "conv1x1-conv3x3":
            return F.conv2d(y0, self.k1, self.b1)
        return F.conv2d(y0, self.scale * self.mask, self.bias, groups=self.out_channels)

    def rep_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        # follow the module's own device *and* dtype: scratch tensors that
        # default to float32 break fusing a half- or double-precision model
        device, dtype = self.k0.device, self.k0.dtype
        if self.seq_type == "conv1x1-conv3x3":
            # fold the 1x1 into the 3x3: contract over mid channels
            rk = F.conv2d(self.k1, self.k0.permute(1, 0, 2, 3))
            rb = torch.ones(
                1, self.mid_planes, 3, 3, device=device, dtype=dtype
            ) * self.b0.view(1, -1, 1, 1)
            rb = F.conv2d(rb, self.k1).view(-1) + self.b1
        else:
            # The depthwise edge filter only maps channel o to itself, so the
            # fold reduces to per-channel products:
            #   rk[o, i] = tmp[o] * k0[o, i]
            #   rb[o]    = b0[o] * sum(tmp[o]) + bias[o]
            tmp = self.scale * self.mask  # [out, 1, 3, 3] depthwise
            rk = tmp * self.k0  # [out, 1, 3, 3] * [out, in, 1, 1]
            rb = self.b0 * tmp.sum(dim=(1, 2, 3)) + self.bias
        return rk, rb


class ECB(nn.Module):
    """Edge-oriented Convolution Block: multi-branch during training,
    a single plain conv after switch_to_deploy().

    Args:
        unshuffle: 1, or the pixel-unshuffle factor f applied to the input
            first (the DIS3 stem). The branches then see in_channels*f*f
            channels at 1/f resolution, and the deploy form is one
            (3f)x(3f) stride-f conv on the original input.
        fused_train: run the training forward as one conv with the fused
            kernel, computed inside autograd from the branch parameters.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth_multiplier: float = 2.0,
        with_idt: bool = True,
        deploy: bool = False,
        unshuffle: int = 1,
        fused_train: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.unshuffle = unshuffle
        self.branch_in = in_channels * unshuffle * unshuffle
        self.deploy = deploy
        self.fused_train = fused_train
        self.with_idt = with_idt and (self.branch_in == out_channels)
        # Fused (kernel, bias) reused across eval forwards, only inside
        # DIS3.cache_rep_params(); see there for why it isn't automatic.
        self._cache_rep = False
        self._rep_cache: tuple[torch.Tensor, torch.Tensor] | None = None

        if deploy:
            self.rep_conv = self._new_deploy_conv()
        else:
            cin = self.branch_in
            self.conv3x3 = nn.Conv2d(cin, out_channels, 3, padding=1)
            self.conv1x1 = nn.Conv2d(cin, out_channels, 1)
            self.conv1x1_3x3 = SeqConv3x3(
                "conv1x1-conv3x3", cin, out_channels, depth_multiplier
            )
            self.conv1x1_sbx = SeqConv3x3("conv1x1-sobelx", cin, out_channels)
            self.conv1x1_sby = SeqConv3x3("conv1x1-sobely", cin, out_channels)
            self.conv1x1_lpl = SeqConv3x3("conv1x1-laplacian", cin, out_channels)

    def _new_deploy_conv(self) -> nn.Conv2d:
        f = self.unshuffle
        return nn.Conv2d(
            self.in_channels, self.out_channels, 3 * f, stride=f, padding=f
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.rep_conv(x)
        if self.unshuffle > 1:
            x = F.pixel_unshuffle(x, self.unshuffle)
        if not self.training:
            # Reuse only without autograd: a cached kernel that carries a
            # graph would be backpropagated through twice.
            if self._cache_rep and not torch.is_grad_enabled():
                if self._rep_cache is None:
                    self._rep_cache = self.rep_params()
                k, b = self._rep_cache
            else:
                k, b = self.rep_params()
            return F.conv2d(x, k, b, padding=1)
        if self.fused_train:
            k, b = self.rep_params()
            return F.conv2d(x, k, b, padding=1)
        assert self.conv1x1.bias is not None
        y = (
            self.conv3x3(x)
            + F.conv2d(
                x,
                F.pad(self.conv1x1.weight, (1, 1, 1, 1)),
                self.conv1x1.bias,
                padding=1,
            )
            + self.conv1x1_3x3(x)
            + self.conv1x1_sbx(x)
            + self.conv1x1_sby(x)
            + self.conv1x1_lpl(x)
        )
        if self.with_idt:
            y = y + x
        return y

    def train(self, mode: bool = True) -> ECB:
        # A training step changes the weights the cached kernel was fused from.
        # Inside a cache_rep_params() block the weights are fixed by contract.
        if not self._cache_rep:
            self._rep_cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._rep_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["_cache_rep"] = False
        state["_rep_cache"] = None
        return state

    def scale_init_(self, s: float) -> None:
        """Scale this block's output at init by `s` (training form only)."""
        if self.deploy:
            raise RuntimeError("scale_init_ requires the training form")
        if self.with_idt:
            raise RuntimeError("scale_init_ can't scale an identity branch")
        with torch.no_grad():
            for conv in (self.conv3x3, self.conv1x1):
                assert conv.bias is not None
                conv.weight.mul_(s)
                conv.bias.mul_(s)
            self.conv1x1_3x3.k1.mul_(s)
            self.conv1x1_3x3.b1.mul_(s)
            for branch in (self.conv1x1_sbx, self.conv1x1_sby, self.conv1x1_lpl):
                branch.scale.mul_(s)
                branch.bias.mul_(s)

    def rep_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused 3x3 kernel and bias over the branch input (after unshuffle).

        Differentiable: fused_train backpropagates through it.
        """
        assert self.conv3x3.bias is not None and self.conv1x1.bias is not None
        k = self.conv3x3.weight.clone()
        b = self.conv3x3.bias.clone()

        k = k + F.pad(self.conv1x1.weight, (1, 1, 1, 1))
        b = b + self.conv1x1.bias

        for branch in (
            self.conv1x1_3x3,
            self.conv1x1_sbx,
            self.conv1x1_sby,
            self.conv1x1_lpl,
        ):
            rk, rb = branch.rep_params()
            k = k + rk
            b = b + rb

        if self.with_idt:
            # identity: +1 at the centre tap of each channel's own kernel
            eye = torch.eye(self.out_channels, device=k.device, dtype=k.dtype)
            k = k + F.pad(eye[:, :, None, None], (1, 1, 1, 1))
        return k, b

    def deploy_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernel and bias of the deploy conv (the stem folded in, if any)."""
        k, b = self.rep_params()
        if self.unshuffle > 1:
            k = fold_unshuffle_kernel(k, self.unshuffle)
        return k, b

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        k, b = self.deploy_params()
        rep_conv = self._new_deploy_conv().to(device=k.device, dtype=k.dtype)
        rep_conv.weight.data = k.detach()
        assert rep_conv.bias is not None
        rep_conv.bias.data = b.detach()
        self.rep_conv = rep_conv
        for attr in (
            "conv3x3",
            "conv1x1",
            "conv1x1_3x3",
            "conv1x1_sbx",
            "conv1x1_sby",
            "conv1x1_lpl",
        ):
            delattr(self, attr)
        self.deploy = True


def bilinear_subpixel_kernel(
    in_channels: int, out_channels: int, scale: int, stem: int
) -> Tensor | None:
    """Kernel that maps x to the PixelShuffle(stem*scale) sub-pixels of
    bilinear upsampling (F.interpolate, align_corners=False) by `scale`.

    Shape [out*(stem*scale)^2, in, 3*stem, 3*stem], stride `stem`, padding
    `stem`. Exact away from the border (the conv zero-pads where interpolate
    clamps). Channels map like DIS2's base: same count, mean to one, or
    broadcast from one; anything else has no bilinear base (None).
    """
    if in_channels == out_channels:
        mix = torch.eye(out_channels)
    elif out_channels == 1:
        mix = torch.full((1, in_channels), 1.0 / in_channels)
    elif in_channels == 1:
        mix = torch.ones(out_channels, 1)
    else:
        return None
    rr = stem * scale  # output pixels per cell along each axis
    taps = torch.zeros(rr, 3 * stem, dtype=torch.float64)
    for i in range(rr):
        # source position of output pixel i of the cell, relative to the
        # cell's first input pixel (input pixels per cell = stem)
        s = (i + 0.5) / scale - 0.5
        a = math.floor(s)
        frac = s - a
        taps[i, a + stem] += 1.0 - frac
        taps[i, a + 1 + stem] += frac
    k2 = taps[:, None, :, None] * taps[None, :, None, :]  # i, j, ky, kx
    k = mix[:, None, None, :, None, None].double() * k2[None, :, :, None, :, :]
    # [out, i, j, in, ky, kx] -> channel out*rr*rr + i*rr + j (CRD order)
    return k.reshape(out_channels * rr * rr, in_channels, 3 * stem, 3 * stem).float()


class LinearBase(nn.Module):
    """Learned linear base: one conv from the input to the sub-pixels,
    added to the tail output before PixelShuffle. Initialised to bilinear.

    With the unshuffle stem the training form is a 3x3 conv on the
    unshuffled input; the deploy form is the folded 6x6 stride-2 conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        scale: int,
        stem: int,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.stem = stem
        self.deploy = deploy
        sub = out_channels * (stem * scale) ** 2
        if deploy or stem == 1:
            self.conv = nn.Conv2d(in_channels, sub, 3 * stem, stride=stem, padding=stem)
        else:
            self.conv = nn.Conv2d(in_channels * stem * stem, sub, 3, padding=1)
        k = bilinear_subpixel_kernel(in_channels, out_channels, scale, stem)
        if k is not None:
            with torch.no_grad():
                if not deploy and stem > 1:
                    k = unfold_unshuffle_kernel(k, stem)
                self.conv.weight.copy_(k)
                assert self.conv.bias is not None
                self.conv.bias.zero_()

    def folded(self) -> bool:
        return self.deploy or self.stem == 1

    def forward(self, x: Tensor) -> Tensor:
        if self.folded():
            return self.conv(x)
        return self.conv(F.pixel_unshuffle(x, self.stem))

    def switch_to_deploy(self) -> None:
        if self.folded():
            self.deploy = True
            return
        w = fold_unshuffle_kernel(self.conv.weight.detach(), self.stem)
        conv = nn.Conv2d(
            self.in_channels,
            w.shape[0],
            3 * self.stem,
            stride=self.stem,
            padding=self.stem,
        ).to(device=w.device, dtype=w.dtype)
        conv.weight.data = w
        assert conv.bias is not None and self.conv.bias is not None
        conv.bias.data = self.conv.bias.detach().clone()
        self.conv = conv
        self.deploy = True


class DIS3(nn.Module):
    """DIS3: reparameterized plain-conv SR / restoration network.

    Args:
        in_channels: Input image channels (3 for RGB, 1 for luma)
        out_channels: Output image channels
        num_features: Feature width C
        num_convs: Number of C->C body convs
        scale: 1, 2, 3 or 4
        unshuffle: Pixel-unshuffle stem (factor 2): head, body and tail run
            at half resolution. Odd sizes are edge-padded and cropped.
        long_skip: Add the head output after the last body activation.
        learned_base: (scale > 1) learned linear base from the input,
            initialised to bilinear, instead of the fixed bilinear base.
        depth_multiplier: Expansion in the 1x1->3x3 rep branch (training only)
        fused_train: Train every ECB through its fused kernel (one conv per
            block; same function and gradients as the branch forward, faster).
        residual_init_std: Target standard deviation of the learned residual
            at init (see DIS2), or None to leave the weights untouched.
        deploy: Build directly in fused inference form
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 32,
        num_convs: int = 10,
        scale: int = 1,
        unshuffle: bool = False,
        long_skip: bool = True,
        learned_base: bool = False,
        depth_multiplier: float = 4.0,
        fused_train: bool = True,
        residual_init_std: float | None = 0.2,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if scale not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported scale factor: {scale}")
        if learned_base and scale == 1:
            raise ValueError(
                "learned_base needs scale > 1; at 1x the input itself is the base"
            )

        self.scale = scale
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stem = STEM_FACTOR if unshuffle else 1
        self.long_skip = long_skip
        shuffle = self.stem * scale

        self.head = ECB(
            in_channels,
            num_features,
            depth_multiplier,
            with_idt=False,
            deploy=deploy,
            unshuffle=self.stem,
            fused_train=fused_train,
        )
        self.head_act = nn.PReLU(num_features)
        self.body = nn.ModuleList(
            [
                ECB(
                    num_features,
                    num_features,
                    depth_multiplier,
                    deploy=deploy,
                    fused_train=fused_train,
                )
                for _ in range(num_convs)
            ]
        )
        self.body_acts = nn.ModuleList(
            [nn.PReLU(num_features) for _ in range(num_convs)]
        )
        # with_idt=False: the tail maps features to PixelShuffle slots
        self.tail = ECB(
            num_features,
            out_channels * shuffle * shuffle,
            depth_multiplier,
            with_idt=False,
            deploy=deploy,
            fused_train=fused_train,
        )
        self.base = (
            LinearBase(in_channels, out_channels, scale, self.stem, deploy)
            if learned_base
            else None
        )
        self.upsampler = nn.PixelShuffle(shuffle) if shuffle > 1 else nn.Identity()

        if not deploy and residual_init_std is not None:
            self._normalise_residual(residual_init_std)

    def _base_skip(self, x: Tensor) -> Tensor | None:
        """Fixed base added at full output resolution (None with learned_base)."""
        if self.base is not None:
            return None
        if self.in_channels == self.out_channels:
            src = x
        elif self.out_channels == 1:
            src = x.mean(dim=1, keepdim=True)
        elif self.in_channels == 1:
            src = x.expand(-1, self.out_channels, -1, -1)
        else:
            return None
        if self.scale == 1:
            return src
        return F.interpolate(
            src, scale_factor=self.scale, mode="bilinear", align_corners=False
        )

    def _pad_to_stem(self, x: Tensor) -> tuple[Tensor, int, int]:
        if self.stem == 1 or torch.onnx.is_in_onnx_export():
            # ONNX export traces the clean graph: even sizes only (see the
            # module docstring; fuse_dis3.py --odd-sizes adds pad and crop)
            return x, 0, 0
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % self.stem, (-w) % self.stem
        if pad_h or pad_w:
            # edge replication = the shader's clamp-to-edge
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return x, pad_h, pad_w

    def _crop(self, y: Tensor, h: int, w: int, padded: bool) -> Tensor:
        if padded:
            y = y[..., : h * self.scale, : w * self.scale]
        return y

    def _full_base(self, x: Tensor) -> Tensor | None:
        """Everything the network adds that isn't the tail's own output."""
        base = self._base_skip(x)
        if self.base is not None:
            h, w = x.shape[-2:]
            xs, ph, pw = self._pad_to_stem(x)
            learned = self._crop(self.upsampler(self.base(xs)), h, w, bool(ph or pw))
            base = learned if base is None else base + learned
        return base

    @torch.no_grad()
    def _normalise_residual(self, target: float, size: int = 64) -> None:
        """Rescale the tail so the residual starts at roughly `target` std
        (one measurement is enough: the tail is linear in its own weights)."""
        gen = torch.Generator().manual_seed(0)
        x = torch.rand(2, self.in_channels, size, size, generator=gen)
        was_training = self.training
        self.eval()
        try:
            base = self._full_base(x)
            out = self(x)
            residual = out - base if base is not None else out
            std = residual.std().item()
        finally:
            self.train(was_training)
        if std > 0 and math.isfinite(std):
            self.tail.scale_init_(target / std)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        # base first: the GLSL converter needs it computed before the add
        skip = self._base_skip(x)
        xs, pad_h, pad_w = self._pad_to_stem(x)
        sub = self.base(xs) if self.base is not None else None

        feat = self.head_act(self.head(xs))
        y = feat
        for conv, act in zip(self.body, self.body_acts, strict=True):
            y = act(conv(y))
        if self.long_skip:
            y = y + feat
        y = self.tail(y)
        if sub is not None:
            y = y + sub
        y = self._crop(self.upsampler(y), h, w, bool(pad_h or pad_w))
        return y + skip if skip is not None else y

    @contextmanager
    def cache_rep_params(self) -> Iterator[None]:
        """Fuse each ECB once and reuse the kernel for every eval forward
        inside this block (the weights must not change inside it). Same
        contract as DIS2.cache_rep_params."""
        ecbs = [m for m in self.modules() if isinstance(m, ECB) and not m.deploy]
        previous = [m._cache_rep for m in ecbs]  # noqa: SLF001
        for m in ecbs:
            m._cache_rep = True  # noqa: SLF001
        try:
            yield
        finally:
            for m, was_on in zip(ecbs, previous, strict=True):
                m._cache_rep = was_on  # noqa: SLF001
                if not was_on:
                    m._rep_cache = None  # noqa: SLF001

    @torch.no_grad()
    def map_state_dict(self, state_dict: dict[str, torch.Tensor]) -> dict[str, Any]:
        """Bring a checkpoint into this model's form before its keys are compared.

        - Fused model, training checkpoint: each ECB is fused on load (the
          1x1->3x3 width is read from the checkpoint), and with the unshuffle
          stem the head and learned base are folded into stride-2 convs.
        - Training model, fused checkpoint: raises, as there are no branch
          weights to load.
        """
        out = dict(state_dict)
        for name, m in self.named_modules():
            prefix = f"{name}."
            if isinstance(m, LinearBase):
                key = f"{prefix}conv.weight"
                if key not in state_dict or m.stem == 1:
                    continue
                w = state_dict[key]
                train_shape = w.shape[-1] == 3
                if m.deploy and train_shape:
                    out[key] = fold_unshuffle_kernel(w, m.stem)
                elif not m.deploy and not train_shape:
                    out[key] = unfold_unshuffle_kernel(w, m.stem)
                continue
            if not isinstance(m, ECB):
                continue
            if not m.deploy:
                if f"{prefix}rep_conv.weight" in state_dict:
                    raise RuntimeError(
                        "This DIS3 checkpoint is already fused (deploy form) and "
                        "can't be loaded into the training form, which has no "
                        "place for the fused weights. Set `deploy: true` in "
                        "network_g to run it, or load the unfused training "
                        "checkpoint to keep training."
                    )
                continue
            k0_key = f"{prefix}conv1x1_3x3.k0"
            if f"{prefix}conv3x3.weight" not in state_dict or k0_key not in state_dict:
                continue
            sub = {
                k[len(prefix) :]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            mid = state_dict[k0_key].shape[0]
            # +0.5 so int(out * multiplier) inside SeqConv3x3 lands on `mid`
            tmp = ECB(
                m.in_channels,
                m.out_channels,
                (mid + 0.5) / m.out_channels,
                with_idt=m.with_idt,
                unshuffle=m.unshuffle,
            )
            try:
                tmp.load_state_dict(sub, strict=True)
            except RuntimeError:
                # shapes don't fit this model: leave the keys for the caller's
                # strict/non-strict key handling to report or skip
                continue
            k, b = tmp.deploy_params()
            for key in sub:
                del out[prefix + key]
            out[f"{prefix}rep_conv.weight"] = k
            out[f"{prefix}rep_conv.bias"] = b
        return out

    def load_state_dict(  # type: ignore[override]
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> nn.modules.module._IncompatibleKeys:
        return super().load_state_dict(
            self.map_state_dict(state_dict), strict=strict, assign=assign
        )

    def switch_to_deploy(self) -> DIS3:
        """Collapse all rep branches into plain convs and fold the stem (in place)."""
        for m in self.modules():
            if isinstance(m, ECB | LinearBase):
                m.switch_to_deploy()
        return self


def _dis3(**kwargs: Any) -> DIS3:
    return DIS3(**kwargs)


@ARCH_REGISTRY.register()
def dis3_u24(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 24,
    num_convs: int = 5,
    scale: int = 1,
    unshuffle: bool = True,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """1x real-time tier for small iGPUs (unshuffle stem, 24f, 5 body convs)."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_u32(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 32,
    num_convs: int = 10,
    scale: int = 1,
    unshuffle: bool = True,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """Unshuffle stem, 32f, 10 body convs: about a quarter of DIS2 Fast's cost."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_u48(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 48,
    num_convs: int = 10,
    scale: int = 1,
    unshuffle: bool = True,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """Main 1x candidate: unshuffle stem, 48f, 10 body convs (0.58x DIS2 Fast's MACs)."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_u64(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 64,
    num_convs: int = 8,
    scale: int = 1,
    unshuffle: bool = True,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """1x quality tier: unshuffle stem, 64f, 8 body convs."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_f32(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 32,
    num_convs: int = 10,
    scale: int = 1,
    unshuffle: bool = False,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """Full-resolution 32f, 10 body convs: DIS2 Fast's shape, the control for the U tiers."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_s(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 16,
    num_convs: int = 3,
    scale: int = 2,
    unshuffle: bool = False,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """Small tier, 16f, 3 body convs at full resolution: the 2x iGPU tier and
    the 1x control for dis3_u24 (same MACs per pixel)."""
    return _dis3(**locals())


@ARCH_REGISTRY.register()
def dis3_m(
    in_channels: int = 3,
    out_channels: int = 3,
    num_features: int = 24,
    num_convs: int = 12,
    scale: int = 2,
    unshuffle: bool = False,
    long_skip: bool = True,
    learned_base: bool = False,
    depth_multiplier: float = 4.0,
    fused_train: bool = True,
    residual_init_std: float | None = 0.2,
    deploy: bool = False,
) -> DIS3:
    """Medium tier, 24f, 12 body convs (0.68x DIS2 Fast's MACs, wider reach)."""
    return _dis3(**locals())

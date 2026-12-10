"""
ONNX to GLSL Shader Converter for DIS (Direct Image Supersampling)

Converts trained ONNX models to mpv-compatible GLSL shaders. The converter
walks the actual ONNX graph instead of assuming a fixed layer layout, so it
supports:
- All DIS scales (1x, 2x, 3x, 4x) including PixelShuffle (DepthToSpace) upsampling
- Regular and depthwise-separable (LightBlock) variants
- PReLU / ReLU activations, including the PReLU that follows PixelShuffle
- The bilinear global residual (Resize) via GPU bilinear sampling of HOOKED
- FP16 and FP32 ONNX weights
- LUMA (1-channel) and RGB/MAIN (3-channel) models, auto-detected

Two emitters:

- Fragment (default): one pass per 4 output channels. Works everywhere mpv
  user shaders work and is the fastest option on mpv's d3d11 backend (the
  Windows default). Measured on a DIS2 Fast 32f/10 at 960x540 (RTX 5080
  Laptop, shader cost above no-shader baseline): 9.9 ms/frame on d3d11,
  6.0 ms on Vulkan.

- Compute (--compute): one compute pass per conv layer, feature maps packed
  spatially into a single texture (ArtCNN-style,
  https://github.com/Artoriuz/ArtCNN, MIT), weights in an fp16 //!TEXTURE
  data block staged through workgroup shared memory (RAVU-style). ~3.5x
  smaller files (weights are 4 hex chars each instead of a decimal
  literal), but slower under mpv: 24.1 ms on d3d11, 11.9 ms on Vulkan
  (fp32 math), 5.6 ms on Vulkan with --fp16-math. Use only for
  size-constrained distribution to gpu-next+Vulkan users. --fp16-math
  produces WRONG results on d3d11 (SPIR-V -> HLSL maps float16_t to SM5
  min16float, which FXC miscompiles). --inline-weights embeds fp32
  constants instead of the texture; d3d11's shader compiler takes ~1
  minute on the result, so it is mostly useful for debugging. Falls back
  to the fragment emitter for graphs the packed layout cannot hold
  (2x/3x/4x DIS models).

DIS3 graphs with the pixel-unshuffle stem (exported as one 6x6 stride-2 conv
on the input) run their body at half resolution: those passes declare
//!WIDTH HOOKED.w HOOKED.w 2 % + 2 / (ceil(W/2), exact for odd sizes), the
stem and the final DepthToSpace address texels by integer coordinate, and the
final pass shuffles back to the output resolution and adds the residual. Both
emitters support it. Export such models with tools/fuse_dis3.py (without
--odd-sizes: the shader handles odd sizes itself).

Supported ONNX ops: Conv (stride 1, 'same' padding, groups=1 or depthwise; or the
DIS3 stride-2 stem on the input),
PRelu, Relu, Add, DepthToSpace (CRD/DCR), Resize (half-pixel bilinear global
residual on the input; bicubic converts with a warning), Constant, Identity,
Cast. Activations fuse after a Conv, a Conv + Add (either order) or a
DepthToSpace. Export models with tools/fuse_dis2.py, tools/fuse_dis3.py or
tools/export_onnx.py; any opset >= 11 works as long as PixelShuffle is
exported as DepthToSpace (Reshape/Transpose chains from older exporters are
not supported).

Border handling: fragment passes sample with clamp-to-edge, ONNX pads with
zeros, so the outermost pixels (up to the receptive radius) differ. Compute
passes read outside the image with texelFetch, which is zero on d3d11 and in
practice on NVIDIA and AMD, but undefined by the GL/Vulkan specs.

Validate a generated shader against ONNX Runtime with tools/validate_glsl.py.

NOTE: intermediate feature maps contain negative values, so the shader needs
float FBOs. Use vo=gpu-next (default float16 FBOs), or vo=gpu with
--fbo-format=rgba16f. With mpv's default unorm FBOs on vo=gpu the features
get clamped and the output degrades subtly.

Usage:
    python tools/export_glsl.py --onnx model.onnx --output shader.glsl --name MyModel
"""

import argparse
import math
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import onnx
    from onnx import numpy_helper
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: onnx not installed. Install with: pip install onnx")


# =============================================================================
# Formatting helpers
# =============================================================================

def format_float(value: float, precision: Optional[int] = None) -> str:
    """Format a float for GLSL.

    precision=None emits the shortest string that round-trips in float32
    (what ArtCNN's shaders use); an integer emits that many significant
    digits instead, for smaller files at slightly reduced accuracy.
    """
    if not math.isfinite(value):
        raise ConversionError(f"non-finite weight value {value} cannot be written to GLSL")
    if precision is None:
        s = str(np.float32(value))
    else:
        s = f"{float(np.float32(value)):.{precision}g}"
    if s in ("0", "-0", "0e+00", "-0e+00"):
        return "0.0"
    if '.' not in s and 'e' not in s and 'E' not in s:
        s += ".0"
    return s


def format_vec4(values: np.ndarray, precision: Optional[int] = None,
                ctor: str = "vec4") -> str:
    """Format up to 4 values as a GLSL vec4, zero-padded."""
    vals = [format_float(float(v), precision) for v in np.asarray(values, dtype=np.float64).flatten()[:4]]
    while len(vals) < 4:
        vals.append("0.0")
    return f"{ctor}({', '.join(vals)})"


def format_mat4(values: np.ndarray, precision: Optional[int] = None,
                ctor: str = "mat4") -> str:
    """Format 16 values as a GLSL mat4 (column-major order expected)."""
    flat = np.asarray(values, dtype=np.float64).flatten()
    vals = [format_float(float(v), precision) for v in flat[:16]]
    while len(vals) < 16:
        vals.append("0.0")
    return f"{ctor}({', '.join(vals)})"


def sanitize(name: str) -> str:
    """Turn an ONNX node/tensor name into a valid GLSL identifier."""
    out = []
    for ch in name:
        out.append(ch if ch.isalnum() else '_')
    s = ''.join(out).strip('_')
    while '__' in s:
        s = s.replace('__', '_')
    if not s or s[0].isdigit():
        s = 'x' + s
    return s


# =============================================================================
# Intermediate representation
# =============================================================================

@dataclass
class Tensor:
    """A value flowing through the graph, materialized as mpv textures.

    kind:
      'hooked'   - the graph input (HOOKED texture)
      'base'     - bilinear-upscaled graph input (virtual; sampled from HOOKED)
      'textures' - feature maps stored in ceil(channels/4) saved textures
    """
    kind: str
    channels: int
    scale: int  # spatial size relative to HOOKED (Fraction(1, 2) after a stride-2 stem)
    textures: List[str] = field(default_factory=list)


@dataclass
class ConvInfo:
    weight: np.ndarray            # [out_ch, in_ch/groups, kh, kw], float32
    bias: Optional[np.ndarray]    # [out_ch] or None
    groups: int
    name: str
    stride: int = 1               # 2 only for the DIS3 stem (input -> half resolution)
    pad: int = 0                  # leading padding of a strided conv


class ConversionError(Exception):
    pass


class ComputeUnsupported(Exception):
    """The graph cannot use the packed compute-shader emitter; the caller
    falls back to the per-4-channel fragment emitter."""
    pass


SUPPORTED_OPS = ("Conv (stride 1, 'same' padding, groups=1 or depthwise; or stride 2 on "
                 "the input, the DIS3 unshuffle stem), PRelu, Relu, "
                 "Add, DepthToSpace, Resize (bilinear global residual on the input), "
                 "Constant, Identity, Cast")


def pack_grid(groups: int) -> Tuple[int, int]:
    """Arrange `groups` vec4 slots into a (gw, gh) grid, gw >= gh, gw*gh ==
    groups exactly (8 -> 4x2, 4 -> 2x2, 3 -> 3x1), following ArtCNN's
    spatial packing of feature maps into a single texture."""
    gh = int(math.isqrt(groups))
    while groups % gh:
        gh -= 1
    return groups // gh, gh


def half_size_expr(tex: str, axis: str) -> str:
    """mpv RPN for ceil(size / 2): exact, so the result never depends on how
    mpv/libplacebo rounds a fractional size (2k -> k, 2k+1 -> k+1)."""
    return f"{tex}.{axis} {tex}.{axis} 2 % + 2 /"


def is_half(scale) -> bool:
    return Fraction(scale) == Fraction(1, 2)


@dataclass
class PackedTensor:
    """A value in the compute-emitter graph.

    kind:
      'hooked' - the graph input (HOOKED texture, 1x scale)
      'base'   - bilinear-upscaled graph input (virtual; sampled from HOOKED)
      'packed' - feature maps at 1x, ceil(channels/4) vec4 groups packed
                 spatially into one texture of size (W*gw, H*gh)
    """
    kind: str
    channels: int
    scale: int = 1
    name: str = ""
    grid: Tuple[int, int] = (1, 1)


# =============================================================================
# Shader emission
# =============================================================================

class ShaderBuilder:
    def __init__(self, model_name: str, hook: str, scale: int, precision: int, source: str):
        self.model_name = model_name
        self.hook = hook            # 'LUMA' or 'MAIN'
        self.scale = scale
        self.precision = precision
        self.source = source
        self.passes: List[str] = []

        if scale > 1:
            # Only run when actually upscaling.
            self.when = f"OUTPUT.w {hook}.w / 1.2 > OUTPUT.h {hook}.h / 1.2 > *"
        else:
            self.when = ""

    # -- header ---------------------------------------------------------------

    def file_header(self) -> str:
        return (
            f"// {self.model_name} - DIS (Direct Image Supersampling)\n"
            f"// Auto-generated mpv GLSL shader ({self.scale}x, {self.hook} hook)\n"
            f"// Source model: {self.source}\n"
            f"// Generated by tools/export_glsl.py\n"
            f"//\n"
            f"// Requires float FBOs for intermediate feature maps:\n"
            f"//   vo=gpu-next (recommended), or vo=gpu with --fbo-format=rgba16f\n"
            f"\n"
        )

    def pass_header(self, desc: str, binds: List[str], save: Optional[str], out_scale: int) -> str:
        lines = [f"//!DESC {self.model_name} {desc}", f"//!HOOK {self.hook}"]
        seen = set()
        bind_list = []
        for tex in ["HOOKED"] + binds:
            if tex not in seen:
                seen.add(tex)
                bind_list.append(tex)
        for tex in bind_list:
            lines.append(f"//!BIND {tex}")
        if save:
            lines.append(f"//!SAVE {save}")
        if is_half(out_scale):
            lines.append(f"//!WIDTH {half_size_expr('HOOKED', 'w')}")
            lines.append(f"//!HEIGHT {half_size_expr('HOOKED', 'h')}")
        elif out_scale != 1:
            if Fraction(out_scale).denominator != 1:
                raise ConversionError(f"unsupported pass scale {out_scale}")
            out_scale = int(out_scale)
            lines.append(f"//!WIDTH HOOKED.w {out_scale} *")
            lines.append(f"//!HEIGHT HOOKED.h {out_scale} *")
        lines.append("//!COMPONENTS 4")
        if self.when:
            lines.append(f"//!WHEN {self.when}")
        lines.append("")
        return "\n".join(lines)

    # -- activation -----------------------------------------------------------

    def _activation_code(self, act: Optional[Tuple[str, Optional[np.ndarray]]],
                         ch_start: int, ch_count: int) -> str:
        if act is None:
            return ""
        kind, slopes = act
        if kind == "relu":
            return "    result = max(result, vec4(0.0));\n"
        if kind == "prelu":
            s = np.asarray(slopes, dtype=np.float64).flatten()
            if s.size == 1:
                s = np.repeat(s, ch_start + ch_count)
            vals = s[ch_start:ch_start + ch_count]
            slope_str = format_vec4(vals, self.precision)
            return f"    result = mix(result * {slope_str}, result, step(vec4(0.0), result));\n"
        raise ConversionError(f"Unknown activation: {kind}")

    # -- conv pass ------------------------------------------------------------

    def emit_conv(self,
                  conv: ConvInfo,
                  inp: Tensor,
                  out_textures: List[str],
                  act: Optional[Tuple[str, Optional[np.ndarray]]],
                  residual: Optional[Tensor],
                  is_output: bool,
                  post_act: Optional[Tuple[str, Optional[np.ndarray]]] = None) -> None:
        """Emit ceil(out_ch/4) passes computing a convolution (+ fused
        activation and residual add; post_act is an activation applied
        after the residual add, for conv -> add -> activation graphs)."""
        out_ch, w_in_ch, kh, kw = conv.weight.shape
        pad_h, pad_w = kh // 2, kw // 2
        depthwise = conv.groups > 1

        if depthwise:
            if conv.groups != out_ch or w_in_ch != 1 or inp.channels != out_ch:
                raise ConversionError(
                    f"Conv '{conv.name}': only groups=1 or full depthwise convs are supported "
                    f"(groups={conv.groups}, weight shape {conv.weight.shape})")

        num_out_groups = (out_ch + 3) // 4
        num_in_groups = (inp.channels + 3) // 4
        assert len(out_textures) == num_out_groups

        for g in range(num_out_groups):
            oc0 = g * 4
            oc1 = min(oc0 + 4, out_ch)
            oc_count = oc1 - oc0

            binds = list(inp.textures)
            if depthwise:
                binds = [inp.textures[g]]
            if residual is not None and residual.kind == "textures":
                binds.append(residual.textures[g])

            desc = f"{conv.name} ({oc_count}ch) {g + 1}/{num_out_groups}"
            save = None if (is_output and num_out_groups == 1) else out_textures[g]
            code = self.pass_header(desc, binds, save, inp.scale)
            code += "vec4 hook() {\n"

            if conv.bias is not None:
                code += f"    vec4 result = {format_vec4(conv.bias[oc0:oc1], self.precision)};\n"
            else:
                code += "    vec4 result = vec4(0.0);\n"

            if depthwise:
                tex = inp.textures[g]
                for ky in range(-pad_h, pad_h + 1):
                    for kx in range(-pad_w, pad_w + 1):
                        w = conv.weight[oc0:oc1, 0, ky + pad_h, kx + pad_w]
                        if np.allclose(w, 0, atol=1e-8):
                            continue
                        code += (f"    result += {format_vec4(w, self.precision)}"
                                 f" * {tex}_texOff(vec2({kx}, {ky}));\n")
            else:
                for ig in range(num_in_groups):
                    ic0 = ig * 4
                    ic1 = min(ic0 + 4, inp.channels)
                    ic_count = ic1 - ic0
                    tex = "HOOKED" if inp.kind == "hooked" else inp.textures[ig]

                    for ky in range(-pad_h, pad_h + 1):
                        for kx in range(-pad_w, pad_w + 1):
                            w = conv.weight[oc0:oc1, ic0:ic1, ky + pad_h, kx + pad_w]
                            if np.allclose(w, 0, atol=1e-8):
                                continue
                            if inp.channels == 1 and inp.kind == "hooked":
                                # LUMA input: single channel in .x
                                code += (f"    result += {format_vec4(w.flatten(), self.precision)}"
                                         f" * {tex}_texOff(vec2({kx}, {ky})).x;\n")
                            else:
                                # mat4 * vec4; GLSL mat4 is column-major so
                                # column i must hold weights for input channel i.
                                w_pad = np.zeros((4, 4), dtype=np.float64)
                                w_pad[:oc_count, :ic_count] = w
                                code += (f"    result += {format_mat4(w_pad.T, self.precision)}"
                                         f" * {tex}_texOff(vec2({kx}, {ky}));\n")

            code += self._activation_code(act, oc0, oc_count)

            if residual is not None:
                if residual.kind == "textures":
                    code += f"    result += {residual.textures[g]}_texOff(vec2(0, 0));\n"
                else:
                    # 'hooked'/'base': GPU bilinear sampling of HOOKED at the
                    # current position matches F.interpolate(align_corners=False)
                    # (and is an exact copy when this pass runs at 1x).
                    code += "    result += HOOKED_tex(HOOKED_pos);\n"

            code += self._activation_code(post_act, oc0, oc_count)

            if is_output:
                code += "    result = clamp(result, vec4(0.0), vec4(1.0));\n"
                if self.hook == "LUMA":
                    code += "    return vec4(result.x, 0.0, 0.0, 1.0);\n}\n\n"
                else:
                    code += "    return vec4(result.rgb, 1.0);\n}\n\n"
            else:
                code += "    return result;\n}\n\n"

            self.passes.append(code)

    # -- strided stem conv (DIS3) -----------------------------------------------

    def emit_conv_strided(self,
                          conv: ConvInfo,
                          inp: Tensor,
                          out_textures: List[str],
                          act: Optional[Tuple[str, Optional[np.ndarray]]]) -> None:
        """Stride-2 conv on HOOKED (the DIS3 pixel-unshuffle stem folded into
        one 6x6 conv), writing ceil(W/2) x ceil(H/2) textures.

        Taps are addressed by integer texel (2*q + offset, from gl_FragCoord):
        normalized positions don't land on texels when W is odd. Sampling at
        texel centres with clamp-to-edge replicates the last row/column, which
        is what the model's pad-to-even does for odd sizes.
        """
        out_ch, w_in_ch, kh, kw = conv.weight.shape
        s, p = conv.stride, conv.pad
        if inp.kind != "hooked" or conv.groups != 1 or s != 2:
            raise ConversionError(
                f"Conv '{conv.name}': strided convs are only supported as a stride-2 "
                f"conv on the input (the DIS3 stem)")
        num_out_groups = (out_ch + 3) // 4
        assert len(out_textures) == num_out_groups
        luma = inp.channels == 1
        out_scale = Fraction(inp.scale) / s
        for g in range(num_out_groups):
            oc0 = g * 4
            oc1 = min(oc0 + 4, out_ch)
            oc_count = oc1 - oc0
            desc = f"{conv.name} ({oc_count}ch, stride {s}) {g + 1}/{num_out_groups}"
            code = self.pass_header(desc, [], out_textures[g], out_scale)
            code += "vec4 hook() {\n"
            code += f"    vec2 base = vec2(ivec2(gl_FragCoord.xy) * {s}) + vec2(0.5);\n"
            if conv.bias is not None:
                code += f"    vec4 result = {format_vec4(conv.bias[oc0:oc1], self.precision)};\n"
            else:
                code += "    vec4 result = vec4(0.0);\n"
            for ky in range(kh):
                for kx in range(kw):
                    w = conv.weight[oc0:oc1, :, ky, kx]
                    if np.allclose(w, 0, atol=1e-8):
                        continue
                    tap = f"HOOKED_tex((base + vec2({kx - p}, {ky - p})) * HOOKED_pt)"
                    if luma:
                        code += (f"    result += {format_vec4(w.flatten(), self.precision)}"
                                 f" * {tap}.x;\n")
                    else:
                        w_pad = np.zeros((4, 4), dtype=np.float64)
                        w_pad[:oc_count, :w_in_ch] = w
                        code += f"    result += {format_mat4(w_pad.T, self.precision)} * {tap};\n"
            code += self._activation_code(act, oc0, oc_count)
            code += "    return result;\n}\n\n"
            self.passes.append(code)

    # -- pixelshuffle pass ----------------------------------------------------

    def emit_pixelshuffle(self,
                          inp: Tensor,
                          out_textures: List[str],
                          r: int,
                          mode: str,
                          act: Optional[Tuple[str, Optional[np.ndarray]]],
                          residual_base: bool = False,
                          is_output: bool = False) -> None:
        """Emit passes performing DepthToSpace [C*r^2, H, W] -> [C, H*r, W*r].

        For each output pixel, idx = (y % r) * r + (x % r) selects which input
        channel supplies the value:
          CRD (PyTorch PixelShuffle): in_ch = out_ch * r^2 + idx
          DCR:                        in_ch = idx * C_out + out_ch
        """
        c_out = inp.channels // (r * r)
        num_out_groups = (c_out + 3) // 4
        out_scale = inp.scale * r
        # from a half-resolution input (DIS3 stem): address texels by integer
        # coordinate, since normalized positions don't map 2:1 at odd sizes
        by_texel = Fraction(inp.scale).denominator != 1
        if by_texel:
            out_scale = Fraction(out_scale)
            if out_scale.denominator != 1:
                raise ConversionError(f"DepthToSpace to a fractional scale {out_scale}")
            out_scale = int(out_scale)
        assert len(out_textures) == num_out_groups
        if is_output and num_out_groups > 1:
            raise ConversionError("PixelShuffle output with more than 4 channels")

        def in_channel(oc: int, idx: int) -> int:
            if mode == "CRD":
                return oc * r * r + idx
            return idx * c_out + oc  # DCR

        for g in range(num_out_groups):
            oc0 = g * 4
            oc1 = min(oc0 + 4, c_out)
            oc_count = oc1 - oc0

            # All (texture, component) pairs this group needs.
            needed_texs: List[int] = []
            for idx in range(r * r):
                for oc in range(oc0, oc1):
                    t = in_channel(oc, idx) // 4
                    if t not in needed_texs:
                        needed_texs.append(t)
            needed_texs.sort()
            binds = [inp.textures[t] for t in needed_texs]
            svar = {t: f"s{si}" for si, t in enumerate(needed_texs)}

            desc = f"PixelShuffle {r}x ({oc_count}ch) {g + 1}/{num_out_groups}"
            save = None if is_output else out_textures[g]
            code = self.pass_header(desc, binds, save, out_scale)
            code += "vec4 hook() {\n"

            if by_texel:
                code += "    ivec2 o = ivec2(gl_FragCoord.xy);\n"
                code += f"    ivec2 lr = o / {r};\n"
                code += f"    ivec2 sp = o - lr * {r};\n"
                code += f"    int idx = sp.y * {r} + sp.x;\n"
                for t in needed_texs:
                    tex = inp.textures[t]
                    code += f"    vec4 {svar[t]} = {tex}_mul * texelFetch({tex}_raw, lr, 0);\n"
            else:
                ref = inp.textures[needed_texs[0]]
                code += f"    vec2 f = fract({ref}_pos * {ref}_size);\n"
                code += f"    ivec2 sp = ivec2(f * vec2({r}.0));\n"
                code += f"    int idx = sp.y * {r} + sp.x;\n"
                for t in needed_texs:
                    tex = inp.textures[t]
                    code += (f"    vec4 {svar[t]} = {tex}_tex((vec2(0.5) - f)"
                             f" * {tex}_pt + {tex}_pos);\n")

            comps = "xyzw"

            def selector(oc: int, idx: int) -> str:
                ch = in_channel(oc, idx)
                return f"{svar[ch // 4]}.{comps[ch % 4]}"

            # If every output component reads component `idx` of a fixed
            # texture (true for CRD when C_out is a multiple of 4 and r == 2),
            # use dynamic component indexing instead of an if-chain.
            dynamic_ok = (r * r == 4)
            if dynamic_ok:
                for oc in range(oc0, oc1):
                    for idx in range(4):
                        ch = in_channel(oc, idx)
                        if ch // 4 != in_channel(oc, 0) // 4 or ch % 4 != idx:
                            dynamic_ok = False

            code += "    vec4 result;\n"
            if dynamic_ok:
                parts = []
                for oc in range(oc0, oc1):
                    parts.append(f"{svar[in_channel(oc, 0) // 4]}[idx]")
                while len(parts) < 4:
                    parts.append("0.0")
                code += f"    result = vec4({', '.join(parts)});\n"
            else:
                for idx in range(r * r):
                    parts = [selector(oc, idx) for oc in range(oc0, oc1)]
                    while len(parts) < 4:
                        parts.append("0.0")
                    kw = "if" if idx == 0 else "else if"
                    if idx == r * r - 1:
                        code += f"    else result = vec4({', '.join(parts)});\n"
                    else:
                        code += f"    {kw} (idx == {idx}) result = vec4({', '.join(parts)});\n"

            code += self._activation_code(act, oc0, oc_count)
            if residual_base:
                # GPU bilinear sample of HOOKED at the output pixel center
                # (matches F.interpolate(align_corners=False)).
                code += "    result += HOOKED_tex(HOOKED_pos);\n"
            if is_output:
                code += "    result = clamp(result, vec4(0.0), vec4(1.0));\n"
                if self.hook == "LUMA":
                    code += "    return vec4(result.x, 0.0, 0.0, 1.0);\n}\n\n"
                else:
                    code += "    return vec4(result.rgb, 1.0);\n}\n\n"
            else:
                code += "    return result;\n}\n\n"
            self.passes.append(code)

    # -- generic add pass (fallback) -------------------------------------------

    def emit_add(self, a: Tensor, b: Tensor, out_textures: List[str]) -> None:
        num_groups = (a.channels + 3) // 4
        for g in range(num_groups):
            binds = [a.textures[g], b.textures[g]]
            code = self.pass_header(f"Add {g + 1}/{num_groups}", binds, out_textures[g], a.scale)
            code += "vec4 hook() {\n"
            code += f"    vec4 result = {a.textures[g]}_texOff(vec2(0, 0));\n"
            code += f"    result += {b.textures[g]}_texOff(vec2(0, 0));\n"
            code += "    return result;\n}\n\n"
            self.passes.append(code)

    def build(self) -> str:
        return self.file_header() + "".join(self.passes)


# =============================================================================
# Compute-shader emission (ArtCNN-style)
#
# One pass per conv layer. A C-channel feature map is stored as a single
# texture of size (W*gw, H*gh): ceil(C/4) vec4 groups arranged in a gw x gh
# grid per logical pixel. Each workgroup cooperatively loads its input tile
# (all groups, plus the conv apron) into shared memory, then every thread
# computes all output channels of one logical pixel with mat4 madds and
# writes them with imageStore. Arithmetic runs in fp16 where
# GL_EXT_shader_explicit_arithmetic_types_float16 is available.
#
# This layout follows ArtCNN (MIT, (c) Joao Chrisostomo, Kacper Michajlow):
# https://github.com/Artoriuz/ArtCNN
# =============================================================================

# fp16 arithmetic types (ArtCNN-style). Verified correct on gpu-next/Vulkan,
# but MISCOMPILES on gpu-next/d3d11 (mpv's Windows default): the
# SPIR-V -> HLSL -> FXC path maps float16_t to SM5 min16float, which produces
# wrong results for this code. Only emitted with --fp16-math.
F16_PRELUDE = """#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#ifdef GL_EXT_shader_explicit_arithmetic_types_float16
#\tdefine V4 f16vec4
#\tdefine M4 f16mat4
#\tdefine F float16_t
#else
#\tdefine V4 vec4
#\tdefine M4 mat4
#\tdefine F float
#endif
"""

# Default: plain fp32 arithmetic, correct on every backend. Intermediate
# textures are still fp16 (mpv's FBO format), as is the weights texture, so
# the bandwidth/size wins are unaffected.
FP32_PRELUDE = """#define V4 vec4
#define M4 mat4
#define F float
"""


class WeightStore:
    """fp16 weights packed into an mpv //!TEXTURE data block (RAVU-style).

    Texels are rgba16hf (4 fp16 values each); shaders fetch them with
    texelFetch through the wat() index macro. Cuts the file to ~4 hex chars
    per weight, and on gpu-next arithmetic runs at fp16 anyway, so storing
    fp16 weights loses nothing.
    """

    NAME = "WEIGHTS"
    WIDTH = 256  # texels per row; any value well under GPU texture limits

    def __init__(self):
        self.texels: List[np.ndarray] = []

    def add_vec4(self, values: np.ndarray) -> int:
        """Store up to 4 values as one texel, zero-padded; returns its index."""
        v = np.zeros(4, dtype=np.float32)
        flat = np.asarray(values, dtype=np.float32).flatten()
        v[:flat.size] = flat
        f16 = v.astype(np.float16)
        if not np.all(np.isfinite(f16)):
            f16 = np.clip(v, -65504, 65504).astype(np.float16)
        self.texels.append(f16)
        return len(self.texels) - 1

    def add_mat4(self, mat: np.ndarray) -> int:
        """Store a 4x4 matrix as 4 column texels; returns the first index."""
        base = len(self.texels)
        for col in np.asarray(mat, dtype=np.float32).T:
            self.add_vec4(col)
        return base

    def index_macro(self) -> str:
        # //!TEXTURE binds expose the bare sampler name (no _raw/_tex macros).
        return (f"#define wat(i) ivec2((i) % {self.WIDTH}, (i) / {self.WIDTH})\n"
                f"#define wtex(i) V4(texelFetch({self.NAME}, wat(i), 0))\n")

    def texture_block(self) -> str:
        n = len(self.texels)
        height = (n + self.WIDTH - 1) // self.WIDTH
        data = np.zeros((height * self.WIDTH, 4), dtype=np.float16)
        data[:n] = np.stack(self.texels)
        return (f"//!TEXTURE {self.NAME}\n"
                f"//!SIZE {self.WIDTH} {height}\n"
                f"//!FORMAT rgba16hf\n"
                f"//!FILTER NEAREST\n"
                f"{data.tobytes().hex()}\n\n")


class ComputePassBuilder:
    def __init__(self, model_name: str, hook: str, scale: int, precision: Optional[int],
                 source: str, weights: Optional[WeightStore] = None,
                 fp16_math: bool = False):
        self.model_name = model_name
        self.hook = hook            # 'LUMA' or 'MAIN'
        self.scale = scale          # network scale (for WHEN / final pass size)
        self.precision = precision
        self.source = source
        self.weights = weights      # None -> ArtCNN-style inline constants
        self.prelude = F16_PRELUDE if fp16_math else FP32_PRELUDE
        self.passes: List[str] = []

        if scale > 1:
            self.when = f"OUTPUT.w {hook}.w / 1.2 > OUTPUT.h {hook}.h / 1.2 > *"
        else:
            self.when = ""

    def file_header(self) -> str:
        return (
            f"// {self.model_name} - DIS (Direct Image Supersampling)\n"
            f"// Auto-generated mpv GLSL shader ({self.scale}x, {self.hook} hook, compute)\n"
            f"// Source model: {self.source}\n"
            f"// Generated by tools/export_glsl.py\n"
            f"//\n"
            f"// Requires compute shader support: vo=gpu-next (recommended),\n"
            f"// or vo=gpu with OpenGL 4.3+ / Vulkan. Intermediate feature maps\n"
            f"// need float FBOs (default on gpu-next; fbo-format=rgba16f on gpu).\n"
            f"\n"
        )

    def pass_header(self, desc: str, binds: List[str], save: Optional[str],
                    compute: Tuple[int, int, int, int],
                    size_mult: Tuple[int, int], half: bool = False) -> str:
        bw, bh, tw, th = compute
        lines = [f"//!DESC {self.model_name} {desc}",
                 f"//!COMPUTE {bw} {bh} {tw} {th}",
                 f"//!HOOK {self.hook}"]
        seen = set()
        for tex in binds:
            if tex not in seen:
                seen.add(tex)
                lines.append(f"//!BIND {tex}")
        if save:
            lines.append(f"//!SAVE {save}")
        sw, sh = size_mult
        if half:
            # packed texture of a half-resolution tensor: ceil(size/2) * grid
            for axis, m in (("WIDTH", sw), ("HEIGHT", sh)):
                expr = half_size_expr(self.hook, axis[0].lower())
                lines.append(f"//!{axis} {expr}" + (f" {m}.0 *" if m != 1 else ""))
        else:
            if sw != 1:
                lines.append(f"//!WIDTH {self.hook}.w {sw}.0 *")
            if sh != 1:
                lines.append(f"//!HEIGHT {self.hook}.h {sh}.0 *")
        if save:
            lines.append("//!COMPONENTS 4")
        if self.when:
            lines.append(f"//!WHEN {self.when}")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _threads(num_in_groups: int, kh: int, kw: int,
                 extra_shared_bytes: int = 0) -> Tuple[int, int]:
        """Largest workgroup whose shared memory (input tile at fp32 vec4 +
        any weight-staging buffer) fits the 32 KB d3d11 hard limit. 12x16
        matches ArtCNN."""
        for tw, th in ((12, 16), (12, 12), (8, 8), (4, 4)):
            tile = num_in_groups * (th + kh - 1) * (tw + kw - 1) * 16
            if tile + extra_shared_bytes <= 32768:
                return tw, th
        raise ConversionError("Conv too wide for compute shared memory")

    def _vec4(self, values: np.ndarray) -> str:
        return format_vec4(values, self.precision, ctor="V4")

    def _mat4(self, values: np.ndarray) -> str:
        return format_mat4(values, self.precision, ctor="M4")

    def _act(self, act: Optional[Tuple[str, Optional[np.ndarray]]],
             var: str, ch_start: int, ch_count: int) -> str:
        """PReLU as max(x,0) + a*min(x,0): exact, and avoids relying on
        mix/step overloads for f16 types."""
        if act is None:
            return ""
        kind, slopes = act
        if kind == "relu":
            return f"    {var} = max({var}, V4(0.0));\n"
        if kind == "prelu":
            s = np.asarray(slopes, dtype=np.float64).flatten()
            if s.size == 1:
                s = np.repeat(s, ch_start + ch_count)
            vals = s[ch_start:ch_start + ch_count]
            return (f"    {var} = max({var}, V4(0.0))"
                    f" + {self._vec4(vals)} * min({var}, V4(0.0));\n")
        raise ConversionError(f"Unknown activation: {kind}")

    def _final_store(self, expr: str, coord: str) -> str:
        code = f"    vec4 res = clamp(vec4({expr}), 0.0, 1.0);\n"
        if self.hook == "LUMA":
            code += f"    imageStore(out_image, {coord}, vec4(res.x, 0.0, 0.0, 1.0));\n"
        else:
            code += f"    imageStore(out_image, {coord}, vec4(res.rgb, 1.0));\n"
        return code

    # -- conv pass (one per layer) --------------------------------------------

    def emit_conv(self,
                  conv: ConvInfo,
                  inp: PackedTensor,
                  out_name: str,
                  out_grid: Tuple[int, int],
                  act: Optional[Tuple[str, Optional[np.ndarray]]],
                  residual: Optional[PackedTensor],
                  is_output: bool,
                  post_act: Optional[Tuple[str, Optional[np.ndarray]]] = None,
                  half: bool = False) -> None:
        out_ch, w_in_ch, kh, kw = conv.weight.shape
        depthwise = conv.groups > 1
        if depthwise and (conv.groups != out_ch or w_in_ch != 1 or inp.channels != out_ch):
            raise ConversionError(
                f"Conv '{conv.name}': only groups=1 or full depthwise convs are supported "
                f"(groups={conv.groups}, weight shape {conv.weight.shape})")

        hooked_in = inp.kind == "hooked"
        luma_in = hooked_in and inp.channels == 1
        num_in_groups = 1 if hooked_in else (inp.channels + 3) // 4
        num_out_groups = (out_ch + 3) // 4
        gw_in, gh_in = (1, 1) if hooked_in else inp.grid
        gw_out, gh_out = (1, 1) if is_output else out_grid
        in_tex = "HOOKED" if hooked_in else inp.name

        # Packed regular convs stage one input group's weights (taps x
        # out-groups mat4s) through shared memory per chunk.
        staged = self.weights is not None and not depthwise and not luma_in
        wchunk = kh * kw * num_out_groups * 4 if staged else 0
        tw, th = self._threads(num_in_groups, kh, kw, wchunk * 16)
        compute = (tw * gw_out, th * gh_out, tw, th)

        binds = [in_tex]
        if self.weights is not None:
            binds.append(WeightStore.NAME)
        if residual is not None:
            binds.append("HOOKED" if residual.kind == "hooked" else residual.name)

        desc = f"{conv.name} ({out_ch}ch)"
        save = None if is_output else out_name
        size_mult = (1, 1) if is_output and self.scale == 1 else (gw_out, gh_out)
        code = self.pass_header(desc, binds, save, compute, size_mult, half=half)
        code += self.prelude
        if self.weights is not None:
            code += self.weights.index_macro()
        code += "\n"

        elem = "F" if luma_in else "V4"
        code += (f"const ivec2 ksize = ivec2({kw}, {kh});\n"
                 "const ivec2 offset = ksize / 2;\n"
                 "const ivec2 wg_size = ivec2(gl_WorkGroupSize);\n"
                 "const ivec2 isize = wg_size + ksize - 1;\n"
                 f"shared {elem} inp[{num_in_groups}][isize.y][isize.x];\n")
        if staged:
            code += f"shared V4 wsh[{wchunk}];\n"
        code += ("void hook() {\n"
                 "    const uvec2 local_xy = gl_LocalInvocationID.xy;\n"
                 "    ivec2 base = ivec2(gl_WorkGroupID) * wg_size;\n"
                 "    for (uint y = local_xy.y; y < isize.y; y += wg_size.y) {\n"
                 "        for (uint x = local_xy.x; x < isize.x; x += wg_size.x) {\n"
                 f"            const ivec2 input_base = (base + ivec2(x,y) - offset) * ivec2({gw_in}, {gh_in});\n")
        for g in range(num_in_groups):
            dx, dy = g % gw_in, g // gw_in
            fetch = f"{in_tex}_mul * texelFetch({in_tex}_raw, input_base + ivec2({dx}, {dy}), 0)"
            if luma_in:
                code += f"            inp[{g}][y][x] = F(({fetch}).x);\n"
            else:
                code += f"            inp[{g}][y][x] = V4({fetch});\n"
        code += ("        }\n"
                 "    }\n"
                 "\n"
                 "    barrier();\n")

        if self.weights is None:
            rv = [f"result{g}" for g in range(num_out_groups)]
            code += self._inline_body(conv, inp, elem, depthwise, luma_in,
                                      num_in_groups, num_out_groups)
        else:
            rv = [f"acc[{g}]" for g in range(num_out_groups)]
            code += self._packed_body(conv, inp, elem, depthwise, luma_in,
                                      num_in_groups, num_out_groups, tw * th)

        for g in range(num_out_groups):
            oc0 = g * 4
            code += self._act(act, rv[g], oc0, min(4, out_ch - oc0))

        if residual is not None:
            code += "    const ivec2 opix = ivec2(gl_GlobalInvocationID);\n"
            if residual.kind == "hooked":
                code += (f"    {rv[0]} += V4(HOOKED_mul * "
                         f"texelFetch(HOOKED_raw, opix, 0));\n")
            else:
                rw, rh = residual.grid
                rt = residual.name
                for g in range(num_out_groups):
                    dx, dy = g % rw, g // rw
                    code += (f"    {rv[g]} += V4({rt}_mul * texelFetch({rt}_raw, "
                             f"opix * ivec2({rw}, {rh}) + ivec2({dx}, {dy}), 0));\n")

        for g in range(num_out_groups):
            oc0 = g * 4
            code += self._act(post_act, rv[g], oc0, min(4, out_ch - oc0))

        if is_output:
            code += self._final_store(rv[0], "ivec2(gl_GlobalInvocationID)")
            code += "}\n\n"
        else:
            code += (f"    const ivec2 output_base = ivec2(gl_GlobalInvocationID)"
                     f" * ivec2({gw_out}, {gh_out});\n")
            for g in range(num_out_groups):
                dx, dy = g % gw_out, g // gw_out
                code += (f"    imageStore(out_image, output_base + ivec2({dx}, {dy}), "
                         f"vec4({rv[g]}));\n")
            code += "}\n\n"

        self.passes.append(code)

    def _inline_body(self, conv: ConvInfo, inp: PackedTensor, elem: str,
                     depthwise: bool, luma_in: bool,
                     num_in_groups: int, num_out_groups: int) -> str:
        """Weights as inline constants (ArtCNN-style)."""
        out_ch, _, kh, kw = conv.weight.shape
        code = ""
        for g in range(num_out_groups):
            oc0, oc1 = g * 4, min(g * 4 + 4, out_ch)
            bias = conv.bias[oc0:oc1] if conv.bias is not None else np.zeros(oc1 - oc0)
            code += f"    V4 result{g} = {self._vec4(bias)};\n"

        for ig in range(num_in_groups):
            taps = []
            for ky in range(kh):
                for kx in range(kw):
                    name = f"inp_{ig}_{kx}_{ky}"
                    taps.append((kx, ky, name))
                    code += (f"    const {elem} {name} = "
                             f"inp[{ig}][local_xy.y + {ky}][local_xy.x + {kx}];\n")
            for og in range(num_out_groups):
                if depthwise and og != ig:
                    continue
                oc0, oc1 = og * 4, min(og * 4 + 4, out_ch)
                oc_count = oc1 - oc0
                for kx, ky, name in taps:
                    if depthwise or luma_in:
                        w = conv.weight[oc0:oc1, 0, ky, kx]
                        if np.allclose(w, 0, atol=1e-8):
                            continue
                        code += f"    result{og} += {self._vec4(w)} * {name};\n"
                    else:
                        ic0 = ig * 4
                        ic1 = min(ic0 + 4, inp.channels)
                        w = conv.weight[oc0:oc1, ic0:ic1, ky, kx]
                        if np.allclose(w, 0, atol=1e-8):
                            continue
                        w_pad = np.zeros((4, 4), dtype=np.float64)
                        w_pad[:oc_count, :ic1 - ic0] = w
                        code += f"    result{og} += {self._mat4(w_pad.T)} * {name};\n"
        return code

    def _packed_body(self, conv: ConvInfo, inp: PackedTensor, elem: str,
                     depthwise: bool, luma_in: bool,
                     num_in_groups: int, num_out_groups: int,
                     num_threads: int) -> str:
        """Weights fetched from the fp16 //!TEXTURE data block.

        Regular convs stage each input group's weight chunk through shared
        memory: every texel is fetched once per workgroup instead of once
        per thread, and the madd loop reads broadcast shared memory. Without
        this the per-thread texture fetches dominate and the pass runs
        several times slower than inline constants.
        """
        out_ch, _, kh, kw = conv.weight.shape
        store = self.weights
        taps = kh * kw

        bias_base = None
        for g in range(num_out_groups):
            oc0, oc1 = g * 4, min(g * 4 + 4, out_ch)
            bias = conv.bias[oc0:oc1] if conv.bias is not None else np.zeros(oc1 - oc0)
            idx = store.add_vec4(bias)
            if bias_base is None:
                bias_base = idx

        w_base = None
        if depthwise or luma_in:
            # one V4 texel per (out group, tap): depthwise diagonal / luma row.
            # depthwise layout is og-major, luma is tap-major (matches the
            # loop nests below).
            if depthwise:
                order = [(og, ky, kx) for og in range(num_out_groups)
                         for ky in range(kh) for kx in range(kw)]
            else:
                order = [(og, ky, kx) for ky in range(kh) for kx in range(kw)
                         for og in range(num_out_groups)]
            for og, ky, kx in order:
                oc0, oc1 = og * 4, min(og * 4 + 4, out_ch)
                idx = store.add_vec4(conv.weight[oc0:oc1, 0, ky, kx])
                if w_base is None:
                    w_base = idx
        else:
            # 4 column texels per (in group, tap, out group) mat4
            for ig in range(num_in_groups):
                ic0 = ig * 4
                ic1 = min(ic0 + 4, inp.channels)
                for ky in range(kh):
                    for kx in range(kw):
                        for og in range(num_out_groups):
                            oc0, oc1 = og * 4, min(og * 4 + 4, out_ch)
                            w_pad = np.zeros((4, 4), dtype=np.float64)
                            w_pad[:oc1 - oc0, :ic1 - ic0] = conv.weight[oc0:oc1, ic0:ic1, ky, kx]
                            idx = store.add_mat4(w_pad)
                            if w_base is None:
                                w_base = idx

        og_n = num_out_groups
        code = (f"    V4 acc[{og_n}];\n"
                f"    for (int og = 0; og < {og_n}; og++)\n"
                f"        acc[og] = wtex({bias_base} + og);\n")
        if depthwise:
            code += (f"    for (int og = 0; og < {og_n}; og++)\n"
                     f"        for (int t = 0; t < {taps}; t++)\n"
                     f"            acc[og] += wtex({w_base} + og * {taps} + t)"
                     f" * inp[og][local_xy.y + t / {kw}][local_xy.x + t % {kw}];\n")
        elif luma_in:
            code += (f"    for (int t = 0; t < {taps}; t++) {{\n"
                     f"        const F v = inp[0][local_xy.y + t / {kw}][local_xy.x + t % {kw}];\n"
                     f"        for (int og = 0; og < {og_n}; og++)\n"
                     f"            acc[og] += wtex({w_base} + t * {og_n} + og) * v;\n"
                     f"    }}\n")
        else:
            chunk = taps * og_n * 4
            code += "    const uint tid = local_xy.y * uint(wg_size.x) + local_xy.x;\n"
            for ig in range(num_in_groups):
                ig_base = w_base + ig * chunk
                code += (f"    barrier();\n"
                         f"    for (uint i = tid; i < {chunk}u; i += {num_threads}u)\n"
                         f"        wsh[i] = wtex({ig_base} + int(i));\n"
                         f"    barrier();\n"
                         f"    for (int t = 0; t < {taps}; t++) {{\n"
                         f"        const V4 v = inp[{ig}][local_xy.y + t / {kw}][local_xy.x + t % {kw}];\n"
                         f"        const int wb = t * {og_n * 4};\n"
                         f"        for (int og = 0; og < {og_n}; og++)\n"
                         f"            acc[og] += M4(wsh[wb + og * 4], wsh[wb + og * 4 + 1],\n"
                         f"                          wsh[wb + og * 4 + 2], wsh[wb + og * 4 + 3]) * v;\n"
                         f"    }}\n")
        return code

    # -- strided stem conv (DIS3) ---------------------------------------------

    def emit_conv_strided(self,
                          conv: ConvInfo,
                          inp: PackedTensor,
                          out_name: str,
                          out_grid: Tuple[int, int],
                          act: Optional[Tuple[str, Optional[np.ndarray]]]) -> None:
        """Stride-2 conv on HOOKED (the DIS3 unshuffle stem as one 6x6 conv)
        into a packed half-resolution texture. Weights are always inline
        constants here (one pass, 3 or 1 input channels). HOOKED reads are
        clamped to the image, i.e. edge replication, which matches the
        model's pad-to-even for odd sizes (and the fragment emitter)."""
        out_ch, w_in_ch, kh, kw = conv.weight.shape
        s, p = conv.stride, conv.pad
        if inp.kind != "hooked" or conv.groups != 1 or s != 2:
            raise ConversionError(
                f"Conv '{conv.name}': strided convs are only supported as a stride-2 "
                f"conv on the input (the DIS3 stem)")
        luma_in = inp.channels == 1
        elem = "F" if luma_in else "V4"
        num_out_groups = (out_ch + 3) // 4
        gw_out, gh_out = out_grid
        tw, th = 12, 16
        compute = (tw * gw_out, th * gh_out, tw, th)
        code = self.pass_header(f"{conv.name} ({out_ch}ch, stride {s})", ["HOOKED"], out_name,
                                compute, (gw_out, gh_out), half=True)
        code += self.prelude + "\n"
        code += (f"const ivec2 ksize = ivec2({kw}, {kh});\n"
                 "const ivec2 wg_size = ivec2(gl_WorkGroupSize);\n"
                 f"const ivec2 isize = wg_size * {s} + ksize - {s};\n"
                 f"shared {elem} inp[isize.y][isize.x];\n"
                 "void hook() {\n"
                 "    const uvec2 local_xy = gl_LocalInvocationID.xy;\n"
                 f"    const ivec2 base = ivec2(gl_WorkGroupID) * wg_size * {s} - {p};\n"
                 "    const ivec2 last = ivec2(HOOKED_size) - 1;\n"
                 "    for (uint y = local_xy.y; y < isize.y; y += wg_size.y) {\n"
                 "        for (uint x = local_xy.x; x < isize.x; x += wg_size.x) {\n"
                 "            const ivec2 c = clamp(base + ivec2(x, y), ivec2(0), last);\n")
        fetch = "HOOKED_mul * texelFetch(HOOKED_raw, c, 0)"
        if luma_in:
            code += f"            inp[y][x] = F(({fetch}).x);\n"
        else:
            code += f"            inp[y][x] = V4({fetch});\n"
        code += ("        }\n"
                 "    }\n"
                 "\n"
                 "    barrier();\n")
        for g in range(num_out_groups):
            oc0, oc1 = g * 4, min(g * 4 + 4, out_ch)
            bias = conv.bias[oc0:oc1] if conv.bias is not None else np.zeros(oc1 - oc0)
            code += f"    V4 result{g} = {self._vec4(bias)};\n"
        for ky in range(kh):
            for kx in range(kw):
                name = f"inp_{kx}_{ky}"
                code += (f"    const {elem} {name} = "
                         f"inp[local_xy.y * {s} + {ky}][local_xy.x * {s} + {kx}];\n")
                for og in range(num_out_groups):
                    oc0, oc1 = og * 4, min(og * 4 + 4, out_ch)
                    w = conv.weight[oc0:oc1, :, ky, kx]
                    if np.allclose(w, 0, atol=1e-8):
                        continue
                    if luma_in:
                        code += f"    result{og} += {self._vec4(w.flatten())} * {name};\n"
                    else:
                        w_pad = np.zeros((4, 4), dtype=np.float64)
                        w_pad[:oc1 - oc0, :w_in_ch] = w
                        code += f"    result{og} += {self._mat4(w_pad.T)} * {name};\n"
        for g in range(num_out_groups):
            code += self._act(act, f"result{g}", g * 4, min(4, out_ch - g * 4))
        code += (f"    const ivec2 output_base = ivec2(gl_GlobalInvocationID)"
                 f" * ivec2({gw_out}, {gh_out});\n")
        for g in range(num_out_groups):
            dx, dy = g % gw_out, g // gw_out
            code += (f"    imageStore(out_image, output_base + ivec2({dx}, {dy}), "
                     f"vec4(result{g}));\n")
        code += "}\n\n"
        self.passes.append(code)

    # -- final DepthToSpace pass ----------------------------------------------

    def emit_dts_output(self,
                        inp: PackedTensor,
                        r: int,
                        mode: str,
                        act: Optional[Tuple[str, Optional[np.ndarray]]],
                        residual_base: bool) -> None:
        """Final pass: unpack [C*r^2, H, W] -> [C, H*r, W*r], optionally add
        the bilinear global residual, clamp, and write the output."""
        c_out = inp.channels // (r * r)
        gw, gh = inp.grid
        tw, th = 12, 16
        # output size relative to HOOKED: r, or r/2 after a DIS3 stem
        out_scale = Fraction(inp.scale) * r
        if out_scale.denominator != 1:
            raise ComputeUnsupported(f"DepthToSpace to a fractional scale {out_scale}")
        out_scale = int(out_scale)
        binds = [inp.name] + (["HOOKED"] if residual_base else [])
        code = self.pass_header(f"DepthToSpace {r}x", binds, None,
                                (tw, th, tw, th), (out_scale, out_scale))
        code += ("void hook() {\n"
                 "    ivec2 o = ivec2(gl_GlobalInvocationID);\n"
                 f"    ivec2 lr = o / {r};\n"
                 f"    ivec2 sp = o - lr * {r};\n"
                 f"    int idx = sp.y * {r} + sp.x;\n"
                 "    vec4 result = vec4(0.0);\n"
                 "    int ch;\n"
                 "    ivec2 tc;\n")
        for c in range(c_out):
            if mode == "CRD":
                code += f"    ch = {c * r * r} + idx;\n"
            else:
                code += f"    ch = idx * {c_out} + {c};\n"
            code += (f"    tc = lr * ivec2({gw}, {gh})"
                     f" + ivec2((ch >> 2) % {gw}, (ch >> 2) / {gw});\n")
            code += (f"    result[{c}] = {inp.name}_mul * "
                     f"texelFetch({inp.name}_raw, tc, 0)[ch & 3];\n")
        if act is not None:
            kind, slopes = act
            if kind == "relu":
                code += "    result = max(result, vec4(0.0));\n"
            else:
                s = np.asarray(slopes, dtype=np.float64).flatten()
                if s.size == 1:
                    s = np.repeat(s, c_out)
                code += (f"    result = max(result, vec4(0.0)) + "
                         f"{format_vec4(s[:c_out], self.precision)} * min(result, vec4(0.0));\n")
        if residual_base:
            code += f"    result += HOOKED_tex((vec2(o) + 0.5) * HOOKED_pt / {out_scale}.0);\n"
        code += self._final_store("result", "o")
        code += "}\n\n"
        self.passes.append(code)

    # -- generic add pass (fallback) ------------------------------------------

    def emit_add(self, a: PackedTensor, b: PackedTensor, out_name: str) -> None:
        gw, gh = a.grid
        tw, th = 12, 16
        code = self.pass_header("Add", [a.name, b.name], out_name,
                                (tw * gw, th * gh, tw, th), (gw, gh))
        code += ("void hook() {\n"
                 "    const ivec2 opix = ivec2(gl_GlobalInvocationID);\n")
        num_groups = (a.channels + 3) // 4
        for g in range(num_groups):
            dx, dy = g % gw, g // gw
            coord = f"opix * ivec2({gw}, {gh}) + ivec2({dx}, {dy})"
            code += (f"    imageStore(out_image, {coord}, "
                     f"vec4({a.name}_mul * texelFetch({a.name}_raw, {coord}, 0)"
                     f" + {b.name}_mul * texelFetch({b.name}_raw, {coord}, 0)));\n")
        code += "}\n\n"
        self.passes.append(code)

    # -- final copy pass (graph ends in a saved texture) ----------------------

    def emit_output_copy(self, inp: PackedTensor) -> None:
        tw, th = 12, 16
        s = inp.scale
        code = self.pass_header("Output", [inp.name], None,
                                (tw, th, tw, th), (s, s))
        code += ("void hook() {\n"
                 "    ivec2 o = ivec2(gl_GlobalInvocationID);\n")
        gw, gh = inp.grid
        code += (f"    vec4 v = {inp.name}_mul * "
                 f"texelFetch({inp.name}_raw, o * ivec2({gw}, {gh}), 0);\n")
        code += self._final_store("v", "o")
        code += "}\n\n"
        self.passes.append(code)

    def build(self) -> str:
        texture = ""
        if self.weights is not None and self.weights.texels:
            texture = self.weights.texture_block()
        return self.file_header() + texture + "".join(self.passes)


# =============================================================================
# ONNX graph walking
# =============================================================================

class GraphConverter:
    def __init__(self, onnx_path: str, model_name: str, precision: Optional[int] = None,
                 expected_scale: Optional[int] = None, verbose: bool = True):
        if not ONNX_AVAILABLE:
            raise ImportError("onnx package required. Install with: pip install onnx")

        self.model = onnx.load(onnx_path)
        self.graph = self.model.graph
        self.model_name = model_name
        self.precision = precision
        self.expected_scale = expected_scale
        self.verbose = verbose
        self.source = Path(onnx_path).name

        self.weights: Dict[str, np.ndarray] = {}
        for init in self.graph.initializer:
            self.weights[init.name] = np.asarray(numpy_helper.to_array(init), dtype=np.float32)

        # Fold Constant nodes into the weights dict.
        self.const_nodes = set()
        for node in self.graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value":
                        self.weights[node.output[0]] = np.asarray(
                            numpy_helper.to_array(attr.t), dtype=np.float32)
                self.const_nodes.add(node.output[0])

        self.consumers: Dict[str, List] = {}
        for node in self.graph.node:
            for name in node.input:
                self.consumers.setdefault(name, []).append(node)

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _single_consumer(self, tensor_name: str):
        cons = self.consumers.get(tensor_name, [])
        return cons[0] if len(cons) == 1 else None

    def _input_channels(self) -> int:
        inp = self.graph.input[0]
        dims = inp.type.tensor_type.shape.dim
        if len(dims) != 4:
            raise ConversionError("Expected NCHW input")
        ch = dims[1].dim_value
        if ch not in (1, 3):
            raise ConversionError(f"Unsupported input channels: {ch} (expected 1 or 3)")
        return ch

    def _detect_scale(self) -> int:
        if any(node.op_type == "Conv" and list(self._attr(node, "strides", [1, 1])) != [1, 1]
               for node in self.graph.node):
            return self._propagate_scale()
        scale = 1
        for node in self.graph.node:
            if node.op_type == "DepthToSpace":
                for attr in node.attribute:
                    if attr.name == "blocksize":
                        scale *= attr.i
        return scale

    def _propagate_scale(self) -> int:
        """Output scale of a graph with a strided conv (DIS3 stem): follow each
        tensor's size relative to the input, since DepthToSpace block sizes no
        longer multiply to the network scale (stride 2, then DepthToSpace 2*r)."""
        scales: Dict[str, Fraction] = {self.graph.input[0].name: Fraction(1)}
        for node in self.graph.node:
            if node.op_type == "Constant" or not node.output:
                continue
            known = [scales[i] for i in node.input if i in scales]
            if not known:
                continue
            if node.op_type == "Conv":
                strides = self._attr(node, "strides", [1, 1])
                if strides[0] != strides[1]:
                    raise ConversionError(f"Conv {self._node_desc(node)}: unequal strides")
                out = known[0] / int(strides[0])
            elif node.op_type == "DepthToSpace":
                out = known[0] * int(self._attr(node, "blocksize"))
            elif node.op_type == "Resize":
                factors = self._resize_factors(node)
                if factors is None or len(factors) != 4:
                    continue  # the Add it feeds takes its scale from the other side
                out = known[0] * Fraction(factors[2]).limit_denominator(64)
            else:
                out = known[0]
            for o in node.output:
                scales[o] = out
        out_scale = scales.get(self.graph.output[0].name)
        if out_scale is None or out_scale.denominator != 1 or out_scale < 1:
            raise ConversionError(f"Could not determine an integer network scale "
                                  f"(found {out_scale})")
        return int(out_scale)

    def _attr(self, node, name, default=None):
        for attr in node.attribute:
            if attr.name == name:
                return onnx.helper.get_attribute_value(attr)
        return default

    @staticmethod
    def _node_desc(node) -> str:
        out = node.output[0] if node.output else "?"
        return f"'{node.name}' (output '{out}')" if node.name else f"with output '{out}'"

    def _check_finite(self, values: np.ndarray, what: str, node) -> None:
        bad = ~np.isfinite(values)
        if bad.any():
            raise ConversionError(
                f"{node.op_type} {self._node_desc(node)}: {what} has {int(bad.sum())} "
                f"non-finite value(s) (NaN or Inf) out of {values.size}. The model itself "
                f"is broken: check the checkpoint, or re-export in fp32 if an fp16 "
                f"export overflowed.")

    def _unsupported(self, node, why: str = "") -> "ConversionError":
        return ConversionError(
            f"Unsupported op '{node.op_type}' in node {self._node_desc(node)}{why}. "
            f"Supported ops: {SUPPORTED_OPS}. PixelShuffle must export as DepthToSpace "
            f"(any opset >= 11, e.g. tools/export_onnx.py or tools/fuse_dis2.py); "
            f"Reshape/Transpose chains from older exporters are not supported.")

    def _unsupported_activation(self, node) -> "ConversionError":
        return self._unsupported(
            node, " (activations are only supported directly after a Conv, after a "
                  "Conv + Add, or after a DepthToSpace, with no other consumer in between)")

    def _resize_factors(self, node) -> Optional[Tuple[float, ...]]:
        # opset 10: Resize(X, scales); opset 11+: Resize(X, roi, scales, sizes)
        scales_name = node.input[1] if len(node.input) == 2 else (
            node.input[2] if len(node.input) > 2 else "")
        scales = self.weights.get(scales_name) if scales_name else None
        if scales is not None and scales.size > 0:
            return tuple(float(v) for v in scales.flatten())
        sizes = self.weights.get(node.input[3]) if len(node.input) > 3 and node.input[3] else None
        if sizes is not None and sizes.size == 4:
            dims = self.graph.input[0].type.tensor_type.shape.dim
            in_hw = [d.dim_value for d in dims[2:]]
            if all(v > 0 for v in in_hw):
                return (1.0, 1.0, float(sizes[2]) / in_hw[0], float(sizes[3]) / in_hw[1])
        return None

    def _check_resize(self, node, scale: int) -> None:
        """The shader implements Resize as GPU bilinear sampling of HOOKED,
        which is half-pixel bilinear at the network's scale. Reject anything
        that would silently compute something else."""
        mode = self._attr(node, "mode", b"nearest")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if mode not in ("linear", "cubic"):
            raise ConversionError(
                f"Resize {self._node_desc(node)}: mode '{mode}' not supported (expected linear)")
        ctm = self._attr(node, "coordinate_transformation_mode", b"half_pixel")
        ctm = ctm.decode() if isinstance(ctm, bytes) else ctm
        if ctm not in ("half_pixel", "pytorch_half_pixel"):
            raise ConversionError(
                f"Resize {self._node_desc(node)}: coordinate_transformation_mode '{ctm}' is "
                f"not supported. GPU bilinear sampling matches 'half_pixel' (PyTorch "
                f"F.interpolate with align_corners=False) only.")
        factors = self._resize_factors(node)
        if factors is None:
            self._log(f"  Warning: could not read the factor of Resize {self._node_desc(node)}; "
                      f"assuming {scale}x")
        elif (len(factors) != 4 or any(abs(f - 1.0) > 1e-6 for f in factors[:2])
              or any(abs(f - scale) > 1e-6 for f in factors[2:])):
            raise ConversionError(
                f"Resize {self._node_desc(node)}: factors {factors} do not match the "
                f"network's {scale}x scale (expected (1, 1, {scale}, {scale}))")
        if mode == "cubic":
            print("\n" + "!" * 72 + "\n"
                  f"WARNING: Resize {self._node_desc(node)} is bicubic, but the shader\n"
                  "uses GPU BILINEAR sampling for it. The output will NOT match the ONNX\n"
                  "model. Retrain/export with a bilinear base for an exact shader.\n"
                  + "!" * 72 + "\n", file=sys.stderr)

    def _conv_info(self, node) -> ConvInfo:
        weight = self.weights.get(node.input[1])
        if weight is None:
            raise ConversionError(f"Conv '{node.name}': weight is not a constant initializer")
        bias = self.weights.get(node.input[2]) if len(node.input) > 2 else None
        self._check_finite(weight, "weight", node)
        if bias is not None:
            self._check_finite(bias, "bias", node)

        groups = self._attr(node, "group", 1)
        strides = self._attr(node, "strides", [1, 1])
        dilations = self._attr(node, "dilations", [1, 1])
        pads = self._attr(node, "pads", [0, 0, 0, 0])
        kh, kw = weight.shape[2], weight.shape[3]

        if list(dilations) != [1, 1]:
            raise ConversionError(f"Conv '{node.name}': only dilation 1 supported")
        if list(strides) == [2, 2]:
            # DIS3 stem: pixel-unshuffle(2) + 3x3 conv folded into a 6x6
            # stride-2 conv with padding 2. Any kernel 2*pad+2 gives H/2
            # outputs for even H, like the unshuffled 'same' conv.
            if (kh != kw or groups != 1 or list(pads) != [pads[0]] * 4
                    or kh != 2 * pads[0] + 2):
                raise ConversionError(
                    f"Conv '{node.name}': stride 2 is only supported as the DIS3 stem "
                    f"(square kernel 2*pad+2, equal pads, groups=1); got kernel {kh}x{kw}, "
                    f"pads {list(pads)}, groups {groups}")
            return ConvInfo(weight=weight, bias=bias, groups=groups,
                            name=sanitize(node.name) or "conv", stride=2, pad=int(pads[0]))
        if list(strides) != [1, 1]:
            raise ConversionError(f"Conv '{node.name}': only stride 1, or stride 2 for the "
                                  f"DIS3 stem, is supported (strides={list(strides)})")
        if list(pads) != [kh // 2, kw // 2, kh // 2, kw // 2]:
            raise ConversionError(f"Conv '{node.name}': only 'same' padding supported (pads={pads})")

        return ConvInfo(weight=weight, bias=bias, groups=groups,
                        name=sanitize(node.name) or "conv")

    def _slopes(self, node) -> np.ndarray:
        s = self.weights.get(node.input[1])
        if s is None:
            raise ConversionError(f"PRelu '{node.name}': slope is not a constant initializer")
        self._check_finite(s, "slope", node)
        return s.flatten()

    # -- main -------------------------------------------------------------------

    def convert(self) -> str:
        in_ch = self._input_channels()
        hook = "LUMA" if in_ch == 1 else "MAIN"
        scale = self._detect_scale()
        if self.expected_scale is not None and self.expected_scale != scale:
            raise ConversionError(
                f"--scale {self.expected_scale} does not match the model "
                f"(detected {scale}x from the ONNX graph)")

        self._log(f"  Input: {in_ch} channel(s) -> hooking {hook}")
        self._log(f"  Detected scale: {scale}x")

        builder = ShaderBuilder(self.model_name, hook, scale, self.precision, self.source)

        input_name = self.graph.input[0].name
        output_name = self.graph.output[0].name
        tensors: Dict[str, Tensor] = {
            input_name: Tensor(kind="hooked", channels=in_ch, scale=1)
        }
        consumed = set()  # node ids fused into another pass
        tex_counter = [0]
        used_names = set()

        def new_textures(base: str, channels: int) -> List[str]:
            n = (channels + 3) // 4
            tex_counter[0] += 1
            base = sanitize(base)[:40]
            if base in used_names:
                base = f"{base}_t{tex_counter[0]}"
            used_names.add(base)
            if n == 1:
                return [base]
            return [f"{base}_{i}" for i in range(n)]

        for node in self.graph.node:
            if id(node) in consumed or node.op_type == "Constant":
                continue

            if node.op_type in ("Identity", "Cast"):
                src = node.input[0]
                if src in self.weights:
                    self.weights[node.output[0]] = self.weights[src]
                elif src in tensors:
                    tensors[node.output[0]] = tensors[src]
                continue

            if node.op_type == "Resize":
                src = node.input[0]
                if src not in tensors or tensors[src].kind != "hooked":
                    raise ConversionError(
                        "Resize is only supported as the bilinear global residual on the input")
                self._check_resize(node, scale)
                tensors[node.output[0]] = Tensor(kind="base", channels=in_ch, scale=scale)
                continue

            if node.op_type == "Conv":
                conv = self._conv_info(node)
                inp = tensors.get(node.input[0])
                if inp is None:
                    raise ConversionError(f"Conv '{node.name}': input tensor not available")
                if inp.kind == "base":
                    raise ConversionError(f"Conv '{node.name}': convolving the bilinear base is unsupported")

                out_ch = conv.weight.shape[0]
                cur_out = node.output[0]

                if conv.stride != 1:
                    act = None
                    nxt = self._single_consumer(cur_out)
                    if nxt is not None and nxt.op_type in ("Relu", "PRelu"):
                        act = ("relu", None) if nxt.op_type == "Relu" else (
                            "prelu", self._slopes(nxt))
                        consumed.add(id(nxt))
                        cur_out = nxt.output[0]
                    if cur_out == output_name:
                        raise ConversionError(f"Conv '{conv.name}': a strided conv can't be the output")
                    out_tex = new_textures(conv.name, out_ch)
                    builder.emit_conv_strided(conv, inp, out_tex, act)
                    tensors[cur_out] = Tensor(kind="textures", channels=out_ch,
                                              scale=Fraction(inp.scale) / conv.stride,
                                              textures=out_tex)
                    continue

                # Fuse a following PRelu/Relu (unless a DepthToSpace follows;
                # DIS applies the upsampler activation after the shuffle).
                act = None
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Relu":
                    act = ("relu", None)
                    consumed.add(id(nxt))
                    cur_out = nxt.output[0]
                elif nxt is not None and nxt.op_type == "PRelu":
                    act = ("prelu", self._slopes(nxt))
                    consumed.add(id(nxt))
                    cur_out = nxt.output[0]

                # Fuse a following Add with an already-computed tensor (residual).
                residual = None
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Add":
                    other = nxt.input[1] if nxt.input[0] == cur_out else nxt.input[0]
                    other_t = tensors.get(other)
                    if other_t is not None:
                        ok_tex = (other_t.kind == "textures"
                                  and other_t.channels == out_ch
                                  and other_t.scale == inp.scale)
                        ok_base = (other_t.kind in ("hooked", "base")
                                   and other_t.channels == out_ch
                                   and (other_t.kind == "base" or other_t.scale == inp.scale
                                        or inp.scale == 1))
                        if ok_tex or ok_base:
                            residual = other_t
                            consumed.add(id(nxt))
                            cur_out = nxt.output[0]

                # conv -> add -> activation: activation after the residual
                post_act = None
                if residual is not None and act is None:
                    nxt = self._single_consumer(cur_out)
                    if nxt is not None and nxt.op_type == "Relu":
                        post_act = ("relu", None)
                        consumed.add(id(nxt))
                        cur_out = nxt.output[0]
                    elif nxt is not None and nxt.op_type == "PRelu":
                        post_act = ("prelu", self._slopes(nxt))
                        consumed.add(id(nxt))
                        cur_out = nxt.output[0]

                is_output = (cur_out == output_name)
                out_tex = new_textures(conv.name, out_ch)
                builder.emit_conv(conv, inp, out_tex, act, residual, is_output, post_act)
                tensors[cur_out] = Tensor(kind="textures", channels=out_ch,
                                          scale=inp.scale, textures=out_tex)
                continue

            if node.op_type == "DepthToSpace":
                inp = tensors.get(node.input[0])
                if inp is None or inp.kind != "textures":
                    raise ConversionError(f"DepthToSpace '{node.name}': input tensor not available")
                r = self._attr(node, "blocksize")
                mode = self._attr(node, "mode", b"DCR")
                mode = mode.decode() if isinstance(mode, bytes) else mode
                if inp.channels % (r * r) != 0:
                    raise ConversionError(f"DepthToSpace '{node.name}': channels not divisible by r^2")
                cur_out = node.output[0]

                # Fuse the post-shuffle activation (PixelShuffleUpsampler.act).
                act = None
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Relu":
                    act = ("relu", None)
                    consumed.add(id(nxt))
                    cur_out = nxt.output[0]
                elif nxt is not None and nxt.op_type == "PRelu":
                    act = ("prelu", self._slopes(nxt))
                    consumed.add(id(nxt))
                    cur_out = nxt.output[0]

                c_out = inp.channels // (r * r)

                # Fuse a following Add with the bilinear global residual
                # (DIS2-style graphs: ... -> DepthToSpace -> Add(Resize(input))).
                residual_base = False
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Add":
                    other = nxt.input[1] if nxt.input[0] == cur_out else nxt.input[0]
                    other_t = tensors.get(other)
                    if (other_t is not None and other_t.kind in ("hooked", "base")
                            and other_t.channels == c_out
                            and (other_t.kind == "base" or inp.scale * r == 1)):
                        residual_base = True
                        consumed.add(id(nxt))
                        cur_out = nxt.output[0]

                is_output = (cur_out == output_name)
                out_tex = new_textures(f"ps{tex_counter[0]}", c_out)
                builder.emit_pixelshuffle(inp, out_tex, r, mode, act,
                                          residual_base=residual_base, is_output=is_output)
                tensors[cur_out] = Tensor(kind="textures", channels=c_out,
                                          scale=inp.scale * r, textures=out_tex)
                continue

            if node.op_type == "Add":
                a = tensors.get(node.input[0])
                b = tensors.get(node.input[1])
                if a is None or b is None:
                    raise ConversionError(f"Add '{node.name}': inputs not available")
                if a.kind != "textures" or b.kind != "textures" or a.channels != b.channels:
                    raise ConversionError(f"Add '{node.name}': unsupported operand combination")
                out_tex = new_textures(f"add{tex_counter[0]}", a.channels)
                builder.emit_add(a, b, out_tex)
                tensors[node.output[0]] = Tensor(kind="textures", channels=a.channels,
                                                 scale=a.scale, textures=out_tex)
                continue

            if node.op_type in ("PRelu", "Relu"):
                raise self._unsupported_activation(node)
            raise self._unsupported(node)

        out_t = tensors.get(output_name)
        if out_t is None:
            raise ConversionError("Graph output was never produced")
        if out_t.kind == "textures" and builder.passes and f"//!SAVE {out_t.textures[0]}" in builder.passes[-1]:
            # Output ended up in a saved texture (e.g. the graph ends with a
            # bare Add): emit a final copy pass with clamp + alpha fixup.
            code = builder.pass_header("Output", [out_t.textures[0]], None, out_t.scale)
            code += "vec4 hook() {\n"
            code += f"    vec4 result = {out_t.textures[0]}_texOff(vec2(0, 0));\n"
            code += "    result = clamp(result, vec4(0.0), vec4(1.0));\n"
            if hook == "LUMA":
                code += "    return vec4(result.x, 0.0, 0.0, 1.0);\n}\n\n"
            else:
                code += "    return vec4(result.rgb, 1.0);\n}\n\n"
            builder.passes.append(code)

        self._log(f"  Generated {len(builder.passes)} passes")
        return builder.build()


class ComputeGraphConverter(GraphConverter):
    """Emit one compute pass per layer with spatially packed feature maps.

    Applicable when every conv runs at the input resolution with at most 16
    vec4 groups (<= 64 channels) and DepthToSpace, if present, produces the
    final output -- true for all DIS2 graphs and 1x DIS graphs. Anything
    else raises ComputeUnsupported and the caller falls back to the
    per-4-channel fragment emitter.
    """

    MAX_GROUPS = 16  # shared-memory budget at 8x8 threads (fp32 fallback)

    def __init__(self, *args, inline_weights: bool = False, fp16_math: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.inline_weights = inline_weights
        self.fp16_math = fp16_math

    def convert(self) -> str:
        in_ch = self._input_channels()
        hook = "LUMA" if in_ch == 1 else "MAIN"
        scale = self._detect_scale()
        if self.expected_scale is not None and self.expected_scale != scale:
            raise ConversionError(
                f"--scale {self.expected_scale} does not match the model "
                f"(detected {scale}x from the ONNX graph)")

        self._log(f"  Input: {in_ch} channel(s) -> hooking {hook}")
        self._log(f"  Detected scale: {scale}x")

        weights = None if self.inline_weights else WeightStore()
        builder = ComputePassBuilder(self.model_name, hook, scale, self.precision,
                                     self.source, weights=weights,
                                     fp16_math=self.fp16_math)

        input_name = self.graph.input[0].name
        output_name = self.graph.output[0].name
        tensors: Dict[str, PackedTensor] = {
            input_name: PackedTensor(kind="hooked", channels=in_ch)
        }
        consumed = set()
        tex_counter = [0]

        def new_texture() -> str:
            tex_counter[0] += 1
            return f"t{tex_counter[0] - 1}"

        def fuse_activation(cur_out: str):
            act = None
            nxt = self._single_consumer(cur_out)
            if nxt is not None and nxt.op_type == "Relu":
                act = ("relu", None)
                consumed.add(id(nxt))
                cur_out = nxt.output[0]
            elif nxt is not None and nxt.op_type == "PRelu":
                act = ("prelu", self._slopes(nxt))
                consumed.add(id(nxt))
                cur_out = nxt.output[0]
            return act, cur_out

        for node in self.graph.node:
            if id(node) in consumed or node.op_type == "Constant":
                continue

            if node.op_type in ("Identity", "Cast"):
                src = node.input[0]
                if src in self.weights:
                    self.weights[node.output[0]] = self.weights[src]
                elif src in tensors:
                    tensors[node.output[0]] = tensors[src]
                continue

            if node.op_type == "Resize":
                src = node.input[0]
                if src not in tensors or tensors[src].kind != "hooked":
                    raise ConversionError(
                        "Resize is only supported as the bilinear global residual on the input")
                self._check_resize(node, scale)
                tensors[node.output[0]] = PackedTensor(kind="base", channels=in_ch, scale=scale)
                continue

            if node.op_type == "Conv":
                conv = self._conv_info(node)
                inp = tensors.get(node.input[0])
                if inp is None:
                    raise ConversionError(f"Conv '{conv.name}': input tensor not available")
                half = inp.kind == "packed" and is_half(inp.scale)
                if conv.stride != 1:
                    if inp.kind != "hooked":
                        raise ConversionError(
                            f"Conv '{conv.name}': strided convs are only supported on the input")
                    out_ch = conv.weight.shape[0]
                    if (out_ch + 3) // 4 > self.MAX_GROUPS:
                        raise ComputeUnsupported(f"conv '{conv.name}' has too many outputs")
                    act, cur_out = fuse_activation(node.output[0])
                    out_grid = pack_grid((out_ch + 3) // 4)
                    out_name = new_texture()
                    builder.emit_conv_strided(conv, inp, out_name, out_grid, act)
                    tensors[cur_out] = PackedTensor(kind="packed", channels=out_ch,
                                                    scale=Fraction(1, conv.stride),
                                                    name=out_name, grid=out_grid)
                    continue
                if inp.kind == "base" or (inp.scale != 1 and not half):
                    raise ComputeUnsupported(
                        f"conv '{conv.name}' does not run at input resolution")

                out_ch = conv.weight.shape[0]
                num_in_groups = 1 if inp.kind == "hooked" else (inp.channels + 3) // 4
                num_out_groups = (out_ch + 3) // 4
                if max(num_in_groups, num_out_groups) > self.MAX_GROUPS:
                    raise ComputeUnsupported(
                        f"conv '{conv.name}' needs {max(num_in_groups, num_out_groups)} "
                        f"vec4 groups (> {self.MAX_GROUPS})")

                act, cur_out = fuse_activation(node.output[0])

                residual = None
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Add":
                    other = nxt.input[1] if nxt.input[0] == cur_out else nxt.input[0]
                    other_t = tensors.get(other)
                    if other_t is not None and other_t.channels == out_ch:
                        if other_t.kind == "packed":
                            residual = other_t
                            consumed.add(id(nxt))
                            cur_out = nxt.output[0]
                        elif other_t.kind == "hooked" and not half:
                            residual = other_t
                            consumed.add(id(nxt))
                            cur_out = nxt.output[0]
                        elif other_t.kind == "base":
                            raise ComputeUnsupported(
                                f"conv '{conv.name}' adds the bilinear base at high resolution")

                # conv -> add -> activation: activation after the residual
                post_act = None
                if residual is not None and act is None:
                    post_act, cur_out = fuse_activation(cur_out)

                is_output = (cur_out == output_name)
                if is_output and out_ch > 4:
                    raise ComputeUnsupported(f"output conv '{conv.name}' has {out_ch} channels")
                if is_output and half:
                    raise ComputeUnsupported(f"output conv '{conv.name}' is at half resolution")

                out_grid = pack_grid(num_out_groups)
                out_name = new_texture()
                if half:
                    builder.emit_conv(conv, inp, out_name, out_grid, act, residual, is_output,
                                      post_act, half=True)
                    tensors[cur_out] = PackedTensor(kind="packed", channels=out_ch,
                                                    scale=inp.scale, name=out_name,
                                                    grid=out_grid)
                    continue
                builder.emit_conv(conv, inp, out_name, out_grid, act, residual, is_output,
                                  post_act)
                tensors[cur_out] = PackedTensor(kind="packed", channels=out_ch,
                                                name=out_name, grid=out_grid)
                continue

            if node.op_type == "DepthToSpace":
                inp = tensors.get(node.input[0])
                if inp is None or inp.kind != "packed":
                    raise ConversionError(f"DepthToSpace '{node.name}': input tensor not available")
                r = self._attr(node, "blocksize")
                mode = self._attr(node, "mode", b"DCR")
                mode = mode.decode() if isinstance(mode, bytes) else mode
                if inp.channels % (r * r) != 0:
                    raise ConversionError(f"DepthToSpace '{node.name}': channels not divisible by r^2")
                c_out = inp.channels // (r * r)

                act, cur_out = fuse_activation(node.output[0])

                residual_base = False
                nxt = self._single_consumer(cur_out)
                if nxt is not None and nxt.op_type == "Add":
                    other = nxt.input[1] if nxt.input[0] == cur_out else nxt.input[0]
                    other_t = tensors.get(other)
                    if (other_t is not None and other_t.kind in ("hooked", "base")
                            and other_t.channels == c_out):
                        residual_base = True
                        consumed.add(id(nxt))
                        cur_out = nxt.output[0]

                if cur_out != output_name or c_out > 4:
                    raise ComputeUnsupported(
                        f"DepthToSpace '{node.name}' is not the final output stage")

                builder.emit_dts_output(inp, r, mode, act, residual_base)
                tensors[cur_out] = PackedTensor(kind="packed", channels=c_out, scale=r)
                continue

            if node.op_type == "Add":
                a = tensors.get(node.input[0])
                b = tensors.get(node.input[1])
                if a is None or b is None:
                    raise ConversionError(f"Add '{node.name}': inputs not available")
                if (a.kind != "packed" or b.kind != "packed"
                        or a.channels != b.channels or a.scale != b.scale or a.scale != 1):
                    raise ComputeUnsupported(f"Add '{node.name}': unsupported operand combination")
                out_name = new_texture()
                builder.emit_add(a, b, out_name)
                tensors[node.output[0]] = PackedTensor(kind="packed", channels=a.channels,
                                                       scale=a.scale, name=out_name, grid=a.grid)
                continue

            if node.op_type in ("PRelu", "Relu"):
                raise self._unsupported_activation(node)
            raise self._unsupported(node)

        out_t = tensors.get(output_name)
        if out_t is None:
            raise ConversionError("Graph output was never produced")
        if out_t.name and builder.passes and f"//!SAVE {out_t.name}" in builder.passes[-1]:
            builder.emit_output_copy(out_t)

        self._log(f"  Generated {len(builder.passes)} compute passes")
        return builder.build()


# =============================================================================
# Entry points
# =============================================================================

def export_onnx_to_glsl(onnx_path: str,
                        output_path: str,
                        model_name: str = "DIS",
                        precision: Optional[int] = None,
                        expected_scale: Optional[int] = None,
                        compute: bool = False,
                        inline_weights: bool = False,
                        fp16_math: bool = False,
                        verbose: bool = True) -> str:
    if verbose:
        print(f"Loading ONNX model: {onnx_path}")
    if not compute:
        converter = GraphConverter(onnx_path, model_name, precision, expected_scale, verbose)
        shader = converter.convert()
    else:
        try:
            converter = ComputeGraphConverter(onnx_path, model_name, precision,
                                              expected_scale, verbose,
                                              inline_weights=inline_weights,
                                              fp16_math=fp16_math)
            shader = converter.convert()
        except ComputeUnsupported as e:
            if verbose:
                print(f"  Compute emitter not applicable ({e});")
                print("  falling back to per-4-channel fragment passes")
            converter = GraphConverter(onnx_path, model_name, precision, expected_scale, verbose)
            shader = converter.convert()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(shader, encoding="utf-8", newline="\n")
    if verbose:
        print(f"\n[OK] Shader saved to: {out}")
    return str(out)


def main():
    parser = argparse.ArgumentParser(
        description="Convert DIS ONNX models to mpv GLSL shaders",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tools/export_glsl.py --onnx model_x2.onnx --output shaders/model_x2.glsl --name MyModel

The scale (1x/2x/3x/4x) and hook (LUMA for 1-channel models, MAIN for RGB
models) are detected automatically from the ONNX graph.
""")
    parser.add_argument('--onnx', type=str, required=True, help='Path to ONNX model file')
    parser.add_argument('--output', '-o', type=str, required=True, help='Output path for GLSL shader')
    parser.add_argument('--name', type=str, default='DIS', help='Model name for shader comments')
    parser.add_argument('--scale', type=int, default=None, choices=[1, 2, 3, 4],
                        help='Optional: assert the model scale (auto-detected otherwise)')
    parser.add_argument('--precision', type=int, default=None,
                        help='Significant digits for weights (default: shortest '
                             'representation that round-trips in float32)')
    parser.add_argument('--compute', action='store_true',
                        help='Emit packed compute passes with an fp16 weights '
                             'texture: ~3.5x smaller file, but slower than the '
                             'default fragment passes under mpv (see module '
                             'docstring for measurements)')
    parser.add_argument('--inline-weights', action='store_true',
                        help='With --compute: embed weights as inline fp32 constants '
                             '(ArtCNN-style) instead of the fp16 //!TEXTURE data '
                             'block; d3d11 compiles the result extremely slowly')
    parser.add_argument('--fp16-math', action='store_true',
                        help='With --compute: use fp16 arithmetic types. Fastest '
                             'compute variant on vo=gpu-next with Vulkan, but '
                             'produces WRONG results on the d3d11 backend (mpv '
                             'Windows default)')
    args = parser.parse_args()

    print("=" * 60)
    print("DIS: ONNX to GLSL Shader Converter")
    print("=" * 60)

    try:
        out = export_onnx_to_glsl(
            onnx_path=args.onnx,
            output_path=args.output,
            model_name=args.name,
            precision=args.precision,
            expected_scale=args.scale,
            compute=args.compute,
            inline_weights=args.inline_weights,
            fp16_math=args.fp16_math,
        )
    except ConversionError as e:
        print(f"\nError: {e}")
        return 1

    print("\nTo use with mpv, add to mpv.conf:")
    print(f'  glsl-shaders="~~/shaders/{Path(out).name}"')
    print("\nNote: use vo=gpu-next, or vo=gpu with fbo-format=rgba16f")
    return 0


if __name__ == "__main__":
    exit(main())

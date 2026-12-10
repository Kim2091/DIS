"""
Validate a generated mpv GLSL shader against its source ONNX model.

Executes the shader's passes on the GPU with moderngl (OpenGL 4.3),
emulating the subset of mpv's user-shader environment that
tools/export_glsl.py emits (HOOK/BIND/SAVE/WIDTH/HEIGHT/COMPUTE
directives; NAME_raw/_mul/_pt/_size/_pos/_tex/_texOff macros), then
compares the result with ONNX Runtime on the same input.

Modes:
- Default: fp32 textures and fp32 math (the f16 arithmetic prelude is
  replaced with fp32), so the comparison isolates emitter logic. Strict
  tolerance (2e-4), or 1/255 for shaders whose weights are stored as fp16
  (--compute without --inline-weights).
- --fbo f16: every texture (HOOKED, saved feature maps, output) is rgba16f,
  as in mpv (vo=gpu-next, or vo=gpu with fbo-format=rgba16f).
- --fp16-math: keep the shader's f16 arithmetic prelude (shaders exported
  with --compute --fp16-math). OpenGL drivers usually do not support
  GL_EXT_shader_explicit_arithmetic_types_float16 (Mesa does not, as of
  26.3), so the validator then emulates it: every V4/M4 literal is rounded
  to fp16, and every accumulate, activation and bias load is rounded to
  fp16 with packHalf2x16. Products inside one 4x4 block are summed before
  rounding, so this slightly under-estimates real fp16 error. The report
  says whether native or emulated fp16 math ran.
- --image: feed a real frame (PNG etc.) instead of uniform noise, so
  activation ranges match real content. --crop WxH+X+Y takes a part of it.

DIS3 graphs with the stride-2 stem: their clean ONNX export needs even sizes,
so for odd inputs the ONNX reference runs on the edge-padded even size and is
cropped (what the PyTorch model does internally). Size expressions may use %.

Error report: max / mean absolute difference and PSNR (on [0, 1] values)
for the interior, and separately for the border band. The border width is
derived from the model's receptive field (the sum of the conv kernel radii,
plus one pixel, times the scale): inside it, mpv's clamp-to-edge sampling
(fragment) or out-of-range texelFetch (compute) and ONNX's zero padding
legitimately differ, so the border is reported but never fails the run.

Usage:
    python tools/validate_glsl.py --onnx model.onnx --glsl shader.glsl [--size 97x65]
    python tools/validate_glsl.py --onnx model.onnx --glsl shader.glsl \\
        --image frame.png --fbo f16 [--fp16-math]

GPU selection: --gl-backend egl --gl-device N picks an EGL device (run with
__EGL_VENDOR_LIBRARY_FILENAMES pointing at Mesa's 50_mesa.json to list only
Mesa devices). The renderer in use is always printed.

Requires: pip install moderngl onnxruntime numpy onnx (and Pillow for --image)
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from export_glsl import F16_PRELUDE, FP32_PRELUDE  # noqa: E402

VERTEX_SHADER = """#version 430
const vec2 verts[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() { gl_Position = vec4(verts[gl_VertexID], 0.0, 1.0); }
"""

# fp16 arithmetic emulated in fp32: values are rounded to half precision at
# the points rewritten by _emulate_fp16_math().
FP16_EMU_PRELUDE = """#define V4 vec4
#define M4 mat4
#define F float
vec4 r16(vec4 v) {
    return vec4(unpackHalf2x16(packHalf2x16(v.xy)), unpackHalf2x16(packHalf2x16(v.zw)));
}
"""

# Accumulator assignments in the compute emitter's output: acc[og] (weights
# texture variant) and resultN (inline variant).
_ACC_ASSIGN = re.compile(r"\b((?:acc\[\w+\]|result\d+)) (\+?=) ([^;]*);")
_CTOR_LITERALS = re.compile(r"\b(V4|M4)\(([^()]*)\)")
_FLOAT_LITERAL = re.compile(r"(?<![\w.])(\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)")

DEFAULT_TOL_FP32 = 2e-4
# With fp16 storage or math the output may not move by a full 8-bit code value.
DEFAULT_TOL_FP16 = 1.0 / 255.0

PROBE_F16_SHADER = """#version 430
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { float v[]; };
void main() {
#ifdef GL_EXT_shader_explicit_arithmetic_types_float16
    v[0] = 1.0;
#else
    v[0] = 0.0;
#endif
}
"""


def _emulate_fp16_math(body: str) -> Tuple[str, int]:
    def round_literal(m: re.Match) -> str:
        v = float(np.float16(float(m.group(1))))
        s = repr(v)
        return s if ("." in s or "e" in s) else s + ".0"

    def ctor(m: re.Match) -> str:
        return f"{m.group(1)}({_FLOAT_LITERAL.sub(round_literal, m.group(2))})"

    body = _CTOR_LITERALS.sub(ctor, body)

    def assign(m: re.Match) -> str:
        lhs, op, rhs = m.group(1), m.group(2), m.group(3)
        if op == "+=":
            return f"{lhs} = r16({lhs} + r16({rhs}));"
        return f"{lhs} = r16({rhs});"

    return _ACC_ASSIGN.subn(assign, body)


@dataclass
class ShaderPass:
    desc: str = ""
    hook: str = ""
    binds: List[str] = field(default_factory=list)
    save: Optional[str] = None
    width: Optional[str] = None
    height: Optional[str] = None
    compute: Optional[Tuple[int, int, int, int]] = None
    body: str = ""


@dataclass
class DataTexture:
    name: str = ""
    size: Tuple[int, int] = (0, 0)
    format: str = ""
    data: bytes = b""


def parse_shader(text: str) -> Tuple[List[ShaderPass], List[DataTexture]]:
    passes: List[ShaderPass] = []
    textures: List[DataTexture] = []
    cur = None
    body_lines: List[str] = []

    def finish():
        if isinstance(cur, ShaderPass):
            cur.body = "\n".join(body_lines).strip() + "\n"
            passes.append(cur)
        elif isinstance(cur, DataTexture):
            cur.data = bytes.fromhex("".join(l.strip() for l in body_lines))
            textures.append(cur)

    for line in text.splitlines():
        if line.startswith("//!DESC"):
            finish()
            cur = ShaderPass(desc=line[7:].strip())
            body_lines = []
        elif line.startswith("//!TEXTURE"):
            finish()
            cur = DataTexture(name=line[10:].strip())
            body_lines = []
        elif cur is None:
            continue
        elif line.startswith("//!HOOK"):
            cur.hook = line[7:].strip()
        elif line.startswith("//!BIND"):
            cur.binds.append(line[7:].strip())
        elif line.startswith("//!SAVE"):
            cur.save = line[7:].strip()
        elif line.startswith("//!WIDTH"):
            cur.width = line[8:].strip()
        elif line.startswith("//!HEIGHT"):
            cur.height = line[9:].strip()
        elif line.startswith("//!SIZE"):
            cur.size = tuple(int(v) for v in line[7:].split())
        elif line.startswith("//!FORMAT"):
            cur.format = line[9:].strip()
        elif line.startswith("//!COMPUTE"):
            cur.compute = tuple(int(v) for v in line[10:].split())
        elif line.startswith("//!"):
            pass  # COMPONENTS / WHEN / FILTER: not needed for validation
        else:
            body_lines.append(line)
    finish()
    return passes, textures


def eval_rpn(expr: Optional[str], hook_size: Tuple[int, int], default: int) -> int:
    """Evaluate an mpv RPN size expression like 'MAIN.w 4.0 *'."""
    if expr is None:
        return default
    w, h = hook_size
    stack: List[float] = []
    for tok in expr.split():
        if tok.endswith(".w"):
            stack.append(float(w))
        elif tok.endswith(".h"):
            stack.append(float(h))
        elif tok in ("*", "/", "+", "-", "%"):
            b, a = stack.pop(), stack.pop()
            ops = {"*": lambda: a * b, "/": lambda: a / b, "+": lambda: a + b,
                   "-": lambda: a - b, "%": lambda: math.fmod(a, b)}
            stack.append(ops[tok]())
        else:
            stack.append(float(tok))
    return int(round(stack[-1]))


def create_context(backend: Optional[str] = None, device: Optional[int] = None):
    import moderngl
    kwargs = {}
    if backend:
        kwargs["backend"] = backend
    if device is not None:
        kwargs["device_index"] = device
    return moderngl.create_standalone_context(require=430, **kwargs)


class ShaderRunner:
    def __init__(self, glsl_path: str, verbose: bool = True, fbo: str = "f32",
                 fp16_math: bool = False, ctx=None):
        import moderngl
        if fbo not in ("f32", "f16"):
            raise ValueError(f"fbo must be f32 or f16, not {fbo}")
        self.mgl = moderngl
        self.ctx = ctx if ctx is not None else create_context()
        self.verbose = verbose
        self.fbo = fbo
        self.fp16_math_mode = "off"
        text = Path(glsl_path).read_text(encoding="utf-8")
        if fp16_math:
            if F16_PRELUDE not in text:
                raise ValueError("--fp16-math: the shader has no fp16 arithmetic prelude "
                                 "(export it with --compute --fp16-math)")
            if self._native_f16():
                self.fp16_math_mode = "native"
            else:
                self.fp16_math_mode = "emulated"
                text = text.replace(F16_PRELUDE, FP16_EMU_PRELUDE)
        else:
            # fp32 fallback so validation isolates emitter logic.
            text = text.replace(F16_PRELUDE, FP32_PRELUDE)
        self.passes, self.data_textures = parse_shader(text)
        if not self.passes:
            raise ValueError("No passes found in shader")
        if self.fp16_math_mode == "emulated":
            total = 0
            for p in self.passes:
                p.body, n = _emulate_fp16_math(p.body)
                total += n
            if total == 0:
                raise ValueError("fp16 emulation found no accumulator statements to round; "
                                 "the emitter's output format changed")

    def _native_f16(self) -> bool:
        import struct
        prog = self.ctx.compute_shader(PROBE_F16_SHADER)
        buf = self.ctx.buffer(reserve=4)
        buf.bind_to_storage_buffer(0)
        prog.run(1)
        ok = struct.unpack("f", buf.read())[0] == 1.0
        buf.release()
        prog.release()
        return ok

    def _macros(self, names: List[str], out_size: Tuple[int, int]) -> str:
        lines = []
        data_names = {dt.name for dt in self.data_textures}
        for name in names:
            if name in data_names:
                # mpv exposes //!TEXTURE binds as the bare sampler only
                lines.append(f"uniform sampler2D {name};")
                continue
            lines.append(f"uniform sampler2D {name}_raw;")
            lines.append(f"uniform vec2 {name}_size;")
            lines.append(f"const float {name}_mul = 1.0;")
            lines.append(f"#define {name}_pt (vec2(1.0) / {name}_size)")
            lines.append(f"#define {name}_tex(p) ({name}_mul * texture({name}_raw, p))")
            lines.append(f"#define {name}_pos (gl_FragCoord.xy / vec2({out_size[0]}.0, {out_size[1]}.0))")
            lines.append(f"#define {name}_texOff(o) {name}_tex({name}_pos + {name}_pt * vec2(o))")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _bind(prog, binds: List[str], textures: Dict[str, object]) -> None:
        for i, b in enumerate(binds):
            if f"{b}_raw" in prog:
                prog[f"{b}_raw"].value = i
                textures[b].use(i)
            elif b in prog:  # //!TEXTURE data textures: bare sampler name
                prog[b].value = i
                textures[b].use(i)
            if f"{b}_size" in prog:
                tex = textures[b]
                prog[f"{b}_size"].value = (float(tex.width), float(tex.height))

    def run(self, hooked: np.ndarray) -> np.ndarray:
        """hooked: float32 HxWx4 input; returns float32 HxWx4 output of the
        final (unsaved) pass."""
        ctx = self.ctx
        h, w = hooked.shape[:2]
        f16 = self.fbo == "f16"
        dtype = "f2" if f16 else "f4"
        np_dtype = np.float16 if f16 else np.float32
        image_format = "rgba16f" if f16 else "rgba32f"

        def make_tex(width, height, data=None):
            tex = ctx.texture((width, height), 4, data=data, dtype=dtype)
            tex.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            return tex

        textures: Dict[str, object] = {
            "HOOKED": make_tex(w, h, np.ascontiguousarray(hooked, dtype=np_dtype).tobytes())
        }
        hook_name = self.passes[0].hook or "MAIN"
        textures[hook_name] = textures["HOOKED"]

        for dt in self.data_textures:
            if dt.format != "rgba16hf":
                raise ValueError(f"Unsupported //!TEXTURE format: {dt.format}")
            tex = ctx.texture(dt.size, 4, data=dt.data, dtype="f2")
            tex.filter = (self.mgl.NEAREST, self.mgl.NEAREST)
            tex.repeat_x = tex.repeat_y = False
            textures[dt.name] = tex

        result = None
        for p in self.passes:
            out_w = eval_rpn(p.width, (w, h), w)
            out_h = eval_rpn(p.height, (w, h), h)
            binds = list(dict.fromkeys(p.binds))
            for b in binds:
                if b not in textures:
                    raise ValueError(f"Pass '{p.desc}' binds unknown texture '{b}'")

            out_tex = make_tex(out_w, out_h)

            if p.compute:
                bw, bh, tw, th = p.compute
                src = (
                    "#version 430\n"
                    f"layout (local_size_x = {tw}, local_size_y = {th}) in;\n"
                    f"layout (binding = 0, {image_format}) uniform writeonly image2D out_image;\n"
                    + self._macros(binds, (out_w, out_h))
                    + p.body
                    + "\nvoid main() { hook(); }\n"
                )
                prog = ctx.compute_shader(src)
                self._bind(prog, binds, textures)
                out_tex.bind_to_image(0, read=False, write=True)
                prog.run(math.ceil(out_w / bw), math.ceil(out_h / bh), 1)
            else:
                src = (
                    "#version 430\n"
                    "out vec4 out_color;\n"
                    + self._macros(binds, (out_w, out_h))
                    + p.body
                    + "\nvoid main() { out_color = hook(); }\n"
                )
                prog = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=src)
                self._bind(prog, binds, textures)
                fbo = ctx.framebuffer(color_attachments=[out_tex])
                fbo.use()
                vao = ctx.vertex_array(prog, [])
                vao.render(self.mgl.TRIANGLES, vertices=3)
                fbo.release()

            ctx.memory_barrier()

            if p.save:
                if p.save in textures:
                    textures[p.save].release()
                textures[p.save] = out_tex
            else:
                result = out_tex

            if self.verbose:
                kind = "compute" if p.compute else "fragment"
                print(f"  [{kind}] {p.desc}: {out_w}x{out_h}"
                      + (f" -> {p.save}" if p.save else " -> OUTPUT"))

        if result is None:
            raise ValueError("Shader has no output pass (every pass has //!SAVE)")
        data = np.frombuffer(result.read(), dtype=np_dtype).reshape(result.height, result.width, 4)
        return data.astype(np.float32)


def receptive_radius(onnx_path: str) -> int:
    """Sum of the conv kernel radii along the graph (an upper bound for a
    plain stack), in input pixels.

    Convs behind a stride-2 stem (DIS3) run at half resolution, so their
    radius counts twice; a strided conv counts its larger side (a 6x6 conv
    with padding 2 reaches 3 pixels)."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(onnx_path)
    inits = {i.name: i for i in model.graph.initializer}
    radius = 0
    stride = {model.graph.input[0].name: 1}  # input pixels per texel of a tensor
    for node in model.graph.node:
        known = [stride[i] for i in node.input if i in stride]
        step = known[0] if known else 1
        if node.op_type == "DepthToSpace":
            step = max(1, step // int(onnx.helper.get_attribute_value(
                next(a for a in node.attribute if a.name == "blocksize"))))
        if node.op_type == "Conv":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            kernel = attrs.get("kernel_shape")
            if kernel is None and node.input[1] in inits:
                kernel = numpy_helper.to_array(inits[node.input[1]]).shape[2:]
            if kernel is None:
                kernel = (3, 3)
            dil = attrs.get("dilations", [1] * len(kernel))
            strides = attrs.get("strides", [1] * len(kernel))
            if list(strides) == [1] * len(kernel):
                radius += max((int(k) - 1) // 2 * int(d) for k, d in zip(kernel, dil)) * step
            else:
                pads = attrs.get("pads", [0] * 2 * len(kernel))
                radius += max(max(int(pd), int(k) - 1 - int(pd))
                              for k, pd in zip(kernel, pads)) * step
                step *= int(strides[0])
        for o in node.output:
            stride[o] = step
    return radius


def needs_even_size(onnx_path: str) -> bool:
    """True for graphs with a stride-2 stem (DIS3): their ONNX export has no
    pad/crop, so odd sizes are compared through an edge-padded input."""
    import onnx
    model = onnx.load(onnx_path)
    for node in model.graph.node:
        if node.op_type == "Conv":
            for a in node.attribute:
                if a.name == "strides" and any(int(v) != 1 for v in a.ints):
                    return True
    return False


def error_stats(ref: np.ndarray, got: np.ndarray) -> Dict[str, float]:
    d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    mse = float(np.mean(d * d))
    return {
        "max": float(d.max()),
        "mean": float(d.mean()),
        "psnr": float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse),
        "count": int(d.size),
    }


def _fmt(s: Dict[str, float]) -> str:
    psnr = "inf" if math.isinf(s["psnr"]) else f"{s['psnr']:.2f} dB"
    return (f"max {s['max']:.3e} ({s['max'] * 255:.3f}/255), "
            f"mean {s['mean']:.3e} ({s['mean'] * 255:.4f}/255), PSNR {psnr}")


def load_image(path: str, channels: int, crop: Optional[str] = None) -> np.ndarray:
    from PIL import Image
    img = Image.open(path)
    img = img.convert("L" if channels == 1 else "RGB")
    if crop:
        m = re.match(r"(\d+)x(\d+)\+(\d+)\+(\d+)$", crop)
        if not m:
            raise ValueError("--crop must be WxH+X+Y, e.g. 256x192+100+80")
        cw, ch, cx, cy = (int(v) for v in m.groups())
        if cx + cw > img.width or cy + ch > img.height:
            raise ValueError(f"--crop {crop} is outside the {img.width}x{img.height} image")
        img = img.crop((cx, cy, cx + cw, cy + ch))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return np.ascontiguousarray(arr)


def validate(onnx_path: str, glsl_path: str, size: Tuple[int, int] = (97, 65),
             seed: int = 0, tol: Optional[float] = None, verbose: bool = True,
             fbo: str = "f32", fp16_math: bool = False, image: Optional[str] = None,
             crop: Optional[str] = None, gl_backend: Optional[str] = None,
             gl_device: Optional[int] = None) -> Tuple[bool, Dict[str, object]]:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    in_ch = inp.shape[1]
    if in_ch not in (1, 3):
        raise ValueError(f"Unsupported input channels: {in_ch}")

    if image:
        img = load_image(image, in_ch, crop)
        source = f"image {Path(image).name}" + (f" crop {crop}" if crop else "")
    else:
        w, h = size
        img = np.random.default_rng(seed).random((h, w, in_ch), dtype=np.float32)
        source = f"uniform noise, seed {seed}"
    h, w = img.shape[:2]
    if fbo == "f16":
        # mpv's HOOKED texture is rgba16f too: give ONNX the same input values
        img = img.astype(np.float16).astype(np.float32)

    # ONNX reference (clamped like the shader output)
    x = img.transpose(2, 0, 1)[None]
    padded = needs_even_size(onnx_path) and (h % 2 or w % 2)
    if padded:
        # the DIS3 model pads odd sizes by edge replication and crops; its
        # clean ONNX export needs even sizes, so do the same here
        x = np.pad(x, ((0, 0), (0, 0), (0, h % 2), (0, w % 2)), mode="edge")
    if "float16" in inp.type:
        x = x.astype(np.float16)
    ref = sess.run(None, {inp.name: x})[0][0].astype(np.float32)
    ref = np.clip(ref.transpose(1, 2, 0), 0.0, 1.0)
    scale = ref.shape[0] // x.shape[2]
    if padded:
        ref = ref[:h * scale, :w * scale]

    hooked = np.zeros((h, w, 4), dtype=np.float32)
    hooked[..., :in_ch] = img
    hooked[..., 3] = 1.0
    ctx = create_context(gl_backend, gl_device)
    renderer = ctx.info.get("GL_RENDERER", "?")
    runner = ShaderRunner(glsl_path, verbose=verbose, fbo=fbo, fp16_math=fp16_math, ctx=ctx)
    if verbose:
        print(f"Running shader: {glsl_path}")
        print(f"  GL renderer: {renderer}")
    out = runner.run(hooked)

    if out.shape[:2] != ref.shape[:2]:
        print(f"FAIL: output size {out.shape[1]}x{out.shape[0]} != "
              f"expected {ref.shape[1]}x{ref.shape[0]}")
        return False, {}

    got = out[..., :in_ch]

    # Border band: OOB fetch semantics vs zero-padding legitimately differ
    # within the receptive field of the image edge.
    radius = receptive_radius(onnx_path)
    c = (radius + 1) * scale
    if ref.shape[0] <= 2 * c or ref.shape[1] <= 2 * c:
        raise ValueError(f"Input {w}x{h} is too small for the {c}-pixel border band "
                         f"(receptive radius {radius}); use a larger --size or image")
    interior = error_stats(ref[c:-c, c:-c], got[c:-c, c:-c])
    band = np.ones(ref.shape[:2], dtype=bool)
    band[c:-c, c:-c] = False
    border = error_stats(ref[band], got[band])

    # --compute shaders without --inline-weights store weights as fp16
    fp16_weights = any(dt.format == "rgba16hf" for dt in runner.data_textures)
    if not image and (fbo == "f16" or fp16_math):
        print("Note: uniform noise drives the activations far beyond real content "
              "(about 7x on DIS2), which inflates fp16 error; use --image for fp16 checks.")
    if tol is None:
        exact = fbo == "f32" and not fp16_math and not fp16_weights
        tol = DEFAULT_TOL_FP32 if exact else DEFAULT_TOL_FP16
    ok = interior["max"] <= tol
    math_desc = {"off": "fp32", "native": "fp16 (native)",
                 "emulated": "fp16 (emulated: this driver lacks the extension)"}[runner.fp16_math_mode]
    weights_desc = "fp16 weights texture" if fp16_weights else "inline fp32 weights"
    print(f"Input: {source}, {w}x{h}; textures {fbo}, math {math_desc}, {weights_desc}; "
          f"renderer {renderer}"
          + ("; ONNX reference on the edge-padded even size, cropped" if padded else ""))
    print(f"  interior {ref.shape[1] - 2 * c}x{ref.shape[0] - 2 * c}: {_fmt(interior)}")
    print(f"  border band {c} px (receptive radius {radius} x scale {scale}, plus margin): "
          f"{_fmt(border)}  [not checked]")
    print(f"{'PASS' if ok else 'FAIL'}: interior max diff {interior['max']:.3e} "
          f"{'<=' if ok else '>'} tol {tol:.3e}")
    return ok, {"interior": interior, "border": border, "border_px": c,
                "renderer": renderer, "fp16_math": runner.fp16_math_mode}


def main():
    parser = argparse.ArgumentParser(description="Validate GLSL shader against ONNX model")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--glsl", required=True)
    parser.add_argument("--size", default="97x65",
                        help="Noise input size WxH (default 97x65); ignored with --image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image", help="Feed this image (PNG etc.) instead of noise")
    parser.add_argument("--crop", help="With --image: use the WxH+X+Y part of it")
    parser.add_argument("--fbo", choices=["f32", "f16"], default="f32",
                        help="Texture format for HOOKED, saved feature maps and the output: "
                             "f32 (default, isolates emitter logic) or f16 (what mpv uses)")
    parser.add_argument("--fp16-math", action="store_true",
                        help="Keep the shader's fp16 arithmetic prelude (native if the driver "
                             "supports it, emulated otherwise)")
    parser.add_argument("--tol", type=float, default=None,
                        help=f"Max interior difference (default {DEFAULT_TOL_FP32:g} for f32 "
                             f"textures, math and weights; 1/255 with --fbo f16, --fp16-math "
                             f"or an fp16 weights texture)")
    parser.add_argument("--gl-backend", help="moderngl backend, e.g. egl")
    parser.add_argument("--gl-device", type=int, help="EGL device index (with --gl-backend egl)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    m = re.match(r"(\d+)x(\d+)$", args.size)
    if not m:
        raise ValueError("--size must be WxH, e.g. 97x65")
    if args.crop and not args.image:
        parser.error("--crop needs --image")
    ok, _ = validate(args.onnx, args.glsl, (int(m.group(1)), int(m.group(2))),
                     seed=args.seed, tol=args.tol, verbose=not args.quiet,
                     fbo=args.fbo, fp16_math=args.fp16_math, image=args.image,
                     crop=args.crop, gl_backend=args.gl_backend, gl_device=args.gl_device)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

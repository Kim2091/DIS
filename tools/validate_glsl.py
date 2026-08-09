"""
Validate a generated mpv GLSL shader against its source ONNX model.

Executes the shader's passes on the GPU with moderngl (OpenGL 4.3),
emulating the subset of mpv's user-shader environment that
tools/export_glsl.py emits (HOOK/BIND/SAVE/WIDTH/HEIGHT/COMPUTE
directives; NAME_raw/_mul/_pt/_size/_pos/_tex/_texOff macros), then
compares the result with ONNX Runtime on the same input.

The f16 arithmetic prelude is replaced with fp32 so the comparison
isolates emitter logic from fp16 rounding; running at half precision in
mpv is a runtime choice with its own (documented, benign) error.

Borders are cropped before comparison: at image edges the shader's
out-of-bounds texel fetches (zero / clamp-to-edge) and PyTorch's zero
padding may legitimately differ.

Usage:
    python tools/validate_glsl.py --onnx model.onnx --glsl shader.glsl [--size 97x65]

Requires: pip install moderngl onnxruntime numpy onnx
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
        elif tok in ("*", "/", "+", "-"):
            b, a = stack.pop(), stack.pop()
            stack.append({"*": a * b, "/": a / b, "+": a + b, "-": a - b}[tok])
        else:
            stack.append(float(tok))
    return int(round(stack[-1]))


class ShaderRunner:
    def __init__(self, glsl_path: str, verbose: bool = True):
        import moderngl
        self.mgl = moderngl
        self.ctx = moderngl.create_standalone_context(require=430)
        self.verbose = verbose
        text = Path(glsl_path).read_text(encoding="utf-8")
        # Force the fp32 fallback so validation isolates emitter logic.
        text = text.replace(F16_PRELUDE, FP32_PRELUDE)
        self.passes, self.data_textures = parse_shader(text)
        if not self.passes:
            raise ValueError("No passes found in shader")

    def _macros(self, names: List[str], out_size: Tuple[int, int]) -> str:
        lines = []
        data_names = {dt.name for dt in self.data_textures}
        for i, name in enumerate(names):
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

        def make_tex(width, height, data=None):
            tex = ctx.texture((width, height), 4, data=data, dtype="f4")
            tex.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            return tex

        textures: Dict[str, object] = {
            "HOOKED": make_tex(w, h, np.ascontiguousarray(hooked, dtype=np.float32).tobytes())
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
                    "layout (binding = 0, rgba32f) uniform writeonly image2D out_image;\n"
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
        data = np.frombuffer(result.read(), dtype=np.float32).reshape(result.height, result.width, 4)
        return data


def validate(onnx_path: str, glsl_path: str, size: Tuple[int, int],
             seed: int = 0, tol: float = 2e-4, verbose: bool = True) -> bool:
    import onnxruntime as ort

    w, h = size
    rng = np.random.default_rng(seed)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_ch = sess.get_inputs()[0].shape[1]
    if in_ch not in (1, 3):
        raise ValueError(f"Unsupported input channels: {in_ch}")

    img = rng.random((h, w, in_ch), dtype=np.float32)

    # ONNX reference (clamped like the shader output)
    x = img.transpose(2, 0, 1)[None]
    ref = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    ref = np.clip(ref.transpose(1, 2, 0), 0.0, 1.0)
    scale = ref.shape[0] // h

    # Shader run: HOOKED as HxWx4
    hooked = np.zeros((h, w, 4), dtype=np.float32)
    hooked[..., :in_ch] = img
    hooked[..., 3] = 1.0
    if verbose:
        print(f"Running shader: {glsl_path}")
    out = ShaderRunner(glsl_path, verbose=verbose).run(hooked)

    if out.shape[:2] != ref.shape[:2]:
        print(f"FAIL: output size {out.shape[1]}x{out.shape[0]} != "
              f"expected {ref.shape[1]}x{ref.shape[0]}")
        return False

    got = out[..., :in_ch]

    # Crop borders: OOB fetch semantics vs zero-padding legitimately differ.
    c = 16 * scale
    if ref.shape[0] <= 2 * c or ref.shape[1] <= 2 * c:
        raise ValueError("Test image too small for border crop")
    ref_i, got_i = ref[c:-c, c:-c], got[c:-c, c:-c]

    max_diff = float(np.max(np.abs(ref_i - got_i)))
    mean_diff = float(np.mean(np.abs(ref_i - got_i)))
    ok = max_diff <= tol
    status = "PASS" if ok else "FAIL"
    print(f"{status}: max diff {max_diff:.3e}, mean diff {mean_diff:.3e} "
          f"(interior {ref_i.shape[1]}x{ref_i.shape[0]}, tol {tol:.0e})")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Validate GLSL shader against ONNX model")
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--glsl", required=True)
    parser.add_argument("--size", default="97x65", help="Input size WxH (default 97x65)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tol", type=float, default=2e-4)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    m = re.match(r"(\d+)x(\d+)$", args.size)
    if not m:
        raise ValueError("--size must be WxH, e.g. 97x65")
    ok = validate(args.onnx, args.glsl, (int(m.group(1)), int(m.group(2))),
                  seed=args.seed, tol=args.tol, verbose=not args.quiet)
    return 0 if ok else 1


if __name__ == "__main__":
    exit(main())

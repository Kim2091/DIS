# Tools

Utility scripts for DIS model conversion and export.

## export_onnx.py

Converts PyTorch models to ONNX format.

```bash
python tools/export_onnx.py pretrained_models/model.safetensors model.onnx --model balanced --scale 4
```

Arguments:
- `input`: Path to input weights (.safetensors or .pth)
- `output`: Path to output ONNX file
- `--model`: Model variant (e.g., `fast`, `balanced`)
- `--scale`: Upscaling factor (1, 2, 3, or 4)
- `--fp16`: Export in FP16 precision
- `--validate`: Validate exported model against PyTorch
- `--no-simplify`: Skip ONNX graph simplification

## fuse_dis2.py

Fuses a trained DIS2 checkpoint (training form, with reparameterization
branches) into the plain-conv deploy form, and optionally exports ONNX.

```bash
# Fuse to a deploy checkpoint
python tools/fuse_dis2.py trained.safetensors fused.safetensors

# Fuse and export ONNX (TensorRT / export_glsl.py ready)
python tools/fuse_dis2.py trained.safetensors fused.onnx --fp16
```

The input channels, feature width, number of body convs, depth multiplier
and scale are read from the checkpoint, so any traiNNer-redux
`dis2_fast` / `dis2_balanced` config works without flags.

Arguments:
- `--scale`, `--in-channels`, `--num-features`, `--num-convs`: optional
  checks; the tool stops if the checkpoint does not match
- `--out-channels`: output channels when they differ from the input
  channels (the scale is then derived from the tail)
- `--legacy-tail-identity`: only for checkpoints trained with this repo's
  old `models/dis2_arch.py`, whose tail had an identity branch when the
  feature width equalled `out_channels * scale^2` (48f at 4x RGB)
- `--fp16`: FP16 ONNX export
- `--opset`: ONNX opset (default 17)
- `--model`: ignored, accepted so old command lines keep working

The fused model computes the same function as the training form and as
traiNNer-redux's own `switch_to_deploy()` (checked by
`tests/test_fuse_dis2.py`, max difference below 1e-4).

## fuse_dis3.py

Fuses a trained DIS3 checkpoint into its deploy form and optionally exports
ONNX. The input channels, feature width, body convs, unshuffle stem,
learned base and scale are read from the checkpoint.

```bash
python tools/fuse_dis3.py trained.safetensors fused.onnx
python tools/fuse_dis3.py trained.safetensors fused_any_size.onnx --odd-sizes
```

Arguments:
- `--in-channels`, `--out-channels`: when the checkpoint is ambiguous or the
  output channels differ from the input
- `--scale`, `--num-features`, `--num-convs`: optional checks
- `--no-long-skip`: the model was trained with `long_skip: false` (the skip
  has no weights, so it cannot be read from the checkpoint)
- `--odd-sizes`: ONNX with an edge pad to even size and a crop, for TensorRT
  and ONNX Runtime. Not for `export_glsl.py`, which needs the plain graph and
  handles odd sizes itself. No effect without the unshuffle stem.
- `--fp16`, `--opset`: as for `fuse_dis2.py`

With the unshuffle stem the deploy graph starts with one 6x6 stride-2 conv
(the pixel-unshuffle and the first 3x3 conv folded together, exact), so it
holds only Conv, PRelu, Add and DepthToSpace (plus Resize for the bilinear
base at 2x and up). `tests/test_fuse_dis3.py` checks it against
traiNNer-redux's `switch_to_deploy()` and ONNX Runtime at even and odd sizes.

## export_glsl.py

Converts ONNX models to mpv-compatible GLSL shaders. Works for all DIS and
DIS2 scales (1x, 2x, 3x, 4x), both the regular and depthwise
(`use_depthwise`) DIS variants, and FP16 or FP32 exports. The converter
walks the ONNX graph directly, so the scale and hook point are detected
automatically:

- 3-channel (RGB) models hook `MAIN`
- 1-channel models hook `LUMA`

```bash
python tools/export_glsl.py --onnx 1x-SwatKats_DIS_Balanced_fp16.onnx --output exports/1x-SwatKats_DIS_Balanced_fp16.glsl --name SwatKats
```

Arguments:
- `--onnx`: Path to the ONNX model (from `export_onnx.py` or `fuse_dis2.py`;
  any opset from 11 up that exports PixelShuffle as `DepthToSpace`)
- `--output`: Output path for the GLSL shader
- `--name`: Model name for shader comments
- `--scale`: Optional; checks the expected scale against what the graph contains
- `--precision`: Significant digits for inline weights (default: the shortest
  form that round-trips in float32, so the weights are exact)
- `--compute`: One compute pass per layer instead of one fragment pass per 4
  output channels, with the weights in an fp16 `//!TEXTURE` block. About 3.5x
  smaller file, but slower than the default fragment shader under mpv (see
  the measurements in the `export_glsl.py` docstring). Graphs the packed
  layout cannot hold (DIS at 2x-4x) fall back to fragment passes.
- `--inline-weights`: With `--compute`: weights as inline fp32 constants
  (ArtCNN-style) instead of the fp16 texture. mpv's d3d11 backend takes about
  a minute to compile the result.
- `--fp16-math`: With `--compute`: fp16 arithmetic. Fastest compute variant on
  `vo=gpu-next` with Vulkan, but gives WRONG results on mpv's d3d11 backend
  (the Windows default). On the disbleed model it costs about 0.36/255 mean
  and up to 8.5/255 max error against ONNX on a real frame (see
  `validate_glsl.py` below), against 0.04/255 mean, 0.34/255 max with fp32 math.

DIS3 models with the unshuffle stem convert with both emitters: the stem
and body run as half-resolution passes (`//!WIDTH HOOKED.w HOOKED.w 2 % + 2 /`,
which is exactly ceil(W/2), so odd sizes work), and the last pass shuffles
back to the output resolution and adds the residual. Odd sizes replicate
the last row or column, like the model's own pad-to-even.

Supported ONNX ops: Conv (stride 1, same padding, regular or depthwise; or
the DIS3 stride-2 stem on the input), PRelu, Relu, Add, DepthToSpace, Resize (bilinear global residual only),
Constant, Identity, Cast. Activations are fused after a Conv, a Conv + Add
(either order) or a DepthToSpace. Anything else stops with an error that
names the node; NaN/Inf weights and a Resize that the shader cannot
reproduce (align_corners, a factor other than the model's scale) are errors
too, and a bicubic Resize converts with a warning, because the shader
samples it bilinearly.

**mpv requirements:** the intermediate feature maps contain negative values,
so the shader needs float FBOs. Use `vo=gpu-next` (recommended), or `vo=gpu`
with `fbo-format=rgba16f`. With the default unorm FBOs on `vo=gpu`, features
get clamped and quality silently degrades.

Known limitation (fragment shader, the default): convolution borders use
clamp-to-edge sampling instead of the zero padding ONNX uses, so the
outermost pixels (up to the receptive radius, 12 pixels for DIS2 Fast
32f/10 at 1x) differ from ONNX inference. This is inherent to mpv hook
shaders (ArtCNN/FSRCNNX behave the same way). Compute shaders read outside
the image with `texelFetch`, which returns zero on d3d11 and in practice on
NVIDIA and AMD (their border matches ONNX in the validator), but is
undefined by the OpenGL/Vulkan specs.

## validate_glsl.py

Runs a generated shader on the GPU (OpenGL 4.3 through moderngl, emulating
mpv's user-shader environment) and compares it with ONNX Runtime on the
same input.

```bash
# Emitter logic check: fp32 textures and math, noise input
python tools/validate_glsl.py --onnx model.onnx --glsl model.glsl

# What mpv does: rgba16f textures, on a real frame
python tools/validate_glsl.py --onnx model.onnx --glsl model.glsl --image frame.png --fbo f16

# A --compute --fp16-math shader, on part of a frame
python tools/validate_glsl.py --onnx model.onnx --glsl model_fp16.glsl \
    --image frame.png --crop 256x192+200+150 --fbo f16 --fp16-math
```

Arguments:
- `--size WxH`: noise input size (default 97x65, which exercises partial
  compute workgroups)
- `--image`, `--crop WxH+X+Y`: feed a real frame (or part of it) instead of
  noise. Use this for fp16 checks: noise drives the activations far beyond
  real content (about 7x on DIS2) and inflates fp16 error.
- `--fbo f16`: every texture is rgba16f, as in mpv (default f32)
- `--fp16-math`: keep the shader's fp16 arithmetic. Mesa's OpenGL drivers do
  not support `GL_EXT_shader_explicit_arithmetic_types_float16`, so there the
  validator emulates it (constants and every accumulate and activation
  rounded to fp16); the report says whether native or emulated math ran.
- `--tol`: maximum interior error (default 2e-4; 1/255 with `--fbo f16`,
  `--fp16-math` or an fp16 weights texture)
- `--gl-backend egl --gl-device N`: pick the GPU. With
  `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`
  only Mesa devices are listed. The renderer in use is always printed.

The report gives max and mean error and PSNR for the interior, and
separately for the border band (the receptive radius plus one pixel, times
the scale), where clamp-to-edge or out-of-range fetches and ONNX's zero
padding legitimately differ. Only the interior decides PASS/FAIL.

For DIS3 stem graphs the ONNX reference for an odd input size runs on the
edge-padded even size and is cropped, as the PyTorch model does.

Tests for these tools are in `tests/` (`python tests/test_fuse_dis2.py`,
`tests/test_fuse_dis3.py`,
`tests/test_export_glsl.py`, `tests/test_validate_glsl.py`; the GPU parts run
when `DIS_TEST_GL_DEVICE` is set to an EGL device index).

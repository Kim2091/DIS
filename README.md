# DIS

DIS (Direct Image Supersampling) is a lightweight image super-resolution architecture optimized for speed and real-time inference. It has support for PyTorch, ONNX, and TensorRT.

This is the inference and ONNX conversion code. To train a model, you'll want to use [traiNNer-redux](https://github.com/Kim2091/traiNNer-redux-1).

## Getting Started

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Kim2091/DIS
    ```

2.  **Install PyTorch with CUDA**:
    Follow the instructions at [pytorch.org](https://pytorch.org/get-started/locally/).

3.  **Install required packages**:
    ```bash
    pip install -r requirements.txt
    ```

## Model Variants

| Variant | Parameters (2x) | Description |
|---------|-----------|-------------|
| `DIS_Balanced` | ~269K | Balance of speed and quality |
| `DIS_Fast` | ~195K | Fastest, recommended |

## DIS2 (experimental)

DIS2 is a reparameterized successor to DIS: it trains with multi-branch
ECB blocks (RepVGG/ECBSR-style) that collapse into a **plain stack of 3x3
convs** for inference, and keeps all convolutions at low resolution
(DIS ran its tail conv at output resolution). Same op set as DIS
(Conv/PReLU/Add/PixelShuffle/Resize), so TensorRT, ONNX, and the GLSL
converter work unchanged on the fused model.

| Variant (2x) | MACs / LR pixel | Deploy params | vs DIS |
|---------|-----------------|--------|--------|
| `DIS2_Fast` (32f, 10 body convs) | ~96K | ~97K | ~2x fewer MACs than DIS_Fast |
| `DIS2_Balanced` (32f, 16 body convs) | ~152K | ~153K | ~1.8x fewer MACs than DIS_Balanced |

These are the traiNNer-redux defaults (`num_features: 32`, `num_convs: 10`
or `16`, `depth_multiplier: 4`). Width and depth are config options, so
check your own model's numbers. At 1x (for example a restoration model)
the tail is 32->3, so Fast is ~94K MACs and ~95K params.

Train with `type: dis2_fast` / `type: dis2_balanced` in traiNNer-redux
(its `traiNNer/archs/dis2_arch.py` is the authoritative copy; this repo's
`models/dis2_arch.py` is kept identical apart from the registry import),
then fuse for release:

```bash
python tools/fuse_dis2.py trained.safetensors fused.onnx --fp16
```

The fuse tool reads the input channels, feature width, number of body
convs, depth multiplier and scale from the checkpoint, so no model flags
are needed.

The training-form checkpoint is ~4x larger than the fused one; always ship
the fused version.

## DIS3 (experimental, untrained)

DIS3 keeps DIS2's rep blocks and plain deploy graph and adds switches aimed
at faster mpv shaders and TensorRT. No DIS3 model has been trained yet; the
presets below are the arms of a planned ablation, not recommendations.

- **Pixel-unshuffle stem** (`unshuffle`): head, body and tail run at half
  resolution on 4x the input channels, then shuffle back before the global
  residual. Each body conv costs a quarter of a full-resolution one, and the
  receptive field doubles. Aimed at 1x restoration.
- **Long skip** (`long_skip`): the head output is added after the last body
  activation. No extra MACs.
- **Learned base** (`learned_base`, scale > 1): a conv from the input to the
  sub-pixels, initialised to bilinear, instead of the fixed bilinear base.
- **Fused-kernel training** (`fused_train`, on by default): each rep block
  trains as one conv whose kernel is computed from its branches. Same
  outputs and gradients, 2-10x faster training steps on CPU.

| Preset | Layout | Scale | MACs / output pixel | Deploy params |
|--------|--------|-------|---------------------|---------------|
| `dis3_u24` | unshuffle, 24f, 5 body convs | 1x | 7.8K | 31K |
| `dis3_u32` | unshuffle, 32f, 10 body convs | 1x | 24.8K | 100K |
| `dis3_u48` | unshuffle, 48f, 10 body convs | 1x | 54.4K | 219K |
| `dis3_u64` | unshuffle, 64f, 8 body convs | 1x | 77.2K | 310K |
| `dis3_f32` | full res, 32f, 10 body convs (DIS2 Fast shape) | 1x | 93.9K | 95K |
| `dis3_s` | full res, 16f, 3 body convs | 1x / 2x | 7.8K / 2.3K (9.1K per LR px) | 7.9K / 9.2K |
| `dis3_m` | full res, 24f, 12 body convs | 2x | 16.4K (65.4K per LR px) | 66K |

Train with `type: dis3_u48` etc. in traiNNer-redux (its
`traiNNer/archs/dis3_arch.py` is the authoritative copy; `models/dis3_arch.py`
here is identical apart from the registry import), then fuse:

```bash
python tools/fuse_dis3.py trained.safetensors fused.onnx
python tools/export_glsl.py --onnx fused.onnx --output dis3.glsl --name DIS3
```

The deploy graph folds the unshuffle and the first conv into one 6x6
stride-2 conv (torch would export PixelUnshuffle as a Reshape/Transpose
chain). That ONNX needs even width and height, which 4:2:0 video always has;
`--odd-sizes` adds a pad and crop for TensorRT or ONNX Runtime. The GLSL
shader handles odd sizes on its own. The long skip has no weights, so the
fuse tool assumes it is on; pass `--no-long-skip` for a model trained
without it.

## Benchmarks

**Configuration**: 2x upscale, 720p, FP16 with TensorRT, 2 streams

| Model | FPS | PSNR (BHI100) | SSIM (BHI100) | Notes |
|-------|-----|---------------|---------------|-------|
| DIS_Balanced | 100 | 27.44 | 0.898 | Slightly behind Compact, faster |
| DIS_Fast | 137 | 27.27 | 0.895 | On par with ArtCNN R8F48, 2x faster |
| ArtCNN R8F48 | 86 | 27.25 | 0.897 | Reference model |
| Compact | 78 | 27.59 | 0.90 | Reference model |


## Usage

### Command-Line Usage

**Image upscaling (PyTorch)**:
```bash
python inference.py --input lr.png --output sr.png --scale 4 --fp16
```

**ONNX inference**:
```bash
python inference.py --input lr.png --output sr.png --model model.onnx --backend onnx
```

**Benchmark**:
```bash
python inference.py --benchmark --scale 4 --fp16
```

## Tools

Utility scripts are located in the `tools/` directory.

**Convert PyTorch model to ONNX**:
```bash
python tools/export_onnx.py --model pretrained_models/model.pth --output model.onnx
```
-   `--dynamic`: Create a model that supports various input sizes.
-   `--fp16`: Convert the model to FP16 for a speed boost.

**Convert ONNX model to an mpv GLSL shader**:
```bash
python tools/export_glsl.py --onnx model.onnx --output model.glsl --name MyModel
```
Supports all scales (1x-4x); the scale and hook point (RGB → `MAIN`, single-channel → `LUMA`) are detected automatically from the ONNX graph. Requires float FBOs in mpv: use `vo=gpu-next`, or `vo=gpu` with `fbo-format=rgba16f`. See [tools/README.md](tools/README.md) for details.

## TensorRT

The easiest way to use this model with TensorRT is through [Vapourkit](https://github.com/Kim2091/vapourkit) or [VideoJaNai](https://github.com/the-database/VideoJaNai).

Alternatively you can convert to TensorRT manually:

```bash
# Dynamic shapes
trtexec --onnx=model_fp16.onnx \
    --minShapes=input:1x3x64x64 \
    --optShapes=input:1x3x256x256 \
    --maxShapes=input:1x3x1024x1024 \
    --saveEngine=model_dynamic.engine \
    --fp16
```



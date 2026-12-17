# CapPhenoFormer

CapPhenoFormer performs RGB-D instance segmentation, four-endpoint localization,
endpoint visibility prediction, and mushroom cap trait measurement. The RGB
encoder is DINOv3 ViT-B/16 and the depth encoder is DINOv3 ViT-S+/16. WDG fuses
RGB and depth features; ACAE exchanges region and endpoint representations.

## Installation

Use Linux with a CUDA-capable GPU, a matching CUDA toolkit, and a C++ compiler.
Create a Python environment and install compatible PyTorch and TorchVision
packages using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).
Then run the following commands from the project root:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation \
  'git+https://github.com/facebookresearch/detectron2.git'

cd mask2former/modeling/pixel_decoder/ops
python setup.py build install
cd ../../../..

git clone https://github.com/facebookresearch/dinov3.git external/dinov3
```

Obtain the ViT-B/16 and ViT-S+/16 pretrained weights from the
[official DINOv3 project](https://github.com/facebookresearch/dinov3) and place
them in `weights/`. The corresponding architecture names are `dinov3_vitb16`
and `dinov3_vits16plus`.

## Data preparation

Prepare aligned RGB images, depth images, and COCO annotations:

```text
data/
  train/
    rgb/
    depth/
    annotations/
  val/
    rgb/
    depth/
    annotations/
  test/
    rgb/
    depth/
    annotations/
```

Each annotation file contains one image and its cap instances. RGB and depth
files share a stem, for example `sample.jpg` and `sample.png`. Training and
perception evaluation use single-channel PNG depth in millimetres. Image IDs
and filenames must be unique within each split. The default input size is
1024 × 900 pixels; use `--image-width` and `--image-height` for another prepared
size. See [data format](docs/DATA_FORMAT.md) for required fields.

## Training

Initialize from the two pretrained encoders and train the task heads:

```bash
python train.py \
  --data-root data \
  --dino-repo external/dinov3 \
  --rgb-weights weights/rgb_b.pth \
  --depth-weights weights/depth_splus.pth \
  --stage1-iters 0 \
  --run-name demo
```

Runs are saved under `output/<run-name>/`. Add `--resume` to continue a run
with the same settings. WDG and ACAE are enabled by default; `--no-wdg` and
`--no-acae` disable the corresponding modules. Use `python train.py --help`
for the available training options.

## Evaluation

```bash
python evaluate.py \
  --run-dir output/demo \
  --data-root data \
  --dino-repo external/dinov3
```

The evaluator reports mask, endpoint, boundary, and visibility metrics.

## Prediction and trait measurement

Export predictions from aligned RGB-D pairs:

```bash
python predict.py \
  --run-dir output/demo \
  --rgb-dir data/test/rgb \
  --depth-dir data/test/depth \
  --image-info data/test/annotations \
  --dino-repo external/dinov3 \
  --output results/predictions.json
```

Measure cap traits and compare them with annotations:

```bash
python evaluate_traits.py \
  --annotations data/test/annotations \
  --predictions results/predictions.json \
  --depth-dir data/test/depth \
  --config phenotyping/defaults.json \
  --output-dir results/traits
```

Set `fx`, `fy`, `cx`, and `cy` in the measurement configuration to the camera
intrinsics for the aligned and cropped images. Outputs include per-instance
traits, matching information, and aggregate metrics. Area denotes the
projected area of the visible cap region. See [measurement usage](phenotyping/README.md).

## Runtime benchmark

```bash
python benchmark.py \
  --run-dir output/demo \
  --rgb data/test/rgb/sample.jpg \
  --depth data/test/depth/sample.png \
  --dino-repo external/dinov3 \
  --output results/benchmark.json
```

The benchmark reports parameter count, inference latency, FPS, and peak GPU
memory for the loaded model.

## Project structure and licenses

See [project structure](docs/PROJECT_STRUCTURE.md) for the source layout and
[third-party notices](THIRD_PARTY_NOTICES.md) for upstream components.
Keep `LICENSE`, `licenses/`, and the original source copyright notices when
redistributing the code. Data and model weights are obtained separately.

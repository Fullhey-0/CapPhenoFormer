# Project structure

| Path | Purpose |
|---|---|
| `train.py` | Training entry point |
| `evaluate.py` | Perception evaluation |
| `predict.py` | RGB-D prediction export |
| `evaluate_traits.py` | Cap trait measurement and evaluation |
| `benchmark.py` | Runtime and memory benchmark |
| `configs/` | Model configurations |
| `mask2former/` | Instance segmentation and RGB-D model components |
| `POET/` | Endpoint decoding and detection utilities |
| `phenotyping/` | Geometry, matching, and trait metrics |
| `datasets/` | Dataset preparation utilities |
| `tools/` | Inspection, conversion, and augmentation utilities |
| `licenses/` | Upstream license copies |

Run the public entry points from the repository root. Training saves its
configuration and checkpoints in `output/<run-name>/`. Evaluation, prediction,
and benchmarking load the saved run configuration.

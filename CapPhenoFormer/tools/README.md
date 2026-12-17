# Utilities

Run these tools from the project root.

| Tool | Purpose |
|---|---|
| `check_release.py` | Check required files and Python source syntax |
| `export_environment.py` | Save installed runtime versions |
| `depth_augmentations.py` | Depth augmentation helpers |
| `convert-torchvision-to-d2.py` | Convert TorchVision ResNet weights to Detectron2 format |
| `convert-pretrained-swin-model-to-d2.py` | Convert Swin pretrained weights |
| `analyze_model.py` | Inspect Detectron2 model parameters and FLOPs |
| `evaluate_coco_boundary_ap.py` | Optional boundary AP evaluation |
| `evaluate_pq_for_semantic_segmentation.py` | Optional panoptic-quality evaluation |

```bash
python tools/check_release.py
python tools/export_environment.py --output output/environment.json
```

Optional boundary and panoptic evaluators use their respective upstream APIs:

```bash
python -m pip install 'git+https://github.com/bowenc0221/boundary-iou-api.git'
python -m pip install 'git+https://github.com/cocodataset/panopticapi.git'
```

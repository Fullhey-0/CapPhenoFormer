#!/usr/bin/env python3
"""Evaluate a trained four-keypoint RGB-D mushroom model on the held-out test set.

This script requires test/annotations/*.json with ground-truth masks and
top/bottom/left/right keypoints.  It never changes the model or annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.logger import setup_logger
from mask2former import add_maskformer2_config, add_dual_swin_maskformer2_config
from mask2former.group_pose_config import add_group_pose_config

# Importing this file registers mushroom_train/val/test and reuses its custom
# COCO evaluator, RLE conversion, and four-keypoint metadata.  It does not
# start training because Train_Mushroon.py guards training with __main__.
import Train_Mushroon as mushroom_training


# =============================== Edit paths ================================
DATASET_ROOT = Path(mushroom_training.DATASET_ROOT)
CONFIG_FILE = Path(__file__).resolve().parent / "output/group_pose_rgbd_4kp/config.yaml"
# After a completed run use model_final.pth.  During training use a saved
# checkpoint instead, for example model_0029999.pth.
CHECKPOINT_FILE = Path(__file__).resolve().parent / "output/group_pose_rgbd_4kp/model_best.pth"
OUTPUT_DIR = Path(__file__).resolve().parent / "output/group_pose_rgbd_4kp/test_evaluation"
SCORE_THRESHOLD = 0.1
# Keep only the highest-score instance when two predicted masks are nearly
# identical. This filters duplicate query predictions without changing AP.
MASK_NMS_IOU_THRESHOLD = 0.70
# Set True only when the checkpoint used the dual-patch Swin configuration.
USE_DUAL_PATCH_CONFIG = False
# ===========================================================================

RGBD_PIXEL_MEAN = [44.53766757, 73.17263865, 52.85218037, 12.62195593]
RGBD_PIXEL_STD = [25.17313806, 41.2114908, 21.94960777, 15.38459126]
KEYPOINT_NAMES = ["top", "bottom", "left", "right"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
# BGR: top, bottom, left, right.
KEYPOINT_COLORS = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 255, 255)]


def make_cfg():
    annotation_dir = get_annotation_dir()
    if not annotation_dir.is_dir() or not list(annotation_dir.glob("*.json")):
        raise FileNotFoundError(
            "Test AP requires per-image ground-truth JSON files in "
            f"{DATASET_ROOT / 'test' / 'annotations'} or annotations_fixed."
        )
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(f"Config not found: {CONFIG_FILE}")
    if not CHECKPOINT_FILE.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_FILE}")

    cfg = get_cfg()
    add_deeplab_config(cfg)
    if USE_DUAL_PATCH_CONFIG:
        add_dual_swin_maskformer2_config(cfg)
    else:
        add_maskformer2_config(cfg)
    add_group_pose_config(cfg)
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.DATASETS.TEST = ("mushroom_test",)
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 1
    cfg.TEST.KEYPOINT_OKS_SIGMAS = [0.2, 0.2, 0.2, 0.2]  # relaxed cap-keypoint OKS tolerance
    if cfg.MODEL.META_ARCHITECTURE != "DualBackboneMaskFormer":
        cfg.MODEL.PIXEL_MEAN = RGBD_PIXEL_MEAN
        cfg.MODEL.PIXEL_STD = RGBD_PIXEL_STD
    cfg.MODEL.WEIGHTS = str(CHECKPOINT_FILE)
    cfg.OUTPUT_DIR = str(OUTPUT_DIR)
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.freeze()
    return cfg


def get_annotation_dir() -> Path:
    annotation_dir = DATASET_ROOT / "test" / "annotations"
    if not annotation_dir.is_dir():
        annotation_dir = DATASET_ROOT / "test" / "annotations_fixed"
    return annotation_dir


def find_depth_image(depth_dir: Path, stem: str) -> Path | None:
    for suffix in (".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"):
        candidate = depth_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


@torch.no_grad()
def predict_instances(model, rgb_bgr: np.ndarray, depth: np.ndarray):
    """Run one RGB-D image through the same model used for COCO evaluation."""
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if rgb_bgr.shape[:2] != depth.shape[:2]:
        raise ValueError(f"RGB/depth size mismatch: {rgb_bgr.shape[:2]} versus {depth.shape[:2]}")
    image = np.concatenate(
        [rgb_bgr.astype(np.float32), np.nan_to_num(depth).astype(np.float32)[:, :, None]], axis=2
    )
    height, width = image.shape[:2]
    inputs = {
        "image": torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))),
        "height": height,
        "width": width,
    }
    return model([inputs])[0]["instances"].to("cpu")


def instances_to_json(instances) -> list[dict]:
    predictions = []
    for score, keypoints in zip(instances.scores.tolist(), instances.pred_keypoints.numpy()):
        predictions.append({
            "score": float(score),
            "keypoints": {
                name: [float(x), float(y), float(visibility)]
                for name, (x, y, visibility) in zip(KEYPOINT_NAMES, keypoints)
            },
        })
    return predictions


def suppress_duplicate_masks(instances, iou_threshold: float):
    """Keep each prediction's mask and four keypoints together during NMS."""
    if len(instances) < 2:
        return instances
    masks = instances.pred_masks.numpy().astype(bool, copy=False)
    scores = instances.scores.numpy()
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    keep = []
    for candidate in np.argsort(-scores):
        duplicate = False
        for kept in keep:
            intersection = np.logical_and(masks[candidate], masks[kept]).sum()
            union = areas[candidate] + areas[kept] - intersection
            if union and intersection / union >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(int(candidate))
    return instances[torch.as_tensor(keep, dtype=torch.long)]


MASK_COLORS = [(255, 80, 80), (80, 220, 80), (80, 160, 255), (220, 80, 220)]


def draw_predictions(image_bgr: np.ndarray, masks: np.ndarray, predictions: np.ndarray):
    """Draw only predicted masks and their top/bottom/left/right point pairs."""
    canvas = image_bgr.copy()
    height, width = canvas.shape[:2]
    for index, mask in enumerate(masks):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (height, width):
            mask = cv2.resize(mask.astype(np.uint8), (width, height),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
        color = np.asarray(MASK_COLORS[index % len(MASK_COLORS)], dtype=np.float32)
        canvas[mask] = (0.55 * canvas[mask] + 0.45 * color).astype(np.uint8)

    def point_xy(point):
        return (int(np.clip(round(float(point[0])), 0, width - 1)),
                int(np.clip(round(float(point[1])), 0, height - 1)))

    for points in predictions:
        if points[0, 2] > 0 and points[1, 2] > 0:
            cv2.line(canvas, point_xy(points[0]), point_xy(points[1]), (0, 0, 255), 2, cv2.LINE_AA)
        if points[2, 2] > 0 and points[3, 2] > 0:
            cv2.line(canvas, point_xy(points[2]), point_xy(points[3]), (0, 255, 0), 2, cv2.LINE_AA)
        for index, (x, y, visibility) in enumerate(points):
            if visibility > 0:
                cv2.circle(canvas, point_xy((x, y)), 5, KEYPOINT_COLORS[index], 2)

    cv2.rectangle(canvas, (0, 0), (min(canvas.shape[1], 720), 54), (0, 0, 0), -1)
    cv2.putText(canvas, "Prediction: circle; top-bottom: red; left-right: green",
                (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    legend_x = 7
    for name, color in zip(KEYPOINT_NAMES, KEYPOINT_COLORS):
        cv2.circle(canvas, (legend_x + 6, 40), 5, color, -1)
        cv2.putText(canvas, name, (legend_x + 16, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (255, 255, 255), 1, cv2.LINE_AA)
        legend_x += 104
    return canvas


def save_prediction_visualizations(model):
    """Write test prediction images and JSON without changing any dataset file."""
    rgb_dir = DATASET_ROOT / "test" / "rgb"
    depth_dir = DATASET_ROOT / "test" / "depth"
    prediction_dir = OUTPUT_DIR / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for rgb_path in sorted(path for path in rgb_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES):
        depth_path = find_depth_image(depth_dir, rgb_path.stem)
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) if depth_path else None
        if rgb is None or depth is None:
            print(f"Skipping {rgb_path.name}: missing or unreadable depth image")
            continue

        instances = predict_instances(model, rgb, depth)
        instances = instances[instances.scores >= SCORE_THRESHOLD]
        before_nms = len(instances)
        instances = suppress_duplicate_masks(instances, MASK_NMS_IOU_THRESHOLD)
        rendered = draw_predictions(rgb, instances.pred_masks.numpy(), instances.pred_keypoints.numpy())
        cv2.imwrite(str(prediction_dir / f"{rgb_path.stem}_prediction.jpg"), rendered)
        item = {"image": rgb_path.name, "predictions": instances_to_json(instances)}
        summary.append(item)
        (prediction_dir / f"{rgb_path.stem}.json").write_text(
            json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Visualized {rgb_path.name}: {before_nms} predictions -> {len(instances)} after mask de-duplication")

    (prediction_dir / "predictions_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return prediction_dir


def main():
    cfg = make_cfg()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(OUTPUT_DIR), name="mask2former")

    model = build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    results = mushroom_training.MushroomTrainer.test(cfg, model)

    result_path = OUTPUT_DIR / "test_metrics.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nTest evaluation complete.")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Metrics saved to: {result_path}")
    prediction_dir = save_prediction_visualizations(model)
    print(f"Prediction images and JSON saved to: {prediction_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate matched instance Boundary IoU from existing COCO GT/prediction JSON.

No model or checkpoint is loaded. Boundary thickness follows Cheng et al.,
CVPR 2021: 2% of the image diagonal by default.
https://openaccess.thecvf.com/content/CVPR2021/html/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.html

Matching is one-to-one, prediction-score ordered, with mask IoU >= 0.5 by
default. The reported mean Boundary IoU is over matched GT instances only;
match recall and an unmatched-as-zero mean are also reported.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO


def boundary_band(mask: np.ndarray, ratio: float) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D instance mask, got {mask.shape}")
    mask = (mask > 0).astype(np.uint8)
    height, width = mask.shape
    thickness = max(1, round(ratio * math.hypot(height, width)))
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=thickness)
    return mask.astype(bool) & ~eroded[1:height + 1, 1:width + 1].astype(bool)


def boundary_iou(pred: np.ndarray, target: np.ndarray, ratio: float) -> float:
    pred_boundary = boundary_band(pred, ratio)
    target_boundary = boundary_band(target, ratio)
    union = np.logical_or(pred_boundary, target_boundary).sum()
    return float(np.logical_and(pred_boundary, target_boundary).sum() / union) if union else 1.0


def evaluate(gt_path: Path, pred_path: Path, match_iou: float,
             boundary_ratio: float, max_dets: int) -> dict:
    with gt_path.open(encoding="utf-8") as handle:
        gt_json = json.load(handle)
    with pred_path.open(encoding="utf-8") as handle:
        predictions = json.load(handle)
    if not isinstance(predictions, list):
        raise ValueError("Prediction JSON must be a COCO detection list")

    gt_ids = {int(image["id"]) for image in gt_json["images"]}
    pred_ids = {int(pred["image_id"]) for pred in predictions}
    unknown_ids = sorted(pred_ids - gt_ids)
    if unknown_ids:
        raise ValueError(f"Prediction image IDs absent from GT JSON: {unknown_ids[:10]}")
    gt_categories = {int(category["id"]) for category in gt_json["categories"]}
    unknown_categories = sorted({int(pred["category_id"]) for pred in predictions} - gt_categories)
    if unknown_categories:
        raise ValueError(
            f"Prediction category IDs absent from GT JSON: {unknown_categories}"
        )
    if any("segmentation" not in pred for pred in predictions):
        raise ValueError("Every prediction must contain a segmentation mask")

    coco_gt = COCO(str(gt_path))
    # pycocotools.loadRes indexes the first result, so construct no detection
    # object for an empty list. Eligible GT still contributes unmatched zeros.
    coco_pred = coco_gt.loadRes(predictions) if predictions else None
    gt_groups: dict[tuple[int, int], list] = defaultdict(list)
    pred_groups: dict[tuple[int, int], list] = defaultdict(list)
    for ann in coco_gt.dataset["annotations"]:
        if not ann.get("iscrowd", 0):
            gt_groups[(int(ann["image_id"]), int(ann["category_id"]))].append(ann)
    for ann in (coco_pred.dataset["annotations"] if coco_pred is not None else []):
        pred_groups[(int(ann["image_id"]), int(ann["category_id"]))].append(ann)

    values = []
    considered_predictions = 0
    for group, targets in gt_groups.items():
        candidates = sorted(pred_groups.get(group, []),
                            key=lambda ann: float(ann["score"]), reverse=True)[:max_dets]
        considered_predictions += len(candidates)
        if not candidates:
            continue
        pred_rles = [coco_pred.annToRLE(ann) for ann in candidates]
        gt_rles = [coco_gt.annToRLE(ann) for ann in targets]
        overlaps = mask_util.iou(pred_rles, gt_rles, [0] * len(targets))
        used_targets = set()
        for pred_index, prediction in enumerate(candidates):
            available = [index for index in range(len(targets)) if index not in used_targets]
            if not available:
                break
            best_gt = max(available, key=lambda index: overlaps[pred_index, index])
            if overlaps[pred_index, best_gt] < match_iou:
                continue
            used_targets.add(best_gt)
            values.append(boundary_iou(
                coco_pred.annToMask(prediction),
                coco_gt.annToMask(targets[best_gt]),
                boundary_ratio,
            ))

    total_gt = sum(len(group) for group in gt_groups.values())
    matched = len(values)
    return {
        "ground_truth": str(gt_path.resolve()),
        "predictions": str(pred_path.resolve()),
        "definition": "mean Boundary IoU over score-ordered, one-to-one mask-IoU-matched instances",
        "match_mask_iou_threshold": match_iou,
        "boundary_band_image_diagonal_ratio": boundary_ratio,
        "max_detections_per_image_category": max_dets,
        "ground_truth_instances": total_gt,
        "matched_instances": matched,
        "considered_predictions_on_gt_categories": considered_predictions,
        "instance_match_recall": matched / total_gt if total_gt else None,
        "matched_boundary_iou": float(np.mean(values)) if values else None,
        "matched_boundary_iou_percent": float(np.mean(values) * 100) if values else None,
        "all_gt_boundary_iou_unmatched_as_zero": float(sum(values) / total_gt) if total_gt else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True, help="COCO ground-truth JSON")
    parser.add_argument("--pred", type=Path, required=True, help="COCO prediction results JSON")
    parser.add_argument("--output", type=Path, help="Optional output JSON path")
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--boundary-ratio", type=float, default=0.02)
    parser.add_argument("--max-dets", type=int, default=15)
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1 or not 0 < args.boundary_ratio < 1 or args.max_dets < 1:
        parser.error("Expected 0 < match-iou <= 1, 0 < boundary-ratio < 1, max-dets >= 1")
    results = evaluate(args.gt, args.pred, args.match_iou,
                       args.boundary_ratio, args.max_dets)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Post-training keypoint visibility and visibility-stratified OKS metrics.

The normal COCO prediction JSON has keypoint coordinates but does not retain
``pred_keypoint_visibility``. Collect those probabilities from the already
loaded model during a separate test-loader pass; no training code is changed.
"""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


KEYPOINT_NAMES = ("top", "bottom", "left", "right")
MATCH_IOU = 0.5
MIN_SCORE = 0.1
VISIBILITY_THRESHOLD = 0.5
MAX_DETS = 15
METRIC_NAMES = ("AP", "AP50", "AP75", "APm", "APl",
                "AR", "AR50", "AR75", "ARm", "ARl")


def _binary_stats(truth: list[int], predictions: list[int], positive: int) -> dict:
    tp = sum(t == positive and p == positive for t, p in zip(truth, predictions))
    fp = sum(t != positive and p == positive for t, p in zip(truth, predictions))
    fn = sum(t == positive and p != positive for t, p in zip(truth, predictions))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"precision": precision, "recall": recall, "f1": f1,
            "valid_count": len(truth), "ground_truth_positive_count": tp + fn,
            "predicted_positive_count": tp + fp}


def collect_visibility_predictions(model, data_loader) -> dict[int, list[dict]]:
    """Keep score, mask RLE and learned four-point visibility probability."""
    import torch

    grouped = defaultdict(list)
    model.eval()
    with torch.inference_mode():
        for batch in data_loader:
            model_outputs = model(batch)
            if len(batch) != len(model_outputs):
                raise ValueError("Test batch and model output lengths differ")
            for sample, output in zip(batch, model_outputs):
                image_id = int(sample["image_id"])
                instances = output["instances"].to("cpu")
                if not instances.has("pred_keypoint_visibility"):
                    raise RuntimeError("Checkpoint did not return learned visibility probabilities")
                if not instances.has("pred_masks"):
                    raise RuntimeError("Checkpoint did not return instance masks")
                order = instances.scores.argsort(descending=True)[:MAX_DETS]
                instances = instances[order]
                probabilities = instances.pred_keypoint_visibility.numpy()
                if probabilities.shape != (len(instances), len(KEYPOINT_NAMES)):
                    raise ValueError(f"Invalid visibility shape: {probabilities.shape}")
                for score, mask, values in zip(instances.scores.tolist(),
                                               instances.pred_masks.numpy(), probabilities):
                    if score < MIN_SCORE:
                        continue
                    binary = np.asfortranarray((mask > 0).astype(np.uint8))
                    rle = mask_util.encode(binary)
                    grouped[image_id].append({
                        "score": float(score),
                        "segmentation": rle,
                        "visibility_probabilities": values.astype(float).tolist(),
                    })
    return dict(grouped)


def evaluate_visibility(coco_gt: COCO, predictions_by_image: dict[int, list[dict]]) -> dict:
    """Greedily match masks 1:1, then classify labeled v=1/v=2 endpoints."""
    gt_by_image = defaultdict(list)
    for annotation in coco_gt.dataset["annotations"]:
        if not annotation.get("iscrowd", 0):
            gt_by_image[int(annotation["image_id"])].append(annotation)
    total_gt = sum(map(len, gt_by_image.values()))
    all_truth, all_prediction = [], []
    per_truth = [[] for _ in KEYPOINT_NAMES]
    per_prediction = [[] for _ in KEYPOINT_NAMES]
    matched = 0
    for image_id, targets in gt_by_image.items():
        candidates = sorted(predictions_by_image.get(image_id, []),
                            key=lambda item: item["score"], reverse=True)[:MAX_DETS]
        if not candidates:
            continue
        overlaps = mask_util.iou(
            [item["segmentation"] for item in candidates],
            [coco_gt.annToRLE(item) for item in targets],
            [0] * len(targets),
        )
        used_targets = set()
        for pred_index, candidate in enumerate(candidates):
            available = [index for index in range(len(targets)) if index not in used_targets]
            if not available:
                break
            target_index = max(available, key=lambda index: overlaps[pred_index, index])
            if overlaps[pred_index, target_index] < MATCH_IOU:
                continue
            used_targets.add(target_index)
            matched += 1
            points = targets[target_index].get("keypoints", [])
            if len(points) != 3 * len(KEYPOINT_NAMES):
                raise ValueError(f"GT annotation {targets[target_index].get('id')} needs four keypoints")
            probabilities = candidate["visibility_probabilities"]
            for index in range(len(KEYPOINT_NAMES)):
                state = int(points[3 * index + 2])
                if state == 0:
                    continue
                if state not in (1, 2):
                    raise ValueError(f"Unexpected GT visibility state: {state}")
                truth = int(state == 2)
                prediction = int(probabilities[index] >= VISIBILITY_THRESHOLD)
                all_truth.append(truth)
                all_prediction.append(prediction)
                per_truth[index].append(truth)
                per_prediction[index].append(prediction)
    undefined_reason = None
    if not total_gt:
        undefined_reason = "no_eligible_ground_truth_instances"
    elif not matched:
        undefined_reason = "no_mask_matched_instances"
    elif not all_truth:
        undefined_reason = "no_labeled_keypoints_on_matched_instances"
    result = {
        "definition": "COCO v=1 occluded, v=2 visible; v=0 ignored",
        "instance_match": "one-to-one greedy mask IoU, prediction score order",
        "mask_iou_threshold": MATCH_IOU,
        "instance_score_threshold": MIN_SCORE,
        "visibility_probability_threshold": VISIBILITY_THRESHOLD,
        "ground_truth_instances": total_gt,
        "matched_instances": matched,
        "instance_match_recall": matched / total_gt if total_gt else None,
        "evaluated_keypoints": len(all_truth),
        "valid_count": len(all_truth),
        "undefined_reason": undefined_reason,
        "accuracy": (sum(a == b for a, b in zip(all_truth, all_prediction)) / len(all_truth)
                     if all_truth else None),
        "visible": _binary_stats(all_truth, all_prediction, 1),
        "occluded": _binary_stats(all_truth, all_prediction, 0),
        "per_keypoint": {},
    }
    for index, name in enumerate(KEYPOINT_NAMES):
        truth, predictions = per_truth[index], per_prediction[index]
        result["per_keypoint"][name] = {
            "count": len(truth),
            "valid_count": len(truth),
            "accuracy": (sum(a == b for a, b in zip(truth, predictions)) / len(truth)
                         if truth else None),
            "visible": _binary_stats(truth, predictions, 1),
            "occluded": _binary_stats(truth, predictions, 0),
        }
    return result


def _localization_subset(coco_gt: COCO, predictions: list[dict],
                         state: int, oks_sigmas: list[float]) -> dict:
    """Ignore the other visibility state in GT; leave predictions unchanged."""
    dataset = copy.deepcopy(coco_gt.dataset)
    instance_count = point_count = 0
    for annotation in dataset["annotations"]:
        points = list(annotation.get("keypoints", []))
        if len(points) != 3 * len(KEYPOINT_NAMES):
            raise ValueError(f"GT annotation {annotation.get('id')} needs four keypoints")
        retained = 0
        for index in range(len(KEYPOINT_NAMES)):
            offset = 3 * index + 2
            if int(points[offset]) == state:
                retained += 1
            else:
                points[offset] = 0
        annotation["keypoints"] = points
        annotation["num_keypoints"] = retained
        instance_count += int(retained > 0)
        point_count += retained
    result = {
        "definition": f"COCO OKS localization of GT v={state} keypoints only",
        "ground_truth_instances_with_points": instance_count,
        "ground_truth_keypoints": point_count,
    }
    if not point_count:
        result.update({name: None for name in METRIC_NAMES})
        return result
    subset_gt = COCO()
    subset_gt.dataset = dataset
    subset_gt.createIndex()
    if predictions:
        # pycocotools may add bbox/area fields in place. Both visibility
        # subsets must start from the same untouched prediction records.
        subset_dt = subset_gt.loadRes(copy.deepcopy(predictions))
    else:
        subset_dt = COCO()
        subset_dt.dataset = {"images": copy.deepcopy(dataset["images"]),
                             "categories": copy.deepcopy(dataset["categories"]),
                             "annotations": []}
        subset_dt.createIndex()
    evaluator = COCOeval(subset_gt, subset_dt, "keypoints")
    evaluator.params.kpt_oks_sigmas = np.asarray(oks_sigmas, dtype=np.float64)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result.update({name: (float(evaluator.stats[index] * 100)
                          if evaluator.stats[index] >= 0 else None)
                   for index, name in enumerate(METRIC_NAMES)})
    return result


def evaluate_localization_by_visibility(coco_gt: COCO, predictions_path: Path,
                                        oks_sigmas: list[float]) -> dict:
    """Return visible/occluded keypoint AP and AR with the run's saved OKS."""
    if len(oks_sigmas) != len(KEYPOINT_NAMES):
        raise ValueError("One OKS sigma is required for each keypoint")
    predictions = [item for item in json.loads(predictions_path.read_text(encoding="utf-8"))
                   if "keypoints" in item]
    return {
        "occluded": _localization_subset(coco_gt, predictions, 1, oks_sigmas),
        "visible": _localization_subset(coco_gt, predictions, 2, oks_sigmas),
        "oks_sigmas": list(oks_sigmas),
        "note": "These AP/AR scores measure location by GT visibility; classification F1 is separate.",
    }

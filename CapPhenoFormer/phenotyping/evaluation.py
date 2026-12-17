"""Recompute paired trait summaries from supplied predictions and depth.

No target metrics, target sample counts or fitted result distributions are used.
Prediction geometry uses model visibility; GT visibility is used only for
reference geometry and for the reported visibility strata.
"""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import CameraIntrinsics, GeometryConfig, measure_instance, visibility_category

TRAITS = {"short_mm": "mm", "long_mm": "mm", "ratio": "dimensionless", "area_cm2": "cm2"}


def _decode_compressed_counts(encoded):
    if isinstance(encoded, bytes):
        encoded = encoded.decode("ascii")
    counts, position = [], 0
    while position < len(encoded):
        value = bits = 0
        while True:
            if position >= len(encoded):
                raise ValueError("Truncated COCO compressed RLE")
            code = ord(encoded[position])-48
            if code < 0 or code > 63:
                raise ValueError("Invalid COCO compressed RLE character")
            position += 1
            value |= (code & 31) << (5*bits)
            bits += 1
            if not code & 32:
                if code & 16:
                    value |= -1 << (5*bits)
                break
        if len(counts) > 2:
            value += counts[-2]
        if value < 0:
            raise ValueError("Negative COCO RLE run")
        counts.append(value)
    return counts


def decode_mask(segmentation, height, width):
    if isinstance(segmentation, dict):
        if tuple(segmentation.get("size", (height, width))) != (height, width):
            raise ValueError("COCO RLE size differs from aligned depth dimensions")
        counts = segmentation["counts"]
        if isinstance(counts, (str, bytes)):
            counts = _decode_compressed_counts(counts)
        flat = np.zeros(height*width, dtype=bool)
        cursor, foreground = 0, False
        for count in counts:
            if int(count) != count or count < 0:
                raise ValueError("COCO RLE runs must be nonnegative integers")
            end = cursor+int(count)
            if end > flat.size:
                raise ValueError("COCO RLE exceeds image size")
            if foreground:
                flat[cursor:end] = True
            cursor = end; foreground = not foreground
        if cursor != flat.size:
            raise ValueError("COCO RLE does not fill image size")
        return flat.reshape((height, width), order="F")
    if isinstance(segmentation, list):
        try:
            from pycocotools import mask as mask_api
        except ImportError as exc:
            raise ImportError("COCO polygon decoding requires pycocotools; RLE input works without it") from exc
        rles = mask_api.frPyObjects(segmentation, height, width)
        return mask_api.decode(mask_api.merge(rles)).astype(bool)
    raise ValueError("Expected COCO RLE or polygon segmentation")


def prediction_points_and_states(prediction, threshold=0.5, positive_class="visible", offset=0.0):
    keypoints = np.asarray(prediction["keypoints"], dtype=float)
    if keypoints.size not in (8, 12):
        raise ValueError("Exactly four keypoints are required (8 XY values or 12 COCO values)")
    keypoints = keypoints.reshape(4, -1)
    points = keypoints[:, :2] + offset
    if not np.isfinite(points).all():
        raise ValueError("Predicted endpoint coordinates must be finite")
    if "visibility_probs" in prediction or "visibility_logits" in prediction:
        if "visibility_probs" in prediction:
            probabilities = np.asarray(prediction["visibility_probs"], dtype=float)
            if probabilities.shape != (4,) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError("visibility_probs must contain four probabilities in [0,1]")
            source = "model_visibility_probs"
        else:
            logits = np.asarray(prediction["visibility_logits"], dtype=float)
            if logits.shape != (4,) or not np.isfinite(logits).all():
                raise ValueError("visibility_logits must contain four finite logits")
            probabilities = 1/(1+np.exp(-np.clip(logits, -700, 700)))
            source = "model_visibility_logits"
        visible = probabilities >= threshold if positive_class == "visible" else probabilities < threshold
        states = np.where(visible, 2, 1).astype(int)
    else:
        labels = prediction.get("keypoint_visibility")
        if labels is None and keypoints.shape[1] == 3:
            labels = keypoints[:, 2]
        if labels is None:
            raise ValueError("Predictions need model visibility_probs/logits or explicit COCO keypoint visibility labels; GT labels are never substituted")
        labels = np.asarray(labels)
        if labels.shape != (4,) or not np.isin(labels, [0, 1, 2]).all():
            raise ValueError("Explicit predicted visibility must contain four COCO labels (0,1,2)")
        states = labels.astype(int)
        source = "model_visibility_labels"
    return points, states, source


def greedy_match(predicted_masks, reference_masks, scores, threshold=0.5):
    """Score-ordered one-to-one mask-IoU matching (single cap class)."""
    used, pairs = set(), {}
    for pred_index in sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j)):
        candidates = []
        for ref_index, reference in enumerate(reference_masks):
            if ref_index in used:
                continue
            prediction = predicted_masks[pred_index]
            union = int(np.logical_or(prediction, reference).sum())
            iou = float(np.logical_and(prediction, reference).sum()/union) if union else 0.0
            candidates.append((iou, -ref_index, ref_index))
        if candidates:
            iou, _, ref_index = max(candidates)
            if iou >= threshold:
                used.add(ref_index);pairs[ref_index] = (pred_index, iou)
    return pairs


def valid_value(value):
    return value is not None and np.isfinite(value) and value > 0


def statistics(rows, trait):
    valid = [row for row in rows if row["matched"] and valid_value(row.get("ref_"+trait)) and valid_value(row.get("pred_"+trait))]
    empty = dict(n=0, reference_mean=None, predicted_mean=None, MAE=None, RMSE=None, MAPE_pct=None, Bias=None)
    if not valid:
        return empty
    reference = np.asarray([r["ref_"+trait] for r in valid], dtype=float)
    predicted = np.asarray([r["pred_"+trait] for r in valid], dtype=float)
    error = predicted-reference
    return dict(n=len(valid), reference_mean=float(reference.mean()), predicted_mean=float(predicted.mean()),
                MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt(np.mean(error**2))),
                MAPE_pct=float(np.mean(np.abs(error)/reference)*100), Bias=float(error.mean()))


def build_tables(rows, prediction_count):
    table9 = [dict(trait=trait, unit=unit, **statistics(rows, trait)) for trait, unit in TRAITS.items()]
    table10 = []
    for trait in ("short_mm", "long_mm", "ratio"):
        for category in ("both_visible", "has_occlusion"):
            field = "ref_"+("ratio_category" if trait == "ratio" else trait.split("_")[0]+"_category")
            selected = [r for r in rows if r[field] == category]
            table10.append(dict(trait=trait, unit=TRAITS[trait], endpoint_state=("all_four_visible" if trait == "ratio" and category == "both_visible" else category), **statistics(selected, trait)))
    matched = sum(bool(r["matched"]) for r in rows)
    coverage = [("ground_truth_matching", len(rows), matched), ("prediction_matching", prediction_count, matched)]
    for trait in TRAITS:
        denominator = len(rows) if trait == "area_cm2" else sum(valid_value(r.get("ref_"+trait)) for r in rows)
        count = next(r["n"] for r in table9 if r["trait"] == trait)
        coverage.append(("valid_"+trait+"_pairs", denominator, count))
    all_valid = sum(r["matched"] and all(valid_value(r.get("ref_"+trait)) and valid_value(r.get("pred_"+trait)) for trait in TRAITS) for r in rows)
    coverage.append(("all_four_traits_valid", len(rows), all_valid))
    table11 = [dict(measure=name, denominator=int(denominator), valid_count=int(count),
                    proportion_pct=float(100*count/denominator) if denominator else None) for name, denominator, count in coverage]
    return table9, table10, table11


def load_ground_truth(path):
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError("No COCO annotation JSON files found")
    records, by_id = {}, {}
    for file in files:
        coco = json.loads(file.read_text(encoding="utf-8-sig"))
        local = {}
        for image in coco["images"]:
            name = str(image["file_name"]).replace("\\", "/").split("/")[-1]
            if name in records:
                raise ValueError(f"Duplicate image file_name in annotations: {name}")
            records[name] = {"image": image, "file_name": name, "annotations": [], "predictions": []}
            local[str(image["id"])] = name
            by_id.setdefault(str(image["id"]), []).append(name)
        for annotation in coco["annotations"]:
            records[local[str(annotation["image_id"])]] ["annotations"].append(annotation)
    return records, by_id


def load_predictions(path, records, by_id, min_score):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    predictions = data.get("predictions") if isinstance(data, dict) else data
    if not isinstance(predictions, list):
        raise ValueError("Predictions must be a COCO-style list or a dict containing a predictions list")
    kept = 0
    for prediction in predictions:
        score = float(prediction["score"])
        if not np.isfinite(score):
            raise ValueError("Prediction scores must be finite")
        if score < min_score:
            continue
        name = prediction.get("file_name")
        if name is not None:
            name = str(name).replace("\\", "/").split("/")[-1]
        else:
            matches = by_id.get(str(prediction.get("image_id")), [])
            if len(matches) != 1:
                raise ValueError("Prediction image_id is missing/ambiguous; supply file_name or use unique COCO image IDs")
            name = matches[0]
        if name not in records:
            raise ValueError(f"Prediction refers to an unknown image: {name}")
        records[name]["predictions"].append(dict(prediction, _export_index=kept))
        kept += 1
    return kept


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["image"])
        writer.writeheader();writer.writerows(rows)


def evaluate(annotations, predictions, depth_dir, output_dir, k=None, geometry=None,
             match_iou=0.5, min_score=0.0, visibility_threshold=0.5,
             visibility_positive="visible", depth_scale=1.0, keypoint_offset=0.0):
    k, geometry = k or CameraIntrinsics(), geometry or GeometryConfig()
    if not (0 < match_iou <= 1 and 0 <= visibility_threshold <= 1 and depth_scale > 0):
        raise ValueError("Invalid IoU/visibility threshold or depth scale")
    if visibility_positive not in ("visible", "occluded"):
        raise ValueError("Visibility positive class must be visible or occluded")
    records, by_id = load_ground_truth(Path(annotations))
    prediction_count = load_predictions(Path(predictions), records, by_id, min_score)
    depth_files = {}
    for path in Path(depth_dir).iterdir():
        if path.suffix.lower() not in (".png", ".tif", ".tiff"):
            continue
        if path.stem in depth_files:
            raise ValueError(f"Ambiguous depth image stem: {path.stem}")
        depth_files[path.stem] = path
    rows, unmatched_predictions = [], []
    for name, record in sorted(records.items()):
        depth_path = depth_files.get(Path(name).stem)
        if depth_path is None:
            raise FileNotFoundError(f"No aligned depth image for {name}")
        with Image.open(depth_path) as image:
            depth = np.asarray(image, dtype=float)*depth_scale
        if depth.ndim != 2:
            raise ValueError(f"Depth must be a single-channel PNG/TIFF: {depth_path}")
        height, width = depth.shape
        if record["image"].get("height", height) != height or record["image"].get("width", width) != width:
            raise ValueError(f"Annotation/depth dimensions differ for {name}")
        anns, preds = record["annotations"], record["predictions"]
        ref_masks = [decode_mask(a["segmentation"], height, width) for a in anns]
        pred_masks = [decode_mask(p["segmentation"], height, width) for p in preds]
        references, predicted = [], []
        for ann, mask in zip(anns, ref_masks):
            points = np.asarray(ann["keypoints"], dtype=float).reshape(4, 3)
            references.append(measure_instance(mask, depth, points[:, :2], points[:, 2], k, geometry))
        for prediction, mask in zip(preds, pred_masks):
            points, states, source = prediction_points_and_states(prediction, visibility_threshold, visibility_positive, keypoint_offset)
            item = measure_instance(mask, depth, points, states, k, geometry)
            item["visibility_source"] = source
            predicted.append(item)
        pairs = greedy_match(pred_masks, ref_masks, [p["score"] for p in preds], match_iou)
        used = {p for p, _ in pairs.values()}
        for pred_index, prediction in enumerate(preds):
            if pred_index not in used:
                unmatched_predictions.append(dict(file_name=name, prediction_index=prediction["_export_index"], score=prediction["score"]))
        for ann_index, (ann, reference) in enumerate(zip(anns, references)):
            row = dict(file_name=name, image_id=record["image"]["id"], annotation_id=ann["id"], matched=ann_index in pairs,
                       ref_short_category=reference["short_category"], ref_long_category=reference["long_category"],
                       ref_ratio_category=visibility_category(reference["visibility_states"]), ref_plane_status=reference["plane_status"])
            measured = None
            if row["matched"]:
                pred_index, iou = pairs[ann_index]
                measured = predicted[pred_index]
                row.update(prediction_index=preds[pred_index]["_export_index"], score=preds[pred_index]["score"], mask_iou=iou,
                           pred_visibility_source=measured["visibility_source"], pred_visibility_states=json.dumps(measured["visibility_states"]),
                           pred_plane_status=measured["plane_status"], pred_short_method=measured["short_method"], pred_long_method=measured["long_method"])
            for trait in TRAITS:
                ref, pred = reference[trait], measured[trait] if measured is not None else None
                row["ref_"+trait], row["pred_"+trait] = ref, pred
                row["error_"+trait] = float(pred-ref) if valid_value(ref) and valid_value(pred) else None
            rows.append(row)
    table9, table10, table11 = build_tables(rows, prediction_count)
    summary = dict(method="confidence-ordered mask IoU matching; prediction geometry uses MODEL visibility; reference visibility only for references/strata",
                   area_target="projected area of the visible cap mask region", intrinsics=asdict(k), geometry=asdict(geometry),
                   evaluation=dict(match_iou=match_iou, min_score=min_score, visibility_threshold=visibility_threshold,
                                   visibility_positive=visibility_positive, depth_scale=depth_scale, keypoint_offset=keypoint_offset),
                   images=len(records), annotated_instances=len(rows), retained_predictions=prediction_count,
                   matched_instances=sum(r["matched"] for r in rows), table9=table9, table10=table10, table11=table11)
    output_dir = Path(output_dir);output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in (("instances.csv", rows), ("unmatched_predictions.csv", unmatched_predictions),
                              ("table9.csv", table9), ("table10.csv", table10), ("table11.csv", table11)):
        write_csv(output_dir/filename, content)
    (output_dir/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="COCO JSON or directory of per-image COCO JSONs")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="JSON with intrinsics, geometry and evaluation mappings")
    for flag in ("fx", "fy", "cx", "cy", "match-iou", "min-score", "visibility-threshold", "depth-scale", "keypoint-offset"):
        parser.add_argument("--"+flag, type=float)
    parser.add_argument("--visibility-positive", choices=["visible", "occluded"])
    args = parser.parse_args(argv)
    settings = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
    calibration = settings.get("intrinsics", {})
    for key in ("fx", "fy", "cx", "cy"):
        if getattr(args, key) is not None:
            calibration[key] = getattr(args, key)
    options = settings.get("evaluation", {})
    for key in ("match_iou", "min_score", "visibility_threshold", "depth_scale", "keypoint_offset", "visibility_positive"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    summary = evaluate(args.annotations, args.predictions, args.depth_dir, args.output_dir,
                       CameraIntrinsics(**calibration), GeometryConfig(**settings.get("geometry", {})), **options)
    print(json.dumps({key: summary[key] for key in ("images", "annotated_instances", "retained_predictions", "matched_instances")}, indent=2))


if __name__ == "__main__":
    main()

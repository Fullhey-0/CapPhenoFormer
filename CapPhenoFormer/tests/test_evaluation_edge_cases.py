"""Evaluation bookkeeping fixtures; native mask/COCO operations are mocked."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class FixtureCOCO:
    def __init__(self, path=None):
        self.dataset = json.loads(Path(path).read_text()) if path else {}

    def loadRes(self, predictions):
        if not predictions:
            raise AssertionError("Empty detections must bypass pycocotools.loadRes")
        result = FixtureCOCO()
        result.dataset = {"annotations": predictions}
        return result

    def annToRLE(self, annotation):
        return annotation["segmentation"]

    def annToMask(self, annotation):
        return annotation["segmentation"]


def load_helper(name):
    # Import the real helper code with inert native-library imports. Individual
    # fixtures control only the external IoU/extraction boundary.
    modules = {key: ModuleType(key) for key in (
        "cv2", "pycocotools", "pycocotools.mask", "pycocotools.coco",
        "pycocotools.cocoeval")}
    modules["pycocotools"].mask = modules["pycocotools.mask"]
    modules["pycocotools.mask"].iou = Mock(side_effect=AssertionError("Unexpected mask operation"))
    modules["pycocotools.coco"].COCO = FixtureCOCO
    modules["pycocotools.cocoeval"].COCOeval = Mock(
        side_effect=AssertionError("Unexpected COCO evaluation"))
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


boundary = load_helper("evaluate_boundary_iou_coco")
visibility = load_helper("evaluate_group_pose_visibility")


def annotation(states=(2, 1, 2, 1), crowd=0):
    return {"id": 1, "image_id": 1, "category_id": 0, "iscrowd": crowd,
            "segmentation": "fixture-mask",
            "keypoints": [value for state in states for value in (10, 10, state)]}


class EvaluationEdgeCaseTests(unittest.TestCase):
    def boundary_result(self, annotations, predictions):
        with tempfile.TemporaryDirectory(prefix="cap_eval_") as folder:
            gt, pred = Path(folder) / "gt.json", Path(folder) / "pred.json"
            gt.write_text(json.dumps({"images": [{"id": 1}],
                                      "categories": [{"id": 0}],
                                      "annotations": annotations}))
            pred.write_text(json.dumps(predictions))
            return boundary.evaluate(gt, pred, .5, .02, 15)

    def test_empty_detections_count_unmatched_gt_without_defining_matched_mean(self):
        result = self.boundary_result([annotation()], [])
        self.assertEqual(result["matched_instances"], 0)
        self.assertEqual(result["instance_match_recall"], 0)
        self.assertEqual(result["all_gt_boundary_iou_unmatched_as_zero"], 0)
        self.assertIsNone(result["matched_boundary_iou"])
        self.assertIsNone(result["matched_boundary_iou_percent"])

    def test_boundary_without_eligible_gt_is_undefined(self):
        for annotations in ([], [annotation(crowd=1)]):
            with self.subTest(annotations=annotations):
                result = self.boundary_result(annotations, [])
                self.assertEqual(result["ground_truth_instances"], 0)
                self.assertIsNone(result["instance_match_recall"])
                self.assertIsNone(result["all_gt_boundary_iou_unmatched_as_zero"])

    def test_boundary_nonempty_matching_result_is_preserved(self):
        prediction = {"image_id": 1, "category_id": 0, "score": .9,
                      "segmentation": "fixture-mask"}
        with patch.object(boundary.mask_util, "iou", return_value=np.array([[1.]])), patch.object(
                boundary, "boundary_iou", return_value=.75):
            result = self.boundary_result([annotation()], [prediction])
        self.assertEqual(result["matched_instances"], 1)
        self.assertEqual(result["matched_boundary_iou_percent"], 75)

    def test_empty_detections_do_not_mask_invalid_prediction_types(self):
        with self.assertRaisesRegex(ValueError, "COCO detection list"):
            self.boundary_result([annotation()], {})

    def visibility_result(self, annotations, predictions):
        gt = FixtureCOCO()
        gt.dataset = {"annotations": annotations}
        return visibility.evaluate_visibility(gt, predictions)

    def assert_undefined_visibility(self, result, reason):
        self.assertEqual(result["valid_count"], 0)
        self.assertEqual(result["evaluated_keypoints"], 0)
        self.assertEqual(result["undefined_reason"], reason)
        self.assertIsNone(result["accuracy"])
        for label in ("visible", "occluded"):
            self.assertEqual(result[label]["valid_count"], 0)
            for metric in ("precision", "recall", "f1"):
                self.assertIsNone(result[label][metric])
        for point in result["per_keypoint"].values():
            self.assertEqual(point["valid_count"], 0)
            self.assertIsNone(point["accuracy"])
        json.dumps(result, allow_nan=False)

    def test_visibility_without_predictions_is_undefined(self):
        result = self.visibility_result([annotation()], {})
        self.assert_undefined_visibility(result, "no_mask_matched_instances")
        self.assertEqual(result["instance_match_recall"], 0)

    def test_visibility_without_mask_matches_is_undefined(self):
        prediction = {"score": .9, "segmentation": "fixture-mask",
                      "visibility_probabilities": [.9, .1, .9, .1]}
        with patch.object(visibility.mask_util, "iou", return_value=np.array([[.25]])):
            result = self.visibility_result([annotation()], {1: [prediction]})
        self.assert_undefined_visibility(result, "no_mask_matched_instances")

    def test_visibility_without_eligible_gt_is_undefined(self):
        result = self.visibility_result([annotation(crowd=1)], {})
        self.assert_undefined_visibility(result, "no_eligible_ground_truth_instances")
        self.assertIsNone(result["instance_match_recall"])

    def test_matched_unannotated_endpoints_are_undefined(self):
        prediction = {"score": .9, "segmentation": "fixture-mask",
                      "visibility_probabilities": [.9, .1, .9, .1]}
        with patch.object(visibility.mask_util, "iou", return_value=np.array([[1.]])):
            result = self.visibility_result([annotation(states=(0, 0, 0, 0))], {1: [prediction]})
        self.assert_undefined_visibility(result, "no_labeled_keypoints_on_matched_instances")
        self.assertEqual(result["matched_instances"], 1)

    def test_nonempty_visibility_scores_are_preserved(self):
        prediction = {"score": .9, "segmentation": "fixture-mask",
                      "visibility_probabilities": [.9, .1, .9, .1]}
        with patch.object(visibility.mask_util, "iou", return_value=np.array([[1.]])):
            result = self.visibility_result([annotation()], {1: [prediction]})
        self.assertEqual(result["valid_count"], 4)
        self.assertIsNone(result["undefined_reason"])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["visible"]["f1"], 1)
        self.assertEqual(result["occluded"]["f1"], 1)

    def test_absent_visibility_class_reports_zero_support_and_undefined_scores(self):
        prediction = {"score": .9, "segmentation": "fixture-mask",
                      "visibility_probabilities": [.9, .9, .9, .9]}
        with patch.object(visibility.mask_util, "iou", return_value=np.array([[1.]])):
            result = self.visibility_result([annotation(states=(2, 2, 2, 2))], {1: [prediction]})
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["visible"]["f1"], 1)
        self.assertEqual(result["occluded"]["ground_truth_positive_count"], 0)
        self.assertEqual(result["occluded"]["predicted_positive_count"], 0)
        for metric in ("precision", "recall", "f1"):
            self.assertIsNone(result["occluded"][metric])


if __name__ == "__main__":
    unittest.main()

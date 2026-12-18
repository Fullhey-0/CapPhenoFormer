#!/usr/bin/env python3
"""
Mushroom RGB-D Training & Eval Script.

"""
try:
    # ignore ShapelyDeprecationWarning from fvcore
    from shapely.errors import ShapelyDeprecationWarning
    import warnings

    warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
except:
    pass

import copy
import itertools
import json
import glob
import logging
import os
import shutil
import time
import datetime
import cv2
from collections import OrderedDict
from typing import Any, Dict, List, Set
from PIL import Image
import numpy as np
from colorama import Fore, Style, init
import matplotlib as mpl
import matplotlib.pyplot as plt
import torch, torchvision

from pycocotools import mask as mask_util

# detectron2 imports
from detectron2.utils.visualizer import Visualizer, GenericMask
import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.data import (
    MetadataCatalog,
    build_detection_train_loader,
    build_detection_test_loader,
    DatasetCatalog,
)
from detectron2.engine import (
    DefaultTrainer,
    DefaultPredictor,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.engine.hooks import HookBase
from detectron2.evaluation import (
    COCOEvaluator,
    DatasetEvaluators,
)
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.utils.logger import setup_logger, log_every_n_seconds
from detectron2.data.datasets import register_coco_instances
from detectron2.config import get_cfg

# Mask2Former imports
from mask2former import (
    SemanticSegmentorWithTTA,
    add_maskformer2_config,
    add_dual_swin_maskformer2_config
)
from mask2former.group_pose_config import add_group_pose_config

from tools.depth_augmentations import add_gaussian_noise, depth_shift, elastic_distortion, apply_gaussian_blur, cutout, \
    dropout, jitter

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.environ.get('CAPPHENOFORMER_DATA_ROOT', os.path.join(PROJECT_ROOT, 'data'))

# Your uploaded dataset uses exactly:
# data/train/{rgb,depth,annotations}
# data/val/{rgb,depth,annotations}
# data/test/{rgb,depth,annotations}
SPLIT_JSON_DIRS = {
    "mushroom_train": os.path.join(DATASET_ROOT, "train", "annotations"),
    "mushroom_val": os.path.join(DATASET_ROOT, "val", "annotations"),
    "mushroom_test": os.path.join(DATASET_ROOT, "test", "annotations"),
}

MUSHROOM_KEYPOINTS = ["top", "bottom", "left", "right"]

# Training-performance controls.  These preserve the RGB-D and four-keypoint
# model definition; adjust them here without changing mapper logic.
VERIFY_IMAGE_SIZES_AT_STARTUP = False
ENABLE_DEPTH_AUGMENTATION = True
DEPTH_AUGMENT_PROBABILITIES = {
    "noise": 0.25,
    "shift": 0.25,
    "elastic": 0.10,
    "blur": 0.10,
    "cutout": 0.10,
    "dropout": 0.15,
    "jitter": 0.25,
}
# A complete validation pass contains both COCO evaluation and loss evaluation.
# Running it every 500 steps was a major source of training interruptions.
EVALUATION_PERIOD = 2000

# Retain the best validation candidate by mean segmentation/keypoint AP.
# The test set is evaluated separately after checkpoint selection is complete.
TOP_VALIDATION_MEAN_AP_CHECKPOINTS = 1
RUN_FINAL_TEST_WITH_BEST_CHECKPOINT = False


def convert_cvat_rle(dataset_dicts):
    for record in dataset_dicts:
        for obj in record.get("annotations", []):
            seg = obj.get("segmentation")

            if not isinstance(seg, dict):
                continue

            counts = seg.get("counts")

            # CVAT 未压缩 RLE：整数列表 → pycocotools RLE bytes
            if isinstance(counts, list):
                obj["segmentation"] = mask_util.frPyObjects(
                    seg,
                    seg["size"][0],
                    seg["size"][1],
                )

            # JSON 压缩 RLE：字符串 → pycocotools 要求的 bytes
            elif isinstance(counts, str):
                obj["segmentation"] = dict(seg)
                obj["segmentation"]["counts"] = counts.encode("ascii")

    return dataset_dicts


def _find_image_for_json(json_path, file_name=None):
    """Find RGB image beside the annotation folder for this split."""
    if file_name is None:
        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        if not coco.get("images"):
            raise ValueError(f"No images[] in {json_path}")
        file_name = coco["images"][0]["file_name"]
    file_name = os.path.basename(file_name)
    split_root = os.path.dirname(os.path.dirname(json_path))
    rgb_path = os.path.join(split_root, "rgb", file_name)
    if not os.path.isfile(rgb_path):
        stem = os.path.splitext(file_name)[0]
        for ext in [".jpg", ".JPG", ".jpeg", ".png"]:
            candidate = os.path.join(split_root, "rgb", stem + ext)
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(f"RGB image not found: {rgb_path}")
    return rgb_path


def _find_depth_for_rgb(rgb_path):
    split_root = os.path.dirname(os.path.dirname(rgb_path))
    stem = os.path.splitext(os.path.basename(rgb_path))[0]
    depth_path = os.path.join(split_root, "depth", stem + ".png")
    if not os.path.isfile(depth_path):
        raise FileNotFoundError(f"Depth image not found: {depth_path}")
    return depth_path


def load_mushroom_per_image_json(json_dir):
    """
    Read one COCO JSON per image and convert it to Detectron2 dataset dicts.
    No manual merging of JSON files is required.
    """
    json_files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in: {json_dir}")

    dataset_dicts = []

    for json_path in json_files:
        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        if len(coco.get("images", [])) != 1:
            raise ValueError(
                f"{json_path} should contain exactly one image in images[]."
            )

        img_info = coco["images"][0]
        image_id = img_info["id"]
        rgb_path = _find_image_for_json(json_path, img_info["file_name"])
        depth_path = _find_depth_for_rgb(rgb_path)
        h, w = int(img_info["height"]), int(img_info["width"])

        # Sizes are already recorded in each COCO images[] record.  Avoid
        # decoding every RGB/depth image on each DatasetCatalog load.  The
        # mapper still validates files when a sample is actually used.
        if VERIFY_IMAGE_SIZES_AT_STARTUP:
            rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if rgb is None or depth is None:
                raise ValueError(f"Cannot read RGB/depth pair: {rgb_path}")
            if rgb.shape[:2] != (h, w) or depth.shape[:2] != (h, w):
                raise ValueError(
                    f"Image metadata/RGB/depth size mismatch for {os.path.basename(rgb_path)}: "
                    f"metadata={(h, w)}, RGB={rgb.shape[:2]}, depth={depth.shape[:2]}"
                )

        record = {
            "file_name": rgb_path,
            "depth_file_name": depth_path,
            "height": h,
            "width": w,
            "image_id": image_id,
            "json_file": json_path,
            "annotations": [],
        }

        for ann in coco.get("annotations", []):
            ann = copy.deepcopy(ann)
            if "keypoints" in ann and len(ann["keypoints"]) != 12:
                raise ValueError(f"{json_path}: annotation {ann.get('id')} does not have 4 keypoints")

            # Detectron2 needs bbox_mode when loading custom dictionaries.
            ann["bbox_mode"] = 1  # BoxMode.XYWH_ABS

            # Your current JSON uses category_id=1 for every mushroom.
            # Internally Detectron2 uses contiguous class id 0.
            ann["category_id"] = 0

            # Keep only non-crowd annotations.
            if ann.get("iscrowd", 0) == 0:
                record["annotations"].append(ann)

        # Filled by register_mushroom_dataset below.
        dataset_dicts.append(record)

    return dataset_dicts


def register_mushroom_dataset(name, json_dir):
    DatasetCatalog.register(
        name,
        # Convert CVAT's JSON-only RLE representation while loading the
        # dataset.  This is deliberately here (not only in DatasetMapper),
        # because COCOEvaluator reads DatasetCatalog directly before mapper
        # transforms are applied.
        lambda d=json_dir: convert_cvat_rle(load_mushroom_per_image_json(d))
    )
    MetadataCatalog.get(name).set(
        thing_classes=["mushroom"],
        keypoint_names=MUSHROOM_KEYPOINTS,
        keypoint_connection_rules=[
            ("top", "bottom", (255, 0, 0)),
            ("left", "right", (0, 255, 0)),
        ],
        keypoint_flip_map=[("left", "right")],
        evaluator_type="coco",
    )
    print(f"Registered Mushroom Dataset: {name} <- {json_dir}")


# Register only folders that actually exist.
dataset_names = []
for _name, _dir in SPLIT_JSON_DIRS.items():
    if os.path.isdir(_dir):
        register_mushroom_dataset(_name, _dir)
        dataset_names.append(_name)

if not dataset_names:
    raise FileNotFoundError(
        "No dataset split directories found. Please create "
        "data/{train,val,test}/annotations "
        "or set CAPPHENOFORMER_DATA_ROOT."
    )


class MushroomRGBDInstanceMapper:
    def __init__(
            self,
            tfm_gens=[],
            is_train=True,
            enable_depth_augmentation=False,
    ):
        self.is_train = is_train
        self.tfm_gens = tfm_gens
        self.enable_depth_augmentation = enable_depth_augmentation
        # self.img_format = image_format

        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {tfm_gens}")

    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """

        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        # Read RGB directly from .jpg and depth directly from .png.
        # IMREAD_UNCHANGED is important: it preserves the original depth
        # bit depth instead of converting it to 8-bit.
        rgb_path = dataset_dict["file_name"]
        depth_path = dataset_dict["depth_file_name"]

        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if rgb is None:
            raise ValueError(f"Cannot read RGB image: {rgb_path}")
        if depth is None:
            raise ValueError(f"Cannot read depth image: {depth_path}")

        if depth.ndim == 3:
            depth = depth[:, :, 0]

        if rgb.shape[:2] != depth.shape[:2]:
            raise ValueError(
                f"RGB/Depth size mismatch: {rgb.shape[:2]} vs {depth.shape[:2]}"
            )

        image = rgb.astype(np.float32, copy=True)
        depth = np.nan_to_num(depth).astype(np.float32, copy=True)
        depth = np.expand_dims(depth, axis=2)

        utils.check_image_size(dataset_dict, image)

        # Simulate occasional depth-sensor defects.  Previously every sample
        # received every augmentation, including costly elastic distortion.
        # Independent probabilities retain robustness without making the
        # entire training set look synthetic.
        if self.is_train and self.enable_depth_augmentation:
            augmented_depth = depth[:, :, 0].copy()
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["noise"]:
                augmented_depth = add_gaussian_noise(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["shift"]:
                augmented_depth = depth_shift(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["elastic"]:
                augmented_depth = elastic_distortion(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["blur"]:
                augmented_depth = apply_gaussian_blur(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["cutout"]:
                augmented_depth = cutout(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["dropout"]:
                augmented_depth = dropout(augmented_depth)
            if np.random.random() < DEPTH_AUGMENT_PROBABILITIES["jitter"]:
                augmented_depth = jitter(augmented_depth)
            depth = np.expand_dims(augmented_depth, axis=2)

        # Apply exactly the same geometric transforms to RGB and depth.
        # This is critical because your RGB and depth images are aligned.
        aug_input = T.AugInput(image, sem_seg=depth[:, :, 0])
        transforms = T.AugmentationList(self.tfm_gens)(aug_input)
        image = aug_input.image
        depth = np.expand_dims(aug_input.sem_seg, axis=2).astype(np.float32, copy=False)

        image = np.concatenate((image, depth), axis=2)

        # TODO: get padding mask
        # by feeding a "segmentation mask" to the same transforms
        padding_mask = np.ones(image.shape[:2])
        # the crop transformation has default padding value 0 for segmentation
        padding_mask = transforms.apply_segmentation(padding_mask)
        padding_mask = ~ padding_mask.astype(bool)

        image_shape = image.shape[:2]  # h, w

        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1))).to(dtype=torch.float32)
        dataset_dict["padding_mask"] = torch.as_tensor(np.ascontiguousarray(padding_mask))

        if not self.is_train:
            # USER: Modify this if you want to keep them for some reason.
            dataset_dict.pop("annotations", None)
            return dataset_dict

        # Build keypoint targets AFTER transforming and filtering instances so
        # masks, labels and points keep exactly the same order.
        if not dataset_dict.get("annotations"):
            return None

        if "annotations" in dataset_dict:
            raw_annos = dataset_dict.pop("annotations")

            # 让 CVAT 的 RLE mask 兼容 pycocotools
            for obj in raw_annos:
                seg = obj.get("segmentation")

                if isinstance(seg, dict):
                    counts = seg.get("counts")

                    # CVAT 未压缩 RLE：counts 是整数列表
                    if isinstance(counts, list):
                        obj["segmentation"] = mask_util.frPyObjects(
                            seg,
                            seg["size"][0],
                            seg["size"][1],
                        )

                    # JSON 压缩 RLE：counts 是字符串
                    elif isinstance(counts, str):
                        obj["segmentation"] = dict(seg)
                        obj["segmentation"]["counts"] = counts.encode("ascii")

            annos = [
                utils.transform_instance_annotations(
                    obj,
                    transforms,
                    image_shape,
                    keypoint_hflip_indices=utils.create_keypoint_hflip_indices(
                        ["mushroom_train"]
                    ),
                )
                for obj in raw_annos
                if obj.get("iscrowd", 0) == 0
            ]
            instances = utils.annotations_to_instances(annos, image_shape, mask_format="bitmask")
            instances.gt_boxes = instances.gt_masks.get_bounding_boxes()
            instances = utils.filter_empty_instances(instances)
            h, w = instances.image_size
            if hasattr(instances, 'gt_masks'):
                gt_masks = instances.gt_masks
                instances.gt_masks = gt_masks
            if len(instances) == 0:
                return None
            if not instances.has("gt_keypoints"):
                raise ValueError("Every mushroom annotation must have four COCO keypoints")
            kpts = instances.gt_keypoints.tensor.to(dtype=torch.float32)
            if kpts.ndim != 3 or kpts.shape[1:] != (4, 3):
                raise ValueError(f"Expected keypoints [N,4,3], got {tuple(kpts.shape)}")
            vis = kpts[:, :, 2]
            if not torch.all((vis == 0) | (vis == 1) | (vis == 2)):
                raise ValueError('COCO visibility must be 0, 1 or 2')
            image_h, image_w = image_shape
            normalized = kpts.clone()
            normalized[..., :2] /= kpts.new_tensor((image_w, image_h))
            normalized[..., :2].clamp_(0.0, 1.0)
            dataset_dict['kpts'] = normalized  # [instances,4,(x,y,v)]
            dataset_dict["labels"] = instances.gt_classes
            dataset_dict["instances"] = instances

        return dataset_dict


class MushroomCOCOEvaluator(COCOEvaluator):
    def __init__(self, *args, **kwargs):
        kwargs["allow_cached_coco"] = False
        # super(CrabLoadingCOCOEvaluator, self).__init__(*args, **kwargs)  # ToDo: set tasks?
        super().__init__(*args, **kwargs)  # ToDo: set tasks?

    def _derive_coco_results(self, coco_eval, iou_type, class_names=None):
        import itertools
        from tabulate import tabulate
        from detectron2.utils.logger import create_small_table

        """
        Derive the desired score numbers from summarized COCOeval.

        Args:
            coco_eval (None or COCOEval): None represents no predictions from model.
            iou_type (str):
            class_names (None or list[str]): if provided, will use it to predict
                per-category AP.

        Returns:
            a dict of {metric name: score}
        """

        metrics = {
            "bbox": [
                "AP",
                "AP50",
                "AP75",
                "APs",
                "APm",
                "APl",
                "AR1",
                "AR10",
                "AR100",
                "ARs",
                "ARm",
                "ARl",
            ],
            "segm": [
                "AP",
                "AP50",
                "AP75",
                "APs",
                "APm",
                "APl",
                "AR1",
                "AR10",
                "AR100",
                "ARs",
                "ARm",
                "ARl",
            ],
            "keypoints": [
                "AP",
                "AP50",
                "AP75",
                "APm",
                "APl",
                "AR",
                "AR50",
                "AR75",
                "ARm",
                "ARl",
            ],  # AP for OKS
        }[iou_type]

        if coco_eval is None:
            self._logger.warn("No predictions from the model!")
            return {metric: float("nan") for metric in metrics}

        # the standard metrics
        results = {
            metric: float(
                coco_eval.stats[idx] * 100 if coco_eval.stats[idx] >= 0 else "nan"
            )
            for idx, metric in enumerate(metrics)
        }
        self._logger.info(
            "Evaluation results for {}: \n".format(iou_type)
            + create_small_table(results)
        )
        if not np.isfinite(sum(results.values())):
            self._logger.info("Some metrics cannot be computed and is shown as NaN.")

        if class_names is None or len(class_names) <= 1:
            return results
        # Compute per-category AP
        # from https://github.com/facebookresearch/Detectron/blob/a6a835f5b8208c45d0dce217ce9bbda915f44df7/detectron/datasets/json_dataset_evaluator.py#L222-L252 # noqa
        precisions = coco_eval.eval["precision"]
        # precision has dims (iou, recall, cls, area range, max dets)
        assert len(class_names) == precisions.shape[2]

        results_per_category = []
        for idx, name in enumerate(class_names):
            # area range index 0: all area ranges
            # max dets index -1: typically 100 per image
            precision = precisions[:, :, idx, 0, -1]
            precision = precision[precision > -1]
            ap = np.mean(precision) if precision.size else float("nan")
            results_per_category.append(("{}".format(name), float(ap * 100)))

        # tabulate it
        N_COLS = min(6, len(results_per_category) * 2)
        results_flatten = list(itertools.chain(*results_per_category))
        results_2d = itertools.zip_longest(
            *[results_flatten[i::N_COLS] for i in range(N_COLS)]
        )
        table = tabulate(
            results_2d,
            tablefmt="pipe",
            floatfmt=".3f",
            headers=["category", "AP"] * (N_COLS // 2),
            numalign="left",
        )
        self._logger.info("Per-category {} AP: \n".format(iou_type) + table)

        results.update({"AP -" + name: ap for name, ap in results_per_category})

        return results


class LossEvalHook(HookBase):
    def __init__(self, eval_period, model, data_loader):
        self._model = model
        self._period = eval_period
        self._data_loader = data_loader

    def _do_loss_eval(self):
        # Copying inference_on_dataset from evaluator.py
        total = len(self._data_loader)
        num_warmup = min(5, total - 1)

        start_time = time.perf_counter()
        total_compute_time = 0
        losses = []
        for idx, inputs in enumerate(self._data_loader):
            if idx == num_warmup:
                start_time = time.perf_counter()
                total_compute_time = 0
            start_compute_time = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            total_compute_time += time.perf_counter() - start_compute_time
            iters_after_start = idx + 1 - num_warmup * int(idx >= num_warmup)
            seconds_per_img = total_compute_time / iters_after_start
            if idx >= num_warmup * 2 or seconds_per_img > 5:
                total_seconds_per_img = (time.perf_counter() - start_time) / iters_after_start
                eta = datetime.timedelta(seconds=int(total_seconds_per_img * (total - idx - 1)))
                log_every_n_seconds(
                    logging.INFO,
                    "Loss on Validation  done {}/{}. {:.4f} s / img. ETA={}".format(
                        idx + 1, total, seconds_per_img, str(eta)
                    ),
                    n=5,
                )
            loss_batch = self._get_loss(inputs)
            losses.append(loss_batch)
        mean_loss = np.mean(losses)
        self.trainer.storage.put_scalar('validation_loss', mean_loss)
        comm.synchronize()

        return losses

    def _get_loss(self, data):
        # How loss is calculated on train_loop
        # Loss evaluation does not call backward; retaining an autograd graph
        # here wastes memory and makes every validation pass slower.
        with torch.no_grad():
            metrics_dict = self._model(data)
        metrics_dict = {
            k: v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
            for k, v in metrics_dict.items()
        }
        total_losses_reduced = sum(loss for loss in metrics_dict.values())
        return total_losses_reduced

    def after_step(self):
        next_iter = self.trainer.iter + 1
        is_final = next_iter == self.trainer.max_iter
        if is_final or (self._period > 0 and next_iter % self._period == 0):
            self._do_loss_eval()
        self.trainer.storage.put_scalars(timetest=12)


class TopValidationMeanAPCheckpointHook(HookBase):
    """Keep the top-K checkpoints by mean validation segmentation/keypoint AP."""

    def __init__(self, eval_period, output_dir, top_k):
        self._period = int(eval_period)
        self._output_dir = output_dir
        self._top_k = int(top_k)
        self._entries = []
        self._metadata_path = os.path.join(output_dir, "top_validation_mean_ap.json")
        self._logger = logging.getLogger("detectron2.trainer")

    @staticmethod
    def extract_ap(results, task):
        if not isinstance(results, dict):
            return None
        task_results = results.get(task)
        if not isinstance(task_results, dict):
            return None
        try:
            value = float(task_results.get("AP"))
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    @staticmethod
    def _sort_entries(entries):
        return sorted(
            entries,
            key=lambda entry: (-float(entry["validation_mean_ap"]), int(entry["iteration"])),
        )

    def before_train(self):
        """Restore the retained candidate pool when training is resumed."""
        if not comm.is_main_process() or not os.path.isfile(self._metadata_path):
            return
        try:
            with open(self._metadata_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            if data.get("selection_metric") != "mean(segm_ap,keypoints_ap)":
                return
            restored = []
            for entry in data.get("candidates", []):
                checkpoint = str(entry["checkpoint"])
                segm_ap = float(entry["validation_segm_ap"])
                keypoints_ap = float(entry["validation_keypoints_ap"])
                mean_ap = float(entry["validation_mean_ap"])
                iteration = int(entry["iteration"])
                if (
                    np.isfinite(segm_ap)
                    and np.isfinite(keypoints_ap)
                    and np.isfinite(mean_ap)
                    and os.path.isfile(os.path.join(self._output_dir, checkpoint))
                ):
                    restored.append({
                        "checkpoint": checkpoint,
                        "iteration": iteration,
                        "validation_segm_ap": segm_ap,
                        "validation_keypoints_ap": keypoints_ap,
                        "validation_mean_ap": mean_ap,
                    })
            ordered = self._sort_entries(restored)
            self._entries = ordered[:self._top_k]
            for entry in ordered[self._top_k:]:
                self._remove_checkpoint(entry['checkpoint'])
            self._write_metadata()
            self._logger.info(
                "Restored %d validation mean-AP candidate checkpoint(s) from %s",
                len(self._entries), self._metadata_path,
            )
        except (OSError, ValueError, TypeError, KeyError) as error:
            self._logger.warning("Ignoring invalid top-K mean-AP metadata: %s", error)

    def _get_validation_scores(self):
        results = getattr(self.trainer, "_last_eval_results", None)
        segm_ap = self.extract_ap(results, "segm")
        keypoints_ap = self.extract_ap(results, "keypoints")
        if segm_ap is None or keypoints_ap is None:
            return None
        return segm_ap, keypoints_ap, (segm_ap + keypoints_ap) / 2.0

    def _write_metadata(self):
        payload = {
            "selected_from_dataset": "mushroom_val",
            "selection_metric": "mean(segm_ap,keypoints_ap)",
            "top_k": self._top_k,
            "candidates": self._entries,
        }
        temporary_path = self._metadata_path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary_path, self._metadata_path)

    def _is_candidate(self, mean_ap):
        return (
            len(self._entries) < self._top_k
            or mean_ap > self._entries[-1]["validation_mean_ap"]
        )

    def _remove_checkpoint(self, checkpoint):
        """Delete only evicted candidates created by this hook inside OUTPUT_DIR."""
        if not checkpoint.startswith("model_val_mean_ap_iter_"):
            return
        checkpoint_path = os.path.abspath(os.path.join(self._output_dir, checkpoint))
        if os.path.dirname(checkpoint_path) != os.path.abspath(self._output_dir):
            return
        try:
            if os.path.isfile(checkpoint_path):
                os.remove(checkpoint_path)
        except OSError as error:
            self._logger.warning("Could not remove evicted candidate %s: %s", checkpoint, error)

    def after_step(self):
        # DefaultTrainer's EvalHook has already populated _last_eval_results.
        next_iter = self.trainer.iter + 1
        is_eval_step = (
            next_iter == self.trainer.max_iter
            or (self._period > 0 and next_iter % self._period == 0)
        )
        if not is_eval_step:
            return

        scores = self._get_validation_scores()
        if comm.is_main_process():
            if scores is None:
                self._logger.warning(
                    "Validation did not return both segm/AP and keypoints/AP; no candidate was saved."
                )
            else:
                segm_ap, keypoints_ap, mean_ap = scores
                if self._is_candidate(mean_ap):
                    checkpoint_stem = f"model_val_mean_ap_iter_{next_iter:07d}"
                    checkpoint_name = checkpoint_stem + ".pth"
                    self.trainer.checkpointer.save(
                        checkpoint_stem,
                        iteration=self.trainer.iter,
                        validation_segm_ap=segm_ap,
                        validation_keypoints_ap=keypoints_ap,
                        validation_mean_ap=mean_ap,
                    )
                    self._entries = [
                        entry for entry in self._entries
                        if entry["checkpoint"] != checkpoint_name
                    ]
                    self._entries.append({
                        "checkpoint": checkpoint_name,
                        "iteration": int(next_iter),
                        "validation_segm_ap": segm_ap,
                        "validation_keypoints_ap": keypoints_ap,
                        "validation_mean_ap": mean_ap,
                    })
                    self._entries = self._sort_entries(self._entries)
                    evicted_entries = self._entries[self._top_k:]
                    self._entries = self._entries[:self._top_k]
                    for entry in evicted_entries:
                        self._remove_checkpoint(entry["checkpoint"])
                    self._write_metadata()
                    self._logger.info(
                        "Saved validation top-%d candidate: segm AP=%.6f, keypoints AP=%.6f, "
                        "mean AP=%.6f at iteration %d (%d candidate(s) retained).",
                        self._top_k, segm_ap, keypoints_ap, mean_ap, next_iter,
                        len(self._entries),
                    )
        comm.synchronize()

class MushroomTrainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to MaskFormer.
    """

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each
        builtin dataset. For your own dataset, you can simply create an
        evaluator manually in your script and do not have to worry about the
        hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        # evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        evaluator_type = "coco"
        if evaluator_type == "coco":
            evaluator_list.append(
                MushroomCOCOEvaluator(dataset_name, output_dir=output_folder,
                                      kpt_oks_sigmas=cfg.TEST.KEYPOINT_OKS_SIGMAS)
            )
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def build_train_loader(cls, cfg):
        if cfg.INPUT.DATASET_MAPPER_NAME == "CocoInstanceMapper":

            augmentation = True

            if augmentation:
                print('Augmentation is True')
                tfm_gens = [
                    T.RandomBrightness(0.9, 1.2),
                    T.RandomContrast(0.9, 1.2),
                    T.RandomSaturation(0.9, 1.2),
                    T.RandomLighting(255)
                ]
            else:
                print('Augmentation is False')
                tfm_gens = []

            mapper = MushroomRGBDInstanceMapper(
                is_train=True,
                tfm_gens=tfm_gens,
                enable_depth_augmentation=ENABLE_DEPTH_AUGMENTATION,
            )

            return build_detection_train_loader(
                cfg,
                mapper=mapper
            )

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):

        return build_detection_test_loader(
            cfg, dataset_name, mapper=MushroomRGBDInstanceMapper(is_train=False, tfm_gens=[])
        )

    @classmethod
    def build_loss_eval_loader(cls, cfg, dataset_name):
        """Validation loader for loss computation, not COCO inference.

        The regular test mapper intentionally removes annotations before model
        inference.  A loss pass needs instances and keypoints, so retain them
        while keeping validation deterministic by using no augmentations.
        """
        return build_detection_test_loader(
            cfg, dataset_name, mapper=MushroomRGBDInstanceMapper(is_train=True, tfm_gens=[])
        )

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
        weight_decay_embed = cfg.SOLVER.WEIGHT_DECAY_EMBED

        defaults = {}
        defaults["lr"] = cfg.SOLVER.BASE_LR
        defaults["weight_decay"] = cfg.SOLVER.WEIGHT_DECAY

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)
                if "backbone" in module_name:
                    hyperparams["lr"] = (
                            hyperparams["lr"] * cfg.SOLVER.BACKBONE_MULTIPLIER
                    )
                if (
                        "relative_position_bias_table" in module_param_name
                        or "absolute_pos_embed" in module_param_name
                ):
                    # print(module_param_name)
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                    cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                    and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                    and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(
                        *[x["params"] for x in self.param_groups]
                    )
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA.
        logger.info("Running inference with test-time augmentation ...")
        model = SemanticSegmentorWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res

    def build_hooks(self):
        hooks = super().build_hooks()
        if len(self.cfg.DATASETS.TEST) > 0:
            val_name = self.cfg.DATASETS.TEST[0]
            hooks.insert(-1, LossEvalHook(
                self.cfg.TEST.EVAL_PERIOD,
                self.model,
                self.build_loss_eval_loader(self.cfg, val_name),
            ))
            # Insert after DefaultTrainer's EvalHook: retain the top validation
            # candidates by the mean of segmentation AP and keypoint AP.
            hooks.insert(-1, TopValidationMeanAPCheckpointHook(
                self.cfg.TEST.EVAL_PERIOD,
                self.cfg.OUTPUT_DIR,
                TOP_VALIDATION_MEAN_AP_CHECKPOINTS,
            ))
        return hooks


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg.OUTPUT_DIR = os.environ.get(
        "CAPPHENOFORMER_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "output", "group_pose_rgbd_4kp"))
    cfg.TEST.KEYPOINT_OKS_SIGMAS = [0.2, 0.2, 0.2, 0.2]  # relaxed cap-keypoint OKS tolerance

    # for poly lr schedule
    add_deeplab_config(cfg)

    ## Adding configurations from config functions
    # If we are doing dual patch SWIN
    if os.path.basename(args.config_file) == "maskformer2_dual_patch_swin_tiny.yaml":
        print_colored("Add Dual Swin Configuration for Dual Patches", 'red')
        add_dual_swin_maskformer2_config(cfg)
    else:
        add_maskformer2_config(cfg)

    add_group_pose_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    default_setup(cfg, args)
    cfg.DATASETS.TRAIN = ("mushroom_train",)
    cfg.DATASETS.TEST = ("mushroom_val",) if "mushroom_val" in DatasetCatalog.list() else ("mushroom_train",)

    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 1
    cfg.SOLVER.IMS_PER_BATCH = 5
    cfg.SOLVER.MAX_ITER = 100000
    cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES = 100  # MAA: 20,30,50,100

    # RGB-D Stats
    # Regular model (Early Fusion): takes RGB-D, 4 channels
    # Dual patch (Intermediate Fusion): takes RGB-D, 4 channels
    # Dual backbone (Late Fusion): takes RGB only data, Depth is hard coded
    intact_mean = [44.53766757, 73.17263865, 52.85218037, 12.62195593]  # BGRD
    intact_std = [25.17313806, 41.2114908, 21.94960777, 15.38459126]  # BGRD

    # MAA: Dual Backbone (Late Fusion) takes RGB only
    if os.path.basename(args.config_file) == "maskformer2_dual_swin_tiny.yaml":
        cfg.MODEL.PIXEL_MEAN = intact_mean[0:3]
        cfg.MODEL.PIXEL_STD = intact_std[0:3]
    else:
        cfg.MODEL.PIXEL_MEAN = intact_mean
        cfg.MODEL.PIXEL_STD = intact_std

    cfg.TEST.EVAL_PERIOD = EVALUATION_PERIOD
    cfg.SOLVER.CHECKPOINT_PERIOD = 10000

    cfg.TEST.DETECTIONS_PER_IMAGE = 15
    cfg.MODEL.MASK_FORMER.NO_OBJECT_WEIGHT = 0.1
    cfg.DATALOADER.NUM_WORKERS = 2

    # Setup logger for "mask_former" module
    setup_logger(
        output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="mask2former"
    )

    return cfg


class GenericMaskPatched(GenericMask):
    def __init__(self, *args, **kwargs):
        super(GenericMaskPatched, self).__init__(*args, **kwargs)

    def mask_to_polygons(self, mask):
        # cv2.RETR_CCOMP flag retrieves all the contours and arranges them to a 2-level
        # hierarchy. External contours (boundary) of the object are placed in hierarchy-1.
        # Internal contours (holes) are placed in hierarchy-2.
        # cv2.CHAIN_APPROX_NONE flag gets vertices of polygons from contours.
        mask = np.ascontiguousarray(mask)  # some versions of cv2 does not support incontiguous arr
        # res = cv2.findContours(mask.astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        # hierarchy = res[-1]
        # if hierarchy is None:  # empty mask
        #     return [], False
        # has_holes = (hierarchy.reshape(-1, 4)[:, 3] >= 0).sum() > 0
        # res = res[-2]
        # # res = [x.flatten() for x in res]

        res = cv2.findContours(mask.astype("uint8"), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        hierarchy = res[-1]
        if hierarchy is None:  # empty mask
            return [], False
        has_holes = (hierarchy.reshape(-1, 4)[:, 3] >= 0).sum() > 0
        res_orig = res[-2]
        res_holes = [res_orig[i].flatten() for i in range(len(res_orig)) if
                     hierarchy[0][i][3] > -1]  # this gives only holes
        res_external = [res_orig[i].flatten() for i in range(len(res_orig)) if
                        hierarchy[0][i][3] == -1]  # this gives only external (with holes filled in)
        res = [res_orig[i].flatten() for i in range(len(res_orig))]  # this gives holes and external (default)

        # if has_holes:
        #     print('HOLEY', len(res_external), len(res_holes), len(res))
        # else:
        #     print('NORMAL', len(res_external), len(res))

        # These coordinates from OpenCV are integers in range [0, W-1 or H-1].
        # We add 0.5 to turn them into real-value coordinate space. A better solution
        # would be to first +0.5 and then dilate the returned polygon by 0.5.
        res = [x + 0.5 for x in res if len(x) >= 6]
        return res, has_holes, res_external, res_holes

    @property
    def polygons(self):
        if self._polygons is None:
            self._polygons, self._has_holes, self._external_polygons, self._internal_polygons = self.mask_to_polygons(
                self._mask)
        return self._polygons

    @property
    def external_polygons(self):
        if self._polygons is None:
            self._polygons, self._has_holes, self._external_polygons, self._internal_polygons = self.mask_to_polygons(
                self._mask)
        return self._external_polygons

    @property
    def internal_polygons(self):
        if self._polygons is None:
            self._polygons, self._has_holes, self._external_polygons, self._internal_polygons = self.mask_to_polygons(
                self._mask)
        return self._internal_polygons

    @property
    def has_holes(self):
        if self._has_holes is None:
            if self._mask is not None:
                self._polygons, self._has_holes, self._external_polygons, self._internal_polygons = self.mask_to_polygons(
                    self._mask)
            else:
                self._has_holes = False  # if original format is polygon, does not have holes
        return self._has_holes


class VisualizerPatched(Visualizer):
    def __init__(self, *args, **kwargs):
        super(VisualizerPatched, self).__init__(*args, **kwargs)

    def draw_instance_predictions(self, predictions):
        from detectron2.utils.visualizer import ColorMode, _create_text_labels

        """
        Draw instance-level prediction results on an image.

        Args:
            predictions (Instances): the output of an instance detection/segmentation
                model. Following fields will be used to draw:
                "pred_boxes", "pred_classes", "scores", "pred_masks" (or "pred_masks_rle").

        Returns:
            output (VisImage): image object with visualizations.
        """
        boxes = predictions.pred_boxes if predictions.has("pred_boxes") else None
        scores = predictions.scores if predictions.has("scores") else None
        classes = predictions.pred_classes.tolist() if predictions.has("pred_classes") else None
        labels = _create_text_labels(classes, scores, self.metadata.get("thing_classes", None))
        keypoints = predictions.pred_keypoints if predictions.has("pred_keypoints") else None

        if predictions.has("pred_masks"):
            masks = np.asarray(predictions.pred_masks)
            masks = [GenericMaskPatched(x, self.output.height, self.output.width) for x in
                     masks]  # GenericMaskPatched instead
        else:
            masks = None

        if self._instance_mode == ColorMode.SEGMENTATION and self.metadata.get("thing_colors"):
            colors = [
                # self._jitter([x / 255 for x in self.metadata.thing_colors[c]]) for c in classes
            ]
            alpha = 0.8
        else:
            colors = None
            alpha = 0.5

        if self._instance_mode == ColorMode.IMAGE_BW:
            self.output.reset_image(
                self._create_grayscale_image(
                    (predictions.pred_masks.any(dim=0) > 0).numpy()
                    if predictions.has("pred_masks")
                    else None
                )
            )
            alpha = 0.3

        self.overlay_instances(
            masks=masks,
            boxes=boxes,
            labels=labels,
            keypoints=keypoints,
            assigned_colors=colors,
            alpha=alpha,
        )
        return self.output

    def draw_mask(self, mask, color, edge_color=None, alpha=0.5):
        # the difference between this and draw polygons is that this implementation uses path,
        # which can draw holes, whereas polygon cannot.
        """
        Args:
            segment: numpy array of shape Nx2, containing all the points in the polygon.
            color: color of the polygon. Refer to `matplotlib.colors` for a full list of
                formats that are accepted.
            edge_color: color of the polygon edges. Refer to `matplotlib.colors` for a
                full list of formats that are accepted. If not provided, a darker shade
                of the polygon color will be used instead.
            alpha (float): blending efficient. Smaller values lead to more transparent masks.

        Returns:
            output (VisImage): image object with polygon drawn.
        """
        import matplotlib as mpl
        import matplotlib.colors as mplc
        from matplotlib.patches import PathPatch
        from matplotlib.path import Path

        if edge_color is None:
            # make edge color darker than the polygon color
            if alpha > 0.8:
                edge_color = self._change_color_brightness(color, brightness_factor=-0.7)
            else:
                edge_color = color
        edge_color = mplc.to_rgb(edge_color) + (1,)

        # segment = mask.external_polygons[1].reshape(-1, 2)
        # polygon = mpl.patches.Polygon(
        #     segment,
        #     fill=True,
        #     facecolor=mplc.to_rgb(color) + (alpha,),
        #     edgecolor=edge_color,
        #     linewidth=max(self._default_font_size // 15 * self.output.scale, 1),
        # )
        # self.output.ax.add_patch(polygon)

        total_path = []
        total_actions = []

        # add polygons function
        def add_polygon(polygons):
            for polygon in polygons:
                polygon = np.array(polygon).reshape(-1, 2)

                if len(polygon > 4):
                    total_path.extend(polygon)
                    actions = [Path.MOVETO] + [Path.LINETO] * (len(polygon) - 2) + [Path.CLOSEPOLY]
                    total_actions.extend(actions)

        # add all polygons
        add_polygon(mask.external_polygons)
        add_polygon(mask.internal_polygons)

        try:
            path = Path(total_path, total_actions)
            patch = PathPatch(
                path,
                fill=True,
                facecolor=mplc.to_rgb(color) + (alpha,),
                edgecolor=edge_color,
                linewidth=max(self._default_font_size // 15 * self.output.scale, 1),
            )
            self.output.ax.add_patch(patch)
        except:
            print(len(total_path), 'total_path')
            print(len(total_actions), 'total_actions')

        return self.output

    def overlay_instances(
            self,
            *,
            boxes=None,
            labels=None,
            masks=None,
            keypoints=None,
            assigned_colors=None,
            alpha=0.5,
    ):
        """
        Args:
            boxes (Boxes, RotatedBoxes or ndarray): either a :class:`Boxes`,
                or an Nx4 numpy array of XYXY_ABS format for the N objects in a single image,
                or a :class:`RotatedBoxes`,
                or an Nx5 numpy array of (x_center, y_center, width, height, angle_degrees) format
                for the N objects in a single image,
            labels (list[str]): the text to be displayed for each instance.
            masks (masks-like object): Supported types are:

                * :class:`detectron2.structures.PolygonMasks`,
                  :class:`detectron2.structures.BitMasks`.
                * list[list[ndarray]]: contains the segmentation masks for all objects in one image.
                  The first level of the list corresponds to individual instances. The second
                  level to all the polygon that compose the instance, and the third level
                  to the polygon coordinates. The third level should have the format of
                  [x0, y0, x1, y1, ..., xn, yn] (n >= 3).
                * list[ndarray]: each ndarray is a binary mask of shape (H, W).
                * list[dict]: each dict is a COCO-style RLE.
            keypoints (Keypoint or array like): an array-like object of shape (N, K, 3),
                where the N is the number of instances and K is the number of keypoints.
                The last dimension corresponds to (x, y, visibility or score).
            assigned_colors (list[matplotlib.colors]): a list of colors, where each color
                corresponds to each mask or box in the image. Refer to 'matplotlib.colors'
                for full list of formats that the colors are accepted in.
        Returns:
            output (VisImage): image object with visualizations.
        """
        from detectron2.utils.colormap import random_color
        from detectron2.utils.visualizer import _SMALL_OBJECT_AREA_THRESH

        num_instances = 0
        if boxes is not None:
            boxes = self._convert_boxes(boxes)
            num_instances = len(boxes)
        if masks is not None:
            masks = self._convert_masks(masks)
            if num_instances:
                assert len(masks) == num_instances
            else:
                num_instances = len(masks)
        if keypoints is not None:
            if num_instances:
                assert len(keypoints) == num_instances
            else:
                num_instances = len(keypoints)
            keypoints = self._convert_keypoints(keypoints)
        if labels is not None:
            assert len(labels) == num_instances
        if assigned_colors is None:
            assigned_colors = [random_color(rgb=True, maximum=1) for _ in range(num_instances)]
        if num_instances == 0:
            return self.output
        if boxes is not None and boxes.shape[1] == 5:
            return self.overlay_rotated_instances(
                boxes=boxes, labels=labels, assigned_colors=assigned_colors
            )

        # Display in largest to smallest order to reduce occlusion.
        areas = None
        if boxes is not None:
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        elif masks is not None:
            areas = np.asarray([x.area() for x in masks])

        if areas is not None:
            sorted_idxs = np.argsort(-areas).tolist()
            # Re-order overlapped instances in descending order.
            boxes = boxes[sorted_idxs] if boxes is not None else None
            labels = [labels[k] for k in sorted_idxs] if labels is not None else None
            masks = [masks[idx] for idx in sorted_idxs] if masks is not None else None
            assigned_colors = [assigned_colors[idx] for idx in sorted_idxs]
            keypoints = keypoints[sorted_idxs] if keypoints is not None else None

        for i in range(num_instances):
            color = assigned_colors[i]
            if boxes is not None:
                self.draw_box(boxes[i], edge_color=color)

            if masks is not None:
                if len(masks[i].internal_polygons) > 0:  # there are holes
                    self.draw_mask(masks[i], color, alpha=alpha)
                else:
                    for segment in masks[i].polygons:
                        self.draw_polygon(segment.reshape(-1, 2), color, alpha=alpha)

            if labels is not None:
                # first get a box
                if boxes is not None:
                    x0, y0, x1, y1 = boxes[i]
                    text_pos = (x0, y0)  # if drawing boxes, put text on the box corner.
                    horiz_align = "left"
                elif masks is not None:
                    # skip small mask without polygon
                    if len(masks[i].polygons) == 0:
                        continue

                    x0, y0, x1, y1 = masks[i].bbox()

                    # draw text in the center (defined by median) when box is not drawn
                    # median is less sensitive to outliers.
                    text_pos = np.median(masks[i].mask.nonzero(), axis=1)[::-1]
                    horiz_align = "center"
                else:
                    continue  # drawing the box confidence for keypoints isn't very useful.
                # for small objects, draw text at the side to avoid occlusion
                instance_area = (y1 - y0) * (x1 - x0)
                if (
                        instance_area < _SMALL_OBJECT_AREA_THRESH * self.output.scale
                        or y1 - y0 < 40 * self.output.scale
                ):
                    if y1 >= self.output.height - 5:
                        text_pos = (x1, y0)
                    else:
                        text_pos = (x0, y1)

                height_ratio = (y1 - y0) / np.sqrt(self.output.height * self.output.width)
                lighter_color = self._change_color_brightness(color, brightness_factor=0.7)
                font_size = (
                        np.clip((height_ratio - 0.02) / 0.08 + 1, 1.2, 2)
                        * 0.5
                        * self._default_font_size
                )
                self.draw_text(
                    labels[i],
                    text_pos,
                    color=lighter_color,
                    horizontal_alignment=horiz_align,
                    font_size=font_size,
                )

        # draw keypoints
        if keypoints is not None:
            for keypoints_per_instance in keypoints:
                self.draw_and_connect_keypoints(keypoints_per_instance)

        return self.output


def main(args):
    """Train with validation evaluation only; never tune on the test split."""
    cfg = setup(args)
    trainer = MushroomTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()

def rgb_result_imshow(image, original_image):
    # cv2 BGR image => cv2 RGB image => change range to [0, 1] and make it a tensor => PIL Image and show it
    im1 = torchvision.transforms.ToPILImage()(
        torch.Tensor(np.transpose(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255, (2, 0, 1))))
    im2 = torchvision.transforms.ToPILImage()(
        torch.Tensor(np.transpose(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB) / 255, (2, 0, 1))))
    Image.fromarray(np.hstack((np.array(im1), np.array(im2)))).show()


def rgb_depth_result_imshow(image, original_image, depth_image):
    if len(depth_image.shape) == 3:
        depth_image = np.squeeze(depth_image)  # Squeeze any extra dimension if it's 3D

    im1 = torchvision.transforms.ToPILImage()(
        torch.Tensor(np.transpose(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255, (2, 0, 1))))
    im2 = torchvision.transforms.ToPILImage()(
        torch.Tensor(np.transpose(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB) / 255, (2, 0, 1))))

    depth_image_normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX)
    depth_image_inverted = 255 - depth_image_normalized  # Invert the depth values

    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image_inverted), cv2.COLORMAP_JET)

    # Set up the plot to display RGB images and depth colormap
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(im1)
    axs[0].set_title("Image with Visualized Data")
    axs[0].axis('off')

    axs[1].imshow(im2)
    axs[1].set_title("Original Image")
    axs[1].axis('off')

    # Show the depth image with jet colormap and color bar
    depth_display = axs[2].imshow(depth_colormap)
    axs[2].set_title("Depth Image")
    axs[2].axis('off')

    norm = mpl.colors.Normalize(vmin=np.min(depth_image), vmax=np.max(depth_image))
    sm = plt.cm.ScalarMappable(cmap='jet', norm=norm)
    sm.set_array([])  # Required for colorbar

    cbar = fig.colorbar(sm, ax=axs[2], fraction=0.046, pad=0.04)
    cbar.set_label('Depth (mm)', rotation=90, labelpad=20)

    # Display the plot
    plt.show()


def preview_dataset():
    """Preview the first few RGB-D samples and their annotations."""
    train_dicts = DatasetCatalog.get("mushroom_train")
    metadata = MetadataCatalog.get("mushroom_train")

    for d in train_dicts[:5]:
        rgb = cv2.imread(d["file_name"], cv2.IMREAD_COLOR)
        depth = cv2.imread(d["depth_file_name"], cv2.IMREAD_UNCHANGED)

        visualizer = Visualizer(rgb[:, :, ::-1], metadata=metadata, scale=1.0)
        out = visualizer.draw_dataset_dict(d)

        depth_display = depth.astype(np.float32)
        if np.ptp(depth_display) > 0:
            depth_display = cv2.normalize(
                depth_display, None, 0, 255, cv2.NORM_MINMAX
            )
        depth_display = depth_display.astype(np.uint8)
        depth_colormap = cv2.applyColorMap(depth_display, cv2.COLORMAP_JET)

        fig, axs = plt.subplots(1, 2, figsize=(12, 5))
        axs[0].imshow(out.get_image())
        axs[0].set_title(os.path.basename(d["file_name"]))
        axs[0].axis("off")
        axs[1].imshow(cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB))
        axs[1].set_title("Depth")
        axs[1].axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    if "mushroom_train" not in DatasetCatalog.list():
        raise RuntimeError(
            "Training split not found. Expected: data/train/annotations/*.json"
        )
    # preview_dataset() # Preview dataset images with annotations for debugging.
    args = default_argument_parser().parse_args()

    ##############################################################################################################################################
    # MAA: Regular Configurations
    # args.config_file = "CrabFormer/configs/coco/instance-segmentation/maskformer2_R50_bs16_50ep.yaml" #trains with ResNet50 RGBD input
    args.config_file = os.path.join(PROJECT_ROOT, "configs/coco/instance-segmentation/swin/maskformer2_swin_large_IN21k_384_bs16_100ep.yaml")
    # args.config_file = "CrabFormer/configs/coco/instance-segmentation/swin/maskformer2_swin_tiny_bs16_50ep.yaml" #SWIN-Tiny RGBD input

    # MAA: Dual Backbone Configurations
    # args.config_file = "CrabFormer/configs/coco/instance-segmentation/swin/MAA/maskformer2_dual_swin_tiny.yaml" #SWIN-Tiny Dual Backbone

    # MAA: Dual Patch Configurations
    # args.config_file = "CrabFormer/configs/coco/instance-segmentation/swin/MAA/maskformer2_dual_patch_swin_tiny.yaml" #SWIN-Tiny Dual Patch
    ###########################################################################################################################################

    # Initial Training Weights
    args.opts = ["MODEL.WEIGHTS", '']  # Model tensors only; do not use --resume for a new keypoint head.
    # args.opts = ["MODEL.WEIGHTS", "Mask2Former/mask2former/modeling/backbone/swin_large_patch4_window12_384_22k.pkl"]

    args.resume = False
    args.num_gpus = 1

    # print("Command Line Args:", args)

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )

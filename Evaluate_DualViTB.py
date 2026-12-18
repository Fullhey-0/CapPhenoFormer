#!/usr/bin/env python3
"""Evaluate a saved RGB ViT-B/16 + depth ViT-S+/16 run on its held-out test split."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--checkpoint',default='model_best.pth')
    parser.add_argument('--dino-repo',type=Path)
    parser.add_argument('--rgb-weights',type=Path)
    parser.add_argument('--depth-weights',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--oks-sigma',type=float,default=None,
                        help='Override saved OKS sigma for all four endpoints; report this change with results')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--skip-visualizations',action='store_true')
    args=parser.parse_args()
    if args.oks_sigma is not None and args.oks_sigma<=0:parser.error('oks-sigma must be positive')
    if not (args.data_root/'test/annotations').is_dir():parser.error('Missing test/annotations directory')
    return args


def main():
    args=parse_args()
    os.environ['CAPPHENOFORMER_DATA_ROOT']=str(args.data_root.expanduser().resolve())
    from detectron2.utils.logger import setup_logger
    from pycocotools.coco import COCO
    import Evaluate_Mushroom_Test as evaluation
    from model_io import load_model_for_inference
    from evaluate_boundary_iou_coco import evaluate as evaluate_boundary_iou
    from evaluate_group_pose_visibility import (
        collect_visibility_predictions,evaluate_localization_by_visibility,evaluate_visibility)

    if 'mushroom_test' not in evaluation.mushroom_training.DatasetCatalog.list():
        raise ValueError('The test split was not registered')
    model,saved_cfg=load_model_for_inference(args.run_dir,args.checkpoint,args.dino_repo,
                                           args.rgb_weights,args.depth_weights,args.device)
    cfg=saved_cfg.clone();cfg.defrost()
    folder=Path(cfg.OUTPUT_DIR)
    output=args.output_dir.resolve() if args.output_dir else folder/'test_evaluation'
    output.mkdir(parents=True,exist_ok=True)
    cfg.OUTPUT_DIR=str(output)
    cfg.DATASETS.TEST=('mushroom_test',)
    if args.oks_sigma is not None:cfg.TEST.KEYPOINT_OKS_SIGMAS=[args.oks_sigma]*4
    cfg.freeze()
    setup_logger(output=str(output),name='mask2former')
    (output/'evaluation_config.yaml').write_text(cfg.dump(),encoding='utf-8')
    metrics=evaluation.mushroom_training.MushroomTrainer.test(cfg,model)
    inference=output/'inference'
    gt_file=inference/'mushroom_test_coco_format.json'
    predictions=inference/'coco_instances_results.json'
    boundary=evaluate_boundary_iou(gt_file,predictions,match_iou=.5,boundary_ratio=.02,max_dets=15)
    coco_gt=COCO(str(gt_file))
    loader=evaluation.mushroom_training.MushroomTrainer.build_test_loader(cfg,'mushroom_test')
    visibility_predictions=collect_visibility_predictions(model,loader)
    metrics['boundary_iou']=boundary['matched_boundary_iou_percent']
    metrics['boundary_iou_details']=boundary
    metrics['keypoint_oks_sigmas']=list(cfg.TEST.KEYPOINT_OKS_SIGMAS)
    metrics['visibility']=evaluate_visibility(coco_gt,visibility_predictions)
    metrics['visibility_split_keypoints']=evaluate_localization_by_visibility(
        coco_gt,predictions,list(cfg.TEST.KEYPOINT_OKS_SIGMAS))
    (output/'boundary_iou_test.json').write_text(json.dumps(boundary,indent=2),encoding='utf-8')
    (output/'test_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    if not args.skip_visualizations:
        evaluation.OUTPUT_DIR=output
        evaluation.save_prediction_visualizations(model)
    print(json.dumps(metrics,indent=2))
    print(f'Metrics saved to {output/"test_metrics.json"}')


if __name__=='__main__':main()

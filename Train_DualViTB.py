#!/usr/bin/env python3
"""Two-stage B/16 RGB + S+/16 depth training with the retained WDG and ACAE."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARCHITECTURE={'rgb_backbone':'dinov3_vitb16','depth_backbone':'dinov3_vits16plus',
              'adapter':'b_splus16_rgbd_v1'}


class FixedInputMapper:
    """Pickleable wrapper around the retained RGB-D annotation mapper."""
    def __init__(self,mapper,width,height):
        self.mapper=mapper;self.width=width;self.height=height

    def __call__(self,sample):
        result=self.mapper(sample)
        if result is None:
            return None
        if tuple(result['image'].shape[-2:])!=(self.height,self.width):
            raise ValueError(f'Expected {self.width}x{self.height} prepared images, '
                             f"got {tuple(result['image'].shape[-2:])}: {sample['file_name']}")
        return result


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--dino-repo',type=Path,required=True)
    p.add_argument('--rgb-weights',type=Path,required=True)
    p.add_argument('--depth-weights',type=Path,required=True)
    p.add_argument('--base-weights',type=Path,default=None,
                   help='Optional trained four-endpoint task baseline; required when stage1-iters>0')
    p.add_argument('--config-file',default=str(ROOT/'configs/capphenoformer_b_splus16.yaml'))
    p.add_argument('--output-root',type=Path,default=ROOT/'output')
    p.add_argument('--run-name',default='')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--image-width',type=int,default=1024)
    p.add_argument('--image-height',type=int,default=900)
    p.add_argument('--online-augmentation',action='store_true',
                   help='Enable online RGB/depth augmentation; disabled for preprocessed inputs by default')
    p.add_argument('--stage1-iters',type=int,default=10000)
    p.add_argument('--stage2-iters',type=int,default=90000)
    p.add_argument('--stage1-lr',type=float,default=1e-4)
    p.add_argument('--stage2-lr',type=float,default=5e-5)
    p.add_argument('--wdg',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--acae',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--initial-seg-ratio',type=float,default=.2)
    p.add_argument('--class-loss-weight',type=float,default=.5)
    p.add_argument('--keypoint-loss-weight',type=float,default=5.)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--num-gpus',type=int,default=1)
    p.add_argument('opts',nargs=argparse.REMAINDER,help='Additional Detectron2 KEY VALUE options')
    a=p.parse_args()
    if a.num_gpus!=1:p.error('This staged recipe supports one GPU')
    if a.stage1_iters<0 or a.stage2_iters<1:p.error('Invalid iteration count')
    if min(a.stage1_lr,a.stage2_lr)<=0 or min(a.batch_size,a.image_width,a.image_height)<1:
        p.error('Invalid learning rate, batch size, or image dimensions')
    if not 0<=a.initial_seg_ratio<1:p.error('initial-seg-ratio must be in [0,1)')
    if min(a.class_loss_weight,a.keypoint_loss_weight)<=0:p.error('Loss weights must be positive')
    if a.run_name and (Path(a.run_name).name!=a.run_name or a.run_name in ('.','..')):
        p.error('run-name must be a single directory name')
    for path,label in [(a.dino_repo/'hubconf.py','DINOv3 repository'),(a.rgb_weights,'ViT-B RGB weights'),
                       (a.depth_weights,'ViT-S+ depth weights'),(Path(a.config_file),'configuration')]:
        if not path.is_file():p.error(f'{label} missing: {path}')
    for split in ('train','val'):
        if not (a.data_root/split/'annotations').is_dir():p.error(f'Missing {split}/annotations')
    if a.stage1_iters>0 and a.base_weights is None:
        p.error('Stage 1 freezes existing task heads and requires --base-weights. '
                'To initialize new task heads without a task checkpoint, use --stage1-iters 0.')
    if a.base_weights is not None and not a.base_weights.is_file():p.error(f'Baseline missing: {a.base_weights}')
    return a


def load_trained_task_weights(model,path):
    """Warm-start matching task tensors only, never either DINO encoder."""
    import torch
    state=torch.load(path,map_location='cpu',weights_only=False)
    state=state.get('model',state)
    destination=model.state_dict()
    matched={k:v for k,v in state.items() if not k.startswith('backbone.') and k in destination
             and hasattr(v,'shape') and tuple(v.shape)==tuple(destination[k].shape)}
    if not any('group_pose_head.' in k for k in matched):
        raise ValueError('Baseline does not contain a compatible trained four-endpoint head')
    if not any(k.startswith('sem_seg_head.pixel_decoder.') for k in matched):
        raise ValueError('Baseline does not contain compatible pixel-decoder weights')
    model.load_state_dict(matched,strict=False)
    return len(matched)


def main():
    a=parse_args()
    os.environ['CAPPHENOFORMER_DATA_ROOT']=str(a.data_root.expanduser().resolve())
    import torch
    import Train_Mushroon as base
    from detectron2.utils.env import seed_all_rng
    from mask2former.modeling.backbone.dinov3_vitb_rgbd import add_dinov3_group_pose_config
    from mask2former.modeling.dual_modules_config import add_dual_modules_config

    name=a.run_name or f'b_splus16_seed{a.seed}'
    run=a.output_root.expanduser().resolve()/name
    run.mkdir(parents=True,exist_ok=True)
    metadata={**ARCHITECTURE,'wdg_enabled':a.wdg,'acae_enabled':a.acae,'gate_implementation':'haar_scg_v1',
              'seed':a.seed,'batch_size':a.batch_size,'stage1_iters':a.stage1_iters,'stage2_iters':a.stage2_iters,
              'stage1_lr':a.stage1_lr,'stage2_lr':a.stage2_lr,'selection_dataset':'mushroom_val',
              'data_root':str(a.data_root.resolve()),'config_file':str(Path(a.config_file).resolve()),
              'additional_config_options':a.opts,
              'rgb_weights':str(a.rgb_weights.resolve()),'depth_weights':str(a.depth_weights.resolve()),
              'base_weights':str(a.base_weights.resolve()) if a.base_weights is not None else None,
              'initial_seg_ratio':a.initial_seg_ratio,'class_loss_weight':a.class_loss_weight,
              'keypoint_loss_weight':a.keypoint_loss_weight,
              'input_width':a.image_width,'input_height':a.image_height,'padding_divisibility':32,
              'online_augmentation':a.online_augmentation,'precision':'amp',
              'optimizer':'AdamW','weight_decay':.05}
    marker=run/'experiment.json'
    if marker.is_file():
        previous=json.loads(marker.read_text(encoding='utf-8'))
        if previous!=metadata:raise RuntimeError('Run architecture/settings differ; use a new run-name')
    elif any(run.glob('stage*/*.pth')):
        raise RuntimeError('Unidentified checkpoints already exist; use a new output directory')
    else:marker.write_text(json.dumps(metadata,indent=2),encoding='utf-8')

    get_cfg_original=base.get_cfg
    def configured_get_cfg():
        cfg=get_cfg_original();add_dinov3_group_pose_config(cfg);add_dual_modules_config(cfg);return cfg
    base.get_cfg=configured_get_cfg
    original_trainer=base.MushroomTrainer
    state={'stage':1,'warm_start':''}

    class Trainer(original_trainer):
        @classmethod
        def build_train_loader(cls,cfg):
            if a.online_augmentation:
                return super().build_train_loader(cfg)
            mapper=FixedInputMapper(base.MushroomRGBDInstanceMapper(
                is_train=True,tfm_gens=[],enable_depth_augmentation=False),a.image_width,a.image_height)
            return base.build_detection_train_loader(cfg,mapper=mapper)

        @classmethod
        def build_model(cls,cfg):
            model=super().build_model(cfg)
            if not state['warm_start'] and a.base_weights is not None:
                load_trained_task_weights(model,a.base_weights)
            if state['stage']==1:
                for key,param in model.named_parameters():
                    trainable=(key.startswith(('backbone.res','backbone.depth_res','backbone.depth_vit.patch_embed.'))
                               or 'sem_seg_head.task_gates.' in key or 'sem_seg_head.shared_fusion.' in key
                               or (a.acae and 'sem_seg_head.predictor.progressive_exchange.' in key))
                    param.requires_grad_(trainable)
            return model
        def build_hooks(self):
            hooks=super().build_hooks()
            if state['stage']==1:
                hooks=[h for h in hooks if not isinstance(h,base.TopValidationMeanAPCheckpointHook)]
            return hooks

    for stage in (1,2):
        if stage==1 and a.stage1_iters==0:continue
        folder=run/f'stage{stage}';folder.mkdir(parents=True,exist_ok=True)
        if stage==1 and (folder/'model_final.pth').is_file():continue
        if stage==2 and (folder/'selection.json').is_file() and (folder/'model_best.pth').is_file():continue
        state['stage']=stage
        state['warm_start']=str(run/'stage1/model_final.pth') if stage==2 and a.stage1_iters>0 else ''
        if (folder/'last_checkpoint').is_file() and not a.resume:
            raise RuntimeError(f'Incomplete run already exists: {folder}. Use --resume or a new run-name.')
        os.environ['CAPPHENOFORMER_OUTPUT_DIR']=str(folder)
        a.eval_only=False
        cfg=base.setup(a)
        cfg.defrost()
        cfg.OUTPUT_DIR=str(folder)
        cfg.MODEL.BACKBONE.NAME='build_dinov3_vitb_rgbd_backbone'
        o=cfg.MODEL.DINOV3_GROUP_POSE
        o.REPO=str(a.dino_repo.resolve());o.WEIGHTS=str(a.rgb_weights.resolve());o.DEPTH_WEIGHTS=str(a.depth_weights.resolve())
        o.RGB_ARCH='dinov3_vitb16';o.DEPTH_ARCH='dinov3_vits16plus';o.LOAD_PRETRAINED=True
        cfg.MODEL.TASK_GATES.ENABLED=True
        cfg.MODEL.TASK_GATES.WAVELET_ENABLED=a.wdg;cfg.MODEL.TASK_GATES.SCG_ENABLED=a.wdg
        cfg.MODEL.PROGRESSIVE_EXCHANGE.ENABLED=a.acae
        cfg.MODEL.PROGRESSIVE_EXCHANGE.AXIAL_ATTENTION_ENABLED=a.acae
        cfg.MODEL.GROUP_POSE.INITIAL_SEG_LOSS_RATIO=a.initial_seg_ratio
        cfg.MODEL.MASK_FORMER.CLASS_WEIGHT=a.class_loss_weight
        cfg.MODEL.GROUP_POSE.KEYPOINT_LOSS_WEIGHT=a.keypoint_loss_weight
        cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY=32
        cfg.MODEL.WEIGHTS=state['warm_start'];cfg.MODEL.DEVICE=a.device
        cfg.SOLVER.OPTIMIZER='ADAMW';cfg.SOLVER.WEIGHT_DECAY=.05;cfg.SOLVER.AMP.ENABLED=True
        cfg.SOLVER.IMS_PER_BATCH=a.batch_size
        cfg.SOLVER.MAX_ITER=a.stage1_iters if stage==1 else a.stage2_iters
        cfg.SOLVER.BASE_LR=a.stage1_lr if stage==1 else a.stage2_lr
        if stage==1:cfg.SOLVER.BACKBONE_MULTIPLIER=1.
        cfg.SOLVER.CHECKPOINT_PERIOD=min(10000,cfg.SOLVER.MAX_ITER)
        cfg.TEST.EVAL_PERIOD=min(2000,cfg.SOLVER.MAX_ITER)
        cfg.TEST.KEYPOINT_OKS_SIGMAS=[.15]*4
        cfg.INPUT.IMAGE_SIZE=a.image_width
        cfg.SEED=a.seed
        cfg.freeze()
        (folder/'config.yaml').write_text(cfg.dump(),encoding='utf-8')
        seed_all_rng(a.seed)
        trainer=Trainer(cfg)
        trainer.resume_or_load(resume=a.resume and (folder/'last_checkpoint').is_file())
        trainer.train()
        if stage==2:
            candidates=folder/'top_validation_mean_ap.json'
            if not candidates.is_file():raise RuntimeError('No validation checkpoint was selected')
            values=json.loads(candidates.read_text(encoding='utf-8')).get('candidates',[])
            if not values:raise RuntimeError('Validation did not produce valid AP scores')
            best=max(values,key=lambda x:(x['validation_mean_ap'],-x['iteration']))
            shutil.copy2(folder/best['checkpoint'],folder/'model_best.pth')
            (folder/'selection.json').write_text(json.dumps({'selection_dataset':'mushroom_val',
                'selection_metric':'mean(segm_ap,keypoints_ap)','candidate':best},indent=2),encoding='utf-8')
    print(f'Training complete; validation-selected checkpoint: {run/"stage2/model_best.pth"}')


if __name__=='__main__':main()

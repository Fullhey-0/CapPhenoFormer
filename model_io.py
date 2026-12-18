"""Load a complete B/S+ inference checkpoint without reading annotations."""
from pathlib import Path
import torch


def load_model_for_inference(run_dir, checkpoint=None, dino_repo=None,
                             rgb_weights=None, depth_weights=None, device='cuda'):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from detectron2.modeling import build_model
    from mask2former import add_maskformer2_config
    from mask2former.group_pose_config import add_group_pose_config
    from mask2former.modeling.dual_modules_config import add_dual_modules_config
    from mask2former.modeling.backbone.dinov3_vitb_rgbd import add_dinov3_group_pose_config

    run = Path(run_dir).expanduser().resolve()
    configs = [run/'stage2/config.yaml', run/'config.yaml']
    config_path = next((p for p in configs if p.is_file()), None)
    if config_path is None: raise FileNotFoundError(f"No saved configuration under {run}")
    folder = config_path.parent
    if checkpoint is None:
        weights = next((folder/n for n in ('model_best.pth','model_final.pth') if (folder/n).is_file()),None)
    else:
        weights = Path(checkpoint).expanduser()
        if not weights.is_absolute(): weights = folder/weights
    if weights is None or not weights.is_file(): raise FileNotFoundError(f"Checkpoint missing: {weights}")
    cfg = get_cfg(); add_deeplab_config(cfg); add_maskformer2_config(cfg)
    add_group_pose_config(cfg); add_dual_modules_config(cfg); add_dinov3_group_pose_config(cfg)
    cfg.merge_from_file(str(config_path))
    options = cfg.MODEL.DINOV3_GROUP_POSE
    if options.DEPTH_ARCH != 'dinov3_vits16plus':
        raise ValueError('A dual-ViT-B checkpoint cannot be resumed as a B/S+ model')
    if dino_repo is not None: options.REPO=str(Path(dino_repo).expanduser().resolve())
    if rgb_weights is not None: options.WEIGHTS=str(Path(rgb_weights).expanduser().resolve())
    if depth_weights is not None: options.DEPTH_WEIGHTS=str(Path(depth_weights).expanduser().resolve())
    # Full checkpoints contain both encoders, so no separate pretrained weights
    # are needed for inference. The official source repository remains needed.
    options.LOAD_PRETRAINED=False
    cfg.MODEL.DEVICE=device;cfg.MODEL.WEIGHTS=str(weights);cfg.OUTPUT_DIR=str(folder)
    cfg.freeze()
    model=build_model(cfg)
    saved=torch.load(weights,map_location='cpu',weights_only=False)
    state=saved.get('model',saved)
    if not isinstance(state,dict):raise TypeError('Expected a complete model state dictionary')
    if state and all(k.startswith('module.') for k in state):state={k[7:]:v for k,v in state.items()}
    # Strict loading rejects wrong encoder size and incomplete task checkpoints.
    model.load_state_dict(state,strict=True)
    model.eval()
    return model,cfg

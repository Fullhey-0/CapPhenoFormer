"""Export joint masks, four endpoints and predicted visibility without GT labels."""
from pathlib import Path
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--rgb-dir', required=True, type=Path)
    parser.add_argument('--depth-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dino-repo', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--min-score', type=float, default=0.5)
    parser.add_argument('--visibility-threshold', type=float, default=0.5)
    parser.add_argument('--image-info', type=Path,
                        help='Optional COCO JSON or JSON directory; reads images metadata only')
    args = parser.parse_args()
    if not 0 <= args.min_score <= 1 or not 0 <= args.visibility_threshold <= 1:
        parser.error('Score and visibility thresholds must be in [0,1]')

    import numpy as np
    import torch
    from pycocotools import mask as mask_util
    from model_io import load_model_for_inference
    from runtime_data import rgbd_input, image_identity_map, find_depth

    identity = image_identity_map(args.image_info)
    rgb_root, depth_root = args.rgb_dir.resolve(), args.depth_dir.resolve()
    files = sorted(p for p in rgb_root.rglob('*') if p.suffix.lower() in
                   {'.jpg', '.jpeg', '.png', '.tif', '.tiff'} and p.is_file())
    if not files:
        raise FileNotFoundError(f'No RGB images under {rgb_root}')
    model, cfg = load_model_for_inference(args.run_dir, args.checkpoint,
                                         dino_repo=args.dino_repo, device=args.device)
    predictions = []
    with torch.inference_mode():
        for index, rgb in enumerate(files):
            item = rgbd_input(rgb, find_depth(rgb, rgb_root, depth_root))
            output = model([item])[0]
            if 'instances' not in output:
                raise RuntimeError('The saved config did not enable instance prediction')
            instances = output['instances'].to('cpu')
            required = ['pred_masks', 'pred_keypoints', 'pred_keypoint_visibility', 'scores']
            absent = [name for name in required if not instances.has(name)]
            if absent:
                raise RuntimeError(f'Model output lacks required joint fields: {absent}')
            meta = identity.get(rgb.name, {
                'image_id': str(rgb.relative_to(rgb_root)),
                'file_name': str(rgb.relative_to(rgb_root)),
            })
            for i in range(len(instances)):
                score = float(instances.scores[i])
                if score < args.min_score:
                    continue
                points = instances.pred_keypoints[i].numpy().reshape(4, 3).copy()
                probabilities = instances.pred_keypoint_visibility[i].numpy().reshape(4)
                if not np.isfinite(points).all() or not np.isfinite(probabilities).all():
                    raise ValueError('Non-finite endpoint coordinates or model visibility')
                labels = np.where(probabilities >= args.visibility_threshold, 2, 1)
                points[:, 2] = labels
                mask = instances.pred_masks[i].numpy().astype(bool)
                if not mask.any():
                    continue
                rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
                rle['counts'] = rle['counts'].decode('ascii')
                yy, xx = np.nonzero(mask)
                predictions.append({
                    **meta, 'category_id': int(instances.pred_classes[i]) + 1,
                    'score': score, 'segmentation': rle,
                    'bbox': [int(xx.min()), int(yy.min()),
                             int(xx.max()-xx.min()+1), int(yy.max()-yy.min()+1)],
                    'keypoints': points.reshape(-1).astype(float).tolist(),
                    'keypoint_visibility': labels.astype(int).tolist(),
                    'visibility_probs': probabilities.astype(float).tolist(),
                })
            print(f'[{index+1}/{len(files)}] {rgb.name}')
    payload = {
        'schema': 'capphenoformer.predictions.v1',
        'keypoint_order': ['top', 'bottom', 'left', 'right'],
        'coordinate_frame': 'original aligned RGB/depth pixels',
        'visibility_probability': 'visible', 'min_score': args.min_score,
        'visibility_threshold': args.visibility_threshold,
        'architecture': {'rgb': 'dinov3_vitb16', 'depth': 'dinov3_vits16plus'},
        'predictions': predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Exported {len(predictions)} instances to {args.output}')


if __name__ == '__main__':
    main()


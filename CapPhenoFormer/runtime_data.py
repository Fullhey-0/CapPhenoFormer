"""Annotation-free RGB-D input construction for inference and timing."""
from pathlib import Path
import json


def rgbd_input(rgb_path, depth_path):
    import cv2
    import numpy as np
    import torch
    rgb_path, depth_path = Path(rgb_path), Path(depth_path)
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise FileNotFoundError(f'Cannot read aligned pair: {rgb_path}, {depth_path}')
    if depth.ndim != 2:
        raise ValueError('Depth must be a single-channel axial-depth image in millimetres')
    if bgr.shape[:2] != depth.shape:
        raise ValueError(f'RGB/depth dimensions differ: {bgr.shape[:2]} vs {depth.shape}')
    # Matches the released training mapper: unnormalized BGR plus physical depth.
    # Model preprocessing and the backbone perform their configured normalization.
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    image = np.concatenate([bgr.astype(np.float32), depth[..., None]], axis=-1)
    height, width = depth.shape
    return {
        'file_name': str(rgb_path), 'depth_file_name': str(depth_path),
        'height': int(height), 'width': int(width),
        'image': torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
        'padding_mask': torch.zeros((height, width), dtype=torch.bool),
    }


def image_identity_map(path):
    """Read image metadata only; never inspect annotations or visibility."""
    if path is None:
        return {}
    path = Path(path)
    files = sorted(path.glob('*.json')) if path.is_dir() else [path]
    mapping = {}
    for file in files:
        payload = json.loads(file.read_text(encoding='utf-8-sig'))
        for image in payload.get('images', []):
            name = Path(image['file_name']).name
            identity = {'image_id': image['id'], 'file_name': image['file_name']}
            # Per-image COCO files may reuse IDs; file_name disambiguates them.
            if name in mapping and mapping[name] != identity:
                raise ValueError(f'Conflicting image metadata for {name}')
            mapping[name] = identity
    return mapping


def find_depth(rgb, rgb_root, depth_root):
    relative = rgb.relative_to(rgb_root).with_suffix('')
    for extension in ('.png', '.tif', '.tiff'):
        candidate = depth_root / (str(relative) + extension)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'No matching depth image for {relative}')


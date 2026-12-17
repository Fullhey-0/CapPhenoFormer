"""Write package/runtime versions for an actual local experiment."""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import platform
import subprocess
from pathlib import Path


def get_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runtime_environment.json'))
    args = parser.parse_args()
    report = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'packages': {name: get_version(name) for name in [
            'torch', 'torchvision', 'detectron2', 'numpy', 'Pillow',
            'pycocotools', 'timm', 'opencv-python', 'scipy', 'omegaconf',
        ]},
    }
    try:
        import torch
        report['cuda_build'] = torch.version.cuda
        report['cuda_available'] = torch.cuda.is_available()
        report['devices'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except (ImportError, OSError) as error:
        report['torch_import_error'] = str(error)
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                text=True, timeout=10, check=False)
        report['git_commit'] = result.stdout.strip() if result.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        report['git_commit'] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()


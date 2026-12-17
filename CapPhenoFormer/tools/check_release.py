"""Check source/package completeness without importing model dependencies."""
from pathlib import Path
import argparse
import ast
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    local_dirs = {'.git', 'data', 'datasets', 'weights', 'checkpoints',
                  'external', 'runs', 'output', 'outputs', '.venv', 'venv'}
    def release_source(path):
        relative = path.relative_to(root)
        return (relative.parts[0] not in local_dirs and
                not any(p == '__pycache__' or p.endswith('.egg-info')
                        for p in relative.parts))
    required = [
        'README.md', 'requirements.txt', 'train.py', 'evaluate.py', 'predict.py',
        'Train_DualViTB.py', 'Evaluate_DualViTB.py', 'model_io.py',
        'evaluate_traits.py', 'benchmark.py',
        'configs/capphenoformer_b_splus16.yaml',
        'mask2former/modeling/backbone/dinov3_vitb_rgbd.py',
        'phenotyping/geometry.py', 'phenotyping/evaluation.py',
        'phenotyping/defaults.json', 'THIRD_PARTY_NOTICES.md',
    ]
    errors = [f'Missing required file: {name}' for name in required if not (root/name).is_file()]
    python_files = [p for p in root.rglob('*.py') if release_source(p)]
    for path in python_files:
        try:
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        except (UnicodeError, SyntaxError) as error:
            errors.append(f'{path.relative_to(root)}: {error}')
    backbone_path = root/'mask2former/modeling/backbone/dinov3_vitb_rgbd.py'
    if backbone_path.is_file():
        backbone = backbone_path.read_text(encoding='utf-8-sig')
        for name in ['dinov3_vitb16', 'dinov3_vits16plus']:
            if name not in backbone:
                errors.append(f'Backbone factory missing: {name}')
    forbidden = []
    for path in root.rglob('*'):
        if not path.is_file() or not release_source(path):
            continue
        if path.suffix.lower() in {'.pth', '.pt', '.ckpt', '.safetensors', '.pyc'}:
            forbidden.append(str(path.relative_to(root)))
    if forbidden:
        errors.append(f'Unwanted checkpoint/cache files: {forbidden}')
    report = {
        'root': str(root), 'python_files_parsed': len(python_files),
        'errors': errors, 'status': 'passed' if not errors else 'failed',
        'scope': 'source/package file and syntax checks',
    }
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()


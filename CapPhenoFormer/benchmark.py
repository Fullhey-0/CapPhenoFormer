"""Measure actual FP32 inference cost; all values are computed at runtime."""
from pathlib import Path
import argparse
import json
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--rgb', required=True, type=Path)
    parser.add_argument('--depth', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dino-repo', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=100)
    parser.add_argument('--output', type=Path, default=Path('cost_benchmark.json'))
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup must be >=0 and repeats must be >=1')

    import torch
    from model_io import load_model_for_inference
    from runtime_data import rgbd_input
    model, cfg = load_model_for_inference(args.run_dir, args.checkpoint,
                                         dino_repo=args.dino_repo, device=args.device)
    model.float().eval()
    item = rgbd_input(args.rgb, args.depth)
    using_cuda = torch.device(args.device).type == 'cuda'
    sync = (lambda: torch.cuda.synchronize(torch.device(args.device))) if using_cuda else (lambda: None)
    latencies = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            result = model([item])
            del result
        sync()
        if using_cuda:
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
        for _ in range(args.repeats):
            sync()
            begin = time.perf_counter()
            result = model([item])
            sync()
            latencies.append((time.perf_counter()-begin)*1000)
            del result
    mean_ms = statistics.mean(latencies)
    report = {
        'architecture': {'rgb': 'dinov3_vitb16', 'depth': 'dinov3_vits16plus'},
        'parameters': sum(p.numel() for p in model.parameters()),
        'parameters_m': sum(p.numel() for p in model.parameters())/1e6,
        'mean_latency_ms': mean_ms, 'median_latency_ms': statistics.median(latencies),
        'latency_std_ms': statistics.stdev(latencies) if len(latencies)>1 else 0.0,
        'fps': 1000/mean_ms, 'precision': 'fp32', 'batch_size': 1,
        'warmup': args.warmup, 'repeats': args.repeats,
        'input_height': item['height'], 'input_width': item['width'],
        'timing_scope': 'model forward plus model postprocessing; excludes file reads and input construction',
        'device': str(args.device), 'torch': torch.__version__, 'cuda_build': torch.version.cuda,
        'peak_allocated_gib': torch.cuda.max_memory_allocated(torch.device(args.device))/2**30 if using_cuda else None,
    }
    if using_cuda:
        report['device_name'] = torch.cuda.get_device_name(torch.device(args.device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()


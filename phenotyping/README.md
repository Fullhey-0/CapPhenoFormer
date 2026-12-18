# Cap trait measurement

This utility estimates semantic long-axis diameter, short-axis diameter,
their ratio, and projected area of the visible cap region from predicted
masks, endpoints, visibility, and aligned depth. It uses local depth checks
and plane geometry to estimate endpoint positions.

## Run

From the project root:

```bash
python evaluate_traits.py \
  --annotations data/test/annotations \
  --predictions results/predictions.json \
  --depth-dir data/test/depth \
  --config phenotyping/defaults.json \
  --output-dir results/traits
```

`--annotations` accepts a COCO JSON file or a flat directory of per-image JSON
files. Use a flat depth directory with unique filename stems. Depth may be PNG
or TIFF and must match the RGB/annotation frame. Predictions are exported by
`predict.py`; their endpoint order is top, bottom, left, right.

## Configuration

Set `intrinsics.fx`, `fy`, `cx`, and `cy` to the calibrated camera parameters
for the prepared images. The `geometry` section controls core-depth selection,
plane fitting, endpoint sampling, and geometric validity checks. The
`evaluation` section controls matching, scores, visibility, and depth units.

Common command-line overrides are `--fx`, `--fy`, `--cx`, `--cy`,
`--depth-scale`, `--match-iou`, `--min-score`, and `--visibility-threshold`.
Use `python evaluate_traits.py --help` for the complete option list.

## Outputs

The output directory contains per-instance values, unmatched predictions,
aggregate trait errors, visibility-group metrics, coverage summaries, and
`summary.json`. Measurements use model-predicted visibility; comparison
references use annotations. Invalid measurements remain missing values.

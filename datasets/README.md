# Dataset preparation

CapPhenoFormer reads aligned RGB-D pairs and one COCO JSON file per image.
Place them under `data/<split>/rgb/`, `data/<split>/depth/`, and
`data/<split>/annotations/`, with `train`, `val`, and `test` splits.

Use matching RGB/depth stems and unique image IDs within each split. Keep all
views and augmented copies of the same source specimen in one split.
See [data format](../docs/DATA_FORMAT.md) for annotation fields and endpoint
visibility labels.

This directory also contains optional Mask2Former dataset preparation
utilities. Their input formats follow the corresponding upstream datasets.

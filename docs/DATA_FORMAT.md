# Data format

RGB, depth, masks, and endpoint coordinates use the same pixel coordinate frame.
Training and perception evaluation read flat `rgb/`, `depth/`, and
`annotations/` directories in each split. Depth is a single-channel PNG with
the same stem as its RGB image and values in millimetres. Missing depth is zero.

## Annotations

Store one COCO JSON file per image. Image IDs and filenames are unique within
a split. The following example shows the required structure:

```json
{
  "images": [{"id": 1, "file_name": "sample.jpg", "width": 1024, "height": 900}],
  "categories": [{"id": 1, "name": "cap"}],
  "annotations": [{
    "id": 1,
    "image_id": 1,
    "category_id": 1,
    "segmentation": [[100, 100, 140, 100, 140, 140, 100, 140]],
    "bbox": [100, 100, 40, 40],
    "area": 1600,
    "iscrowd": 0,
    "keypoints": [120, 100, 2, 120, 140, 2, 100, 120, 2, 140, 120, 2],
    "num_keypoints": 4
  }]
}
```

Four endpoints are ordered **top, bottom, left, right**. Each COCO endpoint is
`[x, y, v]`, where `v=0` is unannotated, `v=1` is occluded, and `v=2` is visible.
Top–bottom defines the semantic short axis; left–right defines the semantic
long axis. These semantic labels are retained during measurement.
Masks describe visible cap regions and may be COCO polygons or RLE.

## Predictions

`predict.py` exports a JSON list of instances. Each instance includes
`image_id`, `file_name`, `score`, `segmentation`, `keypoints`, and
`visibility_probs`. Endpoint coordinates are in the original image frame.
Visibility probabilities contain four values in endpoint order and represent
the probability of being visible.

The trait evaluator also accepts `{"predictions": [...]}`, `visibility_logits`,
or explicit `keypoint_visibility` labels. Endpoint arrays may contain eight XY
values or twelve COCO XY/state values. Image identities must match the
annotations, and filenames must have unique basenames.

## Camera geometry

Use aligned physical depth for measurement. Configure camera intrinsics after
cropping or resizing. `depth_scale` converts stored depth values to millimetres;
use `1.0` when depth is already stored in millimetres.

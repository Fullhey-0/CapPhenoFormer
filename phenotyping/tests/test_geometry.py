"""Analytical fixtures test geometry/metrics, not manuscript result values."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from phenotyping.geometry import (CameraIntrinsics, GeometryConfig, fit_plane_points,
                                  measure_instance, projected_visible_area, ray_depth)
from phenotyping.evaluation import (build_tables, decode_mask, evaluate, greedy_match,
                                    prediction_points_and_states, statistics)


def encode_uncompressed(mask):
    runs, last, count = [], False, 0
    for value in np.asarray(mask).reshape(-1, order="F"):
        if value == last:
            count += 1
        else:
            runs.append(count);count = 1;last = bool(value)
    runs.append(count)
    return {"size": list(mask.shape), "counts": runs}


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.k = CameraIntrinsics(500, 500, 32, 32)
        self.cfg = GeometryConfig()
        self.mask = np.zeros((64, 64), dtype=bool)
        self.mask[8:56, 8:56] = True
        self.depth = np.full((64, 64), 500.0)
        self.points = np.array([[32, 20], [32, 40], [17, 30], [47, 30]], dtype=float)

    def test_frontoparallel_area_scale_and_ray_depth(self):
        plane = (np.array([0., 0., 1.]), -500.)
        area = projected_visible_area(self.mask, plane, self.k, self.cfg)
        self.assertAlmostEqual(area, self.mask.sum()*500**2/(500*500)/100)
        doubled = projected_visible_area(self.mask, (plane[0], -1000.), self.k, self.cfg)
        self.assertAlmostEqual(doubled, 4*area)
        self.assertEqual(ray_depth(32, 32, plane, self.k, self.cfg), 500)
        self.assertIsNone(ray_depth(32, 32, (np.array([1.,0.,0.]), -500.), self.k, self.cfg))

    def test_svd_plane_and_degenerate_support(self):
        y, x = np.mgrid[-10:11, -10:11]
        points = np.column_stack((x.ravel(), y.ravel(), (500+0.1*x+0.2*y).ravel()))
        plane, info = fit_plane_points(points, self.cfg)
        self.assertEqual(info["status"], "ok")
        self.assertLess(np.max(np.abs(points @ plane[0]+plane[1])), 1e-8)
        collinear = np.column_stack((np.arange(100), np.zeros(100), np.full(100,500)))
        self.assertIsNone(fit_plane_points(collinear, self.cfg)[0])

    def test_missing_visible_depth_copies_pair_and_occlusion_requires_plane(self):
        plane = (np.array([0.,0.,1.]), -500.)
        quality = {"status":"ok", "core_depth_median_mm":500., "core_depth_mean_mm":500.}
        with patch("phenotyping.geometry.fit_local_plane", return_value=(plane,quality)), patch(
                "phenotyping.geometry.visible_depth", side_effect=[(None,"invalid"),(500.,"observed"),(500.,"observed"),(500.,"observed")]):
            result = measure_instance(self.mask,self.depth,self.points,[2,2,2,2],self.k,self.cfg)
        self.assertAlmostEqual(result["short_mm"],20.)
        self.assertEqual(result["short_method"],"visible_depth_copied_from_pair")
        with patch("phenotyping.geometry.fit_local_plane",return_value=(None,quality)):
            result = measure_instance(self.mask,self.depth,self.points,[1,2,2,2],self.k,self.cfg)
        self.assertIsNone(result["short_mm"])
        self.assertEqual(result["short_method"],"unresolved_occluded_plane")

    def test_visibility_is_model_input_not_ground_truth_substitution(self):
        prediction = {"keypoints":self.points.reshape(-1).tolist(), "visibility_probs":[0.1,0.9,0.8,0.2]}
        _, states, source = prediction_points_and_states(prediction)
        self.assertEqual(states.tolist(),[1,2,2,1])
        self.assertEqual(source,"model_visibility_probs")
        with self.assertRaisesRegex(ValueError,"GT labels are never substituted"):
            prediction_points_and_states({"keypoints":self.points.reshape(-1).tolist()})

    def test_rle_decoding_and_greedy_matching(self):
        self.assertTrue(np.array_equal(decode_mask(encode_uncompressed(self.mask),64,64),self.mask))
        expected = np.array([1,1,0,0,0,1,0,0,0],dtype=bool).reshape(3,3,order="F")
        self.assertTrue(np.array_equal(decode_mask({"size":[3,3],"counts":"023O0"},3,3),expected))
        pairs = greedy_match([self.mask,self.mask],[self.mask],[.2,.9],.5)
        self.assertEqual(pairs[0][0],1)

    def test_metrics_and_coverage_are_computed_without_target_counts(self):
        rows=[]
        for ref,pred,matched in [(10.,11.,True),(5.,3.,True),(7.,None,False)]:
            row={"matched":matched,"ref_short_category":"both_visible","ref_long_category":"both_visible","ref_ratio_category":"both_visible"}
            for trait in ("short_mm","long_mm","ratio","area_cm2"):
                row["ref_"+trait]=ref;row["pred_"+trait]=pred
            rows.append(row)
        metrics=statistics(rows,"short_mm")
        self.assertEqual(metrics["n"],2)
        self.assertAlmostEqual(metrics["MAE"],1.5)
        self.assertAlmostEqual(metrics["RMSE"],np.sqrt(2.5))
        self.assertAlmostEqual(metrics["MAPE_pct"],25.)
        _,_,coverage=build_tables(rows,4)
        self.assertEqual(coverage[0]["denominator"],3)
        self.assertEqual(coverage[0]["valid_count"],2)
        self.assertEqual(coverage[1]["denominator"],4)

    def test_full_evaluator_prediction_geometry_independent_of_gt_visibility(self):
        def fake_core(mask,depth,cfg):
            return mask & np.isfinite(depth) & (depth>0),500.,500.
        prediction={"image_id":1,"score":.9,"segmentation":encode_uncompressed(self.mask),
                    "keypoints":self.points.reshape(-1).tolist(),"visibility_probs":[.99]*4}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);depths=root/"depth";depths.mkdir()
            Image.fromarray(self.depth.astype(np.uint16)).save(depths/"cap.png")
            (root/"pred.json").write_text(json.dumps([prediction]))
            observed=[]
            for states in ([2,2,2,2],[0,0,0,0]):
                points=np.column_stack((self.points,states)).reshape(-1).tolist()
                coco={"images":[{"id":1,"file_name":"cap.png","height":64,"width":64}],
                      "annotations":[{"id":1,"image_id":1,"segmentation":encode_uncompressed(self.mask),"keypoints":points}]}
                (root/"gt.json").write_text(json.dumps(coco))
                with patch("phenotyping.geometry.core_support",side_effect=fake_core):
                    result=evaluate(root/"gt.json",root/"pred.json",depths,root/str(states[0]),self.k,self.cfg)
                with (root/str(states[0])/"instances.csv").open(encoding="utf-8-sig",newline="") as handle:
                    row=next(csv.DictReader(handle))
                observed.append((float(row["pred_short_mm"]),json.loads(row["pred_visibility_states"]),result["table9"][0]["n"]))
            self.assertEqual(observed[0][:2],observed[1][:2])
            self.assertAlmostEqual(observed[0][0],20.)
            self.assertEqual(observed[0][2],1)
            self.assertEqual(observed[1][2],0)


if __name__=="__main__":
    unittest.main()

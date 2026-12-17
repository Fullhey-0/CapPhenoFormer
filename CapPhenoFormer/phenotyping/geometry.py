"""Measure the supplied visible mask and semantic endpoint pairs.

The geometric recipes and initial thresholds are carried forward from the
existing measurement utilities. Configurable defaults are implementation
choices, not a claim that a particular historical run used this configuration.
"""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float = 1283.82
    fy: float = 1350.0
    cx: float = 512.0
    cy: float = 270.0

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all() or self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera intrinsics must be finite, with positive focal lengths")


@dataclass(frozen=True)
class GeometryConfig:
    core_margin_px: float = 4.0
    core_margin_fraction: float = 0.20
    core_depth_cluster_mm: float = 30.0
    min_core_mean_points: int = 20
    min_plane_points: int = 80
    max_plane_points: int = 1600
    plane_trim_passes: int = 2
    plane_trim_min_mm: float = 4.0
    plane_trim_max_mm: float = 12.0
    plane_trim_mad_factor: float = 3.0
    plane_min_normal_z: float = 0.65
    plane_max_rmse_mm: float = 8.0
    plane_min_inlier_fraction: float = 0.50
    endpoint_radius_px: int = 7
    endpoint_min_points: int = 3
    endpoint_depth_tolerance_mm: float = 25.0
    ray_denom_min: float = 0.05
    max_depth_mm: float = 2000.0
    plane_seed: int = 42


def xyz(u, v, z, k):
    return np.array([(u-k.cx)*z/k.fx, (v-k.cy)*z/k.fy, z], dtype=float)


def ray_depth(u, v, plane, k, cfg):
    if plane is None or not np.isfinite([u, v]).all():
        return None
    n, offset = plane
    q = np.array([(u-k.cx)/k.fx, (v-k.cy)/k.fy, 1.0])
    denominator = float(n @ q)
    if abs(denominator) < cfg.ray_denom_min:
        return None
    z = -offset/denominator
    return float(z) if np.isfinite(z) and 0 < z <= cfg.max_depth_mm else None


def core_support(mask, depth, cfg):
    # Local import keeps projection/metrics usable without OpenCV.
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Geometry core extraction requires opencv-python") from exc
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= cfg.max_depth_mm)
    core = mask & valid & (distance >= max(cfg.core_margin_px, float(distance.max())*cfg.core_margin_fraction))
    if not core.any():
        return core, None, None
    median = float(np.median(depth[core]))
    cluster = core & (np.abs(depth-median) <= cfg.core_depth_cluster_mm)
    mean = float(np.mean(depth[cluster])) if cluster.sum() >= cfg.min_core_mean_points else None
    return cluster, median, mean


def fit_plane_points(points, cfg):
    """Orthogonal SVD plane with the existing median/MAD trimming policy."""
    points = np.asarray(points, dtype=float)
    if len(points) < cfg.min_plane_points:
        return None, {"status": "insufficient_plane_points"}

    def solve(p):
        center = p.mean(axis=0)
        _, singular, vt = np.linalg.svd(p-center, full_matrices=False)
        if len(singular) < 2 or singular[1] <= np.finfo(float).eps:
            return None
        normal = vt[-1]
        if normal[2] < 0:
            normal = -normal
        return normal, float(-normal @ center)

    plane = solve(points)
    if plane is None:
        return None, {"status": "degenerate_plane_support"}
    inlier = np.ones(len(points), dtype=bool)
    for _ in range(cfg.plane_trim_passes):
        residual = np.abs(points @ plane[0] + plane[1])
        median = float(np.median(residual))
        limit = max(cfg.plane_trim_min_mm, min(cfg.plane_trim_max_mm,
                    median + cfg.plane_trim_mad_factor*float(np.median(np.abs(residual-median)))))
        inlier = residual <= limit
        if inlier.sum() < cfg.min_plane_points:
            return None, {"status": "insufficient_plane_inliers"}
        plane = solve(points[inlier])
        if plane is None:
            return None, {"status": "degenerate_plane_support"}
    rmse = float(np.sqrt(np.mean((points[inlier] @ plane[0]+plane[1])**2)))
    info = {"status": "ok", "plane_rmse_mm": rmse, "normal_z": float(plane[0][2]),
            "inlier_fraction": float(inlier.mean())}
    if plane[0][2] < cfg.plane_min_normal_z or rmse > cfg.plane_max_rmse_mm or inlier.mean() < cfg.plane_min_inlier_fraction:
        info["status"] = "unreliable_plane"
        return None, info
    return plane, info


def fit_local_plane(mask, depth, k, cfg):
    support, median, core_mean = core_support(mask, depth, cfg)
    ys, xs = np.nonzero(support)
    if len(xs) > cfg.max_plane_points:
        # A fresh deterministic RNG means identical masks/depth yield identical
        # fits independently of GT/prediction ordering.
        selected = np.random.default_rng(cfg.plane_seed).choice(len(xs), cfg.max_plane_points, replace=False)
        xs, ys = xs[selected], ys[selected]
    z = depth[ys, xs]
    points = np.column_stack(((xs-k.cx)*z/k.fx, (ys-k.cy)*z/k.fy, z))
    plane, info = fit_plane_points(points, cfg)
    info.update(core_depth_median_mm=median, core_depth_mean_mm=core_mean)
    return plane, info


def visible_depth(u, v, mask, depth, plane, core_median, k, cfg):
    height, width = mask.shape
    px, py = int(round(u)), int(round(v))
    if not (0 <= px < width and 0 <= py < height):
        return None, "outside_image"
    expected = ray_depth(u, v, plane, k, cfg) if plane is not None else core_median
    if expected is None:
        return None, "no_depth_reference"
    radius = cfg.endpoint_radius_px
    x0, x1 = max(0, px-radius), min(width, px+radius+1)
    y0, y1 = max(0, py-radius), min(height, py+radius+1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    local = depth[y0:y1, x0:x1]
    good = mask[y0:y1, x0:x1] & np.isfinite(local) & (local > 0) & (local <= cfg.max_depth_mm)
    good &= (xx-u)**2+(yy-v)**2 <= radius**2
    good &= np.abs(local-expected) <= cfg.endpoint_depth_tolerance_mm
    if good.sum() < cfg.endpoint_min_points:
        return None, "no_reliable_local_depth"
    return float(np.median(local[good])), "observed_local_depth"


def projected_visible_area(mask, plane, k, cfg):
    """Physical footprint of visible mask pixels on the fitted cap plane, cm²."""
    if plane is None or not mask.any():
        return None
    normal, offset = plane
    yy, xx = np.nonzero(mask)
    denominator = normal[0]*(xx-k.cx)/k.fx + normal[1]*(yy-k.cy)/k.fy + normal[2]
    if np.any(np.abs(denominator) < cfg.ray_denom_min):
        return None
    z = -offset/denominator
    if np.any(~np.isfinite(z) | (z <= 0) | (z > cfg.max_depth_mm)):
        return None
    return float(np.sum(offset**2/(k.fx*k.fy*np.abs(denominator)**3))/100)


def visibility_category(states):
    return "unannotated" if np.any(np.asarray(states) == 0) else (
        "both_visible" if np.all(np.asarray(states) == 2) else "has_occlusion")


def measure_instance(mask, depth, keypoints, states, k=None, cfg=None):
    """Measure one instance using only its own mask, coordinates and states.

    For predictions, states MUST be obtained from model output. This function
    accepts no ground-truth prediction pairing or evaluation visibility labels.
    """
    k = k or CameraIntrinsics()
    cfg = cfg or GeometryConfig()
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth, dtype=float)
    points = np.asarray(keypoints, dtype=float).reshape(4, 2)
    states = np.asarray(states)
    if mask.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("Mask and aligned single-channel depth dimensions must agree")
    if states.shape != (4,) or not np.isin(states, [0, 1, 2]).all():
        raise ValueError("Visibility states must be four COCO labels (0,1,2)")
    plane, quality = fit_local_plane(mask, depth, k, cfg)
    raw, sources = [], []
    for (u, v), state in zip(points, states):
        if not np.isfinite([u, v]).all():
            z, status = None, "nonfinite_coordinate"
        elif state == 0:
            z, status = None, "unannotated"
        elif state == 1:
            z = ray_depth(u, v, plane, k, cfg)
            status = "occluded_ray_plane" if z is not None else "unresolved_occluded_plane"
        else:
            z, status = visible_depth(u, v, mask, depth, plane, quality.get("core_depth_median_mm"), k, cfg)
        raw.append(z); sources.append(status)
    result = {"area_cm2": projected_visible_area(mask, plane, k, cfg), "plane_status": quality["status"],
              "plane_rmse_mm": quality.get("plane_rmse_mm"), "visibility_states": states.astype(int).tolist()}
    for label, (a, b) in {"short": (0, 1), "long": (2, 3)}.items():
        za, zb = raw[a], raw[b]
        va, vb = states[a], states[b]
        category = visibility_category(states[[a, b]])
        if category == "unannotated":
            method = "unannotated"
        elif (va == 1 and za is None) or (vb == 1 and zb is None):
            method = "unresolved_occluded_plane"
        elif za is not None and zb is not None:
            method = "both_obtained"
        elif za is None and zb is not None:
            za = zb; method = "visible_depth_copied_from_pair"
        elif zb is None and za is not None:
            zb = za; method = "visible_depth_copied_from_pair"
        elif va == vb == 2 and quality.get("core_depth_mean_mm") is not None:
            za = zb = quality["core_depth_mean_mm"]; method = "both_visible_core_mean"
        else:
            method = "unresolved_depth"
        value = None
        if not method.startswith("unresolved") and method != "unannotated" and za is not None and zb is not None:
            distance = float(np.linalg.norm(xyz(*points[a], za, k)-xyz(*points[b], zb, k)))
            value = distance if np.isfinite(distance) and distance > 0 else None
        result[f"{label}_mm"] = value
        result[f"{label}_category"] = category
        result[f"{label}_method"] = method
    short, long = result["short_mm"], result["long_mm"]
    result["ratio"] = long/short if short is not None and long is not None else None
    result["endpoint_depth_sources"] = sources
    return result

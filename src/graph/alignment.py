"""Estimate a proper similarity from RGB predictions, preserving A0 identity."""

from dataclasses import dataclass

import numpy as np


class AlignmentError(ValueError):
    """Insufficient or contradictory metric or gravity evidence."""


class EvidenceError(AlignmentError):
    """A valid reconstruction lacks reliable scale or gravity evidence."""


@dataclass(frozen=True)
class Alignment:
    """Map row vectors in the DA3 world to metres in a +Z-up frame."""

    scale: float
    rotation: np.ndarray
    origin: np.ndarray
    diagnostics: dict

    def __post_init__(self):
        r = self.rotation
        if (
            not np.isfinite(self.scale)
            or self.scale <= 1e-8
            or self.origin.shape != (3,)
            or not np.isfinite(self.origin).all()
            or r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1.0)
        ):
            raise AlignmentError(
                "Expected positive scale, finite origin and proper rotation"
            )

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        return ((xyz - self.origin) @ self.rotation.T * self.scale).astype(
            np.float32
        )

    def cameras(self, world_from_camera: np.ndarray) -> np.ndarray:
        result = world_from_camera.copy()
        result[:, :3, 3] = self.apply(world_from_camera[:, :3, 3])
        result[:, :3, :3] = self.rotation @ world_from_camera[:, :3, :3]
        return result

    def record(self, poses: np.ndarray) -> dict:
        return dict(
            scale_m_per_unit=self.scale,
            R_aligned_from_da3=self.rotation.tolist(),
            origin_da3=self.origin.tolist(),
            T_aligned_from_camera=self.cameras(poses).tolist(),
            diagnostics=self.diagnostics,
            source="estimated",
            vertical="predicted floor",
        )


def metric_scale(geometry: dict, depth_m: np.ndarray, config: dict) -> tuple:
    """Give every view equal weight after per-pixel camera-Z ratio pooling."""
    if depth_m.shape != geometry["depth"].shape:
        raise AlignmentError("Metric grid differs from DA3")
    medians, deviations, counts = [], [], []
    for z, m, valid in zip(
        geometry["depth"], depth_m, geometry["valid"], strict=True
    ):
        keep = valid & np.isfinite(m) & (m > 0) & np.isfinite(z) & (z > 1e-8)
        ratios = m[keep] / z[keep]
        if len(ratios) < config["min_ratios"]:
            raise EvidenceError(f"Only {len(ratios)} valid scale ratios")
        median = float(np.median(ratios))
        medians.append(median)
        deviations.append(float(np.median(abs(ratios / median - 1))))
        counts.append(len(ratios))
    scale = float(np.median(medians))
    dispersion = float(np.median(abs(np.asarray(medians) / scale - 1)))
    if (
        not np.isfinite(scale)
        or scale <= 1e-8
        or max(dispersion, *deviations) > config["max_dispersion"]
    ):
        raise EvidenceError(
            f"Unstable depth scale: {medians}, relative MAD {deviations}"
        )
    return scale, dict(
        ratios=counts,
        view_scales=medians,
        relative_mad=deviations,
        between_views_mad=dispersion,
    )


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def plane(
    points: np.ndarray, cameras: np.ndarray, config: dict, seed: int
) -> tuple:
    """Fit a plane in metres by RANSAC and SVD. Orient it toward cameras."""
    if len(points) < config["min_pixels"] or not np.isfinite(points).all():
        raise EvidenceError(f"Insufficient valid plane support: {len(points)}")
    rng = np.random.default_rng(seed)
    sample = points[
        rng.choice(len(points), min(6000, len(points)), replace=False)
    ]
    a, b, c = sample[rng.integers(len(sample), size=(3, 256))]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-6
    if not keep.any():
        raise EvidenceError("Degenerate plane samples")
    normals = normals[keep] / lengths[keep, None]
    offsets = (a[keep] * normals).sum(1)
    tolerance = config["plane_tolerance_m"]
    votes = (abs(sample @ normals.T - offsets) <= tolerance).sum(0)
    best = votes.argmax()
    mask = abs(points @ normals[best] - offsets[best]) <= tolerance
    for _ in range(2):
        if (
            mask.sum() < config["min_pixels"]
            or mask.mean() < config["min_fraction"]
        ):
            raise EvidenceError(
                f"Weak plane consensus: {mask.sum()}/{len(mask)}"
            )
        inliers = points[mask]
        origin = inliers.mean(0)
        _, singular, axes = np.linalg.svd(inliers - origin, full_matrices=False)
        if singular[1] / np.sqrt(len(inliers)) < tolerance:
            raise EvidenceError("Insufficient independent plane extent")
        up = axes[-1]
        mask = abs((points - origin) @ up) <= tolerance
    if (
        mask.sum() < config["min_pixels"]
        or mask.mean() < config["min_fraction"]
    ):
        raise EvidenceError("Refined plane has insufficient support")
    height = np.median((cameras - origin) @ up)
    if abs(height) <= tolerance:
        raise EvidenceError("Camera lies on the plane")
    return (
        up * np.sign(height),
        origin,
        dict(
            pixels=len(points),
            inliers=int(mask.sum()),
            camera_distance_m=float(abs(height)),
        ),
    )


def surface_points(geometry, masks, detections, tag):
    """Lift valid pixels of all predicted surface masks before voxelization."""
    clouds = []
    for v, record in enumerate(detections):
        indices = [
            i for i, d in enumerate(record["detections"]) if d["tag"] == tag
        ]
        if not indices:
            continue
        surface = masks[v][indices].any(axis=0) & geometry["valid"][v]
        y, x = np.where(surface)
        r = (
            np.column_stack((x, y, np.ones(len(x))))
            @ np.linalg.inv(geometry["K"][v]).T
        )
        camera = r * geometry["depth"][v, y, x, None]
        pose = geometry["T_world_from_camera"][v]
        clouds.append(camera @ pose[:3, :3].T + pose[:3, 3])
    return np.concatenate(clouds) if clouds else np.empty((0, 3))


def estimate(
    geometry, depth_m, masks, detections, config, seed=42
) -> Alignment:
    scale, details = metric_scale(geometry, depth_m, config)
    poses = geometry["T_world_from_camera"]
    cameras = poses[:, :3, 3] * scale
    floor = surface_points(geometry, masks, detections, "floor")
    up, center, details["floor"] = plane(floor * scale, cameras, config, seed)
    camera_up = -poses[:, :3, 1]
    angles = [angle(up, axis) for axis in camera_up]
    details["camera_up_deg"] = angles
    if np.median(angles) > config["max_up_angle"]:
        raise EvidenceError(f"Contradictory camera up directions: {angles}")
    ceiling = surface_points(geometry, masks, detections, "ceiling")
    if len(ceiling) >= config["min_pixels"]:
        down, _, details["ceiling"] = plane(
            ceiling * scale, cameras, config, seed
        )
        details["ceiling_deg"] = angle(up, -down)
        if details["ceiling_deg"] > config["max_ceiling_angle"]:
            raise EvidenceError(f"Contradictory ceiling normal: {details}")
    else:
        details["ceiling_pixels"] = len(ceiling)
    # Gravity fixes two degrees of freedom. Retain projected DA3 X as heading.
    axis = np.eye(3)[int(abs(up[0]) > 0.95)]
    x = axis - up * (up @ axis)
    x /= np.linalg.norm(x)
    return Alignment(
        scale, np.stack((x, np.cross(up, x), up)), center / scale, details
    )

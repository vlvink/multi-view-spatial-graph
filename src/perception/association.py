"""A0 association of lifted instance masks using voxel overlap."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def match(scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Maximize admissible match count, breaking ties by total score."""
    if not scores.size:
        return []
    admissible = scores >= threshold
    weights = np.where(admissible, min(scores.shape) + 1 + scores, 0)
    rows, columns = linear_sum_assignment(weights, maximize=True)
    return [
        (int(row), int(column)) for row, column in zip(rows, columns)
        if admissible[row, column]
    ]


def mask_cloud(
    mask: np.ndarray, valid: np.ndarray, depth: np.ndarray, K: np.ndarray,
    T_world_from_camera: np.ndarray, voxel: float,
) -> np.ndarray:
    """Backproject masked camera-Z depth onto the shared world voxel grid."""
    y, x = np.nonzero(mask & valid)
    if not len(x):
        return np.empty((0, 3), dtype=np.int64)
    pixels = np.column_stack([x, y, np.ones(len(x))])
    camera_points = (pixels @ np.linalg.inv(K).T) * depth[y, x, None]
    rotation = T_world_from_camera[:3, :3]
    world_points = camera_points @ rotation.T + T_world_from_camera[:3, 3]
    if not np.isfinite(world_points).all():
        raise ValueError("Invalid predicted 3D points")
    return np.unique(np.floor(world_points / voxel).astype(np.int64), axis=0)


def _voxel_coverage(source: dict, target: dict) -> float:
    """Return the fraction of source cells within a target voxel diagonal."""
    distances, _ = target["tree"].query(
        source["cells"], distance_upper_bound=1.733
    )
    return np.isfinite(distances).mean()


def similarity(a: dict, b: dict) -> float:
    """Return the smaller of the two directional voxel coverage fractions."""
    if np.any(a["high"] + 1 < b["low"]) or np.any(b["high"] + 1 < a["low"]):
        return 0.
    return min(_voxel_coverage(a, b), _voxel_coverage(b, a))


def associate(
    views: list[np.ndarray], geo: dict, c: dict,
) -> tuple[list[list[dict]], list[list[int]], float]:
    """Associate masks across views using geometry and report empty clouds."""
    depth = geo["depth"]
    voxel = c["voxel_depth_fraction"] * float(np.median(depth[geo["valid"]]))
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Degenerate depth scale")
    tracks = []
    failures = []
    for view, masks in enumerate(views):
        candidates = []
        for index, mask in enumerate(masks):
            cells = mask_cloud(
                mask, geo["valid"][view], depth[view], geo["K"][view],
                geo["T_world_from_camera"][view], voxel,
            )
            if not len(cells):
                failures.append([view, index])
                continue
            candidates.append({
                "view": view, "index": index, "cells": cells,
                "tree": cKDTree(cells), "low": cells.min(0),
                "high": cells.max(0),
            })
        scores = np.zeros((len(candidates), len(tracks)))
        for row, candidate in enumerate(candidates):
            for column, track in enumerate(tracks):
                scores[row, column] = max(
                    similarity(candidate, previous) for previous in track
                )
        matches = dict(match(scores, c["association_overlap"]))
        for row, candidate in enumerate(candidates):
            if row in matches:
                tracks[matches[row]].append(candidate)
            else:
                tracks.append([candidate])
    return tracks, failures, voxel

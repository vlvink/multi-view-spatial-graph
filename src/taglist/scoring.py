"""Class-agnostic 3D association and multiview mask evaluation."""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .run import read_json, write_json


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


def _track_ious(
    track: list[dict], views: list[np.ndarray], labels: np.ndarray,
    object_ids: np.ndarray, areas: np.ndarray, histogram_size: int,
) -> np.ndarray:
    """Pool IoU over the views in which a track made a prediction."""
    intersections = np.zeros(len(object_ids), dtype=np.int64)
    unions = np.zeros_like(intersections)
    for observation in track:
        view = observation["view"]
        mask = views[view][observation["index"]]
        histogram = np.bincount(labels[view][mask], minlength=histogram_size)
        overlap = histogram[object_ids]
        intersections += overlap
        unions += mask.sum() + areas[view] - overlap
    return intersections / np.maximum(unions, 1)


def evaluate(
    tracks: list[list[dict]], views: list[np.ndarray], gt: np.ndarray,
    objects: dict[int, str], min_pixels: int, match_iou: float,
) -> tuple[dict, dict]:
    """Match visible reference objects to tracks using pooled mask IoU."""
    ids = sorted(objects)
    area = np.array([[(label == key).sum() for key in ids] for label in gt])
    visible = np.max(area, axis=0) >= min_pixels
    eligible = np.array(ids, dtype=int)[visible]
    if not len(eligible):
        raise ValueError("No annotated objects meet the visibility criterion")
    scores = np.zeros((len(tracks), len(eligible)))
    eligible_areas = area[:, visible]
    for row, track in enumerate(tracks):
        scores[row] = _track_ious(
            track, views, gt, eligible, eligible_areas, max(ids) + 1
        )
    assignment = dict(match(scores, match_iou))
    detected = {int(eligible[column]) for column in assignment.values()}
    results = []
    for row, row_scores in enumerate(scores):
        if row in assignment:
            column = assignment[row]
            outcome = "found"
        else:
            column = int(row_scores.argmax())
            outcome = (
                "duplicate" if row_scores[column] >= match_iou else "unmatched"
            )
        results.append({
            "track": row, "outcome": outcome,
            "best_or_assigned_gt": int(eligible[column]),
            "iou": float(row_scores[column]),
        })
    missed = sorted(set(eligible.tolist()) - detected)
    counts = {
        "scene_gt": len(ids), "visible_gt": len(eligible),
        "found": len(detected), "missed": len(missed),
        "duplicates": sum(row["outcome"] == "duplicate" for row in results),
        "unmatched": sum(row["outcome"] == "unmatched" for row in results),
        "tracks": len(tracks),
    }
    details = {
        "tracks": results, "missed": [(key, objects[key]) for key in missed],
        "outside_visibility": [
            (key, objects[key]) for key in ids if key not in eligible
        ],
        "visible": [(int(key), objects[int(key)]) for key in eligible],
    }
    return counts, details


def _read_references(root: Path, scene: Path) -> tuple[dict, np.ndarray]:
    """Load annotated object names and per-view reference instance IDs."""
    records = read_json(scene / "3dssg_objects.json")["objects"]
    objects = {int(record["id"]): record["label"] for record in records}
    with np.load(root / "gt" / "labels.npz") as reference:
        return objects, reference["labels"]


def _read_geometry(root: Path) -> dict[str, np.ndarray]:
    """Load the predicted cameras, depths and validity mask for one scene."""
    with np.load(root / "geometry" / "geometry.npz") as data:
        return {key: data[key] for key in data.files}


def check_association(c: dict, root: Path, scene: Path, out: Path) -> None:
    """Measure track fragmentation using reference masks and DA3 geometry."""
    objects, labels = _read_references(root, scene)
    views = []
    for label in labels:
        ids, pixels = np.unique(label, return_counts=True)
        valid_ids = [
            key for key, count in zip(ids, pixels)
            if key in objects and count >= c["mask_min_pixels"]
        ]
        view_ids = np.asarray(valid_ids)[:, None, None]
        views.append(np.equal(label[None], view_ids))
    tracks, failures, _ = associate(views, _read_geometry(root), c)
    counts, details = evaluate(
        tracks, views, labels, objects, c["visible_min_pixels"], c["match_iou"]
    )
    counts["masks_without_depth"] = len(failures)
    write_json(out / "counts.json", counts)
    write_json(out / "objects.json", details)


def _read_masks(
    folder: Path, frames: list[dict], metadata: list[dict], labels: np.ndarray,
) -> list[np.ndarray]:
    """Read SAM masks that share the reference frame identifiers and grid."""
    views = []
    paired = zip(frames, metadata, strict=True)
    for index, (frame, record) in enumerate(paired):
        grid = labels[index].shape
        same_grid = tuple(reversed(frame["size"])) == grid
        if frame["key"] != record["frame"] or not same_grid:
            raise ValueError("GT and SAM 3 frame identifiers or grids differ")
        with np.load(folder / f"{index:03}.npz") as packed:
            masks = np.unpackbits(
                packed["masks"], axis=-1, count=labels.shape[-1]
            ).astype(bool)
        if masks.shape != (len(record["detections"]), *grid):
            raise ValueError("Detection and mask counts or grids differ")
        views.append(masks)
    return views


def score(c: dict, root: Path, scene: Path, method: str, out: Path) -> None:
    """Save multiview detection scores, assignments and fused track clouds."""
    folder = root / method / "masks"
    metadata = read_json(folder / "detections.json")
    frames = read_json(root / "frames" / "frames.json")
    objects, labels = _read_references(root, scene)
    views = _read_masks(folder, frames, metadata, labels)
    geometry = _read_geometry(root)
    if labels.shape != geometry["depth"].shape:
        raise ValueError("Reference and predicted arrays have different grids")
    tracks, failures, voxel = associate(views, geometry, c)
    counts, details = evaluate(
        tracks, views, labels, objects, c["visible_min_pixels"], c["match_iou"]
    )
    counts.update(
        prompts=sum(record["prompts"] for record in metadata),
        masks=sum(map(len, views)), masks_without_depth=len(failures),
    )
    clouds = {}
    for index, track in enumerate(tracks):
        cells = np.unique(
            np.concatenate([observation["cells"] for observation in track]),
            axis=0,
        )
        clouds[f"track_{index}"] = ((cells + .5) * voxel).astype("float32")
        observations = []
        for observation in track:
            view = observation["view"]
            mask_index = observation["index"]
            observations.append(dict(
                frame=frames[view]["key"], mask_index=mask_index,
                **metadata[view]["detections"][mask_index],
            ))
        details["tracks"][index]["observations"] = observations
    details.update(
        voxel_size_predicted_units=voxel, masks_without_depth=failures
    )
    np.savez_compressed(out / "clouds.npz", **clouds)
    write_json(out / "counts.json", counts)
    write_json(out / "objects.json", details)

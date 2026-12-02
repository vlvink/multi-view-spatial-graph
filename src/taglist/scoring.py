"""Class-agnostic 3D association in predicted space and multiview mask evaluation."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .run import dump, read


def match(scores, threshold):
    """Maximize admissible match count, then total score, with one match per side."""
    if not scores.size:
        return []
    good = scores >= threshold
    weights = np.where(good, min(scores.shape) + 1 + scores, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [(int(i),int(j)) for i,j in zip(rows,cols) if good[i,j]]


def mask_cloud(mask, valid, depth, K, T_world_from_camera, voxel):
    """Backproject camera-Z and quantize on one scene-wide grid in predicted units."""
    y, x = np.nonzero(mask & valid)
    if not len(x):
        return np.empty((0,3), dtype=np.int64)
    pixels = np.column_stack([x, y, np.ones(len(x))])
    xyz = (pixels @ np.linalg.inv(K).T) * depth[y,x,None]
    xyz = xyz @ T_world_from_camera[:3,:3].T + T_world_from_camera[:3,3]
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid predicted 3D points")
    return np.unique(np.floor(xyz/voxel).astype(np.int64), axis=0)


def similarity(a, b):
    """Minimum bidirectional coverage within one voxel diagonal in grid units."""
    if (np.any(a["high"]+1 < b["low"]) or np.any(b["high"]+1 < a["low"])):
        return 0.
    def covered(source, dest):
        d, _ = dest["tree"].query(source["cells"], distance_upper_bound=1.733)
        return np.isfinite(d).mean()
    return min(covered(a,b), covered(b,a))


def associate(views, geo, c):
    """Associate each new view with existing tracks; no GT, semantics or camera IDs as cues."""
    valid = geo["valid"]
    depth = geo["depth"]
    voxel = c["voxel_depth_fraction"] * float(np.median(depth[valid]))
    if not np.isfinite(voxel) or voxel <= 0:
        raise ValueError("Degenerate depth scale")
    tracks = []
    failures = []
    for i, masks in enumerate(views):
        candidates = []
        for j, mask in enumerate(masks):
            cells = mask_cloud(mask,valid[i],depth[i],geo["K"][i],geo["T_world_from_camera"][i],voxel)
            if not len(cells):
                failures.append([i,j])
                continue
            candidates.append(dict(view=i, index=j, cells=cells, tree=cKDTree(cells),
                                   low=cells.min(0), high=cells.max(0)))
        scores = np.zeros((len(candidates),len(tracks)))
        for a, candidate in enumerate(candidates):
            for b, track in enumerate(tracks):
                scores[a,b] = max(similarity(candidate, prev) for prev in track)
        matches = dict(match(scores, c["association_overlap"]))
        for a, candidate in enumerate(candidates):
            if a in matches:
                tracks[matches[a]].append(candidate)
            else:
                tracks.append([candidate])
    return tracks, failures, voxel


def evaluate(tracks, views, gt, objects, min_pixels, match_iou):
    """Match tracks by IoU pooled over the frames in which each track made a prediction."""
    ids = sorted(objects)
    area = np.array([[(label == k).sum() for k in ids] for label in gt])
    visible = np.max(area, axis=0) >= min_pixels
    eligible = np.array(ids, dtype=int)[visible]
    if not len(eligible):
        raise ValueError("No annotated objects meet the visibility criterion")
    scores = np.zeros((len(tracks),len(eligible)))
    for t, track in enumerate(tracks):
        intersections = np.zeros(len(eligible),dtype=np.int64)
        unions = np.zeros_like(intersections)
        for obs in track:
            v = obs["view"]
            mask = views[v][obs["index"]]
            histogram = np.bincount(gt[v][mask], minlength=max(ids)+1)
            inter = histogram[eligible]
            intersections += inter
            unions += mask.sum() + area[v,visible] - inter
        scores[t] = intersections / np.maximum(unions,1)
    assignment = dict(match(scores, match_iou))
    detected = {int(eligible[j]) for j in assignment.values()}
    results = []
    for i,row in enumerate(scores):
        j = assignment.get(i, int(row.argmax()))
        kind = "found" if i in assignment else ("duplicate" if row[j] >= match_iou else "unmatched")
        results.append(dict(track=i, outcome=kind, best_or_assigned_gt=int(eligible[j]),
                            iou=float(row[j])))
    missed = sorted(set(eligible.tolist())-detected)
    counts = dict(scene_gt=len(ids), visible_gt=len(eligible), found=len(detected), missed=len(missed),
                  duplicates=sum(r["outcome"]=="duplicate" for r in results),
                  unmatched=sum(r["outcome"]=="unmatched" for r in results), tracks=len(tracks))
    details = dict(tracks=results, missed=[(k,objects[k]) for k in missed],
                   outside_visibility=[(k,objects[k]) for k in ids if k not in eligible],
                   visible=[(int(k),objects[int(k)]) for k in eligible])
    return counts, details


def check_association(c, root, scene, out):
    """Measure fragmentation on perfect visible instance masks with unchanged DA3."""
    objects = {int(o["id"]): o["label"] for o in read(scene / "3dssg_objects.json")["objects"]}
    with np.load(root / "gt" / "labels.npz") as data:
        gt = data["labels"]
    views = []
    for label in gt:
        ids, pixels = np.unique(label, return_counts=True)
        valid_ids = [k for k, n in zip(ids, pixels)
                     if k in objects and n >= c["mask_min_pixels"]]
        views.append(np.equal(label[None], np.asarray(valid_ids)[:, None, None]))
    with np.load(root / "geometry" / "geometry.npz") as data:
        geometry = {k: data[k] for k in data.files}
    tracks, failures, _ = associate(views, geometry, c)
    counts, details = evaluate(tracks, views, gt, objects, c["visible_min_pixels"], c["match_iou"])
    counts["masks_without_depth"] = len(failures)
    dump(out / "counts.json", counts)
    dump(out / "objects.json", details)


def score(c, root, scene, method, out):
    folder = root / method / "masks"
    meta = read(folder / "detections.json")
    frames = read(root/"frames"/"frames.json")
    objects = {int(o["id"]):o["label"] for o in read(scene/"3dssg_objects.json")["objects"]}
    with np.load(root/"gt"/"labels.npz") as ref:
        gt = ref["labels"]
    views = []
    for i, (f, m) in enumerate(zip(frames,meta,strict=True)):
        if f["key"] != m["frame"] or tuple(reversed(f["size"])) != gt[i].shape:
            raise ValueError("GT and SAM 3 frame identifiers or grids differ")
        with np.load(folder / f"{i:03}.npz") as z:
            masks = np.unpackbits(z["masks"], axis=-1,count=gt.shape[-1]).astype(bool)
        if masks.shape != (len(m["detections"]),*gt[i].shape):
            raise ValueError("Detection and mask counts or grids differ")
        views.append(masks)
    with np.load(root/"geometry"/"geometry.npz") as data:
        geometry = {k:data[k] for k in data.files}
    if gt.shape != geometry["depth"].shape:
        raise ValueError("Reference and predicted arrays have different grids")
    tracks, failures, voxel = associate(views,geometry,c)
    counts, details = evaluate(tracks,views,gt,objects,c["visible_min_pixels"],c["match_iou"])
    counts.update(prompts=sum(d["prompts"] for d in meta), masks=sum(map(len,views)),
                  masks_without_depth=len(failures))
    clouds = {}
    for i, track in enumerate(tracks):
        cells = np.unique(np.concatenate([obs["cells"] for obs in track]), axis=0)
        clouds[f"track_{i}"] = ((cells + .5) * voxel).astype("float32")
        details["tracks"][i]["observations"] = [
            dict(frame=frames[o["view"]]["key"], mask_index=o["index"],
                 **meta[o["view"]]["detections"][o["index"]]) for o in track]
    details.update(voxel_size_predicted_units=voxel, masks_without_depth=failures)
    np.savez_compressed(out / "clouds.npz", **clouds)
    dump(out / "counts.json", counts)
    dump(out / "objects.json", details)

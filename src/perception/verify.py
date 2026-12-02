"""Audit RGB alignment and independently reconstruct exported voxel-center clouds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _records(path: Path):
    return json.loads(path.read_text())


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_masks(root: Path, view: int, count: int, width: int, height: int) -> np.ndarray:
    with np.load(root / "fixed/masks" / f"{view:03}.npz", allow_pickle=False) as data:
        packed = data["masks"]
    _check(packed.shape == (count, height, (width + 7) // 8) and packed.dtype == np.uint8,
           f"Packed SAM mask shape/count differs in view {view}")
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def _decode_gif(path: Path) -> dict:
    with Image.open(path) as gif:
        _check(gif.format == "GIF" and gif.is_animated, f"Expected an animation in {path}")
        frames = gif.n_frames
        duration = 0
        for i in range(frames):
            gif.seek(i)
            gif.load()
            delay = gif.info.get("duration", 0)
            _check(delay > 0, f"Invalid frame duration in {path}, frame {i}")
            duration += delay
        return dict(frames=frames, size=list(gif.size), duration_ms=duration)


def verify_scene(root: Path, *, visuals: bool = False) -> dict:
    """Verify all exported points and observation assignments against saved inputs."""
    root = Path(root)
    manifest = _records(root / "manifest.json")
    frames = _records(root / "frames/frames.json")
    detections = _records(root / "fixed/masks/detections.json")
    metadata = _records(root / "nodes.json")
    nodes = metadata["nodes"]
    views = len(frames)
    _check(len(detections) == views and views >= 2, "Broken RGB/detection cardinality")
    keys = [f["key"] for f in frames]
    _check(len(set(keys)) == views and metadata["order"] == list(range(views)),
           "Frame keys or frame processing order differ")
    _check([record["frame"] for record in detections] == keys, "Detection frame IDs differ")

    artifact_names = ["frames/frames.json", "frames/manifest.json", "fixed/masks/detections.json",
                      "fixed/masks/manifest.json", "geometry/geometry.npz", "geometry/manifest.json",
                      "nodes.json", "clouds.npz"]
    rgb_hashes = []
    for v, frame in enumerate(frames):
        _check(Path(frame["image"]).name == frame["image"], "Invalid RGB file reference")
        path = root / "frames" / frame["image"]
        with Image.open(path) as rgb:
            _check(rgb.mode == "RGB" and list(rgb.size) == frame["size"],
                   f"Invalid RGB mode or size {path}")
            rgb.load()
        rgb_hashes.append(_digest(path))
        artifact_names.extend((f"frames/{frame['image']}", f"fixed/masks/{v:03}.npz"))
    rgb_paths = {f"frames/{f['image']}": h for f, h in zip(frames, rgb_hashes)}
    sam_settings = _records(root / "fixed/masks/manifest.json")["settings"]
    da3_settings = _records(root / "geometry/manifest.json")["settings"]
    _check(sam_settings["frames"] == da3_settings["rgb_sha"] == rgb_hashes,
           "Model receipts do not refer to these RGB images in this order")
    for name in artifact_names:
        actual = rgb_paths[name] if name in rgb_paths else _digest(root / name)
        _check(manifest["artifact_sha256"].get(name) == actual, f"Artifact digest differs: {name}")

    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as geo:
        depth, valid = geo["depth"], geo["valid"]
        camera, poses = geo["K"], geo["T_world_from_camera"]
    _check(depth.ndim == 3 and depth.shape[0] == views and valid.shape == depth.shape
           and valid.dtype == np.bool_, "Invalid depth or validity shape")
    _check(valid.reshape(views, -1).any(axis=1).all() and np.isfinite(depth[valid]).all()
           and (depth[valid] > 0).all(), "A DA3 depth map has no usable positive support")
    _check(camera.shape == (views, 3, 3) and poses.shape == (views, 4, 4),
           "Camera shape differs")
    _check(np.isfinite(camera).all() and np.isfinite(poses).all()
           and (camera[:, (0, 1), (0, 1)] > 0).all()
           and np.allclose(camera[:, 2, :], [0, 0, 1])
           and np.allclose(poses[:, 3, :], [0, 0, 0, 1]), "Invalid calibration")
    rotation = poses[:, :3, :3]
    _check(np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-3)
           and np.allclose(np.linalg.det(rotation), 1.0, atol=1e-3), "Invalid camera rotation")
    step = float(np.median(depth[valid])) * manifest["protocol"]["voxel_depth_fraction"]
    _check(step > 0 and step == metadata["voxel_size"], "Voxel size differs from depth protocol")

    # Each entry records the owner of one (view, mask), or None for a failed lift.
    owner = {}
    chunks = {}
    for node in nodes:
        track = node["track"]
        observations = node["observations"]
        _check(track not in chunks and observations, f"Duplicate or empty track {track}")
        _check(len({o["view"] for o in observations}) == len(observations),
               f"Two masks in the same view for track {track}")
        chunks[track] = []
        for o in observations:
            v, j = o["view"], o["index"]
            _check(0 <= v < views and 0 <= j < len(detections[v]["detections"]),
                   f"Unknown observation {(v, j)}")
            source = detections[v]["detections"][j]
            _check(o["frame"] == keys[v] and o["tag"] == source["tag"]
                   and o["score"] == source["score"], f"Wrong source record {(v, j)}")
            _check((v, j) not in owner, f"Mask {(v, j)} assigned more than once")
            owner[v, j] = track
    for failed in metadata["failed"]:
        v, j = failed["view"], failed["index"]
        _check(0 <= v < views and 0 <= j < len(detections[v]["detections"])
               and failed["frame"] == keys[v] and failed["reason"] == "no_valid_depth"
               and (v, j) not in owner, f"Invalid failed observation {(v, j)}")
        owner[v, j] = None

    for v, (frame, record) in enumerate(zip(frames, detections)):
        width, height = frame["size"]
        _check((height, width) == depth.shape[1:], f"Pixel grids disagree in view {v}")
        masks = _read_masks(root, v, len(record["detections"]), width, height)
        # Rebuild from integer pixel centers and camera-Z. Solve the ray system
        # at the native intrinsic precision used in the persisted reconstruction.
        inverse = np.linalg.solve(camera[v], np.eye(3, dtype=camera.dtype))
        for j, mask in enumerate(masks):
            y, x = np.where(valid[v] & mask)
            _check((v, j) in owner and ((owner[v, j] is None) == (len(x) == 0)),
                   f"Mask {(v, j)} has missing or inconsistent assignment")
            if len(x):
                pixels = np.array([x, y, np.ones_like(x)])
                camera_xyz = (inverse @ pixels) * depth[v, y, x]
                world_xyz = rotation[v] @ camera_xyz + poses[v, :3, 3, None]
                cells = np.floor(world_xyz.T / step).astype(np.int64)
                chunks[owner[v, j]].append(np.unique(cells, axis=0))

    points = 0
    with np.load(root / "clouds.npz", allow_pickle=False) as clouds:
        _check(set(clouds.files) == {f"track_{track}" for track in chunks}, "Cloud keys differ")
        for node in nodes:
            track = node["track"]
            cells = np.unique(np.concatenate(chunks[track]), axis=0)
            expected = ((cells + 0.5) * step).astype(np.float32)
            exported = clouds[f"track_{track}"]
            _check(exported.dtype == np.float32 and len(expected) == node["points"]
                   and np.array_equal(expected, exported), f"Voxel centers differ for track {track}")
            points += len(expected)
    counts = dict(views=views, masks=len(owner), unliftable=len(metadata["failed"]),
                  tracks=len(nodes), multiview_tracks=sum(len(n["observations"]) > 1 for n in nodes),
                  points=points)
    _check(manifest["counts"] == counts, "Published scene counts do not match assignments")
    result = dict(scene=manifest["scene_id"], upstream=manifest["upstream"],
                  status="verified", **counts)
    if visuals:
        names = ["capture-to-cloud.gif"] + (["object-orbit.gif"] if nodes else [])
        result["animations"] = {name: _decode_gif(root / "visuals" / name) for name in names}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="+", type=Path)
    parser.add_argument("--visuals", action="store_true", help="Decode every frame of the scene GIFs.")
    args = parser.parse_args()
    print(json.dumps([verify_scene(folder, visuals=args.visuals) for folder in args.scene], indent=2))

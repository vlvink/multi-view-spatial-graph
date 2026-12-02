"""Audit RGB alignment and reconstruct exported voxel-center clouds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _file_sha256(path: Path) -> str:
    """Calculate an artifact digest for comparison with the scene manifest."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict | list:
    """Read an object or array from a scene artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def _check(condition: bool, message: str) -> None:
    """Raise a validation error when an artifact violates its contract."""
    if not condition:
        raise ValueError(message)


def _read_masks(
    root: Path, view: int, count: int, width: int, height: int
) -> np.ndarray:
    """Unpack the recorded detections into a binary mask per instance."""
    path = root / "fixed/masks" / f"{view:03}.npz"
    with np.load(path, allow_pickle=False) as data:
        packed = data["masks"]
    shape = (count, height, (width + 7) // 8)
    _check(
        packed.shape == shape and packed.dtype == np.uint8,
        f"Packed SAM mask shape/count differs in view {view}",
    )
    return np.unpackbits(packed, axis=-1, count=width).astype(bool)


def _decode_gif(path: Path) -> dict:
    """Decode every animation frame and return its total display time."""
    with Image.open(path) as gif:
        _check(gif.format == "GIF" and gif.is_animated,
               f"Expected an animation in {path}")
        frames = gif.n_frames
        duration = 0
        for index in range(frames):
            gif.seek(index)
            gif.load()
            delay = gif.info.get("duration", 0)
            _check(delay > 0, f"Invalid frame duration in {path}, "
                              f"frame {index}")
            duration += delay
        return dict(frames=frames, size=list(gif.size), duration_ms=duration)


def _verify_inputs(
    root: Path, manifest: dict, frames: list[dict], detections: list[dict],
    order: list[int],
) -> None:
    """Verify view ordering, RGB grids and the digests of all artifacts."""
    keys = [frame["key"] for frame in frames]
    views = len(frames)
    _check(len(detections) == views and views >= 2,
           "Broken RGB/detection cardinality")
    _check(len(set(keys)) == views and order == list(range(views)),
           "Frame keys or frame processing order differ")
    _check([record["frame"] for record in detections] == keys,
           "Detection frame IDs differ")

    files = [
        "frames/frames.json", "frames/manifest.json",
        "fixed/masks/detections.json", "fixed/masks/manifest.json",
        "geometry/geometry.npz", "geometry/manifest.json", "nodes.json",
        "clouds.npz",
    ]
    rgb_hashes = []
    digests = {}
    for view, frame in enumerate(frames):
        image = frame["image"]
        _check(Path(image).name == image, "Invalid RGB file reference")
        name = f"frames/{image}"
        with Image.open(root / name) as rgb:
            _check(rgb.mode == "RGB" and list(rgb.size) == frame["size"],
                   f"Invalid RGB mode or size {root / name}")
            rgb.load()
        digests[name] = _file_sha256(root / name)
        rgb_hashes.append(digests[name])
        files.extend((name, f"fixed/masks/{view:03}.npz"))

    sam = _read_json(root / "fixed/masks/manifest.json")["settings"]
    da3 = _read_json(root / "geometry/manifest.json")["settings"]
    _check(sam["frames"] == da3["rgb_sha"] == rgb_hashes,
           "Model receipts do not refer to these RGB images in this order")
    for name in files:
        actual = digests.get(name) or _file_sha256(root / name)
        _check(manifest["artifact_sha256"].get(name) == actual,
               f"Artifact digest differs: {name}")


def _read_geometry(root: Path, views: int) -> dict[str, np.ndarray]:
    """Load depth, intrinsics and rigid world-from-camera transforms."""
    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as data:
        keys = ("depth", "valid", "K", "T_world_from_camera")
        geometry = {key: data[key] for key in keys}
    depth, valid = geometry["depth"], geometry["valid"]
    _check(
        depth.ndim == 3 and depth.shape[0] == views
        and valid.shape == depth.shape and valid.dtype == np.bool_,
        "Invalid depth or validity shape",
    )
    _check(
        valid.reshape(views, -1).any(axis=1).all()
        and np.isfinite(depth[valid]).all() and (depth[valid] > 0).all(),
        "A DA3 depth map has no usable positive support",
    )
    camera = geometry["K"]
    poses = geometry["T_world_from_camera"]
    _check(camera.shape == (views, 3, 3) and poses.shape == (views, 4, 4),
           "Camera shape differs")
    _check(
        np.isfinite(camera).all() and np.isfinite(poses).all()
        and (camera[:, (0, 1), (0, 1)] > 0).all()
        and np.allclose(camera[:, 2, :], [0, 0, 1])
        and np.allclose(poses[:, 3, :], [0, 0, 0, 1]),
        "Invalid calibration",
    )
    rotations = poses[:, :3, :3]
    identity = rotations @ rotations.transpose(0, 2, 1)
    _check(
        np.allclose(identity, np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(rotations), 1.0, atol=1e-3),
        "Invalid camera rotation",
    )
    return geometry


def _observation_owners(
    metadata: dict, frames: list[dict], detections: list[dict]
) -> dict[tuple[int, int], int | None]:
    """Map each observation to a unique track or a documented failed lift."""
    owners = {}
    tracks = set()
    for node in metadata["nodes"]:
        track = node["track"]
        observations = node["observations"]
        _check(track not in tracks and observations,
               f"Duplicate or empty track {track}")
        tracks.add(track)
        _check(len({obs["view"] for obs in observations}) == len(observations),
               f"Two masks in the same view for track {track}")
        for observation in observations:
            view, index = observation["view"], observation["index"]
            key = (view, index)
            _check(0 <= view < len(frames)
                   and 0 <= index < len(detections[view]["detections"]),
                   f"Unknown observation {key}")
            source = detections[view]["detections"][index]
            _check(
                observation["frame"] == frames[view]["key"]
                and observation["tag"] == source["tag"]
                and observation["score"] == source["score"],
                f"Wrong source record {key}",
            )
            _check(key not in owners, f"Mask {key} assigned more than once")
            owners[key] = track
    for failed in metadata["failed"]:
        view, index = failed["view"], failed["index"]
        key = (view, index)
        _check(
            0 <= view < len(frames)
            and 0 <= index < len(detections[view]["detections"])
            and failed["frame"] == frames[view]["key"]
            and failed["reason"] == "no_valid_depth" and key not in owners,
            f"Invalid failed observation {key}",
        )
        owners[key] = None
    return owners


def _reconstruct_cells(
    root: Path, frames: list[dict], detections: list[dict],
    geometry: dict[str, np.ndarray], owners: dict[tuple[int, int], int | None],
    step: float,
) -> dict[int, list[np.ndarray]]:
    """Backproject valid mask pixels and collect occupied cells per track."""
    cells = {track: [] for track in owners.values() if track is not None}
    depth, valid = geometry["depth"], geometry["valid"]
    for view, (frame, record) in enumerate(zip(frames, detections)):
        width, height = frame["size"]
        _check((height, width) == depth.shape[1:],
               f"Pixel grids disagree in view {view}")
        masks = _read_masks(root, view, len(record["detections"]),
                            width, height)
        camera = geometry["K"][view]
        world_from_camera = geometry["T_world_from_camera"][view]
        inverse = np.linalg.solve(camera, np.eye(3, dtype=camera.dtype))
        for index, mask in enumerate(masks):
            key = (view, index)
            y, x = np.where(valid[view] & mask)
            _check(key in owners and ((owners[key] is None) == (len(x) == 0)),
                   f"Mask {key} has missing or inconsistent assignment")
            if len(x):
                pixels = np.array([x, y, np.ones_like(x)])
                camera_xyz = (inverse @ pixels) * depth[view, y, x]
                world_xyz = (world_from_camera[:3, :3] @ camera_xyz
                             + world_from_camera[:3, 3, None])
                indices = np.floor(world_xyz.T / step).astype(np.int64)
                cells[owners[key]].append(np.unique(indices, axis=0))
    return cells


def _verify_clouds(
    root: Path, nodes: list[dict], cells: dict[int, list[np.ndarray]],
    step: float,
) -> int:
    """Check all exported clouds against the independently rebuilt centers."""
    points = 0
    with np.load(root / "clouds.npz", allow_pickle=False) as clouds:
        _check(set(clouds.files) == {f"track_{track}" for track in cells},
               "Cloud keys differ")
        for node in nodes:
            track = node["track"]
            occupied = np.unique(np.concatenate(cells[track]), axis=0)
            expected = ((occupied + 0.5) * step).astype(np.float32)
            exported = clouds[f"track_{track}"]
            _check(
                exported.dtype == np.float32
                and len(expected) == node["points"]
                and np.array_equal(expected, exported),
                f"Voxel centers differ for track {track}",
            )
            points += len(expected)
    return points


def verify_scene(root: Path, *, visuals: bool = False) -> dict:
    """Verify cloud points and observation assignments against saved inputs."""
    root = Path(root)
    manifest = _read_json(root / "manifest.json")
    frames = _read_json(root / "frames/frames.json")
    detections = _read_json(root / "fixed/masks/detections.json")
    metadata = _read_json(root / "nodes.json")
    _verify_inputs(root, manifest, frames, detections, metadata["order"])
    geometry = _read_geometry(root, len(frames))
    median_depth = float(np.median(geometry["depth"][geometry["valid"]]))
    step = median_depth * manifest["protocol"]["voxel_depth_fraction"]
    _check(step > 0 and step == metadata["voxel_size"],
           "Voxel size differs from depth protocol")

    nodes = metadata["nodes"]
    owners = _observation_owners(metadata, frames, detections)
    cells = _reconstruct_cells(
        root, frames, detections, geometry, owners, step
    )
    counts = dict(
        views=len(frames), masks=len(owners),
        unliftable=len(metadata["failed"]), tracks=len(nodes),
        multiview_tracks=sum(len(node["observations"]) > 1 for node in nodes),
        points=_verify_clouds(root, nodes, cells, step),
    )
    _check(manifest["counts"] == counts,
           "Published scene counts do not match assignments")
    result = dict(scene=manifest["scene_id"], upstream=manifest["upstream"],
                  status="verified", **counts)
    if visuals:
        names = ["capture-to-cloud.gif"]
        if nodes:
            names.append("object-orbit.gif")
        result["animations"] = {
            name: _decode_gif(root / "visuals" / name) for name in names
        }
    return result


def main() -> None:
    """Print independent verification results for each scene directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="+", type=Path)
    parser.add_argument("--visuals", action="store_true",
                        help="Decode every frame of the scene GIFs.")
    args = parser.parse_args()
    results = [verify_scene(path, visuals=args.visuals) for path in args.scene]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

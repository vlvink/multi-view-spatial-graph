"""Frozen RGB perception for per-instance point clouds in a static scene."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from src.taglist import models, scene
from src.taglist.run import artifact, file_sha256, read_json, write_json

_ROOT = Path(__file__).resolve().parents[2]
_CUTOFFS = ("sam_score", "mask_threshold", "mask_min_pixels", "mask_nms_iou")
_STAGES = ("frames", "geometry", "fixed/masks")
_PROTOCOL_KEYS = (
    "resolution", "seed", "depth_conf_percentile", "fixed_tags", *_CUTOFFS,
    "voxel_depth_fraction", "association_overlap",
)


def _checkpoint_hashes(folder: str | Path) -> dict[str, str]:
    """Return hashes for the local model weights and processor files."""
    suffixes = {".json", ".txt", ".safetensors"}
    files = sorted(
        path for path in Path(folder).iterdir()
        if path.is_file() and path.suffix in suffixes
    )
    if not any(path.suffix == ".safetensors" for path in files):
        raise FileNotFoundError(f"No safetensors checkpoint in {folder}")
    return {path.name: file_sha256(path) for path in files}


def _exclude_mask_padding(folder: Path, frames: list[dict]) -> None:
    """Remove detections in the letterboxed margins of a photo."""
    for view, frame in enumerate(frames):
        if "content" not in frame:
            continue
        path = folder / f"{view:03}.npz"
        width, _ = frame["size"]
        with np.load(path, allow_pickle=False) as data:
            masks = np.unpackbits(data["masks"], axis=-1, count=width)
        left, top, right, bottom = frame["content"]
        masks[:, :top] = masks[:, bottom:] = 0
        masks[:, :, :left] = masks[:, :, right:] = 0
        np.savez_compressed(path, masks=np.packbits(masks, axis=-1))


def _run_model_stage(stage: str, config: dict, directory: Path) -> None:
    """Run one frozen model and save its outputs with input provenance."""
    frame_dir = directory / "frames"
    frames = read_json(frame_dir / "frames.json")
    hashes = [file_sha256(frame_dir / frame["image"]) for frame in frames]

    if stage == "geometry":
        settings = dict(
            rgb_sha=hashes, weights=_checkpoint_hashes(config["da3"]),
            seed=config["seed"], resolution=config["resolution"],
            exclude_padding=True,
            depth_conf_percentile=config["depth_conf_percentile"],
            source=file_sha256(Path(scene.__file__)),
        )
        with artifact(directory / "geometry", settings) as output:
            if output is not None:
                scene.geometry(
                    config, frames, frame_dir, output, exclude_padding=True
                )
        return

    if stage != "masks":
        raise ValueError(f"Unknown perception stage {stage}")
    tags = models.normalize(config["fixed_tags"])
    settings = dict(
        frames=hashes, sam_files=_checkpoint_hashes(config["sam"]),
        tags=tags, cutoffs=[config[key] for key in _CUTOFFS],
        seed=config["seed"], source=file_sha256(Path(models.__file__)),
    )
    with artifact(directory / "fixed/masks", settings) as output:
        if output is not None:
            prompts = [dict(frame=frame["key"], tags=tags) for frame in frames]
            models.segment(config, frames, frame_dir, prompts, output)
            _exclude_mask_padding(output, frames)


def _prepare_inputs(
    config: dict, source: Path, directory: Path
) -> tuple[Path | None, dict]:
    """Prepare RGB frames and record their source."""
    frame_dir = directory / "frames"
    resolution = config["resolution"]
    if config["input_kind"] == "scan":
        from src.perception.scan_data import acquire_sequence, prepare_frames

        archive, provenance = acquire_sequence(
            source.name, source.parent,
            allow_download=config["download_if_missing"],
        )
        settings = dict(
            source=provenance, views=config["views"], resolution=resolution
        )
        with artifact(frame_dir, settings) as output:
            prepare_frames(archive, output, config["views"], resolution)
        return archive, provenance

    settings = dict(source=str(source), resolution=resolution)
    with artifact(frame_dir, settings) as output:
        scene.prepare_photos(source, output, config["resolution"])
    frames = read_json(frame_dir / "frames.json")
    return None, {"photos": {f["key"]: f["input_sha256"] for f in frames}}


def _run_fresh_inference(
    config: dict, source: Path, directory: Path
) -> tuple[Path | None, dict]:
    """Prepare RGB inputs and run DA3 and SAM in their model environments."""
    archive, provenance = _prepare_inputs(config, source, directory)
    if len(read_json(directory / "frames/frames.json")) < 2:
        raise ValueError(
            "Multi-view perception requires at least two RGB views"
        )
    workers = (
        ("geometry", config["da3_python"]), ("masks", config["sam_python"])
    )
    for stage, python in workers:
        print(f"Running {stage} for {source.name}", flush=True)
        subprocess.run(
            [python, "-m", "src.perception.pipeline", stage, str(directory)],
            input=json.dumps(config), text=True, cwd=_ROOT, check=True,
        )
    return archive, provenance


def _read_frames(root: Path) -> tuple[list[dict], list[str]]:
    """Load frame records and hash each RGB file in capture order."""
    frames = read_json(root / "frames/frames.json")
    if len(frames) < 2 or len({f["key"] for f in frames}) != len(frames):
        raise ValueError("Expected distinct input views of one room")
    hashes = []
    for frame in frames:
        name = frame["image"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid frame image name {name}")
        path = root / "frames" / name
        with Image.open(path) as image:
            if list(image.size) != frame["size"] or image.mode != "RGB":
                raise ValueError(f"RGB grid mismatch for {frame['key']}")
        hashes.append(file_sha256(path))
    return frames, hashes


def _stage_files(root: Path, frames: list[dict]) -> list[Path]:
    """List the frame, geometry and segmentation artifacts for one room."""
    paths = [root / stage / "manifest.json" for stage in _STAGES]
    paths.extend((
        root / "frames/frames.json", root / "geometry/geometry.npz",
        root / "fixed/masks/detections.json",
    ))
    for view, frame in enumerate(frames):
        paths.extend((
            root / "frames" / frame["image"],
            root / "fixed/masks" / f"{view:03}.npz",
        ))
    return paths


def _validate_replay(
    config: dict, source: Path, rgb_hashes: list[str]
) -> dict:
    """Validate the RGB inputs and protocol of cached predictions."""
    geometry = read_json(source / "geometry/manifest.json")["settings"]
    sam = read_json(source / "fixed/masks/manifest.json")["settings"]
    frames = read_json(source / "frames/manifest.json")["settings"]
    resolution = config["resolution"]
    if frames.get("resolution", resolution) != resolution:
        raise ValueError("Replay resolution differs from cached inference")
    seed = config["seed"]
    if any(stage.get("seed", seed) != seed for stage in (geometry, sam)):
        raise ValueError("Replay seed differs from cached inference")
    if not geometry.get("rgb_sha") == sam.get("frames") == rgb_hashes:
        raise ValueError(
            "Stage manifests do not bind both predictions to these RGB files"
        )
    if (
        sam.get("tags") != models.normalize(config["fixed_tags"])
        or sam.get("cutoffs") != [config[key] for key in _CUTOFFS]
        or geometry.get("depth_conf_percentile")
        != config["depth_conf_percentile"]
    ):
        raise ValueError("Replay protocol differs from cached inference")
    return geometry


def _replay(config: dict, source: Path, directory: Path) -> dict:
    """Copy cached artifacts and verify their provenance and digests."""
    frames, hashes = _read_frames(source)
    geometry = _validate_replay(config, source, hashes)
    manifest = source / "manifest.json"
    baseline = {}
    if manifest.is_file():
        baseline = read_json(manifest).get("artifact_sha256", {})
    for path in _stage_files(source, frames):
        key = path.relative_to(source).as_posix()
        destination = directory / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        if key in baseline and file_sha256(destination) != baseline[key]:
            raise ValueError(f"Artifact digest mismatch for {key}")
    return dict(
        cached_root=str(source), stage_frame_hashes_verified=True,
        cached_geometry_excludes_padding=geometry.get(
            "exclude_padding", False
        ),
    )


def _validate_depth(
    depth: np.ndarray, valid: np.ndarray, frames: list[dict]
) -> None:
    """Validate camera-axis depth and its support on the RGB grids."""
    views = len(frames)
    if (
        depth.ndim != 3 or depth.shape[0] != views
        or valid.shape != depth.shape or valid.dtype != np.bool_
        or any(f["size"] != [depth.shape[2], depth.shape[1]] for f in frames)
    ):
        raise ValueError(
            "Depth and validity must match the [views,height,width] RGB grid"
        )
    if (
        not valid.reshape(views, -1).any(axis=1).all()
        or not np.isfinite(depth[valid]).all() or np.any(depth[valid] <= 0)
    ):
        raise ValueError("Invalid or empty camera-Z depth in an input view")


def _validate_cameras(
    intrinsics: np.ndarray, world_from_camera: np.ndarray, views: int
) -> None:
    """Validate pixel intrinsics and rigid world-from-camera transforms."""
    if (
        intrinsics.shape != (views, 3, 3) or not np.isfinite(intrinsics).all()
        or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)
        or not np.allclose(intrinsics[:, 2, :], [0, 0, 1])
        or np.any(np.abs(np.linalg.det(intrinsics)) < 1e-10)
    ):
        raise ValueError("Invalid pixel intrinsics")
    if (
        world_from_camera.shape != (views, 4, 4)
        or not np.isfinite(world_from_camera).all()
        or not np.allclose(world_from_camera[:, 3, :], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid T_world_from_camera")
    rotations = world_from_camera[:, :3, :3]
    if (
        not np.allclose(
            rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3
        )
        or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-3)
    ):
        raise ValueError("DA3 rotations are not proper rigid transforms")


def _read_geometry(root: Path, frames: list[dict]) -> dict[str, np.ndarray]:
    """Load depth and camera geometry on the recorded RGB grids."""
    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as data:
        keys = ("depth", "valid", "K", "T_world_from_camera")
        geometry = {key: data[key] for key in keys}
    _validate_depth(geometry["depth"], geometry["valid"], frames)
    _validate_cameras(
        geometry["K"], geometry["T_world_from_camera"], len(frames)
    )
    return geometry


def _read_masks(
    folder: Path, frames: list[dict], records: list[dict]
) -> list[np.ndarray]:
    """Load the binary instance masks aligned with each frame's detections."""
    masks = []
    for view, (frame, record) in enumerate(zip(frames, records, strict=True)):
        width, height = frame["size"]
        if frame["key"] != record["frame"]:
            raise ValueError(f"RGB and mask frame mismatch in view {view}")
        with np.load(folder / f"{view:03}.npz", allow_pickle=False) as data:
            packed = data["masks"]
        shape = (len(record["detections"]), height, (width + 7) // 8)
        if packed.dtype != np.uint8 or packed.shape != shape:
            raise ValueError(
                f"Packed mask count or grid differs in view {view}"
            )
        masks.append(np.unpackbits(packed, axis=-1, count=width).astype(bool))
    return masks


def _assemble_node(
    number: int, track: list[dict], frames: list[dict], records: list[dict],
    voxel_size: float,
) -> tuple[dict, np.ndarray]:
    """Return the source observations and voxel-center cloud of one track."""
    cells = np.unique(np.concatenate([obs["cells"] for obs in track]), axis=0)
    cloud = ((cells + 0.5) * voxel_size).astype(np.float32)
    observations = []
    for obs in track:
        view, index = obs["view"], obs["index"]
        observations.append(dict(
            frame=frames[view]["key"], view=view, index=index,
            **records[view]["detections"][index],
        ))
    node = dict(track=number, observations=observations, points=len(cloud))
    return node, cloud


def _export(
    config: dict, directory: Path, frames: list[dict]
) -> dict[str, int]:
    """Associate lifted observations and publish their nodes and clouds."""
    from src.taglist import scoring

    geometry = _read_geometry(directory, frames)
    mask_dir = directory / "fixed/masks"
    records = read_json(mask_dir / "detections.json")
    masks = _read_masks(mask_dir, frames, records)
    tracks, failed, voxel_size = scoring.associate(masks, geometry, config)
    nodes, clouds = [], {}
    for number, track in enumerate(tracks):
        node, cloud = _assemble_node(
            number, track, frames, records, voxel_size
        )
        nodes.append(node)
        clouds[f"track_{number}"] = cloud

    np.savez_compressed(directory / "clouds.npz", **clouds)
    write_json(directory / "nodes.json", dict(
        nodes=nodes, order=list(range(len(frames))), voxel_size=voxel_size,
        coordinates="shared DA3 world; voxel centers; arbitrary units",
        failed=[
            dict(
                view=view, index=index, frame=frames[view]["key"],
                reason="no_valid_depth",
            )
            for view, index in failed
        ],
    ))
    return dict(
        views=len(frames), masks=sum(len(view) for view in masks),
        unliftable=len(failed), tracks=len(nodes),
        multiview_tracks=sum(len(track) > 1 for track in tracks),
        points=sum(node["points"] for node in nodes),
    )


def _validate_config(config: dict, scene_id: str) -> None:
    """Validate the scene identifier, thresholds and prompt vocabulary."""
    if (
        not scene_id or Path(scene_id).name != scene_id
        or scene_id in (".", "..")
    ):
        raise ValueError("scene_id must be a single directory name")
    if (
        not 0 < config["association_overlap"] <= 1
        or not 0 < config["voxel_depth_fraction"]
        or not 0 <= config["depth_conf_percentile"] < 100
        or not 0 < config["sam_score"] <= 1
        or not 0 < config["mask_threshold"] <= 1
        or not 0 < config["mask_nms_iou"] <= 1
        or config["mask_min_pixels"] < 1
        or not models.normalize(config["fixed_tags"])
    ):
        raise ValueError("Invalid perception thresholds or prompt vocabulary")
    if config["resolution"] < 28 or config["resolution"] % 14:
        raise ValueError("resolution must be a multiple of 14 and at least 28")


def _write_manifest(
    directory: Path, config: dict, scene_id: str, provenance: dict,
    frames: list[dict], counts: dict[str, int],
) -> None:
    """Record the inputs, output digests and protocol of a complete scene."""
    from src.taglist import scoring

    paths = _stage_files(directory, frames)
    paths.extend((directory / "nodes.json", directory / "clouds.npz"))
    sources = (__file__, scoring.__file__, scene.__file__, models.__file__)
    replay = config["input_kind"] == "replay"
    write_json(directory / "manifest.json", dict(
        format_version=1, scene_id=scene_id, input_kind=config["input_kind"],
        source=provenance,
        perception="fixed SAM 3 + joint DA3 + A0 voxel association",
        upstream="cached predictions" if replay else "fresh inference",
        protocol={key: config[key] for key in _PROTOCOL_KEYS},
        counts=counts,
        artifact_sha256={
            p.relative_to(directory).as_posix(): file_sha256(p) for p in paths
        },
        code_sha256={Path(p).name: file_sha256(Path(p)) for p in sources},
    ))


def run_scene(config: dict) -> Path:
    """Run perception for one scene and publish its object clouds."""
    config = dict(config)
    if config["input_kind"] not in {"scan", "photos", "replay"}:
        raise ValueError("input_kind must be scan, photos, or replay")
    source = Path(config["input_path"]).expanduser().resolve()
    scene_id = config.get("scene_id") or source.name
    _validate_config(config, scene_id)
    for key in ("da3", "sam", "da3_python", "sam_python"):
        config[key] = str(Path(config[key]).expanduser().absolute())

    output_dir = os.environ.get("MVSG_RUN_DIR") or config["output_dir"]
    base = Path(output_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    output = base / scene_id
    if output.exists():
        raise FileExistsError(
            f"Scene output already exists: {output}. "
            "Select a fresh output directory."
        )
    archive = (
        Path(config["sequence_path"]).resolve() if config.get("sequence_path")
        else None
    )
    with tempfile.TemporaryDirectory(dir=base, prefix=".cv-") as work:
        staging = Path(work) / "scene"
        staging.mkdir()
        if config["input_kind"] == "replay":
            provenance = _replay(config, source, staging)
        else:
            capture, provenance = _run_fresh_inference(config, source, staging)
            archive = capture or archive
        frames, _ = _read_frames(staging)
        counts = _export(config, staging, frames)
        _write_manifest(staging, config, scene_id, provenance, frames, counts)
        staging.rename(output)

    if config.get("render", True):
        from src.perception.visualize import render_scene

        render_scene(
            output, output, output / "visuals",
            scene_id=scene_id, sequence=archive,
        )
    return output


if __name__ == "__main__":
    _run_model_stage(sys.argv[1], json.load(sys.stdin), Path(sys.argv[2]))

"""Frozen RGB perception from a single static scene to per-instance point clouds."""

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
from src.taglist.run import artifact, dump, read, sha

_ROOT = Path(__file__).resolve().parents[2]
_CUTOFFS = ("sam_score", "mask_threshold", "mask_min_pixels", "mask_nms_iou")
_STAGES = ("frames", "geometry", "fixed/masks")


def _checkpoint_files(folder):
    files = sorted(p for p in Path(folder).iterdir()
                   if p.is_file() and p.suffix in {".json", ".txt", ".safetensors"})
    if not any(p.suffix == ".safetensors" for p in files):
        raise FileNotFoundError(f"No safetensors checkpoint in {folder}")
    return {p.name: sha(p) for p in files}


def _worker(stage, cfg, directory):
    frames_dir = directory / "frames"
    frames = read(frames_dir / "frames.json")
    hashes = [sha(frames_dir / frame["image"]) for frame in frames]
    if stage == "geometry":
        settings = dict(rgb_sha=hashes, weights=_checkpoint_files(cfg["da3"]),
                        seed=cfg["seed"], resolution=cfg["resolution"],
                        exclude_padding=True,
                        depth_conf_percentile=cfg["depth_conf_percentile"],
                        source=sha(Path(scene.__file__)))
        with artifact(directory / "geometry", settings) as out:
            if out is not None:
                scene.geometry(cfg, frames, frames_dir, out, exclude_padding=True)
        return
    if stage != "masks":
        raise ValueError(f"Unknown perception stage {stage}")
    tags = models.normalize(cfg["fixed_tags"])
    settings = dict(frames=hashes, sam_files=_checkpoint_files(cfg["sam"]), tags=tags,
                    cutoffs=[cfg[k] for k in _CUTOFFS], seed=cfg["seed"],
                    source=sha(Path(models.__file__)))
    with artifact(directory / "fixed/masks", settings) as out:
        if out is not None:
            prompts = [dict(frame=f["key"], tags=tags) for f in frames]
            models.segment(cfg, frames, frames_dir, prompts, out)
            # Padded photo folders have black margins outside each image's content.
            for view, f in enumerate(frames):
                if "content" in f:
                    path = out / f"{view:03}.npz"
                    with np.load(path, allow_pickle=False) as data:
                        masks = np.unpackbits(data["masks"], axis=-1, count=f["size"][0])
                    x, y, right, bottom = f["content"]
                    masks[:, :y] = masks[:, bottom:] = 0
                    masks[:, :, :x] = masks[:, :, right:] = 0
                    np.savez_compressed(path, masks=np.packbits(masks, axis=-1))


def _prepare(cfg, source, directory):
    """Produce and persist frames, DA3 geometry and one fixed-vocabulary SAM pass."""
    if cfg["input_kind"] == "scan":
        from src.perception.scan_data import acquire_sequence, prepare_frames
        archive, provenance = acquire_sequence(
            source.name, source.parent, allow_download=cfg["download_if_missing"])
        with artifact(directory / "frames", dict(source=provenance, views=cfg["views"],
                                                 resolution=cfg["resolution"])) as out:
            prepare_frames(archive, out, cfg["views"], cfg["resolution"])
    else:
        archive = None
        with artifact(directory / "frames", dict(source=str(source),
                                                 resolution=cfg["resolution"])) as out:
            scene.prepare_photos(source, out, cfg["resolution"])
        photos = read(directory / "frames/frames.json")
        provenance = {"photos": {f["key"]: f["input_sha256"] for f in photos}}
    if len(read(directory / "frames/frames.json")) < 2:
        raise ValueError("Multi-view perception requires at least two RGB views")
    # Isolate checkpoints so CUDA memory is returned before the next model starts.
    for stage, python in [("geometry", cfg["da3_python"]), ("masks", cfg["sam_python"])]:
        print(f"Running {stage} for {source.name}", flush=True)
        subprocess.run(
            [python, "-m", "src.perception.pipeline", stage, str(directory)],
            input=json.dumps(cfg), text=True, cwd=_ROOT, check=True,
        )
    return archive, provenance


def _check_frames(root):
    frames = read(root / "frames/frames.json")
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
        hashes.append(sha(path))
    return frames, hashes


def _stage_files(root, frames):
    paths = [root / stage / "manifest.json" for stage in _STAGES]
    paths.extend([root / "frames/frames.json", root / "geometry/geometry.npz",
                  root / "fixed/masks/detections.json"])
    for view, frame in enumerate(frames):
        paths.extend([root / "frames" / frame["image"],
                      root / "fixed/masks" / f"{view:03}.npz"])
    return paths


def _replay(cfg, source, directory):
    """Require the cached predictions to be bound to the same RGB and protocol."""
    frames, hashes = _check_frames(source)
    geo = read(source / "geometry/manifest.json")["settings"]
    sam = read(source / "fixed/masks/manifest.json")["settings"]
    frame_settings = read(source / "frames/manifest.json")["settings"]
    if frame_settings.get("resolution", cfg["resolution"]) != cfg["resolution"]:
        raise ValueError("Replay resolution differs from cached inference")
    if any(s.get("seed", cfg["seed"]) != cfg["seed"] for s in (geo, sam)):
        raise ValueError("Replay seed differs from cached inference")
    if geo.get("rgb_sha") != hashes or sam.get("frames") != hashes:
        raise ValueError("Stage manifests do not bind both predictions to these RGB files")
    if (sam.get("tags") != models.normalize(cfg["fixed_tags"])
            or sam.get("cutoffs") != [cfg[k] for k in _CUTOFFS]
            or geo.get("depth_conf_percentile") != cfg["depth_conf_percentile"]):
        raise ValueError("Replay protocol differs from cached inference")
    saved = source / "manifest.json"
    baseline = read(saved).get("artifact_sha256", {}) if saved.is_file() else {}
    for path in _stage_files(source, frames):
        dest = directory / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        key = path.relative_to(source).as_posix()
        if key in baseline and sha(dest) != baseline[key]:
            raise ValueError(f"Artifact digest mismatch for {key}")
    return dict(cached_root=str(source), stage_frame_hashes_verified=True,
                cached_geometry_excludes_padding=geo.get("exclude_padding", False))


def _geometry(root, frames):
    """Validate jointly estimated camera-Z depth [V,H,W] and DA3 camera matrices."""
    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as f:
        geo = {key: f[key] for key in ("depth", "valid", "K", "T_world_from_camera")}
    d, valid = geo["depth"], geo["valid"]
    k, t = geo["K"], geo["T_world_from_camera"]
    v = len(frames)
    if (d.ndim != 3 or d.shape[0] != v or valid.shape != d.shape
            or valid.dtype != np.bool_ or any(f["size"] != [d.shape[2], d.shape[1]] for f in frames)):
        raise ValueError("Depth and validity must match the [views,height,width] RGB grid")
    if (not valid.reshape(v, -1).any(axis=1).all()
            or not np.isfinite(d[valid]).all() or np.any(d[valid] <= 0)):
        raise ValueError("Invalid or empty camera-Z depth in an input view")
    if (k.shape != (v, 3, 3) or not np.isfinite(k).all()
            or np.any(k[:, (0, 1), (0, 1)] <= 0)
            or not np.allclose(k[:, 2, :], [0, 0, 1])
            or np.any(np.abs(np.linalg.det(k)) < 1e-10)):
        raise ValueError("Invalid pixel intrinsics")
    if (t.shape != (v, 4, 4) or not np.isfinite(t).all()
            or not np.allclose(t[:, 3, :], [0, 0, 0, 1])):
        raise ValueError("Invalid T_world_from_camera")
    rotations = t[:, :3, :3]
    if (not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-3)):
        raise ValueError("DA3 rotations are not proper rigid transforms")
    return geo


def _export(cfg, directory, frames):
    from src.taglist import scoring
    geo = _geometry(directory, frames)
    records = read(directory / "fixed/masks/detections.json")
    masks = []
    for v, (frame, record) in enumerate(zip(frames, records, strict=True)):
        width, height = frame["size"]
        if frame["key"] != record["frame"]:
            raise ValueError(f"RGB and mask frame mismatch in view {v}")
        with np.load(directory / "fixed/masks" / f"{v:03}.npz", allow_pickle=False) as f:
            packed = f["masks"]
        if (packed.dtype != np.uint8
                or packed.shape != (len(record["detections"]), height, (width + 7) // 8)):
            raise ValueError(f"Packed mask count or grid differs in view {v}")
        masks.append(np.unpackbits(packed, axis=-1, count=width).astype(bool))
    tracks, failed, voxel = scoring.associate(masks, geo, cfg)
    nodes, clouds = [], {}
    for number, track in enumerate(tracks):
        cells = np.unique(np.concatenate([o["cells"] for o in track]), axis=0)
        cloud = ((cells + .5) * voxel).astype(np.float32)
        observations = []
        for o in track:
            v, j = o["view"], o["index"]
            observations.append(dict(frame=frames[v]["key"], view=v, index=j,
                                     **records[v]["detections"][j]))
        nodes.append(dict(track=number, observations=observations, points=len(cloud)))
        clouds[f"track_{number}"] = cloud
    np.savez_compressed(directory / "clouds.npz", **clouds)
    dump(directory / "nodes.json", dict(
        nodes=nodes, order=list(range(len(frames))), voxel_size=voxel,
        coordinates="shared DA3 world; voxel centers; arbitrary units",
        failed=[dict(view=v, index=j, frame=frames[v]["key"], reason="no_valid_depth")
                for v, j in failed],
    ))
    return dict(views=len(frames), masks=sum(len(m) for m in masks),
                unliftable=len(failed), tracks=len(nodes),
                multiview_tracks=sum(len(t) > 1 for t in tracks),
                points=sum(n["points"] for n in nodes))


def run_scene(config: dict) -> Path:
    """Run perception for one scene and publish complete artifacts atomically."""
    cfg = dict(config)
    kind = cfg["input_kind"]
    if kind not in {"scan", "photos", "replay"}:
        raise ValueError("input_kind must be scan, photos, or replay")
    source = Path(cfg["input_path"]).expanduser().resolve()
    ident = cfg.get("scene_id") or source.name
    if not ident or Path(ident).name != ident or ident in (".", ".."):
        raise ValueError("scene_id must be a single directory name")
    if (not 0 < cfg["association_overlap"] <= 1 or not 0 < cfg["voxel_depth_fraction"]
            or not 0 <= cfg["depth_conf_percentile"] < 100
            or not 0 < cfg["sam_score"] <= 1 or not 0 < cfg["mask_threshold"] <= 1
            or not 0 < cfg["mask_nms_iou"] <= 1 or cfg["mask_min_pixels"] < 1
            or not models.normalize(cfg["fixed_tags"])):
        raise ValueError("Invalid perception thresholds or prompt vocabulary")
    if cfg["resolution"] < 28 or cfg["resolution"] % 14:
        raise ValueError("resolution must be a multiple of 14 and at least 28")
    for key in ("da3", "sam", "da3_python", "sam_python"):
        cfg[key] = str(Path(cfg[key]).expanduser().absolute())
    base = Path(os.environ.get("MVSG_RUN_DIR") or cfg["output_dir"]).resolve()
    output = base / ident
    base.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Scene output already exists: {output}. Select a fresh output directory.")
    archive = Path(cfg["sequence_path"]).resolve() if cfg.get("sequence_path") else None
    with tempfile.TemporaryDirectory(dir=base, prefix=".cv-") as work:
        staging = Path(work) / "scene"
        staging.mkdir()
        if kind == "replay":
            provenance = _replay(cfg, source, staging)
        else:
            capture, provenance = _prepare(cfg, source, staging)
            archive = capture or archive
        frames, _ = _check_frames(staging)
        counts = _export(cfg, staging, frames)
        paths = _stage_files(staging, frames) + [staging / "nodes.json", staging / "clouds.npz"]
        artifacts = {p.relative_to(staging).as_posix(): sha(p) for p in paths}
        protocol = {k: cfg[k] for k in (
            "resolution", "seed", "depth_conf_percentile", "fixed_tags",
            *_CUTOFFS, "voxel_depth_fraction", "association_overlap")}
        from src.taglist import scoring
        dump(staging / "manifest.json", dict(
            format_version=1, scene_id=ident, input_kind=kind, source=provenance,
            perception="fixed SAM 3 + joint DA3 + A0 voxel association",
            upstream="cached predictions" if kind == "replay" else "fresh inference",
            protocol=protocol, counts=counts, artifact_sha256=artifacts,
            code_sha256={p.name: sha(p) for p in
                         (Path(__file__), Path(scoring.__file__), Path(scene.__file__),
                          Path(models.__file__))},
        ))
        staging.rename(output)
    if cfg.get("render", True):
        from src.perception.visualize import render_scene
        render_scene(output, output, output / "visuals", scene_id=ident, sequence=archive)
    return output


if __name__ == "__main__":
    _worker(sys.argv[1], json.load(sys.stdin), Path(sys.argv[2]))

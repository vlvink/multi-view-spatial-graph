"""Convert verified photo observations to aligned RSN features."""

import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageOps

from src.graph import alignment, scene
from src.perception import pipeline, verify
from src.artifacts import file_sha256, read_json


def settings_digest(config: dict) -> str:
    """Identify the frozen perception settings for the released model."""
    cv = config["cv"]
    settings = dict(
        cv={k: cv[k] for k in pipeline._PROTOCOL_KEYS},
        metric=config["metric"],
    )
    return scene.fingerprint(settings)


def check_models(dest: Path, scan: str, config: dict) -> None:
    """Verify the exact CV checkpoints and processors consumed by workers."""
    root = dest / "cv" / scan
    geometry = read_json(root / "geometry/manifest.json")["settings"]
    masks = read_json(root / "fixed/masks/manifest.json")["settings"]
    metric_hash = file_sha256(
        Path(config["metric"]["directory"]) / "config.json"
    )
    if (dest / "metric.json").is_file():
        metric = read_json(dest / "metric.json")
        if (
            metric["config_sha256"] != metric_hash
            or metric["sha256"] != config["metric"]["sha256"]
            or metric["model"] != config["metric"]["revision"]
        ):
            raise ValueError("Unexpected DA3Metric model")
    if (
        scene.fingerprint(
            [geometry["weights"], masks["sam_files"], metric_hash]
        )
        != config["rgb"]["models_sha256"]
    ):
        raise ValueError("CV checkpoint or processor differs from the release")


def originals(source: Path, frames: list[dict]) -> dict:
    """Load unresized, EXIF-corrected RGB indexed in reconstruction order."""
    rgb = {}
    for view, frame in enumerate(frames):
        path = source / frame["key"]
        if path.parent != source or file_sha256(path) != frame["input_sha256"]:
            raise ValueError(f"Changed photo: {path}")
        with Image.open(path) as raw:
            rgb[view] = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
    return rgb


def restore_mask(mask: np.ndarray, frame: dict) -> np.ndarray:
    """Undo letterboxing on the working grid before resizing to upright RGB."""
    image = Image.fromarray(mask).crop(tuple(frame["content"]))
    image = image.resize(tuple(frame["raw_size"]), Image.Resampling.NEAREST)
    return np.asarray(image, dtype=bool)


def working_masks(root, frames):
    folder = root / "fixed/masks"
    detections = read_json(folder / "detections.json")
    return pipeline._read_masks(folder, frames, detections), detections


def align(root: Path, out: Path, config: dict) -> alignment.Alignment | None:
    verify.verify_scene(root)
    if not read_json(root / "nodes.json")["nodes"]:
        scene.dump(
            out / "alignment.json", {"status": "empty", "geometry": "valid"}
        )
        return None
    frames = read_json(root / "frames/frames.json")
    geometry = pipeline._read_geometry(root, frames)
    masks, detections = working_masks(root, frames)
    cv = config["cv"]
    subprocess.run(
        [cv["da3_python"], "-m", "src.graph.metric_depth", str(root), str(out)],
        input=json.dumps(
            dict(
                metric=config["metric"],
                resolution=cv["resolution"],
                seed=cv["seed"],
                device=cv["device"],
            )
        ),
        text=True,
        check=True,
    )
    with np.load(out / "metric.npz", allow_pickle=False) as data:
        transform = alignment.estimate(
            geometry,
            data["depth_m"],
            masks,
            detections,
            config["metric"],
            cv["seed"],
        )
    scene.dump(
        out / "alignment.json",
        transform.record(geometry["T_world_from_camera"]),
    )
    return transform


def read_objects(root, frames, nodes, masks, rgb_by_id, transform):
    """Restore the exact observation grids and transform each track once."""
    objects = []
    with np.load(root / "clouds.npz", allow_pickle=False) as clouds:
        for node in nodes["nodes"]:
            if transform is None:
                raise ValueError(
                    "Cannot encode objects without metric alignment"
                )
            track = node["track"]
            xyz = transform.apply(clouds[f"track_{track}"])
            observed = {}
            for obs in node["observations"]:
                view = obs["view"]
                mask = restore_mask(masks[view][obs["index"]], frames[view])
                if mask.shape != rgb_by_id[view].shape[:2] or not mask.any():
                    raise ValueError(
                        f"Invalid restored mask for track {track}, view {view}"
                    )
                observed[view] = mask
            objects.append(dict(id=track, xyz=xyz, masks=observed))
    return objects


def build_rgb_graph(scene_dir, rgb_by_id, alignment, encoder, seed=42):
    """Return graph and matching masks in identical track order, including N=0."""
    root = Path(scene_dir)
    frames = read_json(root / "frames/frames.json")
    keys = list(range(len(frames)))
    if keys != list(rgb_by_id):
        raise ValueError("RGB IDs must match the reconstructed order")
    nodes = read_json(root / "nodes.json")
    masks, detections = working_masks(root, frames)
    verify._observation_owners(nodes, frames, detections)
    objects = read_objects(root, frames, nodes, masks, rgb_by_id, alignment)
    crops, owners = [], []
    for i, obj in enumerate(objects):
        for fid, mask in obj["masks"].items():
            crops.append((rgb_by_id[fid], mask))
            owners.append(i)
    features = encoder(crops)
    visual = [
        features[np.asarray(owners) == i].mean(0) for i in range(len(objects))
    ]
    graph = scene.scene(
        [o["id"] for o in objects],
        [o["xyz"] for o in objects],
        visual,
        keys,
        seed,
    )
    return graph, objects


def reconstruct(config: dict, out: Path, encoder, code: str) -> tuple:
    """Estimate metric geometry from photos and persist the RSN inputs."""
    cv = dict(config["cv"], output_dir=str(out / "cv"), record_memory=True)
    if not cv["input_path"]:
        raise ValueError("Supply cv.input_path for a photo folder")
    root = pipeline.run_scene(cv)
    transform = align(root, out, config)
    frames = read_json(root / "frames/frames.json")
    rgb = originals(Path(cv["input_path"]), frames)
    graph, observations = build_rgb_graph(
        root, rgb, transform, encoder, config["seed"]
    )
    meta = dict(
        scan=root.name,
        frames=list(rgb),
        source="rgb",
        units="m",
        up="+Z",
        images=[scene.hash_rgb(im) for im in rgb.values()],
        dino=encoder.provenance,
        seed=config["seed"],
        code=code,
        protocol=config["protocol"],
        calibration=read_json(out / "alignment.json"),
        metric=config["metric"],
        cv_manifest=file_sha256(root / "manifest.json"),
        cv_settings={k: cv[k] for k in pipeline._PROTOCOL_KEYS},
        rgb_grid=read_json(root / "geometry/manifest.json")["settings"][
            "rgb_sha"
        ],
        observations=[
            [
                {k: obs[k] for k in ("frame", "view", "index")}
                for obs in node["observations"]
            ]
            for node in read_json(root / "nodes.json")["nodes"]
        ],
    )
    scene.save_graph(out / "features.npz", graph, meta)
    np.savez_compressed(
        out / "aligned.npz",
        **{f"track_{o['id']}": o["xyz"] for o in observations},
    )
    return graph, observations, meta

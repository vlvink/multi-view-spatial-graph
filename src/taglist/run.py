"""Run individual pilot stages and publish their cached artifacts."""

from collections.abc import Iterator
from contextlib import contextmanager
import csv
import fcntl
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile

METHODS = ("fixed", "ram", "vlm")
_PACKAGES = (
    "numpy",
    "scipy",
    "torch",
    "torchvision",
    "transformers",
    "depth-anything-3",
    "open3d",
    "plyfile",
    "ram",
    "Pillow",
    "omegaconf",
)


def write_json(path: Path, value: object) -> None:
    """Write an indented UTF-8 JSON artifact with finite numeric values."""
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> dict | list | str | int | float | bool | None:
    """Read a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(4 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


dump = write_json
read = read_json
sha = file_sha256


def _installed_versions() -> dict[str, str]:
    """Collect versions of the optional packages present in this worker."""
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


@contextmanager
def artifact(path: Path, settings: dict) -> Iterator[Path | None]:
    """Yield a staging directory, or None for a compatible completed stage."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path / "manifest.json")["settings"] != settings:
            raise ValueError(
                f"Incompatible artifact {path}. Use a new run_dir."
            )
        print(f"Using {path}", flush=True)
        yield None
        return

    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staging = Path(work) / "new"
        staging.mkdir()
        yield staging
        manifest = {"settings": settings, "versions": _installed_versions()}
        write_json(staging / "manifest.json", manifest)
        staging.rename(path)
    print(f"Wrote {path}", flush=True)


def _validate_config(config: dict) -> None:
    """Check the method, thresholds and geometry settings for a pilot run."""
    if config["method"] not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    probabilities = (
        "sam_score",
        "mask_threshold",
        "mask_nms_iou",
        "association_overlap",
        "match_iou",
    )
    for key in probabilities:
        if not 0 < config[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    positive = (
        "visible_min_pixels",
        "mask_min_pixels",
        "voxel_depth_fraction",
    )
    if min(config[key] for key in positive) <= 0 or not (
        0 <= config["depth_conf_percentile"] < 100
    ):
        raise ValueError("Invalid depth, mask, visibility or voxel settings")


def _record_protocol(config: dict, root: Path, scene_dir: Path) -> None:
    """Save the shared protocol or verify it against a previous pilot stage."""
    per_run = {
        "stage",
        "method",
        "run_dir",
        "vlm_model",
        "router_endpoint",
        "ram",
        "sam",
        "da3",
    }
    protocol = {k: v for k, v in config.items() if k not in per_run}
    protocol["data_manifest_sha256"] = file_sha256(scene_dir / "download.json")
    path = root / "protocol.json"
    if path.exists():
        if read_json(path) != protocol:
            raise ValueError(
                "Shared protocol changed. Choose a fresh run_dir."
            )
    else:
        staging = path.with_suffix(".tmp")
        write_json(staging, protocol)
        staging.replace(path)


def execute(c: dict) -> None:
    """Run the configured pilot stage under the shared output lock."""
    _validate_config(c)
    root = Path(c["run_dir"])
    scene_dir = Path(c["data_root"]) / c["scan"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _record_protocol(c, root, scene_dir)
        _run_stage(c, root, scene_dir)


def _generate_tags(
    config: dict,
    branch: Path,
    frames: list[dict],
    folder: Path,
    settings: dict,
) -> None:
    """Generate or reuse per-frame prompts for one experimental arm."""
    from . import models

    method = config["method"]
    settings.update(source=file_sha256(Path(models.__file__)), method=method)
    if method == "ram":
        settings["checkpoint"] = file_sha256(Path(config["ram"]))
    elif method == "vlm":
        settings.update(
            model=config["vlm_model"], endpoint=config["router_endpoint"]
        )
    with artifact(branch / "tags", settings) as out:
        if out is not None:
            models.tags(
                config, frames, folder, out, branch / "responses", settings
            )


def _segment_frames(
    config: dict,
    branch: Path,
    frames: list[dict],
    folder: Path,
    settings: dict,
) -> None:
    """Segment the selected frames with the prompts saved for this arm."""
    from . import models

    checkpoint = Path(config["sam"])
    if not any(checkpoint.glob("*.safetensors")):
        raise FileNotFoundError(f"No SAM 3 safetensors in {checkpoint}")
    prompts = branch / "tags" / "prompts.json"
    settings.update(
        source=file_sha256(Path(models.__file__)),
        tags=file_sha256(prompts),
        sam_files={
            path.name: file_sha256(path)
            for path in sorted(checkpoint.iterdir())
            if path.is_file()
            and path.suffix in (".safetensors", ".json", ".txt")
        },
    )
    with artifact(branch / "masks", settings) as out:
        if out is not None:
            models.segment(config, frames, folder, read_json(prompts), out)


def _score_predictions(
    config: dict, root: Path, scene_dir: Path, settings: dict
) -> None:
    """Score predicted tracks or run the reference-mask association control."""
    from . import scoring

    method = config["method"]
    branch = root / method
    control = config["stage"] == "association_check"
    settings["source"] = file_sha256(Path(scoring.__file__))
    if not control:
        settings["masks"] = file_sha256(branch / "masks" / "manifest.json")
    settings["geometry"] = file_sha256(root / "geometry" / "manifest.json")
    settings["gt"] = file_sha256(root / "gt" / "manifest.json")
    destination = root / "association_check" if control else branch / "score"
    with artifact(destination, settings) as out:
        if out is not None:
            if control:
                scoring.check_association(config, root, scene_dir, out)
            else:
                scoring.score(config, root, scene_dir, method, out)


def _comparison_settings(branch: Path) -> dict:
    """Return the inputs and implementations that must agree across arms."""
    masks = branch / "masks" / "manifest.json"
    segmentation = read_json(masks)
    evaluation = read_json(branch / "score" / "manifest.json")["settings"]
    if evaluation["masks"] != file_sha256(masks):
        raise ValueError(
            f"Scores for {branch.name} do not belong to the saved masks"
        )
    shared = {k: v for k, v in segmentation["settings"].items() if k != "tags"}
    shared["segmentation_versions"] = segmentation["versions"]
    shared["evaluation"] = {
        k: v for k, v in evaluation.items() if k != "masks"
    }
    return shared


def _write_summary(root: Path) -> None:
    """Compare arms that share the same evaluation settings."""
    rows = []
    reference = None
    for method in METHODS:
        branch = root / method
        settings = _comparison_settings(branch)
        if reference is not None and reference != settings:
            raise ValueError(
                "Arms used different segmenters, geometry, GT or scoring code"
            )
        reference = settings
        counts = read_json(branch / "score" / "counts.json")
        rows.append(dict(method=method, **counts))

    destination = root / "comparison.csv"
    staging = root / "comparison.csv.tmp"
    with staging.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(destination)
    print(destination.read_text())


def _run_stage(config: dict, root: Path, scene_dir: Path) -> None:
    """Dispatch a pilot stage with the shared frames and its cache settings."""
    from . import scene

    stage = config["stage"]
    frames_dir = root / "frames"
    if stage == "prepare":
        settings = {"source": file_sha256(Path(scene.__file__))}
        with artifact(frames_dir, settings) as out:
            if out is not None:
                scene.prepare(config, scene_dir, out)
        return

    manifest = frames_dir / "frames.json"
    frames = read_json(manifest)
    settings = {"frames": file_sha256(manifest)}
    branch = root / config["method"]
    if stage == "gt":
        settings["source"] = file_sha256(Path(scene.__file__))
        with artifact(root / "gt", settings) as out:
            if out is not None:
                scene.ground_truth(scene_dir, frames, frames_dir, out)
    elif stage == "geometry":
        checkpoint = Path(config["da3"])
        settings.update(
            source=file_sha256(Path(scene.__file__)),
            checkpoint=file_sha256(checkpoint / "model.safetensors"),
            model_config=file_sha256(checkpoint / "config.json"),
        )
        with artifact(root / "geometry", settings) as out:
            if out is not None:
                scene.geometry(config, frames, frames_dir, out)
    elif stage == "tags":
        _generate_tags(config, branch, frames, frames_dir, settings)
    elif stage == "masks":
        _segment_frames(config, branch, frames, frames_dir, settings)
    elif stage in ("association_check", "score"):
        _score_predictions(config, root, scene_dir, settings)
    elif stage == "summary":
        _write_summary(root)
    else:
        raise ValueError(
            "Use prepare, gt, geometry, association_check, tags, masks, "
            "score or summary"
        )


if __name__ == "__main__":
    execute(json.load(sys.stdin))

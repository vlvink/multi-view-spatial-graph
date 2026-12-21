"""Reconstruct one RGB scene, export a trained graph and record provenance."""

import os
from pathlib import Path
import subprocess
import time

import torch

from src.graph import cv_bridge, predict, scene
from src.graph.features import Dino
from src.models.mvsg import REL
from src.artifacts import file_sha256, read_json

# Digest of the E1 release metadata and the RGB settings in predict.yaml.
# This binds the deployment cutoffs to the checkpoint without the full report.
_RELEASE_SHA256 = "7a14c93270134c3841ea0ed07fef49d48277fc6ac560d2ba3f8d3141a866fcbc"


def _local_path(value: str) -> Path:
    """Keep weights and results inside the project, without symlink traversal."""
    path = Path(value).absolute()
    root = Path.cwd()
    if ".." in path.parts or not path.is_relative_to(root):
        raise ValueError(f"Expected a project-local path: {path}")
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Unexpected symlink: {current}")
    return path


def _check_release(config: dict) -> None:
    model, rgb = config["model"], config["rgb"]
    if (
        config["protocol"] != "defense-v1"
        or config["seed"] != 42
        or list(model["thresholds"]) != list(REL)
        or scene.fingerprint([model, rgb]) != _RELEASE_SHA256
    ):
        raise ValueError("Expected the released E1 model and RGB thresholds")
    if cv_bridge.settings_digest(config) != rgb["settings_sha256"]:
        raise ValueError("Incompatible RGB perception settings")


def _predict(config: dict, out: Path, code: str) -> dict:
    """Run perception and the GNN using only photo observations."""
    if not config["cv"]["input_path"]:
        raise ValueError("Supply cv.input_path for a photo folder")
    source = Path(config["cv"]["input_path"]).expanduser()
    if not source.is_dir():
        raise ValueError(f"Expected a photo directory: {source}")
    config = dict(config, cv=dict(config["cv"], input_path=str(source)))
    _check_release(config)
    model = config["model"]
    net, info = predict.restore_locked(
        config, model, _local_path(config["checkpoint"])
    )
    encoder = Dino(config["dino"], config["device"])
    graph, _, meta = cv_bridge.reconstruct(config, out, encoder, code)
    cv_bridge.check_models(out, meta["scan"], config)
    frames = read_json(out / "cv" / meta["scan"] / "frames/frames.json")
    result = predict.export_graph(
        net, info, graph, config["device"], meta["observations"]
    )
    result.update(
        scene=meta["scan"],
        feature_key=scene.fingerprint(meta),
        checkpoint_sha256=model["checkpoint_sha256"],
        run=model["run"],
        calibration="deployment",
        photos={f["key"]: f["input_sha256"] for f in frames},
        lock_sha256=model["lock_sha256"],
    )
    return result


def _manifest(config: dict) -> dict:
    """Record the exact inputs to inference even outside a Git checkout."""
    files = [Path("scripts/gnn.py"), *sorted(Path("src").glob("*.py"))]
    for package in ("graph", "models", "perception"):
        files.extend(sorted(Path("src", package).glob("*.py")))
    hashes = {str(p): file_sha256(p) for p in files}
    revision = None
    if Path(".git").exists():
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    return dict(
        config=config,
        code=scene.fingerprint(hashes),
        files=hashes,
        git=revision,
        torch=str(torch.__version__),
    )


def run(config: dict) -> Path:
    """Write a new run directory. Preserve partial outputs on failure."""
    out = _local_path(os.environ.get("MVSG_RUN_DIR") or config["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    record = _manifest(config)
    scene.dump(out / "manifest.json", record)
    try:
        graph = _predict(config, out, record["code"])
        scene.dump(out / "graph.json", graph)
        record.update(
            status="complete",
            input_views=len(graph["frames"]),
            checkpoint_sha256=graph["checkpoint_sha256"],
        )
    except Exception as error:
        record.update(
            status="failed", failure=type(error).__name__, detail=str(error)
        )
        raise
    finally:
        record["seconds"] = time.monotonic() - start
        scene.dump(out / "manifest.json", record)
    return out

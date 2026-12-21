"""Feature arrays and provenance for reconstructed RGB object tracks."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from src.artifacts import file_sha256, fingerprint, receipt
from src.graph.features import box_and_sample
from src.models.mvsg import REL

VERSION = 2


@contextmanager
def atomic(path: Path):
    """Publish only complete writes, retaining failed attempts for inspection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid4().hex}")
    yield temp
    temp.replace(path)


def dump(path: Path, value) -> None:
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def vocabulary(names: list) -> list:
    if (
        not isinstance(names, list)
        or len(names) != 160
        or not all(isinstance(s, str) and s.strip() for s in names)
        or len(set(names)) != 160
    ):
        raise ValueError("Expected 160 unique non-empty class names")
    return names


def scene(ids, clouds, visual, frames, seed=42) -> dict:
    """Pack aligned metric XYZ per track. Only the sampled shape is normalized."""
    for values in (ids, frames):
        if len(values) and np.asarray(values).dtype.kind not in "iu":
            raise ValueError("Expected integer track and frame IDs")
    n = len(ids)
    if len(clouds) != n or len(visual) != n:
        raise ValueError("Expected one cloud and embedding per instance")
    rng = np.random.default_rng(seed)
    packed = [box_and_sample(p, rng) for p in clouds]
    graph = dict(
        ids=np.asarray(ids, np.int64),
        frames=np.asarray(frames, np.int64),
        points=np.asarray([p for p, _ in packed], np.float32).reshape(
            n, 3, 512
        ),
        boxes=np.asarray([b for _, b in packed], np.float32).reshape(n, 7),
        visual=np.asarray(visual, np.float32)
        if n
        else np.empty((0, 1024), np.float32),
        version=np.array(VERSION),
        rel=np.array(REL),
    )
    validate(graph)
    return graph


def validate(g: dict) -> None:
    """Reject ambiguous IDs, malformed arrays and incompatible label order."""
    if (
        g["version"].shape != ()
        or g["version"].item() != VERSION
        or g["rel"].tolist() != list(REL)
    ):
        raise ValueError("Unsupported graph format or relation vocabulary")
    n, v = len(g["ids"]), len(g["frames"])
    if not v:
        raise ValueError("No views")

    def check(key, shape, dtype):
        a = g[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key}. Expected finite {dtype} {shape}")

    for key in ("ids", "frames"):
        a = g[key]
        check(key, (len(a),), np.int64)
        if np.any(a < 0) or len(np.unique(a)) != len(a):
            raise ValueError(f"Invalid or duplicate {key}")
    check("points", (n, 3, 512), np.float32)
    check("boxes", (n, 7), np.float32)
    check("visual", (n, 1024), np.float32)
    if (g["boxes"][:, 3:6] < 0).any():
        raise ValueError("Negative box side")


def save_graph(path: Path, g: dict, meta: dict) -> None:
    validate(g)
    with atomic(path) as temp, temp.open("wb") as stream:
        np.savez_compressed(stream, **g)
    dump(
        path.with_suffix(".json"),
        dict(metadata=meta, key=fingerprint(meta), sha256=file_sha256(path)),
    )


def load_graph(path: Path) -> dict:
    """Read an exported feature graph after verifying its receipt."""
    meta = receipt(path)
    with np.load(path, allow_pickle=False) as data:
        g = dict(data)
    validate(g)
    if meta["frames"] != g["frames"].tolist():
        raise ValueError(f"Frame mismatch at {path}")
    return g


def inputs(g: dict, device: str) -> tuple:
    """Return points, appearance and metric boxes in RSN forward order."""
    return tuple(
        torch.from_numpy(g[k]).to(device) for k in ("points", "visual", "boxes")
    )


def pair_indices(n: int) -> tuple:
    """Index all directed, non-self pairs in row-major order."""
    return np.where(~np.eye(n, dtype=bool))


def hash_rgb(image: np.ndarray) -> str:
    """Identify the exact decoded pixels and their orientation."""
    return hashlib.sha256(
        str(image.shape).encode() + image.tobytes()
    ).hexdigest()

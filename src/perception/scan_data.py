"""Verified RGB capture sequences from the project's pinned 3RScan mirror."""

from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib import request
from uuid import UUID
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.fetch_taglist_scene import PILOT_REVISION, REPO
from src.taglist import scene
from src.taglist.run import file_sha256, read_json, write_json


def _mirror_entry(scan: str) -> dict:
    """Return the pinned file record for a scan's capture sequence."""
    api = f"https://huggingface.co/api/datasets/{REPO}"
    url = f"{api}/tree/{PILOT_REVISION}/{scan}"
    with request.urlopen(url, timeout=60) as response:
        entries = json.load(response)
    matches = [
        entry for entry in entries
        if entry["path"] == f"{scan}/sequence.zip" and entry["type"] == "file"
    ]
    if len(matches) != 1 or matches[0]["size"] <= 0:
        raise ValueError(
            f"No unique sequence.zip entry for {scan} at {PILOT_REVISION}"
        )
    return matches[0]


def _verify_mirror(path: Path, entry: dict) -> str:
    """Check a Git or LFS object against the mirror and return its SHA-256."""
    size = path.stat().st_size
    if size != entry["size"]:
        raise ValueError(
            f"3RScan archive length differs from the mirror for {path}"
        )
    digest = file_sha256(path)
    if "lfs" in entry:
        expected = entry["lfs"]["oid"]
        actual = digest
    else:
        expected = entry["oid"]
        git_hash = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as source:
            while chunk := source.read(4 * 1024**2):
                git_hash.update(chunk)
        actual = git_hash.hexdigest()
    if actual != expected:
        raise ValueError(
            f"3RScan archive hash differs from the pinned mirror for {path}"
        )
    return digest


def _receipt(scan: str, digest: str) -> dict:
    """Describe the pinned source and SHA-256 of a local archive."""
    return {
        "scan": scan, "repo": REPO, "revision": PILOT_REVISION,
        "sha256": {"sequence.zip": digest},
    }


def _verify_cached(scan: str, archive: Path, manifest: Path) -> dict:
    """Validate a cached archive against its original download receipt."""
    stored = read_json(manifest)
    actual = _receipt(scan, file_sha256(archive))
    identity_matches = all(
        actual[key] == stored.get(key) for key in ("scan", "repo", "revision")
    )
    if (
        not identity_matches
        or actual["sha256"]["sequence.zip"] != stored["sha256"]["sequence.zip"]
    ):
        raise ValueError(
            f"Scan identity, revision or sequence hash mismatch: {manifest}"
        )
    return actual


def _download_sequence(
    scan: str, archive: Path, staging: Path, entry: dict,
) -> str:
    """Publish a verified archive and accept a concurrent verified download."""
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{PILOT_REVISION}"
    temp_archive = staging / archive.name
    with (
        request.urlopen(f"{base}/{scan}/sequence.zip", timeout=120) as source,
        temp_archive.open("wb") as target,
    ):
        shutil.copyfileobj(source, target, length=4 * 1024**2)
    digest = _verify_mirror(temp_archive, entry)
    try:
        os.link(temp_archive, archive)
    except FileExistsError:
        _verify_mirror(archive, entry)
    return digest


def acquire_sequence(
    scan: str, data_root: Path, *, allow_download: bool = True,
) -> tuple[Path, dict]:
    """Get a verified sequence.zip, accepting existing receipts offline."""
    if str(UUID(scan)) != scan:
        raise ValueError("Expected a canonical 3RScan UUID")
    directory = Path(data_root) / scan
    archive = directory / "sequence.zip"
    receipt = directory / "rgb-source.json"
    if archive.is_file():
        for manifest in (directory / "download.json", receipt):
            if manifest.is_file():
                return archive, _verify_cached(scan, archive, manifest)
    if not allow_download:
        raise FileNotFoundError(
            f"Missing verified sequence or source manifest in {directory}"
        )

    entry = _mirror_entry(scan)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=directory, prefix=".acquire-"
    ) as work:
        staging = Path(work)
        if archive.is_file():
            digest = _verify_mirror(archive, entry)
        else:
            digest = _download_sequence(scan, archive, staging, entry)
        record = _receipt(scan, digest)
        temp_receipt = staging / receipt.name
        write_json(temp_receipt, record)
        try:
            os.link(temp_receipt, receipt)
        except FileExistsError:
            _verify_cached(scan, archive, receipt)
    return archive, record


def prepare_frames(
    sequence: Path, out: Path, views: int, resolution: int,
) -> list[dict]:
    """Save sparse upright frames on the DA3 grid and return their index."""
    sequence = Path(sequence)
    if sequence.name != "sequence.zip":
        raise ValueError(
            "Expected the original 3RScan file named sequence.zip"
        )
    out.mkdir(parents=True, exist_ok=True)
    scene.prepare(
        {"views": views, "resolution": resolution}, sequence.parent, out
    )
    return read_json(out / "frames.json")


def read_trajectory(
    sequence: Path, keys: list[str], count: int,
) -> Iterator[tuple[str, Image.Image]]:
    """Yield up to count upright frames spanning all required keys."""
    if not keys or len(keys) != len(set(keys)) or count < len(keys):
        raise ValueError(
            "Provide unique input frame keys and count >= len(keys)"
        )
    with ZipFile(sequence) as archive:
        frames = scene.list_rgb_frame_keys(archive)
        positions = {key: index for index, key in enumerate(frames)}
        if len(positions) != len(frames) or not set(keys).issubset(positions):
            raise ValueError(
                f"Missing or duplicate RGB capture members in {sequence}"
            )
        indices = sorted(positions[key] for key in keys)
        target = min(count, indices[-1] - indices[0] + 1)
        while len(indices) < target:
            gap = int(np.argmax(np.diff(indices)))
            midpoint = (indices[gap] + indices[gap + 1]) // 2
            indices.insert(gap + 1, midpoint)
        for index in indices:
            key = frames[index]
            yield key, scene.read_upright_rgb(archive, key)

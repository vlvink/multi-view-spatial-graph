"""Verified RGB capture sequences from the project's pinned 3RScan mirror."""

from collections.abc import Iterator
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib import request
from uuid import UUID
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.fetch_taglist_scene import PILOT_REVISION, REPO
from src.taglist import scene
from src.taglist.run import sha


def _mirror_entry(scan: str) -> dict:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{PILOT_REVISION}/{scan}"
    with request.urlopen(url, timeout=60) as response:
        entries = json.load(response)
    matches = [
        entry for entry in entries
        if entry["path"] == f"{scan}/sequence.zip" and entry["type"] == "file"
    ]
    if len(matches) != 1 or matches[0]["size"] <= 0:
        raise ValueError(f"No unique sequence.zip entry for {scan} at {PILOT_REVISION}")
    return matches[0]


def _verify_mirror(path: Path, entry: dict) -> str:
    """Check the pinned Git object ID or LFS SHA-256 and return the file SHA-256."""
    size = path.stat().st_size
    if size != entry["size"]:
        raise ValueError(f"3RScan archive length differs from the mirror for {path}")
    digest = sha(path)
    if "lfs" in entry:
        expected = entry["lfs"]["oid"]
        actual = digest
    else:
        expected = entry["oid"]
        git = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(4 * 1024**2), b""):
                git.update(chunk)
        actual = git.hexdigest()
    if actual != expected:
        raise ValueError(f"3RScan archive hash differs from the pinned mirror for {path}")
    return digest


def _receipt(scan: str, digest: str) -> dict:
    return {"scan": scan, "repo": REPO, "revision": PILOT_REVISION,
            "sha256": {"sequence.zip": digest}}


def _verify_cached(scan: str, archive: Path, manifest: Path) -> dict:
    stored = json.loads(manifest.read_text())
    actual = _receipt(scan, sha(archive))
    names = ("scan", "repo", "revision")
    if (any(actual[k] != stored.get(k) for k in names)
            or actual["sha256"]["sequence.zip"] != stored["sha256"]["sequence.zip"]):
        raise ValueError(f"Scan identity, revision or sequence hash mismatch: {manifest}")
    return actual


def acquire_sequence(scan: str, data_root: Path, *, allow_download: bool = True
                     ) -> tuple[Path, dict]:
    """Get one verified sequence.zip. Reads old benchmark receipts offline.

    The cache is data_root/scan. Only the RGB members of sequence.zip are read
    for inference and for visualization. A download fetches the complete
    original ZIP (which also contains Tango sensor metadata and depth).
    """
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
        raise FileNotFoundError(f"Missing verified sequence or source manifest in {directory}")

    entry = _mirror_entry(scan)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".acquire-") as work:
        staging = Path(work)
        if archive.is_file():
            digest = _verify_mirror(archive, entry)
        else:
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{PILOT_REVISION}/{scan}/sequence.zip"
            temp_archive = staging / "sequence.zip"
            with request.urlopen(url, timeout=120) as source, temp_archive.open("wb") as target:
                for chunk in iter(lambda: source.read(4 * 1024**2), b""):
                    target.write(chunk)
            digest = _verify_mirror(temp_archive, entry)
            try:
                # A concurrent downloader may publish the same verified file first.
                os.link(temp_archive, archive)
            except FileExistsError:
                _verify_mirror(archive, entry)

        record = _receipt(scan, digest)
        temp_receipt = staging / receipt.name
        temp_receipt.write_text(json.dumps(record, indent=2))
        try:
            os.link(temp_receipt, receipt)
        except FileExistsError:
            _verify_cached(scan, archive, receipt)
    return archive, record


def prepare_frames(sequence: Path, out: Path, views: int, resolution: int) -> list[dict]:
    """Write upright sparse PNGs and frames.json on the published DA3 pixel grid."""
    sequence = Path(sequence)
    if sequence.name != "sequence.zip":
        raise ValueError("Expected the original 3RScan file named sequence.zip")
    out.mkdir(parents=True, exist_ok=True)
    scene.prepare({"views": views, "resolution": resolution}, sequence.parent, out)
    return json.loads((out / "frames.json").read_text())


def read_trajectory(sequence: Path, keys: list[str], count: int
                    ) -> Iterator[tuple[str, Image.Image]]:
    """Yield real upright RGB photographs, including each mandatory input frame.

    Uses at most count photographs over the capture interval spanned by keys.
    Subdivides the largest stride until the requested number of frames is
    reached. The keys are ordered as in the actual capture, including gaps
    in the original sequence numbering.
    """
    if not keys or len(keys) != len(set(keys)) or count < len(keys):
        raise ValueError("Provide unique input frame keys and count >= len(keys)")
    suffix = ".color.jpg"
    with ZipFile(sequence) as archive:
        frames = sorted(
            name[:-len(suffix)] for name in archive.namelist()
            if re.fullmatch(r"frame-\d+\.color\.jpg", name)
        )
        positions = {key: i for i, key in enumerate(frames)}
        if len(positions) != len(frames) or not set(keys).issubset(positions):
            raise ValueError(f"Missing or duplicate RGB capture members in {sequence}")
        indices = sorted(positions[key] for key in keys)
        target = min(count, indices[-1] - indices[0] + 1)
        while len(indices) < target:
            # Evenly fill each sparse interval without dropping its endpoints.
            gap = int(np.argmax(np.diff(indices)))
            indices.insert(gap + 1, (indices[gap] + indices[gap + 1]) // 2)
        for index in indices:
            key = frames[index]
            with Image.open(BytesIO(archive.read(key + suffix))) as raw:
                rgb = raw.convert("RGB").transpose(Image.Transpose.ROTATE_270)
            yield key, rgb

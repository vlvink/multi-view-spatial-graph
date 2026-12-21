"""File digests and stage receipts for a fresh RGB reconstruction."""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
from pathlib import Path

_PACKAGES = (
    "numpy",
    "scipy",
    "torch",
    "torchvision",
    "transformers",
    "depth-anything-3",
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
def artifact(path: Path, settings: dict) -> Iterator[Path]:
    """Record a completed worker stage inside the unpublished scene."""
    path.mkdir(parents=True, exist_ok=False)
    yield path
    manifest = {"settings": settings, "versions": _installed_versions()}
    write_json(path / "manifest.json", manifest)


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def receipt(path: Path) -> dict:
    record = read_json(path.with_suffix(".json"))
    if (
        record["key"] != fingerprint(record["metadata"])
        or file_sha256(path) != record["sha256"]
    ):
        raise ValueError(f"Graph integrity failure at {path}")
    return record["metadata"]

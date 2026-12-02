"""Download one 3RScan scan and extract its original 3DSSG records."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
from urllib import request
from uuid import UUID
import zipfile

REPO = "maartenImjalli143/3RScan"
PILOT_REVISION = "f7bc41800229185ee086dab156a79db917ba75d4"
GRAPHS = "https://campar.in.tum.de/public_datasets/3DSSG/3DSSG.zip"


def _verify_download(directory: Path) -> None:
    """Verify all files from an earlier download against their SHA-256 sums."""
    manifest = json.loads((directory / "download.json").read_text())
    for name, expected in manifest["sha256"].items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as source:
            while chunk := source.read(1024**2):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Changed or incomplete download: {name}")


def _download_file(scan: str, directory: Path, entry: dict) -> tuple[str, str]:
    """Download a pinned scan file and verify its Git or LFS object ID."""
    name = Path(entry["path"]).name
    if entry["type"] != "file" or entry["path"] != f"{scan}/{name}":
        raise ValueError(f"Unexpected file entry: {entry['path']}")
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{PILOT_REVISION}"
    path = directory / name
    digest = hashlib.sha256()
    git_hash = hashlib.sha1(f"blob {entry['size']}\0".encode())
    with (
        request.urlopen(f"{base}/{scan}/{name}", timeout=90) as response,
        path.open("wb") as target,
    ):
        while chunk := response.read(1024**2):
            digest.update(chunk)
            git_hash.update(chunk)
            target.write(chunk)
    if "lfs" in entry:
        valid = digest.hexdigest() == entry["lfs"]["oid"]
    else:
        valid = git_hash.hexdigest() == entry["oid"]
    if not valid or path.stat().st_size != entry["size"]:
        raise ValueError(f"Integrity check failed for {name}")
    return name, digest.hexdigest()


def _extract_graph_records(
    scan: str, directory: Path, archive: bytes,
) -> dict[str, str]:
    """Write the scan's two graph records and return their SHA-256 sums."""
    hashes = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as graph:
        for key in ("objects", "relationships"):
            path, = (
                name for name in graph.namelist()
                if Path(name).name == key + ".json"
            )
            scans = json.loads(graph.read(path))["scans"]
            record, = (item for item in scans if item["scan"] == scan)
            data = json.dumps(record, indent=2).encode()
            name = f"3dssg_{key}.json"
            (directory / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def fetch(scan: str, parent: Path) -> Path:
    """Publish a verified scene directory or validate an earlier download."""
    if str(UUID(scan)) != scan:
        raise ValueError("Expected a canonical scan UUID")
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / scan
    if target.exists():
        _verify_download(target)
        return target

    api = f"https://huggingface.co/api/datasets/{REPO}"
    url = f"{api}/tree/{PILOT_REVISION}/{scan}"
    with request.urlopen(url, timeout=60) as response:
        files = json.load(response)
    required = {
        "sequence.zip", "labels.instances.annotated.v2.ply", "semseg.v2.json",
    }
    if not required.issubset({Path(entry["path"]).name for entry in files}):
        raise ValueError(
            "Scan does not have the expected RGB-D and instance annotations"
        )
    with tempfile.TemporaryDirectory(dir=parent) as work:
        staging = Path(work) / scan
        staging.mkdir()
        hashes = dict(_download_file(scan, staging, entry) for entry in files)
        with request.urlopen(GRAPHS, timeout=60) as response:
            archive = response.read()
        hashes.update(_extract_graph_records(scan, staging, archive))
        manifest = {
            "scan": scan, "repo": REPO, "revision": PILOT_REVISION,
            "graph_url": GRAPHS,
            "graph_zip_sha256": hashlib.sha256(archive).hexdigest(),
            "sha256": hashes,
        }
        (staging / "download.json").write_text(json.dumps(manifest, indent=2))
        staging.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scan", default="531cff10-0021-28f6-8f94-80db8fdbbbee"
    )
    parser.add_argument("--root", type=Path, default=Path("data/3rscan"))
    args = parser.parse_args()
    print(fetch(args.scan, args.root))

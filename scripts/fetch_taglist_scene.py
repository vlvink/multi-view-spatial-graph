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


def fetch(scan, parent):
    """Publish the verified directory atomically, or validate an earlier download."""
    if str(UUID(scan)) != scan:
        raise ValueError("Expected a canonical scan UUID")
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / scan
    if target.exists():
        manifest = json.loads((target / "download.json").read_text())
        for name, expected in manifest["sha256"].items():
            if hashlib.sha256((target / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Changed or incomplete download: {name}")
        return target
    api = f"https://huggingface.co/api/datasets/{REPO}"
    revision = PILOT_REVISION
    with request.urlopen(f"{api}/tree/{revision}/{scan}", timeout=60) as res:
        files = json.load(res)
    required = {"sequence.zip", "labels.instances.annotated.v2.ply", "semseg.v2.json"}
    if not required.issubset({Path(f["path"]).name for f in files}):
        raise ValueError("Scan does not have the expected RGB-D and instance annotations")
    with tempfile.TemporaryDirectory(dir=parent) as work:
        tmp = Path(work) / scan
        tmp.mkdir()
        hashes = {}
        for f in files:
            name = Path(f["path"]).name
            if f["type"] != "file" or f["path"] != f"{scan}/{name}":
                raise ValueError(f"Unexpected file entry: {f['path']}")
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{scan}/{name}"
            with request.urlopen(url, timeout=90) as res, (tmp / name).open("wb") as out:
                sha = hashlib.sha256()
                git = hashlib.sha1(f"blob {f['size']}\0".encode())
                while chunk := res.read(1024 * 1024):
                    sha.update(chunk)
                    git.update(chunk)
                    out.write(chunk)
            hashes[name] = sha.hexdigest()
            valid = (hashes[name] == f["lfs"]["oid"] if "lfs" in f else git.hexdigest() == f["oid"])
            if not valid or (tmp / name).stat().st_size != f["size"]:
                raise ValueError(f"Integrity check failed for {name}")
        with request.urlopen(GRAPHS, timeout=60) as res:
            archive = res.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            for key in ("objects", "relationships"):
                path, = [p for p in z.namelist() if Path(p).name == key + ".json"]
                record, = [s for s in json.loads(z.read(path))["scans"] if s["scan"] == scan]
                data = json.dumps(record, indent=2).encode()
                name = f"3dssg_{key}.json"
                (tmp / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
        (tmp / "download.json").write_text(json.dumps(dict(
            scan=scan, repo=REPO, revision=revision, graph_url=GRAPHS,
            graph_zip_sha256=hashlib.sha256(archive).hexdigest(), sha256=hashes), indent=2))
        tmp.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", default="531cff10-0021-28f6-8f94-80db8fdbbbee")
    parser.add_argument("--root", type=Path, default=Path("data/3rscan"))
    args = parser.parse_args()
    print(fetch(args.scan, args.root))

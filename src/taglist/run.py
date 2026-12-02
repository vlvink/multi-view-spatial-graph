"""Coordinate immutable pilot artifacts; CPU, RAM++ and SAM 3 can use separate environments."""
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import metadata
import json
from pathlib import Path
import sys
import tempfile

METHODS = ("fixed", "ram", "vlm")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


@contextmanager
def artifact(path, settings):
    """Publish a stage only after successful completion, and check reuse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path / "manifest.json")["settings"] != settings:
            raise ValueError(f"Incompatible artifact {path}. Use a new run_dir.")
        print(f"Using {path}", flush=True)
        yield None
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / "new"
        tmp.mkdir()
        yield tmp
        versions = {}
        for pkg in ("numpy","scipy","torch","torchvision","transformers","depth-anything-3",
                    "open3d","plyfile","ram","Pillow","omegaconf"):
            try:
                versions[pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                pass
        dump(tmp / "manifest.json", dict(settings=settings, versions=versions))
        tmp.rename(path)
        print(f"Wrote {path}", flush=True)


def execute(c):
    stage, method = c["stage"], c["method"]
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    for key in ("sam_score","mask_threshold","mask_nms_iou","association_overlap","match_iou"):
        if not 0 < c[key] <= 1:
            raise ValueError(f"{key} must be in (0, 1]")
    if (min(c["visible_min_pixels"], c["mask_min_pixels"], c["voxel_depth_fraction"]) <= 0
            or not 0 <= c["depth_conf_percentile"] < 100):
        raise ValueError("Invalid depth, mask, visibility or voxel settings")
    root = Path(c["run_dir"])
    scene = Path(c["data_root"]) / c["scan"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = {k:v for k,v in c.items() if k not in
                  ("stage","method","run_dir","vlm_model","router_endpoint","ram","sam","da3")}
        config["data_manifest_sha256"] = sha(scene / "download.json")
        marker = root / "protocol.json"
        if marker.exists() and read(marker) != config:
            raise ValueError("Shared protocol changed. Choose a fresh run_dir.")
        if not marker.exists():
            tmp = marker.with_suffix(".tmp")
            dump(tmp, config)
            tmp.replace(marker)
        _stage(c, root, scene, stage, method)


def _stage(c, root, scene, stage, method):
    from . import scene as data

    frames_dir = root / "frames"
    branch = root / method
    if stage == "prepare":
        with artifact(frames_dir, {"source": sha(Path(data.__file__))}) as out:
            if out:
                data.prepare(c, scene, out)
        return
    frames = read(frames_dir / "frames.json")
    settings = {"frames": sha(frames_dir / "frames.json")}
    if stage == "gt":
        settings["source"] = sha(Path(data.__file__))
        with artifact(root / "gt", settings) as out:
            if out:
                data.ground_truth(scene, frames, frames_dir, out)
    elif stage == "geometry":
        settings.update(source=sha(Path(data.__file__)), checkpoint=sha(Path(c["da3"])/"model.safetensors"),
                        model_config=sha(Path(c["da3"])/"config.json"))
        with artifact(root / "geometry", settings) as out:
            if out:
                data.geometry(c, frames, frames_dir, out)
    elif stage == "tags":
        from . import models
        settings.update(source=sha(Path(models.__file__)), method=method)
        if method == "ram":
            settings["checkpoint"] = sha(Path(c["ram"]))
        elif method == "vlm":
            settings.update(model=c["vlm_model"], endpoint=c["router_endpoint"])
        with artifact(branch / "tags", settings) as out:
            if out:
                models.tags(c, frames, frames_dir, out, branch / "responses", settings)
    elif stage == "masks":
        from . import models
        weights = sorted(Path(c["sam"]).glob("*.safetensors"))
        if not weights:
            raise FileNotFoundError(f"No SAM 3 safetensors in {c['sam']}")
        settings.update(source=sha(Path(models.__file__)), tags=sha(branch / "tags" / "prompts.json"),
                        sam_files={p.name:sha(p) for p in sorted(Path(c["sam"]).iterdir())
                                   if p.is_file() and p.suffix in (".safetensors",".json",".txt")})
        with artifact(branch / "masks", settings) as out:
            if out:
                models.segment(c, frames, frames_dir, read(branch/"tags"/"prompts.json"), out)
    elif stage == "association_check":
        from . import scoring
        settings.update(source=sha(Path(scoring.__file__)), geometry=sha(root/"geometry"/"manifest.json"),
                        gt=sha(root/"gt"/"manifest.json"))
        with artifact(root / "association_check", settings) as out:
            if out:
                scoring.check_association(c, root, scene, out)
    elif stage == "score":
        from . import scoring
        settings.update(source=sha(Path(scoring.__file__)), masks=sha(branch/"masks"/"manifest.json"),
                        geometry=sha(root/"geometry"/"manifest.json"), gt=sha(root/"gt"/"manifest.json"))
        with artifact(branch / "score", settings) as out:
            if out:
                scoring.score(c, root, scene, method, out)
    elif stage == "summary":
        import csv
        rows = []
        reference = None
        for name in METHODS:
            arm = root / name
            segmentation = read(arm / "masks" / "manifest.json")
            evaluation = read(arm / "score" / "manifest.json")["settings"]
            shared = {k:v for k,v in segmentation["settings"].items() if k != "tags"}
            shared["segmentation_versions"] = segmentation["versions"]
            shared["evaluation"] = {k:v for k,v in evaluation.items() if k != "masks"}
            if evaluation["masks"] != sha(arm / "masks" / "manifest.json"):
                raise ValueError(f"Scores for {name} do not belong to the saved masks")
            if reference is not None and reference != shared:
                raise ValueError("Arms used different segmenters, geometry, GT or scoring code")
            reference = shared
            result = read(root / name / "score" / "counts.json")
            rows.append(dict(method=name, **result))
        with (root/"comparison.csv.tmp").open("w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (root/"comparison.csv.tmp").replace(root/"comparison.csv")
        print((root/"comparison.csv").read_text())
    else:
        raise ValueError("Use prepare, gt, geometry, association_check, tags, masks, score or summary")


if __name__ == "__main__":
    execute(json.load(sys.stdin))

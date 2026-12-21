"""Build a self-contained, offline viewer for one photo prediction."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from src import artifacts
from src.perception import verify
from src.artifacts import file_sha256, read_json


def _frame(root: Path, info: dict, index: int, count: int) -> dict:
    """Map detection indices to bounding boxes on the original working grid."""
    width, height = info["size"]
    masks = verify._read_masks(root, index, count, width, height)
    boxes = []
    for mask in masks:
        y, x = np.where(mask)
        if x.size:
            boxes.append(
                [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
            )
        else:
            boxes.append(None)
    image = (root / "frames" / info["image"]).read_bytes()
    return dict(
        name=info["key"],
        png=base64.b64encode(image).decode("ascii"),
        size=info["size"],
        boxes=boxes,
    )


def render(run: Path, destination: Path) -> None:
    """Embed the verified RGB grids, tracks and positive edges without raw EXIF."""
    graph = read_json(run / "graph.json")
    name = graph["scene"]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid scene identifier")
    root = run / "cv" / name
    verify.verify_scene(root)
    metadata = artifacts.receipt(run / "features.npz")
    if (
        graph["feature_key"] != artifacts.fingerprint(metadata)
        or metadata["cv_manifest"] != file_sha256(root / "manifest.json")
        or graph["frames"] != metadata["frames"]
        or [n["observations"] for n in graph["nodes"]] != metadata["observations"]
    ):
        raise ValueError("Graph and CV artifacts are from different runs")
    records = read_json(root / "frames/frames.json")
    detections = read_json(root / "fixed/masks/detections.json")
    frames = [
        _frame(root, frame, i, len(d["detections"]))
        for i, (frame, d) in enumerate(zip(records, detections, strict=True))
    ]
    edges = [e for e in graph["edges"] if e["relations"]]
    payload = dict(
        scene=name,
        model=graph.get("run") or graph["model"],
        warning=graph.get("warning"),
        frames=frames,
        nodes=graph["nodes"],
        thresholds=graph["thresholds"],
        edges=edges,
    )
    # A filename may contain HTML. Never let it terminate the JSON script.
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("__SCENE_JSON__", data))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.output or args.run / "scene.html"
    render(args.run, path)
    print(path)


if __name__ == "__main__":
    main()

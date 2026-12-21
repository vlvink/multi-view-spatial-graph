"""Frozen standalone DA3Metric worker in the DA3 Python environment."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from src.artifacts import file_sha256, read_json, write_json
from src.perception.depth import _validate_rgb_grid


def estimate(root: Path, out: Path, config: dict) -> None:
    from depth_anything_3.api import DepthAnything3
    import torch

    metric = config["metric"]
    folder = Path(metric["directory"])
    if (
        read_json(folder / "config.json")["model_name"] != "da3metric-large"
        or file_sha256(folder / "model.safetensors") != metric["sha256"]
    ):
        raise ValueError(
            "Expected the pinned standalone DA3Metric-Large weights"
        )
    frames = read_json(root / "frames/frames.json")
    images = []
    for frame in frames:
        with Image.open(root / "frames" / frame["image"]) as image:
            images.append(image.convert("RGB"))
    device = config["device"]
    torch.manual_seed(config["seed"])
    net = DepthAnything3.from_pretrained(str(folder), local_files_only=True)
    net = net.to(device).eval()
    with torch.inference_mode():
        prediction = net.inference(
            image=images,
            process_res=config["resolution"],
            process_res_method="upper_bound_resize",
            infer_gs=False,
        )
    raw = np.asarray(prediction.depth)
    _validate_rgb_grid(images, prediction.processed_images, raw)
    # The standalone network returns canonical-focal depth. Only DA3Nested
    # applies apply_metric_scaling internally in this installation.
    with np.load(root / "geometry/geometry.npz", allow_pickle=False) as data:
        focal = data["K"][:, (0, 1), (0, 1)].mean(axis=1)
    metres = raw * (focal[:, None, None] / 300.0)
    np.savez_compressed(out / "metric.npz", depth_m=metres, focal_px=focal)
    peak = (
        torch.cuda.max_memory_allocated(device)
        if device.startswith("cuda")
        else 0
    )
    write_json(
        out / "metric.json",
        dict(
            focal_px=focal.tolist(),
            model=metric["revision"],
            sha256=metric["sha256"],
            config_sha256=file_sha256(folder / "config.json"),
            peak_allocated_bytes=peak,
            conversion="standalone DA3Metric depth * mean predicted focal px / 300",
        ),
    )


if __name__ == "__main__":
    estimate(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin))

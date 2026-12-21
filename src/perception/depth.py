"""EXIF-aware photo preparation and joint DA3 geometry estimation."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.artifacts import file_sha256, write_json


def _patch_aligned_size(
    size: tuple[int, int], resolution: int
) -> tuple[int, int]:
    """Return image dimensions rounded to the DA3 patch grid."""
    width, height = size
    longest = max(width, height)
    return (
        max(14, round(width * resolution / longest / 14) * 14),
        max(14, round(height * resolution / longest / 14) * 14),
    )


def prepare_photos(folder: Path, out: Path, resolution: int) -> None:
    """Save upright photos on a shared grid with each content rectangle."""
    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    )
    if not paths:
        raise ValueError(f"No supported RGB photos in {folder}")
    frames = []
    for view, path in enumerate(paths):
        with Image.open(path) as raw:
            size = ImageOps.exif_transpose(raw).size
        frames.append({
            "key": path.name,
            "image": f"{view:03}.png",
            "raw_size": size,
            "scaled": _patch_aligned_size(size, resolution),
            "input_sha256": file_sha256(path),
        })

    width = max(frame["scaled"][0] for frame in frames)
    height = max(frame["scaled"][1] for frame in frames)
    for frame, path in zip(frames, paths, strict=True):
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        rgb = rgb.resize(frame["scaled"], Image.Resampling.LANCZOS)
        x = (width - rgb.width) // 2
        y = (height - rgb.height) // 2
        canvas = Image.new("RGB", (width, height))
        canvas.paste(rgb, (x, y))
        canvas.save(out / frame["image"])
        frame["size"] = [width, height]
        frame["content"] = [x, y, x + rgb.width, y + rgb.height]
    write_json(out / "frames.json", frames)


def _validate_rgb_grid(
    images: list[Image.Image], processed: np.ndarray, depth: np.ndarray
) -> None:
    """Check that the prediction and original RGB share the same pixel grid."""
    if depth.shape != (len(images), images[0].height, images[0].width):
        raise ValueError("DA3 returned an unexpected depth grid")
    difference = np.abs(np.asarray(processed, float) - np.stack(images))
    if difference.max() > 2:
        raise ValueError(
            "DA3 modified the input image grid; masks would be misaligned"
        )


def _world_from_cameras(
    intrinsics: np.ndarray, extrinsics: np.ndarray, views: int
) -> np.ndarray:
    """Validate DA3 calibration and return rigid camera-to-world transforms."""
    if intrinsics.shape != (views, 3, 3) or extrinsics.shape not in (
        (views, 3, 4), (views, 4, 4)
    ):
        raise ValueError("Invalid DA3 camera shapes")
    focal_lengths = intrinsics[:, (0, 1), (0, 1)]
    if not np.isfinite(intrinsics).all() or not np.all(focal_lengths > 0):
        raise ValueError("Invalid DA3 intrinsics")
    camera_from_world = np.tile(np.eye(4), (views, 1, 1))
    camera_from_world[:, :extrinsics.shape[1], :] = extrinsics
    rotations = camera_from_world[:, :3, :3]
    if (
        not np.isfinite(camera_from_world).all()
        or not np.allclose(
            rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3
        )
        or not np.allclose(np.linalg.det(rotations), 1, atol=1e-3)
        or not np.allclose(camera_from_world[:, 3, :], [0, 0, 0, 1])
    ):
        raise ValueError("Non-rigid DA3 pose")
    return np.linalg.inv(camera_from_world)


def geometry(
    c: dict, frames: list[dict], folder: Path, out: Path,
) -> None:
    """Save jointly estimated RGB-only DA3 depth and camera geometry."""
    from depth_anything_3.api import DepthAnything3
    import torch

    torch.manual_seed(c["seed"])
    model = DepthAnything3.from_pretrained(c["da3"], local_files_only=True)
    model = model.to(c["device"]).eval()
    images = []
    for frame in frames:
        with Image.open(folder / frame["image"]) as image:
            images.append(image.convert("RGB"))
    with torch.inference_mode():
        prediction = model.inference(
            image=images,
            extrinsics=None,
            intrinsics=None,
            process_res=c["resolution"],
            process_res_method="upper_bound_resize",
            use_ray_pose=False,
            ref_view_strategy="saddle_balanced",
            infer_gs=False,
        )
    depth = np.asarray(prediction.depth)
    intrinsics = np.asarray(prediction.intrinsics)
    _validate_rgb_grid(images, prediction.processed_images, depth)
    world_from_camera = _world_from_cameras(
        intrinsics, np.asarray(prediction.extrinsics), len(frames)
    )
    valid, cutoff = valid_depth_mask(
        depth, np.asarray(prediction.conf), frames,
        c["depth_conf_percentile"],
    )
    np.savez_compressed(
        out / "geometry.npz", depth=depth, valid=valid, K=intrinsics,
        T_world_from_camera=world_from_camera, cutoff=cutoff,
    )


def valid_depth_mask(
    d: np.ndarray, conf: np.ndarray, frames: list[dict], percentile: float,
) -> tuple[np.ndarray, float]:
    """Select positive camera-Z depth above the scene confidence cutoff."""
    if conf.shape != d.shape:
        raise ValueError("DA3 confidence grid missing or inconsistent")
    valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
    for index, frame in enumerate(frames):
        left, top, right, bottom = frame["content"]
        width, height = frame["size"]
        if not (
            0 <= left < right <= width and 0 <= top < bottom <= height
        ):
            raise ValueError(
                f"Invalid image content rectangle in {frame['key']}"
            )
        valid[index, :top] = valid[index, bottom:] = False
        valid[index, :, :left] = valid[index, :, right:] = False
    if not valid.reshape(len(frames), -1).any(axis=1).all():
        raise ValueError("Empty geometry in at least one view")
    cutoff = np.percentile(conf[valid], percentile)
    valid &= conf >= cutoff
    if not valid.reshape(len(frames), -1).any(axis=1).all():
        raise ValueError("Confidence filtering removed an entire view")
    return valid, cutoff

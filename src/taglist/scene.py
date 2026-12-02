"""3RScan RGB preparation, predicted geometry and reference rendering."""

from collections.abc import Callable
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from .run import file_sha256, write_json


def list_rgb_frame_keys(archive: ZipFile) -> list[str]:
    """List RGB frame identifiers in capture order."""
    return sorted(
        name.removesuffix(".color.jpg")
        for name in archive.namelist()
        if re.fullmatch(r"frame-\d+\.color\.jpg", name)
    )


def read_upright_rgb(archive: ZipFile, key: str) -> Image.Image:
    """Read a Tango landscape frame in upright RGB orientation."""
    with Image.open(BytesIO(archive.read(key + ".color.jpg"))) as raw:
        return raw.convert("RGB").transpose(Image.Transpose.ROTATE_270)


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


def prepare(c: dict, scene: Path, out: Path) -> None:
    """Save uniformly sampled upright RGB frames and their grid dimensions."""
    records = []
    with ZipFile(scene / "sequence.zip") as archive:
        keys = list_rgb_frame_keys(archive)
        if not 2 <= c["views"] <= len(keys):
            raise ValueError(f"Expected 2..{len(keys)} unique views")
        indices = np.linspace(0, len(keys) - 1, c["views"]).round().astype(int)
        resolution = c["resolution"]
        if resolution < 28 or resolution % 14:
            raise ValueError(
                "resolution must be a positive DA3 patch multiple >= 28"
            )
        for view, index in enumerate(indices):
            key = keys[index]
            upright = read_upright_rgb(archive, key)
            size = _patch_aligned_size(upright.size, resolution)
            name = f"{view:03}.png"
            upright.resize(size, Image.Resampling.LANCZOS).save(out / name)
            records.append({
                "key": key,
                "image": name,
                "raw_size": (upright.height, upright.width),
                "size": size,
            })
    write_json(out / "frames.json", records)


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
    c: dict, frames: list[dict], folder: Path, out: Path, *,
    exclude_padding: bool = False,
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
        c["depth_conf_percentile"], exclude_padding,
    )
    np.savez_compressed(
        out / "geometry.npz", depth=depth, valid=valid, K=intrinsics,
        T_world_from_camera=world_from_camera, cutoff=cutoff,
    )


def valid_depth_mask(
    d: np.ndarray, conf: np.ndarray, frames: list[dict], percentile: float,
    exclude_padding: bool = False,
) -> tuple[np.ndarray, float]:
    """Select positive camera-Z depth above the scene confidence cutoff."""
    if conf.shape != d.shape:
        raise ValueError("DA3 confidence grid missing or inconsistent")
    valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
    if exclude_padding:
        for index, frame in enumerate(frames):
            if "content" not in frame:
                continue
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


def rays(
    width: int, height: int, K: np.ndarray, T_world_from_camera: np.ndarray
) -> np.ndarray:
    """Return world rays through integer pixel centers with camera-Z depth."""
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    directions = pixels @ np.linalg.inv(K).T @ T_world_from_camera[:3, :3].T
    origins = np.broadcast_to(T_world_from_camera[:3, 3], directions.shape)
    return np.ascontiguousarray(
        np.concatenate((origins, directions), axis=-1), dtype=np.float32
    )


def _read_reference_mesh(
    scene: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read labeled triangles and the three vertex object IDs for each face."""
    from plyfile import PlyData

    mesh = PlyData.read(scene / "labels.instances.annotated.v2.ply")
    vertices = mesh["vertex"]
    points = np.stack([vertices[k] for k in ("x", "y", "z")], axis=1)
    faces = np.stack(mesh["face"]["vertex_indices"]).astype("uint32")
    return points.astype("float32"), faces, vertices["objectId"][faces]


def _read_calibration(
    archive: ZipFile,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Read co-located RGB and depth intrinsics and the sensor depth scale."""
    lines = archive.read("_info.txt").decode().splitlines()
    info = dict(line.split(" = ", 1) for line in lines if " = " in line)
    for sensor in ("Color", "Depth"):
        values = info[f"m_calibration{sensor}Extrinsic"]
        extrinsic = np.fromstring(values, sep=" ").reshape(4, 4)
        if not np.allclose(extrinsic, np.eye(4)):
            raise ValueError(
                "This GT renderer expects co-located Tango optical frames"
            )
    color = np.fromstring(info["m_calibrationColorIntrinsic"], sep=" ")
    depth = np.fromstring(info["m_calibrationDepthIntrinsic"], sep=" ")
    return (
        color.reshape(4, 4)[:3, :3], depth.reshape(4, 4)[:3, :3],
        float(info["m_depthShift"]),
    )


def _render_reference_labels(
    cast_rays: Callable, frame: dict, intrinsics: np.ndarray,
    world_from_camera: np.ndarray, vertex_ids: np.ndarray,
) -> np.ndarray:
    """Return an upright instance map containing faces with a single ID."""
    import open3d as o3d

    height, width = frame["size"]  # Stored RGB is rotated after resizing.
    scale_x = width / frame["raw_size"][0]
    scale_y = height / frame["raw_size"][1]
    resize = np.array([
        [scale_x, 0, (scale_x - 1) / 2],
        [0, scale_y, (scale_y - 1) / 2],
        [0, 0, 1],
    ])
    camera_rays = rays(width, height, resize @ intrinsics, world_from_camera)
    hit = cast_rays(o3d.core.Tensor(camera_rays))["primitive_ids"].numpy()
    covered = hit < len(vertex_ids)
    triangle_ids = vertex_ids[hit[covered]]
    consistent = (triangle_ids == triangle_ids[:, :1]).all(axis=1)
    labels = np.zeros((height, width), dtype=np.int32)
    labels[covered] = np.where(consistent, triangle_ids[:, 0], 0)
    return np.rot90(labels, k=-1).copy()


def _reference_check(
    cast_rays: Callable, archive: ZipFile, key: str, labels: np.ndarray,
    intrinsics: np.ndarray, world_from_camera: np.ndarray, depth_scale: float,
) -> dict:
    """Compare rendered depth with the sensor and report instance coverage."""
    import open3d as o3d

    with Image.open(BytesIO(archive.read(key + ".depth.pgm"))) as image:
        measured = np.asarray(image, dtype=np.float32) / depth_scale
    height, width = measured.shape
    camera_rays = rays(width, height, intrinsics, world_from_camera)
    expected = cast_rays(o3d.core.Tensor(camera_rays))["t_hit"].numpy()
    valid = np.isfinite(expected) & (measured > 0)
    if not valid.any() or not (labels > 0).any():
        raise ValueError(f"No reference depth/instance coverage in {key}")
    error = np.median(np.abs(expected[valid] - measured[valid]))
    return {
        "frame": key,
        "depth_median_absolute_error_m": float(error),
        "depth_pixels": int(valid.sum()),
        "instance_pixel_fraction": float((labels > 0).mean()),
    }


def _save_reference_overlay(
    image: Path, labels: np.ndarray, out: Path,
) -> None:
    """Save RGB blended with the visible instance IDs."""
    with Image.open(image) as source:
        rgb = np.asarray(source, dtype=np.float32)
    colors = (labels[..., None] * np.array([71, 131, 197])) % 255
    overlay = np.where(labels[..., None] > 0, rgb * .55 + colors * .45, rgb)
    Image.fromarray(overlay.astype("uint8")).save(out)


def ground_truth(
    scene: Path, frames: list[dict], folder: Path, out: Path,
) -> None:
    """Render reference instance masks and validate their camera alignment."""
    import open3d as o3d

    points, faces, vertex_ids = _read_reference_mesh(scene)
    tracer = o3d.t.geometry.RaycastingScene()
    tracer.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(faces))
    labels, checks = [], []
    with ZipFile(scene / "sequence.zip") as archive:
        color_k, depth_k, depth_scale = _read_calibration(archive)
        for frame in frames:
            key = frame["key"]
            pose = np.loadtxt(BytesIO(archive.read(key + ".pose.txt")))
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError(f"Invalid dataset camera in {key}")
            label = _render_reference_labels(
                tracer.cast_rays, frame, color_k, pose, vertex_ids
            )
            labels.append(label)
            checks.append(_reference_check(
                tracer.cast_rays, archive, key, label, depth_k, pose,
                depth_scale,
            ))
            _save_reference_overlay(
                folder / frame["image"], label, out / frame["image"]
            )
    np.savez_compressed(out / "labels.npz", labels=labels)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    if np.median([r["depth_median_absolute_error_m"] for r in checks]) > .20:
        raise ValueError(f"GT pose/depth sanity check failed: {checks}")

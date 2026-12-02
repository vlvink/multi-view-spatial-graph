"""3RScan image sampling, RGB-only reconstruction and independent GT rendering."""
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from .run import dump, sha


def prepare(c, scene, out):
    """Select uniformly spaced frames and rotate Tango landscape storage upright."""
    with ZipFile(scene / "sequence.zip") as archive:
        keys = sorted(n[:-10] for n in archive.namelist()
                      if re.fullmatch(r"frame-\d+\.color\.jpg", n))
        if not 2 <= c["views"] <= len(keys):
            raise ValueError(f"Expected 2..{len(keys)} unique views")
        chosen = [keys[i] for i in np.linspace(0, len(keys)-1, c["views"]).round().astype(int)]
        records = []
        for i, key in enumerate(chosen):
            raw = Image.open(BytesIO(archive.read(key + ".color.jpg"))).convert("RGB")
            upright = raw.transpose(Image.Transpose.ROTATE_270)
            res = c["resolution"]
            if res < 28 or res % 14:
                raise ValueError("resolution must be a positive DA3 patch multiple >= 28")
            size = tuple(max(14, round(d * res / max(upright.size) / 14) * 14)
                         for d in upright.size)
            name = f"{i:03}.png"
            upright.resize(size, Image.Resampling.LANCZOS).save(out / name)
            records.append(dict(key=key, image=name, raw_size=raw.size, size=size))
    (out / "frames.json").write_text(json.dumps(records, indent=2))


def prepare_photos(folder: Path, out: Path, resolution: int) -> None:
    """Place upright photos on a shared grid and retain each valid RGB rectangle."""
    suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    if not files:
        raise ValueError(f"No supported RGB photos in {folder}")
    frames = []
    for i, path in enumerate(files):
        with Image.open(path) as raw:
            size = ImageOps.exif_transpose(raw).size
        scaled = tuple(max(14, round(s * resolution / max(size) / 14) * 14) for s in size)
        frames.append(dict(key=path.name, image=f"{i:03}.png", raw_size=size,
                           scaled=scaled, input_sha256=sha(path)))
    width, height = (max(record["scaled"][axis] for record in frames) for axis in (0, 1))
    for frame, path in zip(frames, files, strict=True):
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
        rgb = rgb.resize(frame["scaled"], Image.Resampling.LANCZOS)
        x, y = (width - rgb.width) // 2, (height - rgb.height) // 2
        canvas = Image.new("RGB", (width, height))
        canvas.paste(rgb, (x, y))
        canvas.save(out / frame["image"])
        frame.update(size=[width, height], content=[x, y, x + rgb.width, y + rgb.height])
    dump(out / "frames.json", frames)


def geometry(c, frames, folder, out, *, exclude_padding=False):
    """Joint DA3 prediction; the only input from the scene is RGB."""
    import torch
    from depth_anything_3.api import DepthAnything3

    torch.manual_seed(c["seed"])
    model = DepthAnything3.from_pretrained(c["da3"], local_files_only=True).to(c["device"]).eval()
    images = [Image.open(folder / f["image"]).convert("RGB") for f in frames]
    with torch.inference_mode():
        p = model.inference(image=images, extrinsics=None, intrinsics=None,
                            process_res=c["resolution"], process_res_method="upper_bound_resize",
                            use_ray_pose=False, ref_view_strategy="saddle_balanced", infer_gs=False)
    d = np.asarray(p.depth)
    k = np.asarray(p.intrinsics)
    ext = np.asarray(p.extrinsics)
    n = len(frames)
    if d.shape != (n, images[0].height, images[0].width):
        raise ValueError("DA3 returned an unexpected depth grid")
    if max(np.abs(np.asarray(p.processed_images, float)-np.stack(images)).max(), 0) > 2:
        raise ValueError("DA3 modified the input image grid; masks would be misaligned")
    if k.shape != (n,3,3) or ext.shape not in ((n,3,4),(n,4,4)):
        raise ValueError("Invalid DA3 camera shapes")
    if not np.isfinite(k).all() or not np.all(k[:,(0,1),(0,1)] > 0):
        raise ValueError("Invalid DA3 intrinsics")
    T_camera_from_world = np.tile(np.eye(4), (n,1,1))
    T_camera_from_world[:,:ext.shape[1],:] = ext
    rotations = T_camera_from_world[:,:3,:3]
    if (not np.isfinite(T_camera_from_world).all() or
        not np.allclose(rotations @ rotations.transpose(0,2,1), np.eye(3), atol=1e-3) or
        not np.allclose(np.linalg.det(rotations), 1, atol=1e-3) or
        not np.allclose(T_camera_from_world[:,3,:], [0,0,0,1])):
        raise ValueError("Non-rigid DA3 pose")
    valid, cutoff = valid_depth_mask(
        d, np.asarray(p.conf), frames, c["depth_conf_percentile"], exclude_padding)
    np.savez_compressed(out / "geometry.npz", depth=d, valid=valid, K=k,
                        T_world_from_camera=np.linalg.inv(T_camera_from_world), cutoff=cutoff)


def valid_depth_mask(d, conf, frames, percentile, exclude_padding=False):
    """Filter camera-Z depth on the shared image grid, optionally excluding letterboxing."""
    if conf.shape != d.shape:
        raise ValueError("DA3 confidence grid missing or inconsistent")
    valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
    if exclude_padding:
        for i, frame in enumerate(frames):
            if "content" in frame:
                x, y, right, bottom = frame["content"]
                width, height = frame["size"]
                if not (0 <= x < right <= width and 0 <= y < bottom <= height):
                    raise ValueError(f"Invalid image content rectangle in {frame['key']}")
                valid[i, :y] = valid[i, bottom:] = False
                valid[i, :, :x] = valid[i, :, right:] = False
    if not valid.reshape(len(frames),-1).any(axis=1).all():
        raise ValueError("Empty geometry in at least one view")
    cutoff = np.percentile(conf[valid], percentile)
    valid &= conf >= cutoff
    if not valid.reshape(len(frames),-1).any(axis=1).all():
        raise ValueError("Confidence filtering removed an entire view")
    return valid, cutoff


def rays(width, height, K, T_world_from_camera):
    """Integer pixel centers; unnormalized directions make hit distance camera-Z."""
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    directions = pixels @ np.linalg.inv(K).T @ T_world_from_camera[:3,:3].T
    origins = np.broadcast_to(T_world_from_camera[:3,3], directions.shape)
    return np.ascontiguousarray(np.concatenate((origins, directions), axis=-1), dtype=np.float32)


def ground_truth(scene, frames, folder, out):
    """Raycast the annotated mesh in GT cameras, exclusively for scoring."""
    import open3d as o3d
    from plyfile import PlyData

    ply = PlyData.read(scene / "labels.instances.annotated.v2.ply")
    vertices = ply["vertex"]
    xyz = np.stack([vertices[k] for k in ("x","y","z")], axis=1).astype("float32")
    faces = np.stack(ply["face"]["vertex_indices"]).astype("uint32")
    ids = vertices["objectId"][faces]
    tracer = o3d.t.geometry.RaycastingScene()
    tracer.add_triangles(o3d.core.Tensor(xyz), o3d.core.Tensor(faces))
    labels = []
    checks = []
    with ZipFile(scene / "sequence.zip") as z:
        info = dict(line.split(" = ",1) for line in z.read("_info.txt").decode().splitlines()
                    if " = " in line)
        def calibration(name):
            return np.fromstring(info["m_calibration"+name], sep=" ").reshape(4,4)
        if not all(np.allclose(calibration(k+"Extrinsic"), np.eye(4)) for k in ("Color","Depth")):
            raise ValueError("This GT renderer expects co-located Tango optical frames")
        for f in frames:
            pose = np.loadtxt(BytesIO(z.read(f["key"] + ".pose.txt")))
            if pose.shape != (4,4) or not np.isfinite(pose).all():
                raise ValueError(f"Invalid dataset camera in {f['key']}")
            # Resize before the clockwise rotation; include half-pixel offset of PIL resize.
            h, w = f["size"]
            sx, sy = w / f["raw_size"][0], h / f["raw_size"][1]
            resize = np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]])
            K = resize @ calibration("ColorIntrinsic")[:3,:3]
            hits = tracer.cast_rays(o3d.core.Tensor(rays(w,h,K,pose)))
            hit = hits["primitive_ids"].numpy()
            mask = hit < len(faces)
            label = np.zeros((h,w), dtype=np.int32)
            tri_ids = ids[hit[mask]]
            # Discard triangles crossing annotation boundaries.
            known = (tri_ids == tri_ids[:,:1]).all(axis=1)
            label[mask] = np.where(known, tri_ids[:,0], 0)
            upright = np.rot90(label, k=-1).copy()
            labels.append(upright)
            measured = np.asarray(Image.open(BytesIO(z.read(f["key"]+".depth.pgm"))),
                                  dtype=np.float32) / float(info["m_depthShift"])
            dh,dw = measured.shape
            cast = tracer.cast_rays(o3d.core.Tensor(rays(dw,dh,calibration("DepthIntrinsic")[:3,:3],pose)))
            expected = cast["t_hit"].numpy()
            valid = np.isfinite(expected) & (measured > 0)
            if not valid.any() or not (upright > 0).any():
                raise ValueError(f"No reference depth/instance coverage in {f['key']}")
            error = float(np.median(np.abs(expected[valid]-measured[valid])))
            checks.append(dict(frame=f["key"], depth_median_absolute_error_m=error,
                               depth_pixels=int(valid.sum()), instance_pixel_fraction=float((upright>0).mean())))
            rgb = np.asarray(Image.open(folder / f["image"]), dtype=np.float32)
            color = (upright[...,None]*np.array([71,131,197])) % 255
            overlay = np.where(upright[...,None]>0, rgb*.55+color*.45, rgb)
            Image.fromarray(overlay.astype("uint8")).save(out / f["image"])
    np.savez_compressed(out / "labels.npz", labels=labels)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    if np.median([r["depth_median_absolute_error_m"] for r in checks]) > .20:
        raise ValueError(f"GT pose/depth sanity check failed: {checks}")

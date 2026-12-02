"""Render real RGB captures, per-view mask evidence and verified voxel clouds."""

from __future__ import annotations

import colorsys
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.taglist.run import sha
from src.taglist.scoring import mask_cloud


# The two photographic panes retain their original aspect ratios.
_WIDTH, _HEIGHT = 892, 500
_LEFT = (20, 86, 201, 414)
_MIDDLE = (211, 86, 392, 414)
_RIGHT = (407, 86, 872, 414)
_EYE = (403, 86, 584, 414)
_MAP = (596, 86, 872, 414)
_BG = (21, 26, 34)
_PANEL = (13, 19, 26)
_INK = (237, 241, 238)
_MUTED = (167, 182, 191)
_MINT = (104, 232, 199)
_WARM = (252, 180, 95)


@lru_cache(maxsize=12)
def _font(size: int, bold: bool = False):
    for name in (("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else
                 ("DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _label(draw, xy, text, size=13, fill=_INK, bold=False, anchor="la"):
    draw.text(xy, text, font=_font(size, bold), fill=fill, anchor=anchor)


def _track_color(track):
    hue = (0.418 + track * 0.61803398875) % 1
    return tuple(round(v * 255) for v in colorsys.hls_to_rgb(hue, .65, .73))


@dataclass
class _Capture:
    key: str
    rgb: Image.Image
    overlay: Image.Image
    mask_file: Path


@dataclass
class _Scene:
    captures: list[_Capture]
    nodes: list[dict]
    poses: np.ndarray
    intrinsics: np.ndarray
    points: np.ndarray
    track_ids: np.ndarray
    first_views: np.ndarray
    observation_indices: dict[tuple[int, int], np.ndarray]


def _load(prepared: Path, objects: Path) -> _Scene:
    records = json.loads((prepared / "frames/frames.json").read_text())
    metadata = json.loads((objects / "nodes.json").read_text())
    nodes = metadata["nodes"]
    step = float(metadata["voxel_size"])
    if not records or not np.isfinite(step) or step <= 0:
        raise ValueError("A scene needs RGB frames and a valid voxel size")
    if metadata.get("order", list(range(len(records)))) != list(range(len(records))):
        raise ValueError("Capture animation expects tracks processed in photo order")
    with np.load(prepared / "geometry/geometry.npz", allow_pickle=False) as archive:
        geo = dict(archive)
    with np.load(objects / "clouds.npz", allow_pickle=False) as archive:
        clouds = dict(archive)
    # Regenerate all observation-to-voxel memberships, including repeated cells.
    # Comparing the union against the exported cloud catches stale/mixed artifacts.
    by_view = [[] for _ in records]
    cells_by_track = {n["track"]: [] for n in nodes}
    for node in nodes:
        for obs in node["observations"]:
            by_view[obs["view"]].append((node["track"], obs["index"]))
    captures = []
    for view, record in enumerate(records):
        with Image.open(prepared / "frames" / record["image"]) as image:
            rgb = image.convert("RGB")
        path = prepared / "fixed/masks" / f"{view:03}.npz"
        with np.load(path, allow_pickle=False) as archive:
            masks = np.unpackbits(archive["masks"], axis=-1, count=rgb.width).astype(bool)
        if masks.shape[1:] != (rgb.height, rgb.width):
            raise ValueError("Misaligned input masks")
        overlay = np.asarray(rgb, dtype=np.float32).copy()
        # Smaller masks paint last, keeping nested visible pieces distinguishable.
        for track, index in sorted(by_view[view], key=lambda x: -int(masks[x[1]].sum())):
            mask = masks[index]
            cells = mask_cloud(mask, geo["valid"][view], geo["depth"][view],
                               geo["K"][view], geo["T_world_from_camera"][view], step)
            if not len(cells):
                raise ValueError(f"Exported observation has no geometry: {view}/{index}")
            cells_by_track[track].append((view, cells))
            color = np.asarray(_track_color(track))
            overlay[mask] = .52 * overlay[mask] + .48 * color
            edge = mask & ~np.logical_and.reduce((
                np.roll(mask, 1, 0), np.roll(mask, -1, 0),
                np.roll(mask, 1, 1), np.roll(mask, -1, 1)))
            overlay[edge] = color
        captures.append(_Capture(record["key"], rgb, Image.fromarray(overlay.astype("uint8")), path))
    points, tracks, first, membership = [], [], [], {}
    for node in nodes:
        track = node["track"]
        observations = cells_by_track[track]
        if not observations:
            raise ValueError(f"Track {track} has no observations")
        view_ids = np.concatenate([np.full(len(cells), v) for v, cells in observations])
        cells, index, inverse = np.unique(
            np.concatenate([c for _, c in observations]), axis=0,
            return_index=True, return_inverse=True)
        xyz = ((cells + .5) * step).astype("float32")
        if not np.array_equal(xyz, clouds[f"track_{track}"]) or node["points"] != len(cells):
            raise ValueError(f"Observation union does not reproduce track {track}")
        for v, _ in observations:
            membership[track, v] = inverse[view_ids == v].reshape(-1)
        points.append(xyz)
        tracks.append(np.full(len(cells), track, dtype=int))
        first.append(view_ids[index])
    return _Scene(captures, nodes, geo["T_world_from_camera"], geo["K"],
                  np.concatenate(points) if points else np.empty((0, 3)),
                  np.concatenate(tracks) if tracks else np.empty(0, dtype=int),
                  np.concatenate(first) if first else np.empty(0, dtype=int), membership)


def _unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-10)


class _Orbit:
    """An orthographic inspection camera, using the first photo to orient the display."""

    def __init__(self, points, poses, box=_RIGHT, fixed_yaw=None):
        up = -poses[0, :3, 1]
        right = poses[0, :3, 0]
        self.basis = np.stack((right, up, _unit(np.cross(right, up)))).T
        local = np.asarray(points @ self.basis)
        low, high = np.min(local, axis=0), np.max(local, axis=0)
        self.center = (low + high) / 2
        radius_xz = .5 * np.hypot(*(high - low)[[0, 2]])
        # Bound both projected extents for every yaw, maintaining constant scale.
        x0, y0, x1, y1 = box
        self.size = (x1-x0, y1-y0)
        extent_y = np.cos(.39) * (high[1] - low[1]) + 2 * np.sin(.39) * radius_xz
        self.scale = min((x1-x0-32) / max(2*radius_xz, 1e-6),
                         (y1-y0-35) / max(extent_y, 1e-6))
        self.radius = max(radius_xz, (high[1]-low[1])*.5, 1e-4)
        self.offset = np.zeros(2)
        if fixed_yaw is not None:
            # Frame the full exported surface and centers for this single azimuth.
            self.scale = 1.
            xy, _ = self._project_local(local, fixed_yaw)
            self.offset = (xy.min(0) + xy.max(0))/2
            span = np.maximum(np.ptp(xy, axis=0), 1e-6)
            self.scale = np.min((np.asarray(self.size)-24) / span)

    def _project_local(self, local, yaw):
        local = local - self.center
        x, y, z = local.T
        side = np.cos(yaw) * x - np.sin(yaw) * z
        toward = np.sin(yaw) * x + np.cos(yaw) * z
        vertical = np.cos(.39)*y - np.sin(.39)*toward
        depth = np.sin(.39)*y + np.cos(.39)*toward
        return np.stack((side, -vertical), axis=1), depth

    def project(self, world, yaw):
        plane, depth = self._project_local(world @ self.basis, yaw)
        uv = (plane - self.offset) * self.scale + np.asarray(self.size)/2
        return uv.round().astype(int), depth


def _splat(width, height, uv, depth, colors):
    """Depth-test all colored 2x2 splats. Larger depth values are closer."""
    raster = np.empty((height, width, 3), dtype=np.uint8)
    raster[:] = _PANEL
    if not len(uv):
        return Image.fromarray(raster)
    offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    xy = (uv[:, None, :] + offsets).reshape(-1, 2)
    pixels = np.nonzero(((xy >= 0) & (xy < (width, height))).all(axis=1))[0]
    if len(pixels):
        ids = pixels // len(offsets)
        flat = xy[pixels, 1]*width + xy[pixels, 0]
        order = np.lexsort((depth[ids], flat))
        last = np.r_[flat[order][1:] != flat[order][:-1], True]
        winners = order[last]
        raster.reshape(-1, 3)[flat[winners]] = colors[ids[winners]]
    return Image.fromarray(raster)


def _camera_cloud(points, colors, pose, intrinsics, image_size):
    """Render the currently available cells from a real or interpolated DA3 camera."""
    width, height = image_size
    scale = min((_EYE[2] - _EYE[0]) / width, (_EYE[3] - _EYE[1]) / height)
    width, height = max(1, round(width*scale)), max(1, round(height*scale))
    cam = (points - pose[:3, 3]) @ pose[:3, :3]
    front = cam[:, 2] > 1e-6
    cam = cam[front]
    pixels = cam @ intrinsics.T
    uv = scale * pixels[:, :2] / pixels[:, 2, None]
    inside = ((uv >= -2) & (uv <= (width, height))).all(axis=1)
    z = cam[inside, 2]
    near = np.percentile(z, 15) if len(z) else 1.
    intensity = np.clip(.55 + .45 * near / np.maximum(z, 1e-6), .6, 1.)
    return _splat(width, height, np.rint(uv[inside]).astype(int), -z,
                  (colors[front][inside] * intensity[:, None]).astype("uint8"))


def _render_cloud(points, colors, orbit, yaw, *, poses=None, index=0):
    uv, depth = orbit.project(points, yaw)
    shades = .78 + .19 * np.clip(depth / orbit.radius, -1, 1)
    panel = _splat(*orbit.size, uv, depth, (colors * shades[:, None]).astype("uint8"))
    if poses is not None:
        draw = ImageDraw.Draw(panel)
        centers = poses[:index+1, :3, 3]
        uv, _ = orbit.project(centers, yaw)
        path = [tuple(p) for p in uv.tolist()]
        if len(path) >= 2:
            draw.line(path, fill=(202, 195, 159), width=1)
        for x, y in path[:-1]:
            draw.ellipse((x-2, y-2, x+2, y+2), fill=(204, 207, 194))
        pose = poses[index]
        s = .095 * orbit.radius
        corners = np.array([[-.62,-.8,1],[.62,-.8,1],[.62,.8,1],[-.62,.8,1]]) * s
        coords, _ = orbit.project(corners @ pose[:3, :3].T + pose[:3, 3], yaw)
        frustum = [tuple(p) for p in coords.tolist()]
        for p in frustum:
            draw.line([path[-1], p], fill=_WARM, width=1)
        draw.line(frustum + frustum[:1], fill=_WARM, width=2)
        x, y = path[-1]
        draw.ellipse((x-2,y-2,x+2,y+2), fill=_WARM)
    return panel


def _sheet(title, scene_id, labels):
    canvas = Image.new("RGB", (_WIDTH, _HEIGHT), _BG)
    draw = ImageDraw.Draw(canvas)
    _label(draw, (20, 11), title, 26, bold=True)
    _label(draw, (872, 24), "Scene  /  " + scene_id, 12, _MUTED, anchor="ra")
    draw.line((20, 53, 872, 53), fill=(69, 84, 95))
    boxes = (_LEFT, _MIDDLE, _EYE, _MAP) if len(labels) == 4 else (_LEFT, _MIDDLE, _RIGHT)
    for label, box in zip(labels, boxes, strict=True):
        _label(draw, (box[0], 61), label, 15, bold=True)
        draw.rectangle(box, fill=_PANEL)
    return canvas


def _paste_fit(canvas, pic, box):
    size = (box[2] - box[0], box[3] - box[1])
    img = ImageOps.contain(pic, size, Image.Resampling.LANCZOS)
    canvas.paste(img, (box[0]+(size[0]-img.width)//2, box[1]+(size[1]-img.height)//2))


def _save_gif(frames, durations, path):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".render-") as work:
        temp = Path(work) / path.name
        frames[0].save(temp, format="GIF", save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, disposal=1, optimize=True)
        temp.replace(path)


def _check_sequence_receipt(prepared, sequence):
    """Compare the archive to the digest recorded when preparing these views."""
    manifest = prepared / "frames/manifest.json"
    if not manifest.exists():
        return
    settings = json.loads(manifest.read_text())["settings"]
    # Standalone scans and older association runs use different receipt schemas.
    source = settings.get("source")
    hashes = (source.get("sha256", {}) if isinstance(source, dict)
              else settings.get("sources", {}))
    expected = hashes.get("sequence.zip")
    if expected is not None and sha(sequence) != expected:
        raise ValueError(f"Sequence SHA-256 differs from the prepared scene: {sequence}")


def _capture_film(scene, scene_id, sequence, destination):
    caps = scene.captures
    keys = [c.key for c in caps]
    if sequence is None:
        stream = ((c.key, c.rgb) for c in caps)
    else:
        from src.perception.scan_data import read_trajectory
        stream = read_trajectory(sequence, keys, max(len(keys), 64))
    labels = _sheet("From RGB to object clouds", scene_id,
                    ("Camera RGB", "Last input + masks", "Object clouds", "Scene and camera path"))
    geometry = np.concatenate((scene.points, scene.poses[:, :3, 3]))
    yaw = -.53
    orbit = _Orbit(geometry, scene.poses, box=_MAP, fixed_yaw=yaw)
    palette = np.array([_track_color(t) for t in scene.track_ids]).reshape(-1, 3)
    panels = []
    for view in range(len(caps)):
        mask = scene.first_views <= view
        panels.append(_render_cloud(scene.points[mask], palette[mask], orbit, yaw,
                                    poses=scene.poses, index=view))
    frames, durations, seen = [], [], set()
    view = -1
    if sequence is not None and len(keys) >= 2:
        times = np.array([int(key.removeprefix("frame-")) for key in keys])
        rotations = Slerp(times, Rotation.from_matrix(scene.poses[:, :3, :3]))
    for key, rgb in stream:
        if key in keys:
            view = keys.index(key)
            if sequence is not None:
                # read_trajectory returns upright decoded RGB, just before the
                # Lanczos grid resize in the 3RScan preparation path.
                ref = caps[view].rgb
                resized = rgb.resize(ref.size, Image.Resampling.LANCZOS)
                if resized.tobytes() != ref.tobytes():
                    raise ValueError(f"Sequence RGB differs from the prepared frame {key}")
            seen.add(key)
        if view < 0:
            raise ValueError("Camera sequence starts before its first inference frame")
        canvas = labels.copy()
        _paste_fit(canvas, rgb, _LEFT)
        _paste_fit(canvas, caps[view].overlay, _MIDDLE)
        pose, intrinsics = scene.poses[view], scene.intrinsics[view]
        interpolated = key != keys[view]
        if interpolated:
            time = int(key.removeprefix("frame-"))
            alpha = (time-times[view]) / (times[view+1]-times[view])
            pose = np.eye(4)
            pose[:3, :3] = rotations(time).as_matrix()
            pose[:3, 3] = (1-alpha)*scene.poses[view, :3, 3] + alpha*scene.poses[view+1, :3, 3]
            intrinsics = (1-alpha)*intrinsics + alpha*scene.intrinsics[view+1]
        available = scene.first_views <= view
        eye = _camera_cloud(scene.points[available], palette[available], pose, intrinsics, caps[view].rgb.size)
        _paste_fit(canvas, eye, _EYE)
        canvas.paste(panels[view], _MAP[:2])
        draw = ImageDraw.Draw(canvas)
        _label(draw, (20, 424), key, 13, _MUTED)
        _label(draw, (211, 424), caps[view].key, 13, _MUTED)
        _label(draw, (403, 424), "Interpolated camera" if interpolated else "DA3 input camera", 13, _MINT)
        _label(draw, (596, 424), "DA3 input cameras", 13, _WARM)
        tracks = len(np.unique(scene.track_ids[available]))
        bar_width = (852-4*(len(caps)-1))/len(caps)
        for j in range(len(caps)):
            x = 20 + j*(bar_width+4)
            draw.rectangle((x, 452, x+max(bar_width,1), 454),
                           fill=_MINT if j <= view else (64, 77, 89))
        _label(draw, (20, 464), f"Input {view+1} / {len(caps)}", 16, bold=True)
        _label(draw, (171, 467), "Uniformly sampled RGB" if sequence is not None else "Sparse RGB views", 13, _MUTED)
        _label(draw, (872, 464), f"{tracks} tracks   /   {available.sum():,} voxel centers", 15,
               _MINT, anchor="ra")
        frames.append(canvas.quantize(colors=256, dither=Image.Dither.NONE))
        durations.append(420 if key in keys else 85)
    if seen != set(keys):
        raise ValueError("Camera sequence omitted an inference frame")
    durations[-1] += 1000
    _save_gif(frames, durations, destination)


def _selected_view(scene, node, view, color):
    obs = next(o for o in node["observations"] if o["view"] == view)
    cap = scene.captures[view]
    with np.load(cap.mask_file, allow_pickle=False) as archive:
        mask = np.unpackbits(archive["masks"][obs["index"]], axis=-1, count=cap.rgb.width).astype(bool)
    rgb = np.asarray(cap.rgb, dtype=float)
    rgb[~mask] *= .48
    rgb[mask] = rgb[mask]*.66 + np.asarray(color)*.34
    # The halo and original scene context preserve the evidence for tiny masks.
    from PIL import ImageFilter
    alpha = Image.fromarray(mask).convert("L")
    outline = np.asarray(alpha.filter(ImageFilter.MaxFilter(5))) > 0
    rgb[outline & ~mask] = color
    return Image.fromarray(rgb.astype("uint8"))


def _detail_film(scene, scene_id, node, destination):
    track = node["track"]
    observations = node["observations"]
    first, last = observations[0]["view"], observations[-1]["view"]
    title = f"Object {track:02d}   /   {observations[0]['tag']}"
    multi = first != last
    canvas = _sheet(title, scene_id, ("First observation", "Last observation" if multi else "Source RGB",
                                       "Fused surface  /  virtual orbit"))
    colors_by_view = [_MINT, _WARM]
    _paste_fit(canvas, _selected_view(scene,node,first,_MINT), _LEFT)
    _paste_fit(canvas, _selected_view(scene,node,last,_WARM) if multi else scene.captures[first].rgb, _MIDDLE)
    draw = ImageDraw.Draw(canvas)
    _label(draw, (20, 424), scene.captures[first].key, 13, _MINT)
    _label(draw, (211, 424), scene.captures[last].key, 13, _WARM if multi else _MUTED)
    _label(draw, (407, 424), "Color = source view; white = shared cells" if multi else "Color = source view", 13, _MUTED)
    draw.line((20, 452, 872, 452), fill=(69, 84, 95))
    points = scene.points[scene.track_ids == track]
    contributors = np.zeros(len(points), int)
    colors = np.empty((len(points), 3), dtype=np.uint8)
    for i, obs in enumerate(observations):
        membership = scene.observation_indices[track, obs["view"]]
        contributors[membership] += 1
        color = colors_by_view[0 if i == 0 else 1] if i in (0,len(observations)-1) else (121,152,245)
        colors[membership] = color
    colors[contributors > 1] = (244, 244, 239)
    if not np.all(contributors):
        raise ValueError(f"Unattributed point in track {track}")
    _label(draw, (20, 464), f"{len(observations)} source view{'s' if multi else ''}", 16, bold=True)
    _label(draw, (873, 464), f"{len(points):,} voxel centers   /   {(contributors>1).sum():,} shared", 15,
           _MINT, anchor="ra")
    orbit = _Orbit(points, scene.poses[first:first+1])
    frames = []
    for yaw in np.linspace(-.20, 2*np.pi-.20, 52, endpoint=False):
        frame = canvas.copy()
        frame.paste(_render_cloud(points, colors, orbit, yaw), _RIGHT[:2])
        frames.append(frame.quantize(colors=256, dither=Image.Dither.NONE))
    _save_gif(frames, [80]*len(frames), destination)


def render_scene(prepared: Path, objects: Path, destination: Path, *,
                 scene_id: str, sequence: Path | None = None,
                 detail_track: int | None = None) -> list[Path]:
    """Make annotated GIFs from a scene's actual frames, tracks and DA3 geometry.

    With a 3RScan sequence ZIP the RGB pane includes additional capture frames.
    The reconstructed scene updates only at inputs used for perception. For the
    object film, an explicit track overrides automatic selection by the number
    of contributing views and surface size among non-structural objects.
    """
    prepared = Path(prepared)
    if sequence is not None:
        sequence = Path(sequence)
        _check_sequence_receipt(prepared, sequence)
    scene = _load(prepared, Path(objects))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    capture = destination/"capture-to-cloud.gif"
    if detail_track is not None and detail_track not in {n["track"] for n in scene.nodes}:
        raise ValueError(f"Unknown track {detail_track}")
    _capture_film(scene, scene_id, sequence, capture)
    if not scene.nodes:
        return [capture]
    background = {"floor", "ceiling", "wall", "door", "window"}
    if detail_track is None:
        node = max(scene.nodes, key=lambda n: (
            len(n["observations"]) > 1,
            any(o["tag"] not in background for o in n["observations"]),
            len(n["observations"]), n["points"], -n["track"]))
    else:
        node = next(n for n in scene.nodes if n["track"] == detail_track)
    detail = destination/"object-orbit.gif"
    _detail_film(scene, scene_id, node, detail)
    return [capture, detail]


def main():
    """Render a fresh perception output or a compatible archived A0 object export."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Prepared RGB, masks and DA3 directory")
    parser.add_argument("--objects", type=Path, help="Directory holding nodes.json and clouds.npz")
    parser.add_argument("--destination", type=Path, help="GIF directory (default: SCENE/visuals)")
    parser.add_argument("--scene-id", help="Display ID (default: scene directory name)")
    parser.add_argument("--sequence", type=Path, help="Original 3RScan sequence.zip for the RGB flight")
    parser.add_argument("--detail-track", type=int, help="Specific track ID for the object orbit")
    args = parser.parse_args()
    outputs = render_scene(args.scene, args.objects or args.scene, args.destination or args.scene/"visuals",
                           scene_id=args.scene_id or args.scene.name, sequence=args.sequence,
                           detail_track=args.detail_track)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()

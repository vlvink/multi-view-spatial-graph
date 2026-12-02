"""Render RGB captures, per-view masks and verified object clouds."""

import argparse
from collections.abc import Iterator
import colorsys
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from scipy.spatial.transform import Rotation, Slerp

from src.taglist.run import file_sha256
from src.taglist.scoring import mask_cloud

_Color = tuple[int, int, int]
_Box = tuple[int, int, int, int]
_Point = tuple[int, int]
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
def _panel_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return a display font of the requested size and weight."""
    names = (
        ("DejaVuSans-Bold.ttf", "Arial Bold.ttf")
        if bold
        else ("DejaVuSans.ttf", "Arial.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    xy: _Point,
    text: str,
    size: int = 13,
    fill: _Color = _INK,
    bold: bool = False,
    anchor: str = "la",
) -> None:
    """Draw a panel label at the specified anchor."""
    draw.text(xy, text, font=_panel_font(size, bold), fill=fill, anchor=anchor)


def _track_color(track: int) -> _Color:
    """Return the track's consistent color across frames and panels."""
    hue = (0.418 + track * 0.61803398875) % 1
    red, green, blue = colorsys.hls_to_rgb(hue, 0.65, 0.73)
    return round(red * 255), round(green * 255), round(blue * 255)


@dataclass
class _Capture:
    """One sparse input view with its mask overlay and original masks."""

    key: str
    rgb: Image.Image
    overlay: Image.Image
    mask_file: Path


@dataclass
class _Scene:
    """Sparse views, calibrated cameras and voxels with source membership."""

    captures: list[_Capture]
    nodes: list[dict]
    poses: np.ndarray
    intrinsics: np.ndarray
    points: np.ndarray
    track_ids: np.ndarray
    first_views: np.ndarray
    observation_indices: dict[tuple[int, int], np.ndarray]


def _color_mask(overlay: np.ndarray, mask: np.ndarray, color: _Color) -> None:
    """Tint the mask interior and give its outline the track color."""
    overlay[mask] = 0.52 * overlay[mask] + 0.48 * np.asarray(color)
    interior = np.logical_and.reduce(
        (
            np.roll(mask, 1, 0),
            np.roll(mask, -1, 0),
            np.roll(mask, 1, 1),
            np.roll(mask, -1, 1),
        )
    )
    overlay[mask & ~interior] = color


def _load_capture(
    prepared: Path,
    view: int,
    record: dict,
    observations: list[tuple[int, int]],
    geometry: dict[str, np.ndarray],
    voxel_size: float,
) -> tuple[_Capture, list[tuple[int, np.ndarray]]]:
    """Load one image and recover the visible voxels for each assigned mask."""
    with Image.open(prepared / "frames" / record["image"]) as image:
        rgb = image.convert("RGB")
    path = prepared / "fixed/masks" / f"{view:03}.npz"
    with np.load(path, allow_pickle=False) as archive:
        masks = np.unpackbits(
            archive["masks"], axis=-1, count=rgb.width
        ).astype(bool)
    if masks.shape[1:] != (rgb.height, rgb.width):
        raise ValueError("Misaligned input masks")

    overlay = np.asarray(rgb, dtype=np.float32).copy()
    cells_by_track = []
    ordered = sorted(observations, key=lambda pair: -int(masks[pair[1]].sum()))
    for track, index in ordered:
        mask = masks[index]
        cells = mask_cloud(
            mask,
            geometry["valid"][view],
            geometry["depth"][view],
            geometry["K"][view],
            geometry["T_world_from_camera"][view],
            voxel_size,
        )
        if not len(cells):
            raise ValueError(
                f"Exported observation has no geometry: {view}/{index}"
            )
        cells_by_track.append((track, cells))
        _color_mask(overlay, mask, _track_color(track))
    painted = Image.fromarray(overlay.astype("uint8"))
    return _Capture(record["key"], rgb, painted, path), cells_by_track


def _merge_observations(
    track: int,
    observations: list[tuple[int, np.ndarray]],
    voxel_size: float,
    clouds: dict[str, np.ndarray],
    expected_count: int,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Rebuild the exported track and identify which views saw each voxel."""
    if not observations:
        raise ValueError(f"Track {track} has no observations")
    views = np.concatenate(
        [np.full(len(cells), view) for view, cells in observations]
    )
    cells, first, inverse = np.unique(
        np.concatenate([cells for _, cells in observations]),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    xyz = ((cells + 0.5) * voxel_size).astype("float32")
    exported = clouds[f"track_{track}"]
    if not np.array_equal(xyz, exported) or expected_count != len(cells):
        raise ValueError(f"Observation union does not reproduce track {track}")
    membership = {
        (track, view): inverse[views == view].reshape(-1)
        for view, _ in observations
    }
    return xyz, views[first], membership


def _load_scene(prepared: Path, objects: Path) -> _Scene:
    """Read the recorded views and cameras and verify their object clouds."""
    records = json.loads((prepared / "frames/frames.json").read_text())
    metadata = json.loads((objects / "nodes.json").read_text())
    nodes = metadata["nodes"]
    step = float(metadata["voxel_size"])
    if not records or not np.isfinite(step) or step <= 0:
        raise ValueError("A scene needs RGB frames and a valid voxel size")
    frame_order = list(range(len(records)))
    if metadata.get("order", frame_order) != frame_order:
        raise ValueError(
            "Capture animation expects tracks processed in photo order"
        )
    with np.load(
        prepared / "geometry/geometry.npz", allow_pickle=False
    ) as archive:
        geometry = dict(archive)
    with np.load(objects / "clouds.npz", allow_pickle=False) as archive:
        clouds = dict(archive)
    by_view = [[] for _ in records]
    cells_by_track = {node["track"]: [] for node in nodes}
    for node in nodes:
        for obs in node["observations"]:
            by_view[obs["view"]].append((node["track"], obs["index"]))

    captures = []
    for view, record in enumerate(records):
        capture, observations = _load_capture(
            prepared, view, record, by_view[view], geometry, step
        )
        captures.append(capture)
        for track, cells in observations:
            cells_by_track[track].append((view, cells))

    points, tracks, first_views, memberships = [], [], [], {}
    for node in nodes:
        track = node["track"]
        xyz, views, membership = _merge_observations(
            track, cells_by_track[track], step, clouds, node["points"]
        )
        points.append(xyz)
        tracks.append(np.full(len(xyz), track, dtype=int))
        first_views.append(views)
        memberships.update(membership)
    return _Scene(
        captures,
        nodes,
        geometry["T_world_from_camera"],
        geometry["K"],
        np.concatenate(points) if points else np.empty((0, 3)),
        np.concatenate(tracks) if tracks else np.empty(0, dtype=int),
        np.concatenate(first_views) if first_views else np.empty(0, dtype=int),
        memberships,
    )


class _Orbit:
    """An orthographic inspection camera oriented by the first RGB view."""

    def __init__(
        self,
        points: np.ndarray,
        poses: np.ndarray,
        box: _Box = _RIGHT,
        fixed_yaw: float | None = None,
    ) -> None:
        up = -poses[0, :3, 1]
        right = poses[0, :3, 0]
        forward = np.cross(right, up)
        forward = forward / max(np.linalg.norm(forward), 1e-10)
        self.basis: np.ndarray = np.stack((right, up, forward)).T
        local = np.asarray(points @ self.basis)
        low, high = local.min(axis=0), local.max(axis=0)
        self.center: np.ndarray = (low + high) / 2
        radius_xz = 0.5 * np.hypot(*(high - low)[[0, 2]])
        self.radius: float = max(radius_xz, (high[1] - low[1]) * 0.5, 1e-4)
        width, height = box[2] - box[0], box[3] - box[1]
        self.size: tuple[int, int] = (width, height)
        extent_y = (
            np.cos(0.39) * (high[1] - low[1]) + 2 * np.sin(0.39) * radius_xz
        )
        self.scale: float = min(
            (width - 32) / max(2 * radius_xz, 1e-6),
            (height - 35) / max(extent_y, 1e-6),
        )
        self.offset: np.ndarray = np.zeros(2)
        if fixed_yaw is not None:
            xy, _ = self._project_local(local, fixed_yaw)
            self.offset = (xy.min(0) + xy.max(0)) / 2
            span = np.maximum(np.ptp(xy, axis=0), 1e-6)
            self.scale = np.min((np.asarray(self.size) - 24) / span)

    def _project_local(
        self, local: np.ndarray, yaw: float
    ) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = (local - self.center).T
        side = np.cos(yaw) * x - np.sin(yaw) * z
        toward = np.sin(yaw) * x + np.cos(yaw) * z
        vertical = np.cos(0.39) * y - np.sin(0.39) * toward
        depth = np.sin(0.39) * y + np.cos(0.39) * toward
        return np.stack((side, -vertical), axis=1), depth

    def project(
        self, world: np.ndarray, yaw: float
    ) -> tuple[np.ndarray, np.ndarray]:
        plane, depth = self._project_local(world @ self.basis, yaw)
        uv = (plane - self.offset) * self.scale + np.asarray(self.size) / 2
        return uv.round().astype(int), depth


def _splat(
    width: int,
    height: int,
    uv: np.ndarray,
    depth: np.ndarray,
    colors: np.ndarray,
) -> Image.Image:
    """Draw 2×2 splats, keeping the nearest sample at each pixel."""
    raster = np.empty((height, width, 3), dtype=np.uint8)
    raster[:] = _PANEL
    if not len(uv):
        return Image.fromarray(raster)
    offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    xy = (uv[:, None, :] + offsets).reshape(-1, 2)
    pixels = np.nonzero(((xy >= 0) & (xy < (width, height))).all(axis=1))[0]
    if len(pixels):
        point_ids = pixels // len(offsets)
        flat = xy[pixels, 1] * width + xy[pixels, 0]
        order = np.lexsort((depth[point_ids], flat))
        last = np.r_[flat[order][1:] != flat[order][:-1], True]
        nearest = order[last]
        raster.reshape(-1, 3)[flat[nearest]] = colors[point_ids[nearest]]
    return Image.fromarray(raster)


def _render_camera_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    pose: np.ndarray,
    intrinsics: np.ndarray,
    image_size: tuple[int, int],
) -> Image.Image:
    """Render the available cells from a real or interpolated DA3 camera."""
    width, height = image_size
    scale = min((_EYE[2] - _EYE[0]) / width, (_EYE[3] - _EYE[1]) / height)
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    front = camera_points[:, 2] > 1e-6
    camera_points = camera_points[front]
    pixels = camera_points @ intrinsics.T
    uv = scale * pixels[:, :2] / pixels[:, 2, None]
    inside = ((uv >= -2) & (uv <= (width, height))).all(axis=1)
    depth = camera_points[inside, 2]
    near = np.percentile(depth, 15) if len(depth) else 1.0
    intensity = np.clip(0.55 + 0.45 * near / np.maximum(depth, 1e-6), 0.6, 1.0)
    shades = (colors[front][inside] * intensity[:, None]).astype("uint8")
    return _splat(
        width, height, np.rint(uv[inside]).astype(int), -depth, shades
    )


def _draw_camera_path(
    panel: Image.Image,
    orbit: _Orbit,
    yaw: float,
    poses: np.ndarray,
    index: int,
) -> None:
    """Mark the camera path through this view and outline its frustum."""
    draw = ImageDraw.Draw(panel)
    centers = poses[: index + 1, :3, 3]
    uv, _ = orbit.project(centers, yaw)
    path = [tuple(p) for p in uv.tolist()]
    if len(path) >= 2:
        draw.line(path, fill=(202, 195, 159), width=1)
    for x, y in path[:-1]:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(204, 207, 194))
    pose = poses[index]
    corners = np.array(
        [[-0.62, -0.8, 1], [0.62, -0.8, 1], [0.62, 0.8, 1], [-0.62, 0.8, 1]]
    ) * (0.095 * orbit.radius)
    uv, _ = orbit.project(corners @ pose[:3, :3].T + pose[:3, 3], yaw)
    frustum = [tuple(p) for p in uv.tolist()]
    for corner in frustum:
        draw.line([path[-1], corner], fill=_WARM, width=1)
    draw.line(frustum + frustum[:1], fill=_WARM, width=2)
    x, y = path[-1]
    draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=_WARM)


def _render_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    orbit: _Orbit,
    yaw: float,
    *,
    poses: np.ndarray | None = None,
    index: int = 0,
) -> Image.Image:
    """Render the shaded voxel centers from a virtual inspection camera."""
    uv, depth = orbit.project(points, yaw)
    shades = 0.78 + 0.19 * np.clip(depth / orbit.radius, -1, 1)
    colors = (colors * shades[:, None]).astype("uint8")
    panel = _splat(*orbit.size, uv, depth, colors)
    if poses is not None:
        _draw_camera_path(panel, orbit, yaw, poses, index)
    return panel


def _make_panel_sheet(
    title: str, scene_id: str, labels: tuple[str, ...]
) -> Image.Image:
    """Draw the title, scene identifier and empty labelled panels."""
    canvas = Image.new("RGB", (_WIDTH, _HEIGHT), _BG)
    draw = ImageDraw.Draw(canvas)
    _draw_label(draw, (20, 11), title, 26, bold=True)
    _draw_label(
        draw, (872, 24), "Scene  /  " + scene_id, 12, _MUTED, anchor="ra"
    )
    draw.line((20, 53, 872, 53), fill=(69, 84, 95))
    boxes = (
        (_LEFT, _MIDDLE, _EYE, _MAP)
        if len(labels) == 4
        else (_LEFT, _MIDDLE, _RIGHT)
    )
    for label, box in zip(labels, boxes, strict=True):
        _draw_label(draw, (box[0], 61), label, 15, bold=True)
        draw.rectangle(box, fill=_PANEL)
    return canvas


def _fit_image_in_panel(
    canvas: Image.Image, pic: Image.Image, box: _Box
) -> None:
    """Center an image in a panel while preserving its aspect ratio."""
    width, height = box[2] - box[0], box[3] - box[1]
    image = ImageOps.contain(pic, (width, height), Image.Resampling.LANCZOS)
    xy = (
        box[0] + (width - image.width) // 2,
        box[1] + (height - image.height) // 2,
    )
    canvas.paste(image, xy)


def _save_gif(
    frames: list[Image.Image], durations: list[int], path: Path
) -> None:
    """Publish a complete looping GIF with the supplied frame durations."""
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=".render-"
    ) as work:
        temp = Path(work) / path.name
        frames[0].save(
            temp,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            disposal=1,
            optimize=True,
        )
        temp.replace(path)


def _check_sequence_receipt(prepared: Path, sequence: Path) -> None:
    """Check that the capture archive matches the recorded source digest."""
    manifest = prepared / "frames/manifest.json"
    if not manifest.exists():
        return
    settings = json.loads(manifest.read_text())["settings"]
    source = settings.get("source")
    hashes = (
        source.get("sha256", {})
        if isinstance(source, dict)
        else settings.get("sources", {})
    )
    expected = hashes.get("sequence.zip")
    if expected is not None and file_sha256(sequence) != expected:
        raise ValueError(
            f"Sequence SHA-256 differs from the prepared scene: {sequence}"
        )


def _scene_overviews(scene: _Scene, palette: np.ndarray) -> list[Image.Image]:
    """Draw the cumulative object clouds and camera path after each input."""
    geometry = np.concatenate((scene.points, scene.poses[:, :3, 3]))
    yaw = -0.53
    orbit = _Orbit(geometry, scene.poses, box=_MAP, fixed_yaw=yaw)
    panels = []
    for view in range(len(scene.captures)):
        mask = scene.first_views <= view
        panels.append(
            _render_cloud(
                scene.points[mask],
                palette[mask],
                orbit,
                yaw,
                poses=scene.poses,
                index=view,
            )
        )
    return panels


def _interpolated_camera(
    scene: _Scene, view: int, time: int, times: np.ndarray, rotations: Slerp
) -> tuple[np.ndarray, np.ndarray]:
    """Return the viewing pose and intrinsics between adjacent DA3 inputs."""
    alpha = (time - times[view]) / (times[view + 1] - times[view])
    pose = np.eye(4)
    pose[:3, :3] = rotations(time).as_matrix()
    start, end = scene.poses[view : view + 2, :3, 3]
    pose[:3, 3] = (1 - alpha) * start + alpha * end
    first_k, next_k = scene.intrinsics[view : view + 2]
    intrinsics = (1 - alpha) * first_k + alpha * next_k
    return pose, intrinsics


@dataclass
class _CameraFrame:
    """One trajectory RGB frame paired with its pose and latest input view."""

    key: str
    rgb: Image.Image
    view: int
    world_from_camera: np.ndarray
    intrinsics: np.ndarray


def _aligned_camera_frames(
    scene: _Scene, sequence: Path | None
) -> Iterator[_CameraFrame]:
    """Pair RGB frames with DA3 cameras and verify the source images."""
    captures = scene.captures
    keys = [capture.key for capture in captures]
    interpolation = None
    if sequence is None:
        stream = ((capture.key, capture.rgb) for capture in captures)
    else:
        from src.perception.scan_data import read_trajectory

        stream = read_trajectory(sequence, keys, max(len(keys), 64))
        if len(keys) >= 2:
            times = np.array([int(key.removeprefix("frame-")) for key in keys])
            rotations = Slerp(
                times, Rotation.from_matrix(scene.poses[:, :3, :3])
            )
            interpolation = (times, rotations)
    seen = set()
    view = -1
    for key, rgb in stream:
        if key in keys:
            view = keys.index(key)
            if sequence is not None:
                reference = captures[view].rgb
                resized = rgb.resize(reference.size, Image.Resampling.LANCZOS)
                if resized.tobytes() != reference.tobytes():
                    raise ValueError(
                        f"Sequence RGB differs from the prepared frame {key}"
                    )
            seen.add(key)
        if view < 0:
            raise ValueError(
                "Camera sequence starts before its first inference frame"
            )
        pose, intrinsics = scene.poses[view], scene.intrinsics[view]
        if interpolation is not None and key != keys[view]:
            time = int(key.removeprefix("frame-"))
            pose, intrinsics = _interpolated_camera(
                scene, view, time, *interpolation
            )
        yield _CameraFrame(key, rgb, view, pose, intrinsics)
    if seen != set(keys):
        raise ValueError("Camera sequence omitted an inference frame")


def _draw_capture_labels(
    canvas: Image.Image,
    frame: _CameraFrame,
    scene: _Scene,
    available: np.ndarray,
    dense: bool,
) -> None:
    """Annotate a walkthrough frame with its camera, source view and counts."""
    key, view = frame.key, frame.view
    input_key = scene.captures[view].key
    view_count = len(scene.captures)
    track_count = len(np.unique(scene.track_ids[available]))
    point_count = available.sum()
    draw = ImageDraw.Draw(canvas)
    _draw_label(draw, (20, 424), key, 13, _MUTED)
    _draw_label(draw, (211, 424), input_key, 13, _MUTED)
    camera_label = (
        "DA3 input camera" if key == input_key else "Interpolated camera"
    )
    _draw_label(draw, (403, 424), camera_label, 13, _MINT)
    _draw_label(draw, (596, 424), "DA3 input cameras", 13, _WARM)
    bar_width = (852 - 4 * (view_count - 1)) / view_count
    for j in range(view_count):
        x = 20 + j * (bar_width + 4)
        draw.rectangle(
            (x, 452, x + max(bar_width, 1), 454),
            fill=_MINT if j <= view else (64, 77, 89),
        )
    _draw_label(
        draw, (20, 464), f"Input {view + 1} / {view_count}", 16, bold=True
    )
    _draw_label(
        draw,
        (171, 467),
        "Uniformly sampled RGB" if dense else "Sparse RGB views",
        13,
        _MUTED,
    )
    _draw_label(
        draw,
        (872, 464),
        f"{track_count} tracks   /   {point_count:,} voxel centers",
        15,
        _MINT,
        anchor="ra",
    )


def _walkthrough_frame(
    template: Image.Image,
    frame: _CameraFrame,
    scene: _Scene,
    map_panel: Image.Image,
    palette: np.ndarray,
    dense: bool,
) -> Image.Image:
    """Show an RGB frame with masks, projected voxels and the scene map."""
    canvas = template.copy()
    capture = scene.captures[frame.view]
    _fit_image_in_panel(canvas, frame.rgb, _LEFT)
    _fit_image_in_panel(canvas, capture.overlay, _MIDDLE)
    available = scene.first_views <= frame.view
    eye = _render_camera_cloud(
        scene.points[available],
        palette[available],
        frame.world_from_camera,
        frame.intrinsics,
        capture.rgb.size,
    )
    _fit_image_in_panel(canvas, eye, _EYE)
    canvas.paste(map_panel, _MAP[:2])
    _draw_capture_labels(canvas, frame, scene, available, dense)
    return canvas.quantize(colors=256, dither=Image.Dither.NONE)


def _write_walkthrough(
    scene: _Scene, scene_id: str, sequence: Path | None, destination: Path
) -> None:
    """Write the walkthrough aligned to the sparse inference inputs."""
    labels = (
        "Camera RGB",
        "Last input + masks",
        "Object clouds",
        "Scene and camera path",
    )
    template = _make_panel_sheet("From RGB to object clouds", scene_id, labels)
    palette = np.array([_track_color(t) for t in scene.track_ids]).reshape(
        -1, 3
    )
    panels = _scene_overviews(scene, palette)
    frames, durations = [], []
    for frame in _aligned_camera_frames(scene, sequence):
        image = _walkthrough_frame(
            template,
            frame,
            scene,
            panels[frame.view],
            palette,
            sequence is not None,
        )
        frames.append(image)
        durations.append(
            420 if frame.key == scene.captures[frame.view].key else 85
        )
    durations[-1] += 1000
    _save_gif(frames, durations, destination)


def _highlight_observation(
    scene: _Scene, node: dict, view: int, color: _Color
) -> Image.Image:
    """Highlight one observation in its original RGB context."""
    observation = next(o for o in node["observations"] if o["view"] == view)
    capture = scene.captures[view]
    with np.load(capture.mask_file, allow_pickle=False) as archive:
        mask = np.unpackbits(
            archive["masks"][observation["index"]],
            axis=-1,
            count=capture.rgb.width,
        ).astype(bool)
    rgb = np.asarray(capture.rgb, dtype=float)
    rgb[~mask] *= 0.48
    rgb[mask] = rgb[mask] * 0.66 + np.asarray(color) * 0.34
    alpha = Image.fromarray(mask).convert("L")
    outline = np.asarray(alpha.filter(ImageFilter.MaxFilter(5))) > 0
    rgb[outline & ~mask] = color
    return Image.fromarray(rgb.astype("uint8"))


def _object_sheet(scene: _Scene, node: dict, scene_id: str) -> Image.Image:
    """Place source observations and their labels beside the orbit panel."""
    observations = node["observations"]
    first = observations[0]["view"]
    last = observations[-1]["view"]
    multiple = first != last
    title = f"Object {node['track']:02d}   /   {observations[0]['tag']}"
    titles = (
        "First observation",
        "Last observation" if multiple else "Source RGB",
        "Fused surface  /  virtual orbit",
    )
    canvas = _make_panel_sheet(title, scene_id, titles)
    _fit_image_in_panel(
        canvas, _highlight_observation(scene, node, first, _MINT), _LEFT
    )
    second_view = (
        _highlight_observation(scene, node, last, _WARM)
        if multiple
        else scene.captures[first].rgb
    )
    _fit_image_in_panel(canvas, second_view, _MIDDLE)
    draw = ImageDraw.Draw(canvas)
    _draw_label(draw, (20, 424), scene.captures[first].key, 13, _MINT)
    _draw_label(
        draw,
        (211, 424),
        scene.captures[last].key,
        13,
        _WARM if multiple else _MUTED,
    )
    legend = (
        "Color = source view; white = shared cells"
        if multiple
        else "Color = source view"
    )
    _draw_label(draw, (407, 424), legend, 13, _MUTED)
    draw.line((20, 452, 872, 452), fill=(69, 84, 95))
    view_count = f"{len(observations)} source view{'s' if multiple else ''}"
    _draw_label(draw, (20, 464), view_count, 16, bold=True)
    return canvas


def _observation_colors(
    scene: _Scene, node: dict, point_count: int
) -> tuple[np.ndarray, int]:
    """Color each voxel by its source observation and count shared voxels."""
    track = node["track"]
    observations = node["observations"]
    contributors = np.zeros(point_count, int)
    colors = np.empty((point_count, 3), dtype=np.uint8)
    for index, observation in enumerate(observations):
        membership = scene.observation_indices[track, observation["view"]]
        contributors[membership] += 1
        color = (121, 152, 245)
        if index == 0:
            color = _MINT
        elif index == len(observations) - 1:
            color = _WARM
        colors[membership] = color
    shared = contributors > 1
    colors[shared] = (244, 244, 239)
    if not np.all(contributors):
        raise ValueError(f"Unattributed point in track {track}")
    return colors, int(shared.sum())


def _write_object_orbit(
    scene: _Scene, scene_id: str, node: dict, destination: Path
) -> None:
    """Write an orbit of a fused object beside its contributing RGB frames."""
    canvas = _object_sheet(scene, node, scene_id)
    points = scene.points[scene.track_ids == node["track"]]
    colors, shared = _observation_colors(scene, node, len(points))
    caption = f"{len(points):,} voxel centers   /   {shared:,} shared"
    _draw_label(
        ImageDraw.Draw(canvas), (873, 464), caption, 15, _MINT, anchor="ra"
    )
    first = node["observations"][0]["view"]
    orbit = _Orbit(points, scene.poses[first : first + 1])
    frames = []
    for yaw in np.linspace(-0.20, 2 * np.pi - 0.20, 52, endpoint=False):
        frame = canvas.copy()
        frame.paste(_render_cloud(points, colors, orbit, yaw), _RIGHT[:2])
        frames.append(frame.quantize(colors=256, dither=Image.Dither.NONE))
    _save_gif(frames, [80] * len(frames), destination)


def _detail_priority(node: dict) -> tuple[bool, bool, int, int, int]:
    """Rank orbit candidates by multi-view support, object type and size."""
    observations = node["observations"]
    background = {"floor", "ceiling", "wall", "door", "window"}
    return (
        len(observations) > 1,
        any(o["tag"] not in background for o in observations),
        len(observations),
        node["points"],
        -node["track"],
    )


def render_scene(
    prepared: Path,
    objects: Path,
    destination: Path,
    *,
    scene_id: str,
    sequence: Path | None = None,
    detail_track: int | None = None,
) -> list[Path]:
    """Render a capture walkthrough and, when tracks exist, an object orbit.

    An optional 3RScan sequence adds RGB frames between the perception inputs.
    """
    prepared = Path(prepared)
    if sequence is not None:
        sequence = Path(sequence)
        _check_sequence_receipt(prepared, sequence)
    scene = _load_scene(prepared, Path(objects))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    capture = destination / "capture-to-cloud.gif"
    if detail_track is not None and not any(
        node["track"] == detail_track for node in scene.nodes
    ):
        raise ValueError(f"Unknown track {detail_track}")
    _write_walkthrough(scene, scene_id, sequence, capture)
    if not scene.nodes:
        return [capture]
    node = (
        max(scene.nodes, key=_detail_priority)
        if detail_track is None
        else next(n for n in scene.nodes if n["track"] == detail_track)
    )
    detail = destination / "object-orbit.gif"
    _write_object_orbit(scene, scene_id, node, detail)
    return [capture, detail]


def main() -> None:
    """Render GIFs from a fresh or archived scene export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene", type=Path, help="Prepared RGB, masks and DA3 directory"
    )
    parser.add_argument(
        "--objects",
        type=Path,
        help="Directory holding nodes.json and clouds.npz",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        help="GIF directory (default: SCENE/visuals)",
    )
    parser.add_argument(
        "--scene-id", help="Display ID (default: scene directory name)"
    )
    parser.add_argument(
        "--sequence",
        type=Path,
        help="Original 3RScan sequence.zip for the RGB flight",
    )
    parser.add_argument(
        "--detail-track",
        type=int,
        help="Specific track ID for the object orbit",
    )
    args = parser.parse_args()
    outputs = render_scene(
        args.scene,
        args.objects or args.scene,
        args.destination or args.scene / "visuals",
        scene_id=args.scene_id or args.scene.name,
        sequence=args.sequence,
        detail_track=args.detail_track,
    )
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()

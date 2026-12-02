"""Regression tests for matching a GIF trajectory to its perception run."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.perception.visualize import render_scene
from src.taglist import scene


class CaptureFilmTest(unittest.TestCase):
    """Check that each rendered frame belongs to the selected capture."""

    root: Path
    archive: Path

    def setUp(self) -> None:
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.archive = self.root / "sequence.zip"
        for name in ("frames", "geometry", "fixed/masks"):
            (self.root / name).mkdir(parents=True)
        self._write_sequence()
        scene.prepare(
            {"views": 2, "resolution": 28}, self.root, self.root / "frames"
        )
        self._write_empty_predictions()

    def _write_empty_predictions(self) -> None:
        with Image.open(self.root / "frames/000.png") as image:
            width, height = image.size
        np.savez(
            self.root / "geometry/geometry.npz",
            K=np.tile(np.eye(3), (2, 1, 1)),
            T_world_from_camera=np.tile(np.eye(4), (2, 1, 1)),
            depth=np.ones((2, height, width)),
            valid=np.ones((2, height, width), bool),
        )
        for i in range(2):
            np.savez(
                self.root / "fixed/masks" / f"{i:03}.npz",
                masks=np.packbits(np.zeros((0, height, width), bool), axis=-1),
            )
        (self.root / "nodes.json").write_text(
            json.dumps({"nodes": [], "voxel_size": 0.1})
        )
        np.savez(self.root / "clouds.npz")

    def _write_sequence(self, change_last: bool = False) -> None:
        with ZipFile(self.archive, "w") as archive:
            for i in range(3):
                pixels = np.zeros((56, 84, 3), dtype=np.uint8)
                pixels[..., i] = 220
                pixels[:20, :15] = 0 if change_last and i == 2 else 115
                data = BytesIO()
                Image.fromarray(pixels).save(data, format="JPEG")
                archive.writestr(f"frame-{i:06}.color.jpg", data.getvalue())

    def render(self, detail_track: int | None = None) -> list[Path]:
        return render_scene(
            self.root,
            self.root,
            self.root / "visuals",
            scene_id="room",
            sequence=self.archive,
            detail_track=detail_track,
        )

    def test_empty_scene_shows_capture_and_only_actual_tracks_get_detail(
        self,
    ) -> None:
        (capture,) = self.render()
        with Image.open(capture) as gif:
            self.assertEqual(gif.n_frames, 3)
        self.assertFalse((capture.parent / "object-orbit.gif").exists())
        with self.assertRaisesRegex(ValueError, "Unknown track"):
            self.render(detail_track=7)

    def test_overlap_in_frame_names_cannot_mix_scenes(self) -> None:
        self._write_sequence(change_last=True)
        with self.assertRaisesRegex(ValueError, "prepared frame frame-000002"):
            self.render()
        self.assertFalse((self.root / "visuals/capture-to-cloud.gif").exists())

    def test_source_receipt_binds_intervening_video_frames_too(self) -> None:
        digests = {"sequence.zip": "0" * 64}
        for settings in (
            {"sources": digests},
            {"source": {"sha256": digests}},
        ):
            with self.subTest(settings=settings):
                (self.root / "frames/manifest.json").write_text(
                    json.dumps({"settings": settings})
                )
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    self.render()


if __name__ == "__main__":
    unittest.main()

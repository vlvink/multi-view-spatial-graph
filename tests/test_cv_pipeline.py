"""Regression tests for A0 replay and its object clouds."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from src.perception import pipeline
from src.taglist.run import file_sha256, read_json, write_json


class PerceptionTest(unittest.TestCase):
    """Check the geometry and provenance of replayed scene nodes."""

    root: Path
    cache: Path
    config: dict

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, {"MVSG_RUN_DIR": ""})
        env.start()
        self.addCleanup(env.stop)
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.cache = self.root / "source"
        for folder in pipeline._STAGES:
            (self.cache / folder).mkdir(parents=True)
        self.config = dict(
            input_kind="replay",
            input_path=str(self.cache),
            scene_id="room",
            render=False,
            output_dir=str(self.root / "outputs"),
            seed=0,
            resolution=28,
            views=2,
            da3="unused",
            sam="unused",
            da3_python="unused",
            sam_python="unused",
            fixed_tags=["chair"],
            voxel_depth_fraction=0.1,
            association_overlap=0.25,
            depth_conf_percentile=10,
            sam_score=0.5,
            mask_threshold=0.5,
            mask_min_pixels=1,
            mask_nms_iou=0.8,
        )
        self._write_predictions()
        self._write_camera_geometry()

    def _write_predictions(self) -> None:
        frames = []
        records = []
        rgb_hashes = []
        for view in range(2):
            key, name = f"photo_{view}", f"{view:03}.png"
            image = self.cache / "frames" / name
            Image.new("RGB", (4, 4), (view + 1, 0, 0)).save(image)
            rgb_hashes.append(file_sha256(image))
            frames.append(dict(key=key, image=name, size=[4, 4]))
            masks = np.zeros((2, 4, 4), dtype=bool)
            masks[0, 1, 1] = True
            masks[1, 2, 2] = True
            np.savez_compressed(
                self.cache / "fixed/masks" / f"{view:03}.npz",
                masks=np.packbits(masks, axis=-1),
            )
            records.append(
                dict(
                    frame=key,
                    detections=[
                        dict(tag="chair", score=0.9),
                        dict(tag="chair", score=0.8),
                    ],
                )
            )
        write_json(self.cache / "frames/frames.json", frames)
        write_json(self.cache / "frames/manifest.json", dict(settings={}))
        write_json(self.cache / "fixed/masks/detections.json", records)
        write_json(
            self.cache / "fixed/masks/manifest.json",
            dict(
                settings=dict(
                    frames=rgb_hashes,
                    cutoffs=[0.5, 0.5, 1, 0.8],
                    tags=["chair"],
                )
            ),
        )
        write_json(
            self.cache / "geometry/manifest.json",
            dict(settings=dict(rgb_sha=rgb_hashes, depth_conf_percentile=10)),
        )

    def _write_camera_geometry(self) -> None:
        depths = np.ones((2, 4, 4), dtype=np.float32)
        valid = np.ones_like(depths, dtype=bool)
        valid[1, 2, 2] = False
        cameras = np.tile(np.eye(4), (2, 1, 1))
        cameras[1, 0, 3] = 1.0
        np.savez_compressed(
            self.cache / "geometry/geometry.npz",
            depth=depths,
            valid=valid,
            K=np.tile(np.eye(3), (2, 1, 1)),
            T_world_from_camera=cameras,
        )

    def test_padding_is_excluded_before_the_depth_confidence_percentile(
        self,
    ) -> None:
        depth = np.ones((2, 4, 4))
        confidence = np.arange(32).reshape(depth.shape)
        frames = [
            dict(key="a", size=[4, 4], content=[1, 0, 3, 4]),
            dict(key="b", size=[4, 4], content=[0, 1, 4, 3]),
        ]
        inside = np.zeros_like(depth, dtype=bool)
        inside[0, :, 1:3] = True
        inside[1, 1:3, :] = True
        confidence[~inside] = -100
        valid, cutoff = pipeline.scene.valid_depth_mask(
            depth, confidence, frames, 10, exclude_padding=True
        )
        self.assertAlmostEqual(cutoff, np.percentile(confidence[inside], 10))
        np.testing.assert_array_equal(valid, inside & (confidence >= cutoff))

    def test_world_transform_and_per_mask_failure(self) -> None:
        result = pipeline.run_scene(self.config)
        nodes = read_json(result / "nodes.json")
        self.assertEqual(len(nodes["nodes"]), 3)
        self.assertEqual(
            nodes["failed"],
            [dict(view=1, index=1, frame="photo_1", reason="no_valid_depth")],
        )
        with np.load(result / "clouds.npz") as clouds:
            np.testing.assert_allclose(clouds["track_0"], [[1.05, 1.05, 1.05]])
            np.testing.assert_allclose(clouds["track_2"], [[2.05, 1.05, 1.05]])
        self.assertEqual(
            read_json(result / "manifest.json")["upstream"],
            "cached predictions",
        )

    def test_standalone_verifier_reads_a_published_scene(self) -> None:
        result = pipeline.run_scene(self.config)
        verifier = Path(pipeline.__file__).with_name("verify.py")
        report = subprocess.check_output(
            [sys.executable, "-I", str(verifier), str(result)],
            cwd=self.root,
            text=True,
        )
        self.assertEqual(json.loads(report)[0]["tracks"], 3)

    def test_stale_rgb_aborts_before_publishing_scene(self) -> None:
        Image.new("RGB", (4, 4)).save(self.cache / "frames/001.png")
        with self.assertRaisesRegex(ValueError, "bind both predictions"):
            pipeline.run_scene(self.config)
        self.assertFalse((Path(self.config["output_dir"]) / "room").exists())

    def test_same_object_in_two_views_has_one_scene_local_id(self) -> None:
        geo_path = self.cache / "geometry/geometry.npz"
        with np.load(geo_path) as data:
            geo = dict(data)
        geo["T_world_from_camera"][1] = geo["T_world_from_camera"][0]
        np.savez_compressed(geo_path, **geo)
        result = pipeline.run_scene(self.config)
        nodes = read_json(result / "nodes.json")["nodes"]
        self.assertEqual([len(node["observations"]) for node in nodes], [2, 1])
        self.assertEqual(nodes[0]["points"], 1)


if __name__ == "__main__":
    unittest.main()

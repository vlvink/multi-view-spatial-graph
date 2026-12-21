"""Regression tests for fixed-vocabulary perception and A0 association."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from src.perception import association, pipeline, verify
from src.artifacts import read_json, write_json


class PerceptionTest(unittest.TestCase):
    """Exercise photo preparation, worker dispatch and verified point clouds."""

    def setUp(self) -> None:
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        photos = self.root / "photos"
        photos.mkdir()
        for view in (1, 0):
            Image.new("RGB", (28, 28), (view + 1, 0, 0)).save(
                photos / f"photo_{view}.png"
            )
        weights = self.root / "weights"
        weights.mkdir()
        (weights / "model.safetensors").write_bytes(b"fixture")
        self.translation = 1.0
        self.config = dict(
            input_path=str(photos),
            scene_id="room",
            output_dir=str(self.root / "outputs"),
            seed=0,
            resolution=28,
            da3=str(weights),
            sam=str(weights),
            da3_python="geometry-python",
            sam_python="masks-python",
            fixed_tags=[" Chair ", "chair"],
            voxel_depth_fraction=0.1,
            association_overlap=0.25,
            depth_conf_percentile=10,
            sam_score=0.5,
            mask_threshold=0.5,
            mask_min_pixels=1,
            mask_nms_iou=0.8,
        )

    def _segment(self, config, frames, folder, tags, out):
        self.assertEqual(tags, ["chair"])
        records = []
        for view, frame in enumerate(frames):
            self.assertEqual(frame["key"], f"photo_{view}.png")
            masks = np.zeros((2, 28, 28), dtype=bool)
            masks[0, 1, 1] = True
            masks[1, 2, 2] = True
            np.savez_compressed(
                out / f"{view:03}.npz", masks=np.packbits(masks, axis=-1)
            )
            detections = [
                dict(tag="chair", score=0.9),
                dict(tag="chair", score=0.8),
            ]
            records.append(dict(frame=frame["key"], detections=detections))
        write_json(out / "detections.json", records)

    def _geometry(self, config, frames, folder, out):
        depths = np.ones((2, 28, 28), dtype=np.float32)
        valid = np.ones_like(depths, dtype=bool)
        valid[1, 2, 2] = False
        cameras = np.tile(np.eye(4), (2, 1, 1))
        cameras[1, 0, 3] = self.translation
        np.savez_compressed(
            out / "geometry.npz",
            depth=depths,
            valid=valid,
            K=np.tile(np.eye(3), (2, 1, 1)),
            T_world_from_camera=cameras,
        )

    def _predict(self) -> Path:
        def run_worker(command, **kwargs):
            python, flag, module, stage, directory = command
            self.assertEqual(Path(python).name, f"{stage}-python")
            self.assertEqual((flag, module), ("-m", "src.perception.pipeline"))
            pipeline._run_model_stage(
                stage, json.loads(kwargs["input"]), Path(directory)
            )

        with (
            mock.patch.object(pipeline.subprocess, "run", run_worker),
            mock.patch.object(pipeline.depth, "geometry", self._geometry),
            mock.patch.object(pipeline.segmentation, "segment", self._segment),
        ):
            return pipeline.run_scene(self.config)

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
        valid, cutoff = pipeline.depth.valid_depth_mask(
            depth, confidence, frames, 10
        )
        self.assertAlmostEqual(cutoff, np.percentile(confidence[inside], 10))
        np.testing.assert_array_equal(valid, inside & (confidence >= cutoff))

    def test_world_transform_and_per_mask_failure(self) -> None:
        result = self._predict()
        nodes = read_json(result / "nodes.json")
        self.assertEqual(len(nodes["nodes"]), 3)
        self.assertEqual(
            nodes["failed"],
            [dict(view=1, index=1, frame="photo_1.png", reason="no_valid_depth")],
        )
        with np.load(result / "clouds.npz") as clouds:
            np.testing.assert_allclose(clouds["track_0"], [[1.05, 1.05, 1.05]])
            np.testing.assert_allclose(clouds["track_2"], [[2.05, 1.05, 1.05]])
        self.assertEqual(
            read_json(result / "manifest.json")["upstream"],
            "fresh inference",
        )

    def test_standalone_verifier_reads_a_published_scene(self) -> None:
        result = self._predict()
        verifier = Path(pipeline.__file__).with_name("verify.py")
        report = subprocess.check_output(
            [sys.executable, "-I", str(verifier), str(result)],
            cwd=self.root,
            text=True,
        )
        self.assertEqual(json.loads(report)[0]["tracks"], 3)

    def test_changed_rgb_is_detected(self) -> None:
        result = self._predict()
        Image.new("RGB", (28, 28)).save(result / "frames/001.png")
        with self.assertRaisesRegex(ValueError, "Model receipts"):
            verify.verify_scene(result)

    def test_missing_second_view_is_not_published(self) -> None:
        photos = self.root / "one_view"
        photos.mkdir()
        Image.new("RGB", (28, 28)).save(photos / "single.png")
        self.config["input_path"] = str(photos)
        with self.assertRaisesRegex(ValueError, "two RGB views"):
            self._predict()
        self.assertFalse((Path(self.config["output_dir"]) / "room").exists())

    def test_maximum_cardinality_precedes_match_score(self) -> None:
        scores = np.array([[1.0, 0.51], [0.52, 0.0]])
        self.assertEqual(association.match(scores, 0.5), [(0, 1), (1, 0)])

    def test_same_object_in_two_views_has_one_scene_local_id(self) -> None:
        self.translation = 0.0
        result = self._predict()
        nodes = read_json(result / "nodes.json")["nodes"]
        self.assertEqual([len(node["observations"]) for node in nodes], [2, 1])
        self.assertEqual(nodes[0]["points"], 1)


if __name__ == "__main__":
    unittest.main()

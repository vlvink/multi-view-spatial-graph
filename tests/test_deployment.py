"""Check the inference release and failure handling without downloading weights."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import yaml

from src.artifacts import read_json
from src.graph import pipeline, predict


class DeploymentTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = yaml.safe_load(Path("configs/predict.yaml").read_text())
        self.config["cv"]["input_path"] = str(self.root)
        self.config["output_dir"] = str(self.root / "result")
        self.config["checkpoint"] = str(self.root / "missing.pt")

    def test_release_binds_model_and_rgb_settings(self):
        pipeline._check_release(self.config)
        cv = self.config["cv"]
        cv["fixed_tags"].pop()
        with self.assertRaisesRegex(ValueError, "perception settings"):
            pipeline._check_release(self.config)

    def test_reject_native_instead_of_rgb_thresholds(self):
        self.config["model"]["thresholds"]["supported by"] = 0.92
        with self.assertRaisesRegex(ValueError, "RGB thresholds"):
            pipeline._check_release(self.config)

    def test_wrong_checkpoint_rejected_before_torch_load(self):
        path = self.root / "wrong.pt"
        path.write_bytes(b"unexpected checkpoint")
        with mock.patch.object(predict.torch, "load") as load:
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                predict.restore_locked(self.config, self.config["model"], path)
            load.assert_not_called()

    def test_missing_weights_leave_failure_record_without_running_cv(self):
        with mock.patch.dict(os.environ, MVSG_RUN_DIR=""):
            with mock.patch.object(pipeline, "Dino") as encoder:
                with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
                    pipeline.run(self.config)
                encoder.assert_not_called()
            manifest = read_json(self.root / "result/manifest.json")
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["failure"], "FileNotFoundError")
            self.assertFalse((self.root / "result/graph.json").exists())
            with self.assertRaises(FileExistsError):
                pipeline.run(self.config)

"""Archive integrity, orientation and frame alignment for 3RScan."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.perception import scan_data


class ScanDataTest(unittest.TestCase):
    """Check archive integrity and alignment of source and prepared images."""

    def test_acquire_and_reuse_pinned_archive_offline(self) -> None:
        scan = "0988ea72-eb32-2e61-8344-99e2283c2728"
        payload = b"stand-in for pinned sequence bytes"
        digest = hashlib.sha256(payload).hexdigest()
        listing = [
            {
                "type": "file",
                "path": f"{scan}/sequence.zip",
                "size": len(payload),
                "lfs": {"oid": digest},
            }
        ]
        with TemporaryDirectory() as work:
            folder = Path(work)
            with patch.object(
                scan_data.request,
                "urlopen",
                side_effect=[
                    BytesIO(json.dumps(listing).encode()),
                    BytesIO(payload),
                ],
            ) as fetch:
                archive, receipt = scan_data.acquire_sequence(scan, folder)
                self.assertEqual(fetch.call_count, 2)
                self.assertEqual(receipt["sha256"]["sequence.zip"], digest)
            with patch.object(
                scan_data.request, "urlopen", side_effect=AssertionError
            ):
                self.assertEqual(
                    scan_data.acquire_sequence(
                        scan, folder, allow_download=False
                    ),
                    (archive, receipt),
                )
                archive.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    scan_data.acquire_sequence(scan, folder)

    def test_reject_incomplete_download_without_publishing(self) -> None:
        scan = "0988ea72-eb32-2e61-8344-99e2283c2728"
        entry = {"path": f"{scan}/sequence.zip", "type": "file", "size": 20}
        with TemporaryDirectory() as work:
            folder = Path(work)
            with (
                patch.object(
                    scan_data.request,
                    "urlopen",
                    side_effect=[
                        BytesIO(json.dumps([entry]).encode()),
                        BytesIO(b"short"),
                    ],
                ),
                self.assertRaisesRegex(ValueError, "length"),
            ):
                scan_data.acquire_sequence(scan, folder)
            self.assertFalse((folder / scan / "sequence.zip").exists())
            self.assertFalse((folder / scan / "rgb-source.json").exists())

    def test_original_and_sparse_frames_share_ids_and_orientation(
        self,
    ) -> None:
        with TemporaryDirectory() as work:
            folder = Path(work)
            capture = folder / "sequence.zip"
            with ZipFile(capture, "w") as archive:
                for i in range(10):
                    colors = np.zeros((28, 56, 3), dtype="uint8")
                    colors[:14] = (230, i * 10, 0)
                    image = BytesIO()
                    Image.fromarray(colors).save(image, format="JPEG")
                    archive.writestr(
                        f"frame-{i * 3:06}.color.jpg", image.getvalue()
                    )
                archive.writestr(
                    "frame-000000.depth.pgm", b"unreadable auxiliary file"
                )
            sparse = scan_data.prepare_frames(
                capture, folder / "frames", 3, 56
            )
            keys = [frame["key"] for frame in sparse]
            trajectory = dict(scan_data.read_trajectory(capture, keys, 7))
            self.assertEqual(len(trajectory), 7)
            self.assertEqual(list(trajectory), sorted(trajectory))
            for frame in sparse:
                with Image.open(folder / "frames" / frame["image"]) as png:
                    np.testing.assert_array_equal(
                        np.asarray(png), np.asarray(trajectory[frame["key"]])
                    )
            rgb = np.asarray(trajectory[keys[0]])
            self.assertEqual(rgb.shape, (56, 28, 3))
            self.assertGreater(rgb[20, 20, 0], 200)
            self.assertLess(rgb[20, 5, 0], 15)
            with self.assertRaisesRegex(ValueError, "count"):
                list(scan_data.read_trajectory(capture, keys, 2))

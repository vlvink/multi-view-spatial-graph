"""Photo and mask alignment at the boundary between perception and the RSN."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from src.graph import cv_bridge, scene
from src.graph.alignment import Alignment
from src.artifacts import file_sha256


class PhotoBridgeTest(unittest.TestCase):
    def test_originals_follow_exif_and_reject_changed_bytes(self):
        with TemporaryDirectory() as work:
            photo = Path(work) / "room.jpg"
            image = Image.new("RGB", (9, 4), "orange")
            orientation = image.getexif()
            orientation[274] = 6  # EXIF orientation 6 rotates 90 degrees right.
            image.save(photo, exif=orientation)
            frames = [dict(key=photo.name, input_sha256=file_sha256(photo))]
            rgb = cv_bridge.originals(photo.parent, frames)
            self.assertEqual(rgb[0].shape, (9, 4, 3))
            image.save(photo)
            with self.assertRaisesRegex(ValueError, "Changed photo"):
                cv_bridge.originals(photo.parent, frames)

    def test_remove_padding_before_resizing_mask(self):
        mask = np.array([[True, False, False], [False, True, False]])
        padded = np.pad(mask, ((1, 3), (3, 2)), constant_values=True)
        record = dict(content=[3, 1, 6, 3], raw_size=[6, 4])
        np.testing.assert_array_equal(
            cv_bridge.restore_mask(padded, record),
            mask.repeat(2, axis=0).repeat(2, axis=1),
        )

    def test_track_fusion_and_non_byte_aligned_masks(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            masks = folder / "fixed/masks"
            masks.mkdir(parents=True)
            frames, records, observations = [], [], []
            rgb = {}
            for view, intensity in enumerate([20, 1]):
                key = f"room-{view}.jpg"
                rgb[view] = np.full((4, 9, 3), intensity, np.uint8)
                frames.append(
                    dict(
                        key=key,
                        size=[9, 4],
                        raw_size=[9, 4],
                        content=[0, 0, 9, 4],
                    )
                )
                mask = np.zeros((1, 4, 9), bool)
                mask[0, 0, 8] = True
                np.savez(
                    masks / f"{view:03}.npz", masks=np.packbits(mask, axis=-1)
                )
                detection = dict(tag="table", score=0.99)
                records.append(dict(frame=key, detections=[detection]))
                observations.append(
                    dict(frame=key, index=0, view=view, **detection)
                )
            scene.dump(folder / "frames/frames.json", frames)
            scene.dump(masks / "detections.json", records)
            node = dict(track=13, observations=observations)
            scene.dump(folder / "nodes.json", dict(nodes=[node], failed=[]))
            np.savez(folder / "clouds.npz", track_13=np.array([[0, 2, 1]]))
            transform = Alignment(2.0, np.eye(3), np.zeros(3), {})

            def encode(items):
                self.assertEqual(len(items), 2)
                for _, mask in items:
                    self.assertTrue(mask[0, 8])
                    self.assertEqual(mask.sum(), 1)
                return np.array(
                    [np.full(1024, image[0, 0, 0]) for image, _ in items]
                )

            graph, tracks = cv_bridge.build_rgb_graph(
                folder, rgb, transform, encode
            )
            self.assertEqual(graph["ids"].tolist(), [13])
            self.assertEqual(graph["frames"].tolist(), [0, 1])
            self.assertEqual(list(tracks[0]["masks"]), [0, 1])
            np.testing.assert_array_equal(
                graph["visual"], np.full((1, 1024), 10.5)
            )
            np.testing.assert_array_equal(graph["boxes"][0, :3], [0, 4, 2])
            with self.assertRaisesRegex(ValueError, "order"):
                cv_bridge.build_rgb_graph(
                    folder, dict(reversed(rgb.items())), transform, encode
                )
            with self.assertRaisesRegex(ValueError, "metric alignment"):
                cv_bridge.build_rgb_graph(folder, rgb, None, encode)
            duplicate = dict(node, track=14)
            scene.dump(
                folder / "nodes.json", dict(nodes=[node, duplicate], failed=[])
            )
            with self.assertRaisesRegex(ValueError, "assigned more than once"):
                cv_bridge.build_rgb_graph(folder, rgb, transform, encode)

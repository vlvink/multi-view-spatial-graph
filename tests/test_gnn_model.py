"""Check the inference feature format, RSN and directed pair order on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.graph import predict, scene
from src.models.mvsg import MVSG, REL


def synthetic():
    rng = np.random.default_rng(42)
    return scene.scene(
        [1, 4, 7],
        [rng.normal(size=(20, 3)) + k for k in range(3)],
        rng.normal(size=(3, 1024)),
        [0, 1],
    )


class FeatureTest(unittest.TestCase):
    def test_round_trip_and_integrity(self):
        graph = synthetic()
        self.assertEqual(
            set(graph),
            {"ids", "frames", "points", "boxes", "visual", "version", "rel"},
        )
        self.assertEqual(graph["version"].item(), 2)
        self.assertEqual(graph["rel"].tolist(), list(REL))
        with TemporaryDirectory() as work:
            path = Path(work) / "features.npz"
            scene.save_graph(path, graph, dict(frames=[0, 1]))
            restored = scene.load_graph(path)
            for key, array in graph.items():
                np.testing.assert_array_equal(restored[key], array)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "integrity"):
                scene.load_graph(path)

    def test_invalid_inputs(self):
        graph = synthetic()
        for bad in (
            dict(ids=np.array([1, 4, 4])),
            dict(rel=graph["rel"][::-1]),
            dict(visual=np.full((3, 1024), np.nan, np.float32)),
            dict(boxes=np.full((3, 7), -1, np.float32)),
            dict(points=graph["points"][:, :, :-1]),
        ):
            with self.subTest(field=next(iter(bad))), self.assertRaises(
                ValueError
            ):
                scene.validate(dict(graph, **bad))


class ModelTest(unittest.TestCase):
    def test_export_preserves_multilabel_decisions_and_empty_pairs(self):
        graph = synthetic()
        observations = [[dict(view=0, index=i)] for i in range(3)]
        checkpoint = dict(
            trained=True,
            mode="rsn",
            seed=42,
            classes=[f"class-{i}" for i in range(160)],
            thresholds=[0.5, 0.6, 0.7, 0.8, 0.9, 0.9, 0.9, 0.9],
        )

        def logits(points, visual, boxes):
            self.assertEqual(points.shape, (3, 3, 512))
            self.assertEqual(visual.shape, (3, 1024))
            self.assertEqual(boxes.shape, (3, 7))
            objects = torch.zeros((3, 160))
            objects[0, 57] = 2
            scores = torch.full((6, 8), -8.0)
            scores[0, :3] = torch.tensor([0.0, 0.0, 2.0])
            scores[2, 7] = 8.0
            return objects, scores

        result = predict.export_graph(
            logits, checkpoint, graph, "cpu", observations
        )
        self.assertEqual(result["nodes"][0]["label"], "class-57")
        self.assertEqual(result["nodes"][1]["observations"], observations[1])
        edges = result["edges"]
        self.assertEqual(
            [(e["source"], e["target"]) for e in edges],
            [(1, 4), (1, 7), (4, 1), (4, 7), (7, 1), (7, 4)],
        )
        self.assertEqual(list(edges[0]["scores"]), list(REL))
        self.assertEqual(edges[0]["scores"]["standing on"], 0.5)
        self.assertEqual(edges[0]["relations"], ["standing on", "hanging on"])
        self.assertEqual(edges[1]["relations"], [])
        self.assertEqual(edges[2]["relations"], ["lower than"])

    @torch.inference_mode()
    def test_permutation_and_vertical_alignment(self):
        graph = synthetic()
        graph["boxes"][:, :2] = 0
        graph["boxes"][1] = graph["boxes"][0]
        graph["boxes"][2, 3:6] = 0
        inputs = scene.inputs(graph, "cpu")
        perm = [2, 0, 1]
        torch.manual_seed(42)
        net = MVSG().eval()
        objects, edges = net(*inputs)
        self.assertEqual(tuple(objects.shape), (3, 160))
        self.assertEqual(tuple(edges.shape), (6, 8))
        reordered_objects, reordered_edges = net(*(t[perm] for t in inputs))
        torch.testing.assert_close(
            reordered_objects, objects[perm], atol=2e-5, rtol=1e-4
        )
        # Directed pairs move with their endpoints when tracks are permuted.
        matrix = torch.zeros(3, 3, 8)
        matrix[scene.pair_indices(3)] = edges
        torch.testing.assert_close(
            reordered_edges,
            matrix[perm][:, perm][scene.pair_indices(3)],
            atol=2e-5,
            rtol=1e-4,
        )

    @torch.inference_mode()
    def test_empty_and_singleton(self):
        net = MVSG().eval()
        for n in (0, 1):
            graph = scene.scene(
                list(range(n)),
                [np.zeros((1, 3))] * n,
                np.zeros((n, 1024)),
                [0, 1],
            )
            objects, edges = net(*scene.inputs(graph, "cpu"))
            self.assertEqual(tuple(objects.shape), (n, 160))
            self.assertEqual(tuple(edges.shape), (0, 8))
            self.assertTrue(torch.isfinite(objects).all())

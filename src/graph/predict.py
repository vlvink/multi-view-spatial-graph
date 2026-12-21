"""Load the released RSN and score all ordered object pairs."""

from pathlib import Path

import numpy as np
import torch

from src.graph import scene
from src.models.mvsg import MVSG, REL
from src.artifacts import file_sha256


def thresholds(values) -> list[float]:
    """Validate the deployment cutoffs in the checkpoint predicate order."""
    a = np.asarray(values, dtype=float)
    if a.shape != (len(REL),) or not ((a >= 0) & (a <= 1)).all():
        raise ValueError("Expected eight finite probability thresholds")
    return a.tolist()


def restore_locked(config: dict, model: dict, path: Path) -> tuple[MVSG, dict]:
    """Verify the exact E1 weights before loading any model onto the GPU."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint: {path}")
    if file_sha256(path) != model["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed for {model['run']}")
    cp = torch.load(path, map_location="cpu", weights_only=True)
    expected = dict(
        version=scene.VERSION,
        protocol=config["protocol"],
        mode="rsn",
        arm="e1",
        seed=config["seed"],
        epoch=model["epoch"],
        rel=list(REL),
    )
    if (
        not isinstance(cp, dict)
        or cp.get("trained") is not True
        or any(cp.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("Incompatible checkpoint metadata")

    scene.vocabulary(cp["classes"])
    net = MVSG()
    net.load_state_dict(cp["state"], strict=True)
    if not all(torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("Non-finite graph weights")

    # The checkpoint's native cutoffs were fitted on annotated geometry.
    # Only the RGB calibration belongs on reconstructed tracks.
    info = {k: cp[k] for k in ("mode", "trained", "seed", "classes")}
    info["thresholds"] = thresholds([model["thresholds"][r] for r in REL])
    return net.to(config["device"]).eval(), info


@torch.inference_mode()
def inference(net, cp, graph, device):
    """Return object probabilities, predicate scores and decisions per pair."""
    nodes, edges = net(*scene.inputs(graph, device))
    if not torch.isfinite(edges).all() or not torch.isfinite(nodes).all():
        raise FloatingPointError("Invalid prediction")
    prob = edges.sigmoid().cpu().numpy()
    return nodes.softmax(1).cpu().numpy(), prob, prob >= cp["thresholds"]


def export_graph(net, cp, graph, device, observations=None):
    """Classify a validated graph with the supplied model and cutoffs."""
    scene.validate(graph)
    if observations is not None and len(observations) != len(graph["ids"]):
        raise ValueError("Expected one observation list per node")
    obj, prob, pred = inference(net, cp, graph, device)
    ids = graph["ids"].tolist()
    nodes, edges = [], []
    for i, (oid, p) in enumerate(zip(ids, obj, strict=True)):
        category = int(p.argmax())
        nodes.append(
            dict(
                id=oid,
                class_id=category,
                label=cp["classes"][category],
                confidence=float(p.max()),
                observations=observations[i] if observations else [],
            )
        )
    for k, (i, j) in enumerate(zip(*scene.pair_indices(len(ids)))):
        edges.append(
            dict(
                source=ids[i],
                target=ids[j],
                scores=dict(zip(REL, prob[k].tolist())),
                relations=[r for r, x in zip(REL, pred[k]) if x],
            )
        )
    return dict(
        model=cp["mode"],
        init="checkpoint",
        trained=cp["trained"],
        seed=cp["seed"],
        warning=cp.get("warning"),
        frames=graph["frames"].tolist(),
        thresholds=dict(zip(REL, cp["thresholds"])),
        nodes=nodes,
        edges=edges,
    )

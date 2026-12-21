"""Adapted from qixun1/scrssg at 6e4c7ec. See NOTICE.md and LICENSE."""

import math

import torch
import torch.nn.functional as F
from torch import nn

REL = (
    "standing on",
    "lying on",
    "hanging on",
    "attached to",
    "supported by",
    "close by",
    "higher than",
    "lower than",
)


def pointnet(size: int, out: int) -> nn.Sequential:
    # PointNetfeat, global features, no batch statistics across objects.
    return nn.Sequential(
        nn.Conv1d(size, 64, 1),
        nn.ReLU(),
        nn.Conv1d(64, 128, 1),
        nn.ReLU(),
        nn.Conv1d(128, out, 1),
        nn.ReLU(),
        nn.AdaptiveMaxPool1d(1),
        nn.Flatten(),
    )


def _projection(a: int, b: int, c: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))


def geometry(box: torch.Tensor, i: torch.Tensor, j: torch.Tensor):
    """Gravity-aligned boxes [center, full extents, yaw]. Oriented axes in rows."""
    c, d, a = box[:, :3], box[:, 3:6].clamp_min(1e-4), box[:, 6]
    logs = d.log()
    spatial = torch.cat(
        [
            d,
            logs.sum(1, keepdim=True),
            logs.amax(1, keepdim=True),
            logs[:, :1] - logs[:, 1:2],
        ],
        1,
    )
    co, si, z = a.cos(), a.sin(), torch.zeros_like(a)
    axes = torch.stack([co, si, z, -si, co, z, z, z, z + 1], 1).view(-1, 3, 3)
    # Node_Descriptor_24(with_bbox=True) uses +/- dimension * axis.
    ext = axes * d[:, :, None]
    six = c[:, None] + torch.cat([ext, -ext], 1)
    delta = c[i] - c[j]
    xy = -delta[:, :2]
    xy = torch.where(
        xy.norm(dim=1, keepdim=True) < 1e-6, box.new_tensor([1.0, 0.0]), xy
    )
    xy = F.normalize(xy, dim=1)
    front = F.pad(xy, (0, 1))
    up = torch.zeros_like(front)
    up[:, 2] = 1
    right = torch.linalg.cross(front, up)
    basis = torch.stack((front, right, up), 2)
    mid = (c[i] + c[j])[:, None] * 0.5

    def distances(k):
        proj = torch.bmm(six[k] - mid, basis)
        ends = torch.stack((proj.amin(1), proj.amax(1)), 2).flatten(1)
        return ends.abs().clamp_min(1e-5).log()

    return spatial, torch.cat(
        [delta, logs[i] - logs[j], distances(i) - distances(j)], 1
    )


class _RelationLayer(nn.Module):
    """RSN message passing on ordered non-self pairs in row-major order."""

    def __init__(self):
        super().__init__()
        self.proj_q = nn.Linear(512, 512)
        self.proj_k = nn.Linear(256, 256)
        self.proj_v = nn.Linear(512, 256)
        self.nn_att = nn.Sequential(
            nn.Conv1d(96, 96, 1), nn.ReLU(), nn.Conv1d(96, 32, 1)
        )
        self.nn_edge = _projection(1280, 768, 256)
        self.update_node = _projection(768, 768, 512)

    def forward(self, x, e, i, j):
        n = len(x)
        augmented = x + x[j].reshape(n, n - 1, 512).amax(1)
        em = self.nn_edge(torch.cat([augmented[i], e, augmented[j]], 1))
        q = self.proj_q(x)[i].reshape(-1, 64, 8)
        k = self.proj_k(e).reshape(-1, 32, 8)
        logits = self.nn_att(torch.cat([q, k], 1)) / math.sqrt(32)
        att = logits.softmax(1).flatten(1)
        values = self.proj_v(x)[j] * att
        agg = values.reshape(n, n - 1, 256).amax(1)
        return self.update_node(torch.cat([x, agg], 1)), em


class MVSG(nn.Module):
    """Two-layer RSN for object classes and directed spatial predicates."""

    def __init__(self):
        super().__init__()
        self.obj_encoder = pointnet(3, 512)
        self.rel_encoder = pointnet(12, 256)
        self.img_feat_converter = nn.Linear(1024, 512)
        self.spatial_encoder = nn.Linear(6, 128)
        self.geo_gate = nn.Sequential(nn.Linear(1024, 1), nn.Sigmoid())
        self.obj_predictor = nn.Linear(640, 160)
        self.rel_predictor = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.Identity(),  # Keep the checkpoint indices after dropout removal.
            nn.ReLU(),
            nn.Linear(256, len(REL)),
        )
        self.node_gru = nn.GRUCell(512, 512)
        self.edge_gru = nn.GRUCell(256, 256)
        self.gconvs = nn.ModuleList([_RelationLayer(), _RelationLayer()])

    def forward(self, points, visual, boxes):
        """Map [N,3,512], [N,1024], [N,7] to [N,160] and [N*(N-1),8]."""
        n = len(points)
        if (
            points.shape != (n, 3, 512)
            or visual.shape != (n, 1024)
            or boxes.shape != (n, 7)
        ):
            raise ValueError("Invalid point, visual or metric box shape")
        if n == 0:
            return points.new_empty((0, 160)), points.new_empty((0, len(REL)))
        idx = torch.arange(n, device=points.device)
        i = idx.repeat_interleave(n - 1)
        j = idx[:-1].repeat(n)
        j = j + (j >= i).long()
        spatial, desc = geometry(boxes, i, j)
        geo = self.obj_encoder(points)
        node = self.node_gru(self.img_feat_converter(visual))
        if n > 1:
            edge = self.edge_gru(self.rel_encoder(desc.unsqueeze(2)))
        for layer, update in enumerate(self.gconvs):
            gate = self.geo_gate(torch.cat([node, geo], 1))
            node = node + gate * geo.sigmoid()
            if n == 1:
                break
            nm, em = update(node, edge, i, j)
            if layer == 0:
                nm, em = nm.relu(), em.relu()
            node = self.node_gru(nm, node)
            edge = self.edge_gru(em, edge)
        nodes = self.obj_predictor(
            torch.cat([node, self.spatial_encoder(spatial)], 1)
        )
        pairs = (
            self.rel_predictor(edge)
            if n > 1
            else points.new_empty((0, len(REL)))
        )
        return nodes, pairs

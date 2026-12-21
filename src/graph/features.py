"""Metric boxes and frozen crop features. See src/models/NOTICE.md."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.artifacts import file_sha256

DINO_REV = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


class Dino:
    """Frozen ViT-L/14 with four registers, using a local pinned checkout."""

    def __init__(self, config: dict, device: str):
        self.device = device
        self.batch = config["batch"]
        repo = Path(config["repo"])
        if repo.name != "dinov2-" + DINO_REV or self.batch < 1:
            raise ValueError(
                "Expected pinned DINOv2 checkout and positive batch"
            )
        digest = file_sha256(Path(config["weights"]))
        if digest != config["sha256"]:
            raise ValueError("DINOv2 checkpoint checksum mismatch")
        self.provenance = {"revision": DINO_REV, "weights": digest}
        if not (repo / "hubconf.py").is_file():
            raise FileNotFoundError(f"Missing local DINOv2 checkout: {repo}")
        self.net = torch.hub.load(
            str(repo), "dinov2_vitl14_reg", source="local", pretrained=False
        )
        self.net.load_state_dict(
            torch.load(config["weights"], map_location="cpu", weights_only=True)
        )
        self.net.requires_grad_(False).eval().to(device)

    @torch.no_grad()
    def __call__(self, observations):
        # Each item is (RGB uint8 HWC, binary mask HW). Pool only masked patches.
        result = []
        for offset in range(0, len(observations), self.batch):
            rgb, masks = [], []
            for im, mask in observations[offset : offset + self.batch]:
                im, mask = np.asarray(im), np.asarray(mask, dtype=bool)
                if (
                    im.dtype != np.uint8
                    or im.shape != mask.shape + (3,)
                    or not mask.any()
                ):
                    raise ValueError(
                        "Expected uint8 RGB and non-empty binary mask of the same size"
                    )
                yy, xx = np.where(mask)
                sl = np.s_[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]
                rgb.append(
                    np.asarray(
                        Image.fromarray(im[sl]).resize(
                            (224, 224), Image.Resampling.BICUBIC
                        )
                    )
                )
                masks.append(
                    np.asarray(
                        Image.fromarray(mask[sl]).resize(
                            (16, 16), Image.Resampling.NEAREST
                        )
                    )
                )
            x = (
                torch.from_numpy(np.stack(rgb))
                .to(self.device)
                .float()
                .permute(0, 3, 1, 2)
                / 255.0
            )
            x = (
                x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            weights = (
                torch.from_numpy(np.stack(masks))
                .to(self.device)
                .flatten(1)
                .float()
            )
            weights = torch.where(
                weights.sum(1, keepdim=True) > 0,
                weights,
                torch.ones_like(weights),
            )
            patches = self.net.get_intermediate_layers(x, n=1)[0].float()
            pooled = torch.bmm(weights[:, None], patches).squeeze(
                1
            ) / weights.sum(1, keepdim=True)
            result.append(pooled.cpu().numpy())
        return (
            np.concatenate(result)
            if result
            else np.empty((0, 1024), np.float32)
        )


def box_and_sample(xyz, rng):
    """Gravity-oriented PCA box with canonical horizontal axis and full extents."""
    p = np.asarray(xyz, np.float32)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or len(p) == 0
        or not np.isfinite(p).all()
    ):
        raise ValueError("Expected finite non-empty XYZ [M,3]")
    q = p - p.mean(0)
    cov = q[:, :2].T @ q[:, :2]
    angle = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    local = q @ rot
    lo, hi = local.min(0), local.max(0)
    center = p.mean(0) + ((hi + lo) / 2) @ rot.T
    sub = q[rng.choice(len(q), 512, replace=len(q) < 512)]
    sub = sub / max(float(np.linalg.norm(sub, axis=1).max()), 1e-5)
    return sub.T, np.r_[center, hi - lo, angle]

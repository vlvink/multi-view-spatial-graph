"""Segment instances with SAM 3 and a fixed set of text prompts."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.artifacts import write_json

MaskCandidate = tuple[float, str, np.ndarray]


def normalize(tags: list[str]) -> list[str]:
    """Return unique, lowercase prompts in alphabetical order."""
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("Expected a JSON array of strings")
    phrases = {" ".join(tag.lower().split()) for tag in tags}
    return sorted(phrases - {""})


def mask_nms(
    candidates: list[MaskCandidate], threshold: float
) -> list[MaskCandidate]:
    """Keep the highest-scoring masks across prompts in one view."""
    kept = []
    for candidate in sorted(candidates, key=lambda item: (-item[0], item[1])):
        mask = candidate[2]
        for _, _, other in kept:
            intersection = np.count_nonzero(mask & other)
            if (
                intersection
                and intersection / np.count_nonzero(mask | other) >= threshold
            ):
                break
        else:
            kept.append(candidate)
    return kept


def _filter_masks(
    instances: dict, tag: str, shape: tuple[int, int], min_pixels: int
) -> list[MaskCandidate]:
    """Select instance masks on the RGB grid that meet the area cutoff."""
    candidates = []
    for score, mask in zip(
        instances["scores"], instances["masks"], strict=True
    ):
        pixels = mask.detach().cpu().numpy().astype(bool)
        if pixels.shape != shape:
            raise ValueError("SAM 3 returned a mask on an unexpected grid")
        if pixels.sum() >= min_pixels:
            candidates.append((float(score), tag, pixels))
    return candidates


def _save_frame_masks(
    path: Path,
    frame: dict,
    prompts: list[str],
    candidates: list[MaskCandidate],
    total: int,
    shape: tuple[int, int],
    threshold: float,
) -> dict:
    """Save packed masks and return their per-frame detection record."""
    kept = mask_nms(candidates, threshold)
    masks = np.zeros((len(kept), *shape), dtype=bool)
    for index, (_, _, pixels) in enumerate(kept):
        masks[index] = pixels
    np.savez_compressed(path, masks=np.packbits(masks, axis=-1))
    return {
        "frame": frame["key"],
        "prompts": len(prompts),
        "raw_masks": total,
        "small_masks": total - len(candidates),
        "suppressed": len(candidates) - len(kept),
        "detections": [{"score": s, "tag": t} for s, t, _ in kept],
    }


def segment(
    c: dict, frames: list[dict], folder: Path, tags: list[str], out: Path
) -> None:
    """Segment every prompted category using one SAM 3 embedding per image."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    device = c["device"]
    model = Sam3Model.from_pretrained(c["sam"], local_files_only=True)
    model = model.eval().to(device)
    processor = Sam3Processor.from_pretrained(c["sam"], local_files_only=True)
    torch.manual_seed(c["seed"])
    records = []
    with torch.inference_mode():
        for index, frame in enumerate(frames):
            with Image.open(folder / frame["image"]) as source:
                image = source.convert("RGB")
            shape = (image.height, image.width)
            inputs = processor(images=image, return_tensors="pt").to(device)
            embedding = model.get_vision_features(
                pixel_values=inputs.pixel_values
            )
            candidates = []
            total = 0
            for tag in tags:
                text = processor(text=tag, return_tensors="pt").to(device)
                prediction = model(vision_embeds=embedding, **text)
                instances = processor.post_process_instance_segmentation(
                    prediction,
                    threshold=c["sam_score"],
                    mask_threshold=c["mask_threshold"],
                    target_sizes=[shape],
                )[0]
                candidates.extend(
                    _filter_masks(instances, tag, shape, c["mask_min_pixels"])
                )
                total += len(instances["scores"])
            records.append(
                _save_frame_masks(
                    out / f"{index:03}.npz",
                    frame,
                    tags,
                    candidates,
                    total,
                    shape,
                    c["mask_nms_iou"],
                )
            )
    write_json(out / "detections.json", records)

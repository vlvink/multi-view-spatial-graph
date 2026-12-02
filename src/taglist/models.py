"""Generate per-view prompts and segment their instances with frozen models."""

import base64
import hashlib
import json
import os
from pathlib import Path
from urllib import error, request

import numpy as np
from PIL import Image

from .run import read_json, write_json

VLM_PROMPT = (
    "List the categories of visible physical objects and architectural "
    "elements in this single indoor photograph. Use short singular English "
    "noun phrases suitable as text prompts for an instance segmenter. "
    "Include small items when identifiable. Do not repeat categories or "
    "infer hidden objects. Return only a JSON array of strings."
)

MaskCandidate = tuple[float, str, np.ndarray]


def normalize(tags: list[str]) -> list[str]:
    """Return unique, lowercase prompts in alphabetical order."""
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("Expected a JSON array of strings")
    phrases = {" ".join(tag.lower().split()) for tag in tags}
    return sorted(phrases - {""})


def _request_vlm_tags(config: dict, path: Path, image: bytes) -> dict:
    """Request and parse object categories for one RGB image."""
    token = os.environ.get("ROUTERAI_API_KEY")
    if not token:
        raise RuntimeError("Set ROUTERAI_API_KEY for the VLM tags stage")
    photo = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [
        {"type": "text", "text": VLM_PROMPT},
        {"type": "image_url", "image_url": {"url": photo}},
    ]
    payload = {
        "model": config["vlm_model"],
        "temperature": 0,
        "max_tokens": 1000,
        "messages": [{"role": "user", "content": content}],
    }
    query = request.Request(
        config["router_endpoint"],
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with request.urlopen(query, timeout=120) as response:
            data = json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(
            f"RouterAI HTTP {exc.code} for {path.name}; "
            "completed frames are cached"
        ) from exc
    answer = data["choices"][0]["message"]["content"].strip()
    if answer.startswith("```") and answer.endswith("```"):
        answer = answer.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return {
        "tags": normalize(json.loads(answer)),
        "raw": answer,
        "model": data.get("model"),
        "usage": data.get("usage"),
        "request_id": data.get("id"),
    }


def router_tags(c: dict, path: Path, responses: Path, settings: dict) -> dict:
    """Return or cache the VLM response for one image."""
    fingerprint = json.dumps([settings, VLM_PROMPT], sort_keys=True).encode()
    image = path.read_bytes()
    key = hashlib.sha256(fingerprint + image).hexdigest()
    responses.mkdir(parents=True, exist_ok=True)
    cache = responses / f"{key}.json"
    if cache.exists():
        return read_json(cache)
    result = _request_vlm_tags(c, path, image)
    staging = cache.with_suffix(".tmp")
    write_json(staging, result)
    staging.replace(cache)
    return result


def _ram_prompts(config: dict, frames: list[dict], folder: Path) -> list[dict]:
    """Generate per-frame English object categories with RAM++."""
    from ram import get_transform, inference_ram
    from ram.models import ram_plus
    import torch

    device = config["device"]
    model = ram_plus(pretrained=config["ram"], image_size=384, vit="swin_l")
    model = model.eval().to(device)
    transform = get_transform(image_size=384)
    results = []
    with torch.inference_mode():
        for frame in frames:
            with Image.open(folder / frame["image"]) as image:
                inputs = (
                    transform(image.convert("RGB")).unsqueeze(0).to(device)
                )
            english, _ = inference_ram(inputs, model)
            results.append(
                {
                    "frame": frame["key"],
                    "tags": normalize(english.split("|")),
                    "raw": english,
                }
            )
    return results


def tags(
    c: dict,
    frames: list[dict],
    folder: Path,
    out: Path,
    responses: Path,
    settings: dict,
) -> None:
    """Save frame prompts from the fixed vocabulary, RAM++ or the VLM."""
    if c["method"] == "ram":
        results = _ram_prompts(c, frames, folder)
    else:
        results = []
        for frame in frames:
            path = folder / frame["image"]
            if c["method"] == "fixed":
                record = {"tags": normalize(c["fixed_tags"])}
            else:
                record = router_tags(c, path, responses, settings)
            results.append(dict(frame=frame["key"], **record))
    write_json(out / "prompts.json", results)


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
    c: dict, frames: list[dict], folder: Path, prompts: list[dict], out: Path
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
        for index, (frame, record) in enumerate(
            zip(frames, prompts, strict=True)
        ):
            if frame["key"] != record["frame"]:
                raise ValueError("Prompts reference a different frame")
            with Image.open(folder / frame["image"]) as source:
                image = source.convert("RGB")
            shape = (image.height, image.width)
            inputs = processor(images=image, return_tensors="pt").to(device)
            embedding = model.get_vision_features(
                pixel_values=inputs.pixel_values
            )
            candidates = []
            total = 0
            for tag in record["tags"]:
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
                    record["tags"],
                    candidates,
                    total,
                    shape,
                    c["mask_nms_iou"],
                )
            )
    write_json(out / "detections.json", records)

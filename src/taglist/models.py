"""Frozen per-view taggers and the shared text-prompted segmenter."""
import base64
import hashlib
import json
import os
from pathlib import Path
from urllib import error, request

import numpy as np
from PIL import Image

from .run import dump, read

VLM_PROMPT = (
    "List the categories of visible physical objects and architectural elements in this "
    "single indoor photograph. Use short singular English noun phrases suitable as "
    "text prompts for an instance segmenter. Include small items when identifiable. "
    "Do not repeat categories or infer hidden objects. Return only a JSON array of strings."
)


def normalize(tags):
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("Expected a JSON array of strings")
    clean = (" ".join(t.lower().strip().split()) for t in tags)
    return sorted({t for t in clean if t})


def router_tags(c, path, responses, settings):
    """Cache each successful call independently so interrupted runs resume per frame."""
    fingerprint = json.dumps([settings, VLM_PROMPT], sort_keys=True).encode()
    image = path.read_bytes()
    key = hashlib.sha256(fingerprint + image).hexdigest()
    responses.mkdir(parents=True, exist_ok=True)
    cache = responses / (key + ".json")
    if cache.exists():
        return read(cache)
    token = os.environ.get("ROUTERAI_API_KEY")
    if not token:
        raise RuntimeError("Set ROUTERAI_API_KEY for the VLM tags stage")
    photo = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [{"type":"text", "text":VLM_PROMPT},
               {"type":"image_url", "image_url":{"url":photo}}]
    payload = dict(model=c["vlm_model"], temperature=0, max_tokens=1000,
                   messages=[dict(role="user", content=content)])
    req = request.Request(c["router_endpoint"], data=json.dumps(payload).encode(),
                          headers={"Authorization":"Bearer "+token, "Content-Type":"application/json"})
    try:
        with request.urlopen(req, timeout=120) as response:
            data = json.load(response)
    except error.HTTPError as exc:
        raise RuntimeError(f"RouterAI HTTP {exc.code} for {path.name}; completed frames are cached") from exc
    answer = data["choices"][0]["message"]["content"].strip()
    if answer.startswith("```") and answer.endswith("```"):
        answer = answer.split("\n",1)[1].rsplit("```",1)[0].strip()
    result = dict(tags=normalize(json.loads(answer)), raw=answer, model=data.get("model"),
                  usage=data.get("usage"), request_id=data.get("id"))
    tmp = cache.with_suffix(".tmp")
    dump(tmp, result)
    tmp.replace(cache)
    return result


def tags(c, frames, folder, out, responses, settings):
    method = c["method"]
    if method == "ram":
        import torch
        from ram import get_transform, inference_ram
        from ram.models import ram_plus

        model = ram_plus(pretrained=c["ram"], image_size=384, vit="swin_l").eval().to(c["device"])
        transform = get_transform(image_size=384)
    results = []
    for frame in frames:
        path = folder / frame["image"]
        if method == "fixed":
            record = dict(tags=normalize(c["fixed_tags"]))
        elif method == "ram":
            with torch.inference_mode():
                inp = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(c["device"])
                english, _ = inference_ram(inp, model)
            record = dict(tags=normalize(english.split("|")), raw=english)
        else:
            record = router_tags(c, path, responses, settings)
        results.append(dict(frame=frame["key"], **record))
    dump(out / "prompts.json", results)


def mask_nms(candidates, threshold):
    """Suppress repeated instance masks across prompts on a single view."""
    result = []
    for candidate in sorted(candidates, key=lambda x: (-x[0], x[1])):
        mask = candidate[2]
        for _, _, other in result:
            inter = np.count_nonzero(mask & other)
            if inter and inter / np.count_nonzero(mask | other) >= threshold:
                break
        else:
            result.append(candidate)
    return result


def segment(c, frames, folder, prompts, out):
    import torch
    from transformers import Sam3Model, Sam3Processor

    model = Sam3Model.from_pretrained(c["sam"], local_files_only=True).eval().to(c["device"])
    processor = Sam3Processor.from_pretrained(c["sam"], local_files_only=True)
    torch.manual_seed(c["seed"])
    info = []
    with torch.inference_mode():
        for i, (f, record) in enumerate(zip(frames, prompts, strict=True)):
            if f["key"] != record["frame"]:
                raise ValueError("Prompts reference a different frame")
            img = Image.open(folder / f["image"]).convert("RGB")
            inputs = processor(images=img, return_tensors="pt").to(c["device"])
            embedding = model.get_vision_features(pixel_values=inputs.pixel_values)
            candidates = []
            total = 0
            for tag in record["tags"]:
                text = processor(text=tag, return_tensors="pt").to(c["device"])
                pred = model(vision_embeds=embedding, **text)
                instances = processor.post_process_instance_segmentation(
                    pred, threshold=c["sam_score"], mask_threshold=c["mask_threshold"],
                    target_sizes=[(img.height,img.width)])[0]
                for score, mask in zip(instances["scores"], instances["masks"], strict=True):
                    total += 1
                    mask = mask.detach().cpu().numpy().astype(bool)
                    if mask.shape != (img.height,img.width):
                        raise ValueError("SAM 3 returned a mask on an unexpected grid")
                    if mask.sum() >= c["mask_min_pixels"]:
                        candidates.append((float(score),tag,mask))
            kept = mask_nms(candidates, c["mask_nms_iou"])
            masks = np.zeros((len(kept),img.height,img.width), dtype=bool)
            for j, (_,_,mask) in enumerate(kept):
                masks[j] = mask
            np.savez_compressed(out / f"{i:03}.npz", masks=np.packbits(masks,axis=-1))
            info.append(dict(frame=f["key"], prompts=len(record["tags"]), raw_masks=total,
                             small_masks=total-len(candidates), suppressed=len(candidates)-len(kept),
                             detections=[dict(score=s,tag=t) for s,t,_ in kept]))
    dump(out / "detections.json", info)

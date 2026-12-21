<div align="center">

# Multi-View Spatial Graph

**Spatial relation prediction from sparse RGB observations**

[Quick start](#quick-start) · [Installation](#installation) · [Weights](#weights) · [Method](#method) · [Results](#results) · [Directory structure](#directory-structure)

<img src="assets/readme/spatial_graph_overview.jpg" width="100%" alt="Conceptual pipeline from RGB views through reconstructed objects to a spatial scene graph">

<sub>Conceptual overview from the project proposal. The reconstruction and graph below come from a real four-view run.</sub>

</div>

**This repository runs a trained model on new RGB images.** Given overlapping photographs of one static indoor scene, MVSG estimates camera geometry, reconstructs object tracks and predicts **directed spatial relations**. Each node links back to its observations. Every ordered pair has eight scores, so you can inspect a missed relation as easily as a confident prediction. The photo path uses RGB alone.

### A showroom from [3RScan](https://waldjohannau.github.io/RIO/)

Follow **pillow #0** and **sofa #3** across the four views. The shading comes from estimated depth. The colors and numbers identify selected object tracks. The same IDs appear in the graph below.

![Four shaded surface reconstructions showing a pillow and sofa tracked across views, a small table, a laptop and a desk](assets/readme/reconstruction.png)

![Six directed predictions with object IDs, relation labels and scores](assets/readme/predictions.svg)

E1 produced **62 tracks**, **3,782 ordered pairs** and **306 positive labels on 298 pairs**. The arrows show six selected predictions. Scores are sigmoid outputs for individual predicates. A track can cover just part of an object, and the same physical object can receive several IDs. This example illustrates inference and does not contribute to the benchmark scores below.

## Quick start

Set up the [two Python environments](#installation), the [E1 checkpoint and frozen vision models](#weights). Run the commands from the repository root.

Place **at least two overlapping photos of one static room** in `data/showroom/`, or pass another folder with `cv.input_path`. Move the camera between shots and include a visible floor for scale and orientation. Images are read in filename order with EXIF rotation applied. Supported extensions are JPG, JPEG, PNG, WebP, BMP and TIFF. The pipeline uses every supplied view.

<details>
<summary>Prepare the four example inputs from a local 3RScan copy</summary>

The example uses [3RScan](https://waldjohannau.github.io/RIO/) by Wald et al., *RIO: 3D Object Instance Re-Localization in Changing Indoor Environments*, ICCV 2019. Obtain the scan through the project under its [terms of use](https://forms.gle/NvL5dvB4tSFrHfQH6). The repository contains model visualizations only. The original RGB files stay local.

Place the scan archive at `data/3rscan/e3004a81-9f2a-2778-874e-fa76b0e67096/sequence.zip`. Run the following in the controller environment **before** creating `data/showroom/`. This reads only the four color frames, rotates them upright and fits the model grid.

```python
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

scene = "e3004a81-9f2a-2778-874e-fa76b0e67096"
out = Path("data/showroom")
with ZipFile(Path("data/3rscan") / scene / "sequence.zip") as archive:
    out.mkdir(parents=True, exist_ok=False)
    for index in (104, 145, 248, 277):
        key = f"frame-{index:06d}"
        with Image.open(BytesIO(archive.read(key + ".color.jpg"))) as raw:
            rgb = raw.convert("RGB").transpose(Image.Transpose.ROTATE_270)
            rgb.resize((280, 504), Image.Resampling.LANCZOS).save(out / f"{key}.png")
```

</details>

### Command line

```bash
export CUDA_VISIBLE_DEVICES=0
unset MVSG_RUN_DIR
py=cache/envs/taglist-sam/bin/python
"$py" scripts/gnn.py cv.input_path=data/showroom output_dir=outputs/showroom
"$py" -m src.visualization.graph outputs/showroom
```

Open **`outputs/showroom/scene.html`** locally to browse the RGB frames, select objects and inspect predicted relations. The viewer embeds the photographs. Keep it private for personal scenes and respect the dataset terms when sharing results.

Each prediction needs a fresh output directory under the project. Omit `output_dir` for a timestamped path. A configured `MVSG_RUN_DIR` takes precedence. The viewer also writes a new file each time, so use `--output` to choose another HTML filename.

### Python

Run in the controller environment from the project root. This repeats the same prediction in a separate directory.

```python
from src.inference import predict_folder

graph = predict_folder("data/showroom", "outputs/showroom-python")
print(len(graph["nodes"]), len(graph["edges"]))
labels = {node["id"]: node["label"] for node in graph["nodes"]}
for edge in graph["edges"]:
    if edge["relations"]:
        print(labels[edge["source"]], edge["relations"], labels[edge["target"]])
        break
```

The [Python API](src/inference.py) takes paths as its first two arguments. Additional Hydra overrides work as in [the CLI](scripts/gnn.py), for example `overrides=("cv.scene_id=kitchen",)`.

| Output inside the run directory | Contents |
| --- | --- |
| `graph.json` | Model and input hashes, class predictions, track observations, scores and accepted predicates |
| `cv/<scene>/` | Prepared frames, jointly estimated geometry, SAM masks and per-track reconstructions |
| `metric.npz`, `alignment.json`, `aligned.npz` | Metric depth and alignment evidence for reconstructed objects |
| `features.npz`, `features.json` | Graph tensors and a receipt binding them to the inputs and code |
| `manifest.json` | Resolved settings, source hashes, checkpoint, timings and completion or failure status |

An empty `edge["relations"]` means that no score reached its predicate cutoff. Count positive pairs separately from labels. Node IDs are local to the reconstruction. A frame's mask index is only meaningful together with its frame key.

## Installation

The verified server used Python 3.11.15 and NVIDIA A100 80 GB GPUs. One visible GPU suffices for the examples. The controller runs the GNN, DINOv2 and SAM 3. Separate DA3 workers keep their NumPy and OmegaConf versions independent. These are setup commands for a **new** environment. The integration checks used the existing environments.

```bash
mkdir -p cache/envs cache/models/gnn
python3.11 -m venv cache/envs/taglist-sam
python3.11 -m venv .venv
py=cache/envs/taglist-sam/bin/python
for interpreter in "$py" .venv/bin/python; do
  "$interpreter" -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
done

"$py" -m pip install hydra-core==1.3.2 omegaconf==2.3.1 \
  transformers==5.3.0 numpy==2.4.6 scipy==1.17.1 Pillow==13.0.0 \
  PyYAML==6.0.4 einops==0.8.2 safetensors==0.8.0 huggingface-hub==1.33.0

.venv/bin/python -m pip install numpy==1.26.4 omegaconf==2.4.0 \
  huggingface-hub==0.36.2 opencv-python==4.11.0.86 xformers==0.0.32.post2 \
  moviepy==1.0.3 open3d==0.20.0 \
  "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

Check both interpreters before downloading the models. The DA3 import may warn about optional Gaussian splatting. The pipeline uses depth and camera estimates only.

```bash
"$py" -c 'import torch, hydra; from transformers import Sam3Model, Sam3Processor; print(torch.__version__, torch.cuda.is_available())'
.venv/bin/python -c 'from depth_anything_3.api import DepthAnything3; print("DA3 OK")'
```

The CUDA check should print `2.8.0+cu128 True`. Override `cv.sam_python` and `cv.da3_python` for alternative interpreter locations.

## Weights

### E1 graph model

The **MVSG inference bundle** includes `cache/models/gnn/mvsg-e1.pt`. The Git checkout excludes weights. For a source-only checkout, obtain the file from the project owner. There is no public checkpoint URL. The original E1 `best.pt` is byte-identical and can be copied to the same destination.

```bash
sha256sum cache/models/gnn/mvsg-e1.pt
```

Expected SHA-256 is `912c7ddae82b837c6f903491df840d746fec61b988bfaa7876fbecd56f096e43`.

The [single inference config](configs/predict.yaml) pairs the released RSN weights (E1, seed 42, epoch 39) with eight calibrated RGB thresholds. The loader verifies the checkpoint and calibration before starting perception. You can override `checkpoint` with another project-local path to the same file. Use a regular file without symlinks.

### Frozen vision models

The pipeline loads local files. Keep the directory names below because the locked protocol includes the metric model path. Accept the applicable model terms before fetching the weights, including access to [SAM 3](https://huggingface.co/facebook/sam3). For gated files use an already authenticated Hugging Face account.

| Component | Pinned source | Destination under `cache/models/` |
| --- | --- | --- |
| Joint depth and cameras | [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) | `DA3-GIANT-1.1/` |
| Instance masks and tokenizer | [SAM 3](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7) | `sam3-transformers/` |
| Metric scale | [DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/4010e39f3634a45bc60553321fb49fb760bd594e) | `gnn/metric/` |
| Appearance encoder | [DINOv2 code](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) and [ViT-L/14 with registers](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth) | `gnn/dinov2-<revision>/` and `gnn/dinov2_vitl14_reg4_pretrain.pth` |

<details>
<summary>Fetch the pinned vision files on a fresh machine</summary>

```bash
hf=cache/envs/taglist-sam/bin/hf
"$hf" download depth-anything/DA3-GIANT-1.1 config.json model.safetensors \
  --revision 72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19 --local-dir cache/models/DA3-GIANT-1.1
"$hf" download depth-anything/DA3METRIC-LARGE config.json model.safetensors \
  --revision 4010e39f3634a45bc60553321fb49fb760bd594e --local-dir cache/models/gnn/metric
"$hf" download facebook/sam3 config.json model.safetensors merges.txt processor_config.json \
  special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json \
  --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir cache/models/sam3-transformers
rev=7764ea0f912e53c92e82eb78a2a1631e92725fc8
git clone https://github.com/facebookresearch/dinov2.git "cache/models/gnn/dinov2-$rev"
git -C "cache/models/gnn/dinov2-$rev" checkout --detach "$rev"
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth \
  -o cache/models/gnn/dinov2_vitl14_reg4_pretrain.pth
```

</details>

## Method

```mermaid
flowchart LR
  I[RGB views] --> D[DA3 depth and cameras]
  I --> S[SAM 3 masks]
  D --> F[Backprojection and voxel association]
  S --> F
  I --> M[DA3Metric]
  M --> A[Scale and floor alignment]
  F --> A
  A --> G[PointNet and 3D boxes]
  F --> V[Masked DINOv2 crops]
  G --> N[RSN graph network]
  V --> N
  N --> O[Objects and directed relations]
```

1. **Estimate geometry and instances.** DA3 jointly estimates intrinsics, poses and camera-axis depth on a common RGB grid. SAM 3 uses a [fixed vocabulary of indoor nouns](configs/predict.yaml). The 59 prompts propose masks. The graph model has a separate vocabulary of 160 object classes.
2. **Associate across views.** Backproject valid pixels with camera-Z depth and the estimated intrinsics. Apply `T_world_from_camera` to move points into a shared reconstruction. The A0 baseline associates masks by voxel overlap and keeps their frame and mask IDs. Equal frame-local indices imply no correspondence.
3. **Estimate metric coordinates.** Convert standalone DA3Metric predictions using the mean estimated focal length in pixels divided by 300. Estimate a robust scale against joint depth, fit the floor plane and rotate its normal toward +Z. [Alignment checks](src/graph/alignment.py) reject weak or contradictory evidence. The RGB path never fills gaps with annotated poses or depth.
4. **Encode each track.** Sample 512 normalized points and aggregate masked DINOv2 patch features across the available crops. The model accepts `points [N, 3, 512]`, `visual [N, 1024]` and `boxes [N, 7]` in that order. Each oriented box stores its center and dimensions in metres and its yaw in radians.
5. **Predict the graph.** The [RSN model](src/models/mvsg.py) combines appearance, PointNet features and pair geometry in two rounds of message passing. It predicts one object class per node and eight independent sigmoid scores for each of the `N × (N − 1)` ordered pairs. A pair may have multiple predicates. The scorer retains both directions and applies each cutoff independently.

**Reading a failure.** Inspect `manifest.json`, then the frames, valid depth, masks, tracks and alignment evidence before interpreting relation scores. A floor that is invisible or nearly edge-on can prevent alignment. For a new room, capture overlapping views with more floor area.

## Results

The original comparison used four views per scan from an internal room-disjoint split of the 3RScan training phase (308 train, 38 validation and 39 test rooms). **E1** was selected on RGB validation using a 0.010 simplicity margin. The table shows macro-F1 over eight predicates, averaged over three seeds for learned models. The released checkpoint uses seed 42.

| Predictor | RGB validation | Test, all 121 scans | Test, matched pairs |
| --- | ---: | ---: | ---: |
| Fixed geometric rules | 0.0095 | 0.0087 | 0.0749 |
| Pairwise MLP, four views | 0.0668 ± 0.0024 | 0.0566 ± 0.0016 | 0.3915 ± 0.0156 |
| **E1 · deployed RSN** | **0.0691 ± 0.0013** | **0.0593 ± 0.0032** | **0.3914 ± 0.0259** |
| E2-4 · four-view RSN | 0.0715 ± 0.0010 | 0.0612 ± 0.0028 | 0.4028 ± 0.0155 |
| E4 · additional RGB supervision and consistency | 0.0716 ± 0.0014 | 0.0645 ± 0.0034 | 0.3910 ± 0.0168 |

Only **1,085 of 7,372** reference relations had both objects matched (14.72%). Of the 121 test scans, 75 produced graphs, 44 failed geometry checks and 2 lacked four views. Failures count as missed positives in the all-scan metric. The matched column isolates the subset where both objects were available.

![Paired differences in test macro-F1 across 39 rooms](assets/readme/comparisons.svg)

E1 improved on rules by **0.050651** with a paired 95% room bootstrap interval of **[0.036384, 0.061578]**. The four-view RSN advantage over the pairwise MLP was 0.004680, below the practical margin. In the figure, E2 uses variable view counts, E3 adds RGB supervision to E2-4, and E4 adds feature consistency. These historical comparisons describe the released model's context. Only E1 is included in the pipeline.

## Directory structure

```text
.
├── assets/readme/          Reconstruction, predicted graph and comparison plot
├── configs/predict.yaml    Model paths, RGB thresholds and geometry settings
├── scripts/gnn.py          Command-line entry point
├── src/
│   ├── inference.py        Python API and runtime setup
│   ├── artifacts.py        File hashes and metadata
│   ├── perception/         Depth, cameras, masks and cross-view association
│   ├── graph/              Metric alignment, object features and graph export
│   ├── models/             Released RSN architecture and attribution
│   └── visualization/      Offline HTML viewer
├── tests/                  Inference and geometry checks
├── cache/                  Local model files and Python environments
├── data/                   Local input photos
└── outputs/                Local predictions
```

Run `"$py" -m unittest discover -s tests -v` in the controller environment to check the inference code without a dataset or GPU. The contents of `cache/`, `data/` and `outputs/` stay out of Git apart from empty directory placeholders.

See [NOTICE](src/models/NOTICE.md) and [LICENSE](src/models/LICENSE) for model attribution. Pretrained model and dataset terms apply separately.

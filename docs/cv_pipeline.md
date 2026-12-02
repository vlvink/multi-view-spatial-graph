# RGB to object point clouds

The pipeline takes RGB views of one static room. SAM 3 segments instances per
view with the same 59 indoor terms. DA3-Giant 1.1 jointly estimates intrinsics,
camera poses and camera-axis depth. A0 associates observations across views on a
scene-wide voxel grid. Each output track represents a candidate object instance
and can contain a single observation.

## Run on a 3RScan capture

From the project root on the configured GPU server, run:

```bash
scan=8e0f1c28-9e28-2339-8584-ff06ff93c341
CUDA_VISIBLE_DEVICES=0 cache/envs/taglist-sam/bin/python scripts/cv_pipeline.py \
    input_kind=scan input_path="data/cv_pipeline_3rscan/$scan" \
    output_dir=outputs/cv_pipeline
```

The directory name is the scan UUID. The loader downloads the original
`sequence.zip` from the pinned 3RScan Hugging Face mirror when needed and checks
the archive against its published hash and size. Eight evenly spaced RGB frames
are used by default. Rendering can use additional RGB frames from the capture.
Only the selected eight views contribute masks, camera estimates and points.
Use `download_if_missing=false` for offline operation with a verified archive.

## Run on photographs

```bash
CUDA_VISIBLE_DEVICES=0 cache/envs/taglist-sam/bin/python scripts/cv_pipeline.py \
    input_kind=photos input_path=/path/to/room/photos scene_id=my-room \
    output_dir=outputs/cv_pipeline
```

Use two or more RGB photographs of the same static scene. The photo path uses
all supported images in filename order, respects EXIF orientation, and records
the mapping to source files. Overlap between views allows repeated observations
of an object to merge. The models infer geometry directly from RGB.

Both entry points use Hydra. The defaults are in `configs/cv_pipeline.yaml`
and `configs/taglist.yaml`. The control process requires Hydra, NumPy, SciPy
and Pillow. The `da3_python` and `sam_python` settings identify the two
existing model environments. The `da3` and `sam` settings point to local
checkpoint directories. `CUDA_VISIBLE_DEVICES` selects the physical GPU,
with logical device `cuda:0`. Use a fresh output directory for another
configuration. If set, `MVSG_RUN_DIR` takes precedence over `output_dir`.

## Read an object

```python
import json
from pathlib import Path

import numpy as np

room = Path("outputs/cv_pipeline/8e0f1c28-9e28-2339-8584-ff06ff93c341")
nodes = json.loads((room / "nodes.json").read_text())
with np.load(room / "clouds.npz", allow_pickle=False) as clouds:
    for node in nodes["nodes"]:
        xyz = clouds[f"track_{node['track']}"]
        assert xyz.shape == (node["points"], 3)
        print(node["track"], xyz.shape, node["observations"][0]["frame"])
```

`xyz` contains float32 voxel centers on the shared DA3 world grid in arbitrary
scene units. Preserving these coordinates retains relative object position for a
downstream relation model. Observations identify the input photo, mask index,
SAM prompt and score. Masks with no valid depth have entries under `failed`.
Structural surfaces can each form a node. Different tracks may represent
fragments of the same physical object.

## Inspect the geometry and animations

- `frames/` holds the RGB inputs. `geometry/geometry.npz` holds
  `depth[V,H,W]`, `valid[V,H,W]`, `K[V,3,3]` and
  `T_world_from_camera[V,4,4]`.
- `fixed/masks/` holds binary masks packed along the width axis and the
  per-view detections. `manifest.json` in the scene root identifies sources,
  configuration, stage artifacts, checksums and output counts.
- `visuals/capture-to-cloud.gif` follows the RGB capture and shows the
  object clouds being assembled from the selected views.
  `visuals/object-orbit.gif` inspects an individual track and its source
  observations. The orbit camera is a visualization camera.

To check the recorded RGB hashes, mask assignments, all reconstructed XYZ
values and the GIF frames on an exported scene, run:

```bash
.venv/bin/python -m src.perception.verify "outputs/cv_pipeline/$scan" --visuals
```

To render a different track from an existing inference, run:

```bash
.venv/bin/python -m src.perception.visualize "outputs/cv_pipeline/$scan" \
    --sequence "data/cv_pipeline_3rscan/$scan/sequence.zip" \
    --detail-track 0 --destination "outputs/cv_pipeline/$scan/track-0"
```

The capture GIF displays real RGB between the eight selected inputs and
interpolates the viewing pose between their DA3 camera estimates. The mask
panel holds the last actual input and the cloud gains points only when a
new input enters the reconstruction. A folder of unrelated snapshots uses
the supplied views without an interpolated flight.

For pixel $(u,v)$, the lift is
`p_camera = depth[v,u] * inv(K) @ [u,v,1]`, followed by
`T_world_from_camera`. The shared voxel width is 2% of the median valid
depth. A0 uses the smaller directional fraction of occupied cells with a
neighbor within one voxel diagonal. The acceptance threshold is 0.25.
An observation can join at most one track, with at most one mask from each
view per track. The output cloud is the union of occupied cells in that track.

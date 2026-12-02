# Multi-View Spatial Graph

Spatial relation prediction from sparse RGB observations.

![Conceptual illustration of sparse RGB views, an object-centric scene representation, and a spatial relation graph.](assets/readme/spatial_graph_overview.jpg)

*Conceptual illustration from Figure 2 in the research proposal; not an experimental result.*

## Overview

<!-- Describe the research question, scope, and expected contributions. -->

## Setup

<!-- Add environment requirements and installation instructions. -->

## Data

<!-- Describe datasets, access instructions, and local path configuration. -->

## Usage

The [RGB perception guide](docs/cv_pipeline.md) covers running frozen SAM 3
and Depth Anything 3 on a photo folder or a 3RScan capture, exporting
per-instance point clouds and rendering animated walkthroughs.

## Experiments and Results

<!-- Document the evaluation protocol, baselines, and verified results. -->

## Repository Structure

- `configs/`: experiment configuration.
- `src/`: reusable pipeline and model code.
- `scripts/`: task entry points.
- `tests/`: correctness checks.
- `notebooks/`: exploration and qualitative analysis.
- `assets/readme/`: version-controlled images used by this README.
- `data/` and `outputs/`: local data and generated artifacts, excluded from Git.

## References

<!-- Add relevant papers and citation information. -->

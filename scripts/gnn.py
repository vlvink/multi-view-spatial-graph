"""Predict a spatial scene graph from an RGB photo folder."""

from pathlib import Path
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference import run_prediction


@hydra.main(version_base="1.3", config_path="../configs", config_name="predict")
def main(config: DictConfig) -> None:
    settings = OmegaConf.to_container(
        config, resolve=True, throw_on_missing=True
    )
    path, graph = run_prediction(settings)
    print(
        path,
        len(graph["nodes"]), "nodes,",
        len(graph["edges"]), "directed pairs,",
        sum(len(edge["relations"]) for edge in graph["edges"]), "labels",
    )


if __name__ == "__main__":
    main()

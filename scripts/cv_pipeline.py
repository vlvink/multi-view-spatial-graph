"""Hydra entry point for RGB scene perception and object-cloud export."""

from pathlib import Path
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.perception.pipeline import run_scene


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="cv_pipeline"
)
def main(config: DictConfig) -> None:
    """Resolve the scene configuration and print the output directory."""
    print(run_scene(OmegaConf.to_container(config, resolve=True)), flush=True)


if __name__ == "__main__":
    main()

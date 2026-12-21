"""Public photo inference API. Run from the repository root."""

import os
from pathlib import Path


def configure_runtime(runtime_cache: str) -> None:
    """Set local worker paths before importing the model stack."""
    cache = Path(runtime_cache).resolve()
    if not cache.is_relative_to(Path.cwd().resolve()):
        raise ValueError("runtime_cache must stay inside the project")
    for name in (
        "TMPDIR",
        "HF_HOME",
        "TORCH_HOME",
        "XDG_CACHE_HOME",
        "MPLCONFIGDIR",
        "CUDA_CACHE_PATH",
    ):
        path = cache / name.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["XFORMERS_DISABLED"] = "1"


def predict_folder(
    photos: str | Path,
    output_dir: str | Path,
    *,
    overrides: tuple[str, ...] = (),
) -> dict:
    """Reconstruct a scene and return its trained graph, including empty pairs.

    Supply a fresh project-local output directory for the graph and receipts.
    The same Hydra overrides as configs/predict.yaml select the model paths and GPU.
    """
    import hydra
    from omegaconf import OmegaConf

    with hydra.initialize_config_dir(
        version_base="1.3", config_dir=str(Path("configs").resolve())
    ):
        cfg = hydra.compose(config_name="predict", overrides=list(overrides))
        cfg.cv.input_path = str(Path(photos).expanduser())
        cfg.output_dir = str(output_dir)
        settings = OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )
    return run_prediction(settings)[1]


def run_prediction(settings: dict) -> tuple[Path, dict]:
    """Use one execution path for the CLI and the Python API."""
    configure_runtime(settings["runtime_cache"])

    from src.graph import pipeline
    from src.artifacts import read_json

    path = pipeline.run(settings) / "graph.json"
    return path, read_json(path)

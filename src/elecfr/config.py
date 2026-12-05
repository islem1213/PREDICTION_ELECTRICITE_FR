"""Load the central YAML configuration and resolve project paths."""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
RESULTS_DIR = ROOT / "results"


@lru_cache(maxsize=1)
def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path(key: str) -> Path:
    """Absolute path of a directory declared in the `data` section (e.g. 'raw_dir')."""
    p = ROOT / load_config()["data"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int | None = None) -> int:
    seed = load_config()["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - global seed for libraries using the legacy RNG
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed

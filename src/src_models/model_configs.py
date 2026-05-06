# models_presets.py
import os
import yaml
from pathlib import Path
from dataclasses import replace

import src_models.models as models_mod
from src_utils.settings import ROOT_DIR

CONFIG_PATH = os.path.join(ROOT_DIR, "config", "model_configs.yaml")

with open(CONFIG_PATH, "r") as f:
    _PRESETS = yaml.safe_load(f)

VALID_MODEL_NAMES = tuple(_PRESETS.keys())

def get_model_cfg(name: str, *, batch_size: int | None = None) -> models_mod.ModelCfg:
    if name not in _PRESETS:
        raise KeyError(f"Unknown model preset: {name}. Valid options: {', '.join(VALID_MODEL_NAMES)}")
    params = _PRESETS[name]
    cfg = models_mod.ModelCfg(**params)
    if batch_size is not None:
        cfg = replace(cfg, batch_size=batch_size)
    if cfg.loss_name not in {"mse", "quantile", "physics_hybrid", "da_ce"}:
        raise ValueError(
            f"Invalid loss_name in config: {cfg.loss_name}. Must be one of 'mse', 'quantile', 'physics_hybrid', or 'da_ce'."
        )
    return cfg

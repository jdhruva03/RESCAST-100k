
import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default Model Config
from src_models.model_cfg import ModelCfg

# Models
from src_models.baseline_lstm import BaselineLSTM
from src_models.robust_enc_dec_lstm import RobustEncDecLSTM
from src_models.robust_concat_transformer import RobustEncDecTransformer
from src_models.tsl_forecasting_adapters import build_tsl_forecasting_adapter


# from src_models.xgboost import XGBoostForecaster


def build_model(model_name: str,
                model_cfg: ModelCfg,
                # --- Args for Simple/EnergyTransformer ---
                n_enc_in: int,
                n_fut_in: int,
                # --- Shared/Static Args ---
                n_house: int,        # d_stat for SQ-CFT
                # --- New Args  ---
                d_exo: int,          # Num weather features
                d_ctrl: int,         # Num control features
                ctx_len: int,        # Context length (L)
                pred_len: int,       # Prediction length (H)
                patch_len: int,      # Patch length (p)
                # --- Transformer HParams ---
                d_model: int,
                nhead: int,
                enc_layers: int,
                dec_layers: int,
                dim_feedforward: int,
                dropout: float
                ) -> nn.Module:
    """
    Builds a PyTorch model module from a name and configuration.

    n_enc_in = 1 + W + H  (prev_target + prev_weather + prev_hvac)
    n_fut_in = W + H      (fut_weather + fut_hvac)

    W = d_exo
    H = d_ctrl
    n_house = d_stat
    """

    # CONVERTS THE NAME TO LOWER CASE
    name = model_name.lower()
    cfg = model_cfg

    print(f"Building model: {model_name} with config: {cfg}")

    if (
        name.startswith("robust_timexer")
        or name.startswith("robust_tsmixer")
        or name in {"timexer", "tsmixer", "patchtst", "autoformer", "fedformer", "nonstationary_transformer"}
    ):
        # Time-Series-Library backbones wrapped with the project's forecasting input/output contract.
        return build_tsl_forecasting_adapter(
            model_name=name,
            cfg=cfg,
            n_enc_in=n_enc_in,
            n_fut_in=n_fut_in,
            n_house=n_house,
            ctx_len=ctx_len,
            pred_len=pred_len,
        )
    # ==============================================================================
    # Local Models (not based on Time-Series-Library backbones)
    # ==============================================================================
    elif name.startswith("robust_concat_transformer"):
        # Robust encoder-only model that uses masking to handle missing sensors.
        print(f"Building RobustEncDecTransformer model with loss type: {cfg.loss_name}...")
        return RobustEncDecTransformer(n_enc_in, n_fut_in, n_house, cfg)
    elif name in {"robust_lstm", "robust_lstm_unmasked"}:
        print(f"Building RobustEncDecLSTM model with loss type: {cfg.loss_name}...")
        return RobustEncDecLSTM(n_enc_in, n_fut_in, n_house, cfg=cfg, d_model=d_model, dropout=dropout,
                                n_enc_layers=enc_layers, n_dec_layers=dec_layers)
    elif name in {"baseline_lstm", "baseline_lstm_quantile"}:
        # Baseline LSTM model
        print(f"Building BaselineLSTM model with loss type: {cfg.loss_name}...")
        baseline_lstm_input_size = 1 + 3 + 2 # Prev target + out_temp, diffuse solar rad, direct solar rad + HVAC setpoint (heating and cooling)
        baseline_lstm_output_size = pred_len # Output horizon length
        return BaselineLSTM(n_enc_in=baseline_lstm_input_size, n_fut_out=baseline_lstm_output_size,
                            cfg=cfg,
                            d_hidden=d_model, dropout=dropout)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

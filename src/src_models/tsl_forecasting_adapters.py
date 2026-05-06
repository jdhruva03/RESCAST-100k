import importlib
import os
import sys
from functools import lru_cache
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn

from src_models.model_cfg import ModelCfg
from src_utils.settings import ROOT_DIR


_TSL_ROOT = os.path.join(ROOT_DIR, "Time-Series-Library")
_STANDARD_ROBUST_TIMEXER_PRESETS = {"robust_timexer", "robust_timexer_unmasked"}
_STANDARD_ROBUST_TSMIXER_PRESETS = {"robust_tsmixer", "robust_tsmixer_unmasked"}


def _ensure_tsl_path() -> None:
    if not os.path.isdir(_TSL_ROOT):
        raise FileNotFoundError(f"Time-Series-Library directory not found at: {_TSL_ROOT}")
    if _TSL_ROOT not in sys.path:
        sys.path.insert(0, _TSL_ROOT)


def _uses_standard_timexer_backbone(model_name: str) -> bool:
    return model_name in _STANDARD_ROBUST_TIMEXER_PRESETS


def _uses_standard_robust_fill_flow(model_name: str) -> bool:
    return (
        model_name in _STANDARD_ROBUST_TIMEXER_PRESETS
        or model_name in _STANDARD_ROBUST_TSMIXER_PRESETS
    )


@lru_cache(maxsize=8)
def _load_tsl_model_class(model_name: str):
    _ensure_tsl_path()
    module_name_map = {
        "timexer": "TimeXer",
        "tsmixer": "TSMixer",
        "patchtst": "PatchTST",
        "autoformer": "Autoformer",
        "fedformer": "FEDformer",
        "nonstationary_transformer": "Nonstationary_Transformer",
    }
    if _uses_standard_timexer_backbone(model_name):
        module_name = "TimeXer"
    elif model_name in _STANDARD_ROBUST_TSMIXER_PRESETS:
        module_name = "TSMixer"
    elif model_name.startswith("robust_timexer"):
        module_name = "RobustTimeXer"
    elif model_name in module_name_map:
        module_name = module_name_map[model_name]
    else:
        raise ValueError(f"Unsupported TSL model name: {model_name}")
    module = importlib.import_module(f"models.{module_name}")
    if not hasattr(module, "Model"):
        raise AttributeError(f"models.{module_name} does not expose `Model`.")
    return module.Model


def _make_tsl_cfg(
    cfg: ModelCfg,
    *,
    seq_len: int,
    pred_len: int,
    enc_in: int,
) -> SimpleNamespace:
    patch_len = max(1, int(cfg.patch_len))
    return SimpleNamespace(
        task_name="long_term_forecast",
        activation="gelu",
        embed="timeF",
        freq="h",
        factor=1,
        moving_avg=25,
        use_norm=1,
        features="M",
        seq_len=int(seq_len),
        label_len=int(min(pred_len, seq_len)),
        pred_len=int(pred_len),
        enc_in=int(enc_in),
        dec_in=int(enc_in),
        c_out=int(enc_in),
        d_model=int(cfg.d_model),
        n_heads=int(cfg.nhead),
        e_layers=int(cfg.enc_layers),
        d_layers=int(cfg.dec_layers),
        d_ff=int(cfg.dim_feedforward),
        dropout=float(cfg.dropout),
        patch_len=patch_len,
        model_name=str(cfg.model_name).lower(),
        p_hidden_dims=[128, 128],
        p_hidden_layers=2,
    )


def _build_tsl_backbone(
    model_name: str,
    tsl_cfg: SimpleNamespace,
) -> nn.Module:
    model_cls = _load_tsl_model_class(model_name)
    if model_name == "patchtst":
        patch_len = max(1, int(tsl_cfg.patch_len))
        stride = max(1, patch_len // 2)
        return model_cls(tsl_cfg, patch_len=patch_len, stride=stride)
    return model_cls(tsl_cfg)


class TSLForecastingAdapter(nn.Module):
    def __init__(
        self,
        *,
        model_name: str,
        cfg: ModelCfg,
        n_enc_in: int,
        n_fut_in: int,
        n_house: int,
        ctx_len: int,
        pred_len: int,
    ):
        super().__init__()
        self.model_name = str(model_name).lower()
        self.pred_len = int(pred_len)
        self.label_len = int(min(pred_len, ctx_len))
        if self.model_name == "fedformer":
            self.label_len = max(1, int(ctx_len // 2))
        self.loss_name = str(cfg.loss_name)
        self.is_robust_timexer = self.model_name.startswith("robust_timexer")
        self.is_robust_tsmixer = self.model_name.startswith("robust_tsmixer")
        self.uses_standard_robust_timexer_flow = _uses_standard_timexer_backbone(self.model_name)
        self.uses_standard_robust_fill_flow = _uses_standard_robust_fill_flow(self.model_name)
        self.uses_custom_robust_timexer_backbone = self.is_robust_timexer and not self.uses_standard_robust_timexer_flow
        self.disable_house_properties = self.model_name == "robust_timexer_hp_ablation"
        self.use_mask_augmentation = "_unmasked" not in self.model_name
        self.nan_fill_value = float(getattr(cfg, "nan_fill_value", -1.0))

        tsl_cfg = _make_tsl_cfg(
            cfg,
            seq_len=ctx_len,
            pred_len=pred_len,
            enc_in=n_enc_in,
        )
        tsl_cfg.model_name = self.model_name
        tsl_cfg.label_len = self.label_len
        tsl_cfg.loss_name = self.loss_name
        tsl_cfg.quantiles = list(getattr(cfg, "quantiles", []))
        tsl_cfg.residual_connection = bool(getattr(cfg, "residual_connection", False))
        tsl_cfg.use_endogenous_house_path = bool(getattr(cfg, "use_endogenous_house_path", False))
        tsl_cfg.n_fut_in = int(n_fut_in)
        tsl_cfg.n_house = 0 if self.disable_house_properties else int(n_house)
        tsl_cfg.disable_house_path = bool(self.disable_house_properties)
        self.backbone = _build_tsl_backbone(self.model_name, tsl_cfg)

        if self.uses_custom_robust_timexer_backbone:
            # RobustTimeXer manages its own point/quantile output heads internally.
            self.output_head = None
        elif self.loss_name == "quantile":
            self.output_head = nn.Linear(1, len(cfg.quantiles))
        elif self.loss_name == "da_ce":
            out_dim = int(getattr(cfg, "da_ce_num_bins", 0))
            if out_dim <= 0:
                raise ValueError("DA-CE requires cfg.da_ce_num_bins > 0 before model build.")
            self.output_head = nn.Linear(1, out_dim)
        else:
            self.output_head = None

    def _nan_to_num_with_missing_mask(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        observed = torch.isfinite(x)
        filled = torch.where(observed, x, torch.zeros_like(x))
        missing_mask = torch.where(
            observed,
            torch.zeros_like(x),
            -torch.ones_like(x),
        )
        return filled, missing_mask

    def _fill_non_finite(self, x: torch.Tensor) -> torch.Tensor:
        fill_value = torch.full_like(x, self.nan_fill_value)
        return torch.where(torch.isfinite(x), x, fill_value)

    def _build_encoder_input(
        self,
        prev_target: torch.Tensor,
        prev_weather: torch.Tensor,
        prev_hvac_setpoint: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([prev_weather, prev_hvac_setpoint, prev_target.unsqueeze(-1)], dim=-1)

    def _build_decoder_input(
        self,
        x_enc: torch.Tensor,
        fut_weather: torch.Tensor,
        fut_hvac_setpoint: torch.Tensor,
    ) -> torch.Tensor:
        target_pad = torch.zeros(
            (x_enc.size(0), self.pred_len, 1),
            device=x_enc.device,
            dtype=x_enc.dtype,
        )
        future_known = torch.cat([fut_weather, fut_hvac_setpoint, target_pad], dim=-1)
        if self.model_name in {"autoformer", "fedformer"}:
            dec_label = x_enc[:, -self.label_len:, :]
            return torch.cat([dec_label, future_known], dim=1)
        return future_known

    def forward(
        self,
        prev_target: torch.Tensor,
        prev_weather: torch.Tensor,
        prev_hvac_setpoint: torch.Tensor,
        fut_weather: torch.Tensor,
        fut_hvac_setpoint: torch.Tensor,
        house_properties: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.uses_custom_robust_timexer_backbone:
            if self.disable_house_properties:
                house_properties = None

            prev_weather_filled, prev_weather_mask = self._nan_to_num_with_missing_mask(prev_weather)
            prev_hvac_filled, prev_hvac_mask = self._nan_to_num_with_missing_mask(prev_hvac_setpoint)
            fut_weather_filled, fut_weather_mask = self._nan_to_num_with_missing_mask(fut_weather)
            fut_hvac_filled, fut_hvac_mask = self._nan_to_num_with_missing_mask(fut_hvac_setpoint)

            exog_mask = torch.cat(
                [
                    torch.cat([prev_weather_mask, prev_hvac_mask], dim=-1),
                    torch.cat([fut_weather_mask, fut_hvac_mask], dim=-1),
                ],
                dim=1,
            )
            if not self.use_mask_augmentation:
                exog_mask = torch.zeros_like(exog_mask)

            house_mask = None
            if house_properties is not None:
                house_properties, house_mask = self._nan_to_num_with_missing_mask(house_properties)
                if not self.use_mask_augmentation:
                    house_mask = torch.zeros_like(house_mask)

            return self.backbone(
                prev_target,
                prev_weather_filled,
                prev_hvac_filled,
                fut_weather_filled,
                fut_hvac_filled,
                house_properties,
                exog_mask=exog_mask,
                house_mask=house_mask,
            )

        if self.uses_standard_robust_fill_flow:
            prev_target = self._fill_non_finite(prev_target)
            prev_weather = self._fill_non_finite(prev_weather)
            prev_hvac_setpoint = self._fill_non_finite(prev_hvac_setpoint)
            fut_weather = self._fill_non_finite(fut_weather)
            fut_hvac_setpoint = self._fill_non_finite(fut_hvac_setpoint)
            if house_properties is not None:
                house_properties = self._fill_non_finite(house_properties)

        _ = house_properties  # Explicitly ignored for classic TSL backbones.

        x_enc = self._build_encoder_input(prev_target, prev_weather, prev_hvac_setpoint)
        x_dec = self._build_decoder_input(x_enc, fut_weather, fut_hvac_setpoint)

        preds = self.backbone(x_enc, None, x_dec, None)
        target_preds = preds[:, -self.pred_len:, -1]

        if self.output_head is None:
            return target_preds
        return self.output_head(target_preds.unsqueeze(-1))


def build_tsl_forecasting_adapter(
    *,
    model_name: str,
    cfg: ModelCfg,
    n_enc_in: int,
    n_fut_in: int,
    n_house: int,
    ctx_len: int,
    pred_len: int,
) -> nn.Module:
    return TSLForecastingAdapter(
        model_name=model_name,
        cfg=cfg,
        n_enc_in=n_enc_in,
        n_fut_in=n_fut_in,
        n_house=n_house,
        ctx_len=ctx_len,
        pred_len=pred_len,
    )

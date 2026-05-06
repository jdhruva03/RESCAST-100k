import os
import time
import numpy as np
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Any, Dict, Optional, Sequence
from torch.backends import cuda as cuda_backend

from src_models.models import build_model
from src_models.model_cfg import ModelCfg

from src_tvt.metrics import (
    mse,
    mae,
    rmse,
    nrmse,
    mape,
    mase,
    r2_score,
    crps_from_quantiles,
    crps_from_discrete_logits,
    per_sample_absolute_error,
    per_sample_crps_from_discrete_logits,
    per_sample_crps_from_quantiles,
    per_sample_mase,
    per_sample_squared_error,
    per_sample_target_mean,
    winsorize_per_sample,
)
from src_tvt.losses import (
    QuantileLoss,
    DistanceAwareCrossEntropyLoss,
    build_da_ce_bin_centers,
    decode_da_ce_logits_to_point,
    pick_point_from_quantiles,
)
from src_tvt.xgboost_flow import train_xgboost_flow

from src_utils.settings import ROOT_DIR

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")  # PyTorch 2.x

ROBUST_EVAL_ENABLED = True
ROBUST_EVAL_LOWER_PERCENTILE = 0.0
ROBUST_EVAL_UPPER_PERCENTILE = 95.0


def _configure_inductor_cache_guards() -> None:
    """Disable inductor autotune caches that can corrupt under shared HPC runs."""
    try:
        import torch._inductor.config as inductor_config

        if hasattr(inductor_config, "autotune_local_cache"):
            inductor_config.autotune_local_cache = False
        if hasattr(inductor_config, "autotune_remote_cache"):
            inductor_config.autotune_remote_cache = False
    except Exception as exc:
        print(f"[compile] Warning: could not set inductor cache guards: {exc}")

def _unwrap_dataset(ds: Any) -> Any:
    curr = ds
    seen = set()
    while curr is not None and hasattr(curr, "dataset"):
        curr_id = id(curr)
        if curr_id in seen:
            break
        seen.add(curr_id)
        curr = getattr(curr, "dataset", None)
    return curr if curr is not None else ds


def _extract_physics_meta(loader: DataLoader) -> Dict[str, Any]:
    ds = getattr(loader, "dataset", None)
    base_ds = _unwrap_dataset(ds)
    cfg = getattr(base_ds, "config", {}) if base_ds is not None else {}
    cfg = cfg if isinstance(cfg, dict) else {}

    features = cfg.get("features", {}) if isinstance(cfg.get("features", {}), dict) else {}
    roles = cfg.get("physics_roles", {}) if isinstance(cfg.get("physics_roles", {}), dict) else {}

    weather_cols = list(features.get("weather", []))
    hvac_cols = list(features.get("hvac_setpoint", []))
    target_col = features.get("target", "")

    def _resolve(col_list, col_name):
        if (col_name is None) or (not col_list):
            return None
        try:
            return col_list.index(col_name)
        except ValueError:
            return None

    target_is_indoor_temp = bool(roles.get("target_is_indoor_temp", False))
    outdoor_idx_cfg = _resolve(weather_cols, roles.get("outdoor_temp_col"))
    solar_idx_cfg = _resolve(weather_cols, roles.get("solar_col"))
    heat_idx_cfg = _resolve(hvac_cols, roles.get("heating_setpoint_col"))
    cool_idx_cfg = _resolve(hvac_cols, roles.get("cooling_setpoint_col"))

    role_indices = {
        "outdoor_temp_idx": outdoor_idx_cfg if outdoor_idx_cfg is not None else (0 if len(weather_cols) > 0 else None),
        "solar_idx": solar_idx_cfg,
        "heating_setpoint_idx": heat_idx_cfg if heat_idx_cfg is not None else (0 if len(hvac_cols) > 0 else None),
        "cooling_setpoint_idx": cool_idx_cfg if cool_idx_cfg is not None else (1 if len(hvac_cols) > 1 else (0 if len(hvac_cols) > 0 else None)),
    }

    valid_temperature_roles = (
        target_is_indoor_temp
        and (outdoor_idx_cfg is not None)
        and (heat_idx_cfg is not None)
        and (cool_idx_cfg is not None)
    )

    return {
        "target_is_indoor_temp": target_is_indoor_temp,
        "valid_temperature_roles": valid_temperature_roles,
        "target_col": target_col,
        "role_indices": role_indices,
    }


def _extract_da_ce_meta(loader: DataLoader) -> Dict[str, Any]:
    ds = getattr(loader, "dataset", None)
    base_ds = _unwrap_dataset(ds)
    cfg = getattr(base_ds, "config", {}) if base_ds is not None else {}
    cfg = cfg if isinstance(cfg, dict) else {}

    bin_cfg = cfg.get("target_binning", {}) if isinstance(cfg.get("target_binning", {}), dict) else {}
    missing = [k for k in ("min", "max", "delta") if k not in bin_cfg]
    if missing:
        raise ValueError(
            f"DA-CE requires target_binning with keys min/max/delta in task config; missing={missing}"
        )

    bin_min = float(bin_cfg["min"])
    bin_max = float(bin_cfg["max"])
    bin_delta = float(bin_cfg["delta"])
    centers = build_da_ce_bin_centers(bin_min=bin_min, bin_max=bin_max, bin_delta=bin_delta)
    return {
        "bin_min": bin_min,
        "bin_max": bin_max,
        "bin_delta": bin_delta,
        "bin_centers": centers,
        "num_bins": int(centers.numel()),
    }


def _inverse_target_tensor(inv_fn, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    vals = tensor.detach().float().cpu().reshape(-1).numpy()
    inv_vals = inv_fn(vals).astype("float32")
    return torch.from_numpy(inv_vals).to(device=device, non_blocking=True).view_as(tensor)


def _configure_model_physics_roles(model: nn.Module, role_indices: Dict[str, Any]):
    base_model = getattr(model, "_orig_mod", model)
    if hasattr(base_model, "set_physics_role_indices"):
        base_model.set_physics_role_indices(role_indices)


def _extract_model_aux(model: nn.Module) -> Optional[Dict[str, Any]]:
    base_model = getattr(model, "_orig_mod", model)
    return getattr(base_model, "last_aux", None)


def _default_house_key_patterns() -> list[str]:
    return ["latitude", "longitude", "state", "sqft|sq_ft|floor_area"]


def _normalize_house_key_patterns(patterns: Optional[Sequence[str]]) -> list[str]:
    if patterns is None:
        return _default_house_key_patterns()
    cleaned = [str(p).strip() for p in patterns if str(p).strip()]
    return cleaned if cleaned else _default_house_key_patterns()


def _extract_house_columns(loader: DataLoader) -> list[str]:
    ds = getattr(loader, "dataset", None)
    base_ds = _unwrap_dataset(ds)
    house_props = getattr(base_ds, "house_props", None) if base_ds is not None else None
    cols = getattr(house_props, "columns", None)
    if cols is None:
        return []
    return [str(c) for c in cols]


def _is_robust_model_name(model_name: str) -> bool:
    name = str(model_name).lower()
    return (
        name.startswith("robust_concat_transformer")
        or name.startswith("robust_lstm")
        or name.startswith("robust_lstm_transformer")
        or name.startswith("robust_transformer_lstm")
        or name.startswith("robust_my_timexer")
        or name.startswith("robust_timexer")
        or name.startswith("robust_tsmixer")
    )


def _build_masking_state(
    loader: DataLoader,
    model_name: str,
    masked_tvt: bool,
    masked_weather_prob: float,
    masked_hvac_pair_prob: float,
    masked_house_key_keep_prob: float,
    masked_house_other_drop_prob: float,
    masked_house_key_patterns: Optional[Sequence[str]],
) -> Dict[str, Any]:
    enabled = bool(masked_tvt)
    if enabled and not _is_robust_model_name(model_name):
        print(
            f"[masked_tvt] Requested masking for non-robust model '{model_name}'. "
            "Masking is disabled."
        )
        enabled = False

    house_cols = _extract_house_columns(loader)
    patterns = _normalize_house_key_patterns(masked_house_key_patterns)
    key_idx = []
    for i, col in enumerate(house_cols):
        low = col.lower()
        if any(re.search(pat, low, flags=re.IGNORECASE) for pat in patterns):
            key_idx.append(i)
    other_idx = [i for i in range(len(house_cols)) if i not in key_idx]

    if enabled and len(house_cols) > 0 and len(key_idx) == 0:
        print(
            "[masked_tvt] No key house properties matched patterns; all house features "
            "will be treated as non-key unless patterns are overridden."
        )

    def _clamp_prob(name: str, value: float) -> float:
        v = float(value)
        if v < 0.0 or v > 1.0:
            print(f"[masked_tvt] {name}={v} is out of [0,1]. Clamping.")
        return float(np.clip(v, 0.0, 1.0))

    return {
        "enabled": enabled,
        "weather_prob": _clamp_prob("masked_weather_prob", masked_weather_prob),
        "hvac_pair_prob": _clamp_prob("masked_hvac_pair_prob", masked_hvac_pair_prob),
        "house_key_keep_prob": _clamp_prob("masked_house_key_keep_prob", masked_house_key_keep_prob),
        "house_other_drop_prob": _clamp_prob("masked_house_other_drop_prob", masked_house_other_drop_prob),
        "house_key_indices": key_idx,
        "house_other_indices": other_idx,
        "warned_hvac_pair_shape": False,
    }


def _apply_structured_masking(
    batch: Dict[str, torch.Tensor],
    masking_state: Optional[Dict[str, Any]],
) -> Dict[str, torch.Tensor]:
    if not masking_state or not masking_state.get("enabled", False):
        return batch

    # Work on cloned covariate tensors to avoid mutating source batch references.
    out = dict(batch)
    for k in ("prev_weather", "fut_weather", "prev_hvac_setpoint", "fut_hvac_setpoint", "house_properties"):
        if k in out:
            out[k] = out[k].clone()

    prev_weather = out.get("prev_weather")
    fut_weather = out.get("fut_weather")
    prev_hvac = out.get("prev_hvac_setpoint")
    fut_hvac = out.get("fut_hvac_setpoint")
    house = out.get("house_properties")

    if prev_weather is not None and fut_weather is not None:
        B, _, W = prev_weather.shape
        p_weather = masking_state["weather_prob"]
        if W > 0 and p_weather > 0.0:
            weather_mask = torch.rand((B, W), device=prev_weather.device) < p_weather
            if weather_mask.any():
                prev_weather[weather_mask.unsqueeze(1).expand(-1, prev_weather.size(1), -1)] = torch.nan
                fut_weather[weather_mask.unsqueeze(1).expand(-1, fut_weather.size(1), -1)] = torch.nan

    if prev_hvac is not None and fut_hvac is not None:
        B, _, H = prev_hvac.shape
        p_hvac_pair = masking_state["hvac_pair_prob"]
        if H >= 2 and p_hvac_pair > 0.0:
            hvac_pair_mask = torch.rand((B,), device=prev_hvac.device) < p_hvac_pair
            if hvac_pair_mask.any():
                sel = hvac_pair_mask.nonzero(as_tuple=True)[0]
                prev_hvac[sel, :, :2] = torch.nan
                fut_hvac[sel, :, :2] = torch.nan
        elif H < 2 and (not masking_state.get("warned_hvac_pair_shape", False)):
            print("[masked_tvt] HVAC setpoint has <2 channels; skipping tandem HVAC masking.")
            masking_state["warned_hvac_pair_shape"] = True

    if house is not None and house.ndim == 2 and house.size(1) > 0:
        B, _ = house.shape
        key_idx = masking_state.get("house_key_indices", [])
        other_idx = masking_state.get("house_other_indices", [])

        key_drop_prob = 1.0 - masking_state["house_key_keep_prob"]
        other_drop_prob = masking_state["house_other_drop_prob"]

        if key_idx and key_drop_prob > 0.0:
            idx = torch.as_tensor(key_idx, device=house.device, dtype=torch.long)
            key_vals = house[:, idx]
            key_drop = torch.rand((B, idx.numel()), device=house.device) < key_drop_prob
            key_vals[key_drop] = torch.nan
            house[:, idx] = key_vals

        if other_idx and other_drop_prob > 0.0:
            idx = torch.as_tensor(other_idx, device=house.device, dtype=torch.long)
            other_vals = house[:, idx]
            other_drop = torch.rand((B, idx.numel()), device=house.device) < other_drop_prob
            other_vals[other_drop] = torch.nan
            house[:, idx] = other_vals

    return out


def _concat_metric_chunks(chunks: list[torch.Tensor]) -> torch.Tensor:
    if not chunks:
        return torch.empty(0, dtype=torch.float32)
    return torch.cat(chunks, dim=0)


def _robust_eval_summary(
    *,
    squared_error_values: torch.Tensor,
    absolute_error_values: torch.Tensor,
    mase_values: torch.Tensor,
    target_mean_values: torch.Tensor,
    crps_values: Optional[torch.Tensor],
    robust_eval: bool = ROBUST_EVAL_ENABLED,
    lower_percentile: float = ROBUST_EVAL_LOWER_PERCENTILE,
    upper_percentile: float = ROBUST_EVAL_UPPER_PERCENTILE,
) -> Dict[str, float]:
    if squared_error_values.numel() == 0:
        metrics = {
            "MSE": float("nan"),
            "MAE": float("nan"),
            "RMSE": float("nan"),
            "NRMSE (%)": float("nan"),
            "MASE": float("nan"),
        }
        if crps_values is not None:
            metrics["CRPS"] = float("nan")
        return metrics

    sq = squared_error_values
    ae = absolute_error_values
    ms = mase_values
    ys = target_mean_values
    cp = crps_values

    if robust_eval:
        sq = winsorize_per_sample(sq, lower_percentile=lower_percentile, upper_percentile=upper_percentile)
        ae = winsorize_per_sample(ae, lower_percentile=lower_percentile, upper_percentile=upper_percentile)
        ms = winsorize_per_sample(ms, lower_percentile=lower_percentile, upper_percentile=upper_percentile)
        if cp is not None and cp.numel() > 0:
            cp = winsorize_per_sample(cp, lower_percentile=lower_percentile, upper_percentile=upper_percentile)

    mse_value = float(sq.mean().item())
    rmse_value = float(torch.sqrt(sq.mean()).item())
    mean_y = float(ys.mean().item()) if ys.numel() > 0 else float("nan")
    metrics = {
        "MSE": mse_value,
        "MAE": float(ae.mean().item()),
        "RMSE": rmse_value,
        "NRMSE (%)": float((rmse_value / (mean_y + 1e-12)) * 100.0),
        "MASE": float(ms.mean().item()),
    }
    if cp is not None:
        metrics["CRPS"] = float(cp.mean().item()) if cp.numel() > 0 else float("nan")
    return metrics

@torch.no_grad()
def run_eval(
    model,
    loader,
    device: torch.device,
    model_name: str,
    model_cfg,
    insample=None,
    max_batches=None,
    inverse_metrics: bool = True,
    amp_dtype=torch.float16,   # or torch.bfloat16 if supported
    masked_tvt: bool = False,
    masked_weather_prob: float = 0.6,
    masked_hvac_pair_prob: float = 0.9,
    masked_house_key_keep_prob: float = 0.9,
    masked_house_other_drop_prob: float = 0.9,
    masked_house_key_patterns: Optional[Sequence[str]] = None,
    masking_state: Optional[Dict[str, Any]] = None,
    return_error_distributions: bool = False,
):
    is_xgboost = "xgboost" in model_name.lower()

    # Model.eval() doesnt work for Xgboost(-ish) models
    if not is_xgboost:
        model.eval()

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    sqerr_chunks: list[torch.Tensor] = []
    abserr_chunks: list[torch.Tensor] = []
    mase_chunks: list[torch.Tensor] = []
    crps_chunks: list[torch.Tensor] = []
    target_mean_chunks: list[torch.Tensor] = []
    n = 0

    if model_cfg.loss_name == "quantile":
        loss_fn = QuantileLoss(quantiles=model_cfg.quantiles).to(device)
    elif model_cfg.loss_name == "da_ce":
        da_ce_meta = _extract_da_ce_meta(loader)
        loss_fn = DistanceAwareCrossEntropyLoss(
            bin_min=da_ce_meta["bin_min"],
            bin_max=da_ce_meta["bin_max"],
            bin_delta=da_ce_meta["bin_delta"],
            sigma_bins=model_cfg.da_ce_sigma_bins,
        ).to(device)
    elif model_cfg.loss_name in {"mse", "physics_hybrid"}:
        loss_fn = mse
    else:
        raise ValueError(f"Unsupported loss_name: {model_cfg.loss_name}")

    physics_meta = _extract_physics_meta(loader)
    if not is_xgboost:
        _configure_model_physics_roles(model, physics_meta["role_indices"])

    inv = None
    ds = getattr(loader, "dataset", None)
    do_transform = getattr(ds, "use_transform", False)
    if inverse_metrics and (ds is not None) and do_transform:
        inv = ds.inverse_target_transform  # np.ndarray -> np.ndarray

    local_masking_state = masking_state
    if local_masking_state is None:
        local_masking_state = _build_masking_state(
            loader=loader,
            model_name=model_name,
            masked_tvt=masked_tvt,
            masked_weather_prob=masked_weather_prob,
            masked_hvac_pair_prob=masked_hvac_pair_prob,
            masked_house_key_keep_prob=masked_house_key_keep_prob,
            masked_house_other_drop_prob=masked_house_other_drop_prob,
            masked_house_key_patterns=masked_house_key_patterns,
        )

    # inference_mode is faster than no_grad for eval
    # autocast speeds matmuls/attention on GPU
    da_ce_warned_inverse = False
    with torch.inference_mode():
        for batch_i, batch in enumerate(loader):
            if is_xgboost:
                if model_cfg.loss_name == "da_ce":
                    raise ValueError("DA-CE is only supported for neural transformer models, not xgboost.")
                # stays on CPU (numpy) until we move preds to GPU
                preds_raw = model.forward(
                    batch["prev_target"], batch["prev_weather"],
                    batch["prev_hvac_setpoint"], batch["fut_weather"],
                    batch["fut_hvac_setpoint"], batch.get("house_properties")
                )
                preds = torch.from_numpy(preds_raw).to(device, non_blocking=True)
                y = batch["target"].to(device, non_blocking=True)
                preds_for_metrics = preds  # xgb path is already point preds
            else:
                # non_blocking helps only if DataLoader uses pin_memory=True
                batch = {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()
                }
                batch = _apply_structured_masking(batch, local_masking_state)

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda" and str(model_name).lower() not in {"autoformer", "fedformer"})):
                    preds_raw = model(
                        batch["prev_target"],
                        batch["prev_weather"],
                        batch["prev_hvac_setpoint"],
                        batch["fut_weather"],
                        batch["fut_hvac_setpoint"],
                        batch["house_properties"],
                    )

                    y = batch["target"]

                    if model_cfg.loss_name == "quantile":
                        preds_for_metrics = pick_point_from_quantiles(
                            preds_raw, model_cfg.quantiles, which=0.5
                        )
                    elif model_cfg.loss_name == "da_ce":
                        preds_for_metrics = decode_da_ce_logits_to_point(preds_raw, loss_fn.bin_centers)
                    else:
                        preds_for_metrics = preds_raw

                preds = preds_for_metrics

            bsz = y.size(0)

            # (Optional) Finite checks are expensive; disable if you trust training.
            # if not torch.isfinite(preds).all():
            #     raise ValueError("Non-finite values found in model predictions.")
            # if not torch.isfinite(y).all():
            #     raise ValueError("Non-finite values found in target values.")

            if model_cfg.loss_name == "da_ce":
                if inv is not None:
                    if not da_ce_warned_inverse:
                        print("[DA-CE] Applying inverse target transform for raw-unit metrics (CPU path).")
                        da_ce_warned_inverse = True
                    y_m = _inverse_target_tensor(inv, y, device=device)
                    prev_m = _inverse_target_tensor(inv, batch["prev_target"], device=device)
                else:
                    y_m = y
                    prev_m = batch["prev_target"]

                sqerr_chunks.append(per_sample_squared_error(preds, y_m).detach().float().cpu())
                abserr_chunks.append(per_sample_absolute_error(preds, y_m).detach().float().cpu())
                mase_chunks.append(per_sample_mase(preds, y_m, prev_m, seasonality_steps=96).detach().float().cpu())
                crps_chunks.append(
                    per_sample_crps_from_discrete_logits(
                        preds_raw,
                        y_m,
                        bin_min=loss_fn.bin_min,
                        bin_max=loss_fn.bin_max,
                        bin_delta=loss_fn.bin_delta,
                    ).detach().float().cpu()
                )
                target_mean_chunks.append(per_sample_target_mean(y_m).detach().float().cpu())

            elif inv is not None:
                p_np = preds.detach().float().cpu().reshape(-1).numpy()
                y_np = y.detach().float().cpu().reshape(-1).numpy()
                p_inv = inv(p_np).astype("float32")
                y_inv = inv(y_np).astype("float32")

                preds_m = torch.from_numpy(p_inv).to(device, non_blocking=True).view_as(preds)
                y_m = torch.from_numpy(y_inv).to(device, non_blocking=True).view_as(y)

                sqerr_chunks.append(per_sample_squared_error(preds_m, y_m).detach().float().cpu())
                abserr_chunks.append(per_sample_absolute_error(preds_m, y_m).detach().float().cpu())

                prev = batch["prev_target"]
                prev_np = prev.detach().float().cpu().reshape(-1).numpy()
                prev_inv = inv(prev_np).astype("float32")
                prev_m = torch.from_numpy(prev_inv).to(device, non_blocking=True).view_as(prev)
                mase_chunks.append(per_sample_mase(preds_m, y_m, prev_m, seasonality_steps=96).detach().float().cpu())

                if model_cfg.loss_name == "quantile" and not is_xgboost:
                    preds_q_np = preds_raw.detach().float().cpu().numpy()
                    preds_q_inv = inv(preds_q_np.reshape(-1)).reshape(preds_q_np.shape)
                    preds_q_m = torch.from_numpy(preds_q_inv).to(device, non_blocking=True)
                    crps_chunks.append(
                        per_sample_crps_from_quantiles(
                            preds_q_m,
                            y_m,
                            model_cfg.quantiles,
                        ).detach().float().cpu()
                    )

                target_mean_chunks.append(per_sample_target_mean(y_m).detach().float().cpu())

            else:
                sqerr_chunks.append(per_sample_squared_error(preds, y).detach().float().cpu())
                abserr_chunks.append(per_sample_absolute_error(preds, y).detach().float().cpu())
                prev_target = batch["prev_target"]
                mase_chunks.append(per_sample_mase(preds, y, prev_target, seasonality_steps=96).detach().float().cpu())

                if model_cfg.loss_name == "quantile" and not is_xgboost:
                    crps_chunks.append(
                        per_sample_crps_from_quantiles(
                            preds_raw,
                            y,
                            model_cfg.quantiles,
                        ).detach().float().cpu()
                    )
                elif model_cfg.loss_name == "da_ce" and not is_xgboost:
                    crps_chunks.append(
                        per_sample_crps_from_discrete_logits(
                            preds_raw,
                            y,
                            bin_min=loss_fn.bin_min,
                            bin_max=loss_fn.bin_max,
                            bin_delta=loss_fn.bin_delta,
                        ).detach().float().cpu()
                    )

                target_mean_chunks.append(per_sample_target_mean(y).detach().float().cpu())

            n += bsz

            if (n % 5000) == 0:
                current_metrics = _robust_eval_summary(
                    squared_error_values=_concat_metric_chunks(sqerr_chunks),
                    absolute_error_values=_concat_metric_chunks(abserr_chunks),
                    mase_values=_concat_metric_chunks(mase_chunks),
                    target_mean_values=_concat_metric_chunks(target_mean_chunks),
                    crps_values=_concat_metric_chunks(crps_chunks) if crps_chunks else None,
                )
                print(
                    f"\r  >> Interim: {n}/{len(loader.dataset)} | NRMSE: {current_metrics['NRMSE (%)']:.2f}%",
                    end="",
                    flush=True,
                )

            if max_batches is not None and (batch_i + 1) >= max_batches:
                break

    squared_error_values = _concat_metric_chunks(sqerr_chunks)
    absolute_error_values = _concat_metric_chunks(abserr_chunks)
    mase_values = _concat_metric_chunks(mase_chunks)
    target_mean_values = _concat_metric_chunks(target_mean_chunks)
    crps_values = _concat_metric_chunks(crps_chunks) if crps_chunks else None

    metrics = _robust_eval_summary(
        squared_error_values=squared_error_values,
        absolute_error_values=absolute_error_values,
        mase_values=mase_values,
        target_mean_values=target_mean_values,
        crps_values=crps_values,
    )

    if return_error_distributions:
        mean_y = float(target_mean_values.mean().item()) if target_mean_values.numel() > 0 else float("nan")
        rmse_values = torch.sqrt(squared_error_values)
        nrmse_values = (rmse_values / (mean_y + 1e-12)) * 100.0
        error_distributions = {
            "mse": squared_error_values.detach().cpu().numpy(),
            "mae": absolute_error_values.detach().cpu().numpy(),
            "rmse": rmse_values.detach().cpu().numpy(),
            "nrmse": nrmse_values.detach().cpu().numpy(),
            "mase": mase_values.detach().cpu().numpy(),
        }
        if crps_values is not None:
            error_distributions["crps"] = crps_values.detach().cpu().numpy()
        metrics["error_distributions"] = error_distributions

    print("")
    print("--- Eval metrics ---")
    print(
        f"MSE: {metrics['MSE']:.4f} |"
        f"MAE: {metrics['MAE']:.4f} |"
        f"RMSE: {metrics['RMSE']:.4f} |"
        f"NRMSE: {metrics['NRMSE (%)']:.2f}% |"
        f"MASE: {metrics['MASE']:.4f}",
        end="",
    )
    if model_cfg.loss_name in {"quantile", "da_ce"}:
        print(f" | CRPS: {metrics['CRPS']:.4f}", end="")
    print("\n--------------------")

    return metrics

def train_val_test(
    loaders: Dict[str, DataLoader],
    d_model: int = 256,
    nhead: int = 8,
    enc_layers: int = 3,
    dec_layers: int = 2,
    dim_feedforward: int = 512,
    dropout: float = 0.1,
    patch_len: int = 12,
    # *** NEW: Added latent dim for physics model ***
    # n_latent_z: int = 16, 
    epochs: int = 1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: Optional[float] = 1.0,
    amp: bool = True,
    device: Optional[str] = None,
    model_name: str = "transformer",
    task_name: str = "forecasting",
    model_cfg: ModelCfg = None,  # If provided, overrides individual model hyperparameters
    eta_min: float = 1e-4, 
    train_filter_name: str = None,  # Name of the filter used during training. Used for saving the model.
    masked_tvt: bool = False,
    masked_weather_prob: float = 0.6,
    masked_hvac_pair_prob: float = 0.9,
    masked_house_key_keep_prob: float = 0.9,
    masked_house_other_drop_prob: float = 0.9,
    masked_house_key_patterns: Optional[Sequence[str]] = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    is_cuda = device.type == "cuda"


    # If model config is not provided, error out since we need it to determine loss type and quantiles
    if model_cfg is None:
        raise ValueError("model_cfg must be provided to determine model hyperparameters, loss type, and quantiles.")

    if train_filter_name is None:
        raise ValueError("train_filter_name must be provided to save the model with a name that reflects the training filter used.")
    else:
        print(f"Training with filter: {train_filter_name}")


    da_ce_meta = None
    if model_cfg.loss_name == "da_ce":
        da_ce_meta = _extract_da_ce_meta(loaders["train"])
        model_cfg.da_ce_num_bins = int(da_ce_meta["num_bins"])
        print(
            f"[DA-CE] Using bins from task config: min={da_ce_meta['bin_min']}, "
            f"max={da_ce_meta['bin_max']}, delta={da_ce_meta['bin_delta']}, "
            f"num_bins={da_ce_meta['num_bins']}"
        )

    # Peek a batch to infer shapes
    first_batch = next(iter(loaders["train"]))
    n_weather = first_batch["prev_weather"].shape[-1]
    n_hvac    = first_batch["prev_hvac_setpoint"].shape[-1]
    n_house   = first_batch["house_properties"].shape[-1]
    ctx_len = first_batch["prev_target"].shape[1]
    pred_len = first_batch["target"].shape[1]

    n_enc_in = 1 + n_weather + n_hvac
    n_fut_in = n_weather + n_hvac

    print(f"Building Model: {model_name}")

    model = build_model(
        model_name=model_name,
        model_cfg=model_cfg,
        n_enc_in=n_enc_in, n_fut_in=n_fut_in, n_house=n_house,
        d_model=d_model, nhead=nhead,
        enc_layers=enc_layers, dec_layers=dec_layers,
        dim_feedforward=dim_feedforward, dropout=dropout,
        d_exo=n_weather, d_ctrl=n_hvac, # for SQ-CFT
        ctx_len=ctx_len, pred_len=pred_len, patch_len=patch_len
    )

    if 'xgboost' in model_name.lower():
        # Call the modular XGBoost flow
        return train_xgboost_flow(model, loaders, device, model_name, model_cfg, run_eval_fn=run_eval)

    physics_meta = _extract_physics_meta(loaders["train"])
    physics_meta["fallback_enabled"] = bool(model_cfg.physics_enable_non_temp_fallback)
    _configure_model_physics_roles(model, physics_meta["role_indices"])
    masking_state = _build_masking_state(
        loader=loaders["train"],
        model_name=model_name,
        masked_tvt=masked_tvt,
        masked_weather_prob=masked_weather_prob,
        masked_hvac_pair_prob=masked_hvac_pair_prob,
        masked_house_key_keep_prob=masked_house_key_keep_prob,
        masked_house_other_drop_prob=masked_house_other_drop_prob,
        masked_house_key_patterns=masked_house_key_patterns,
    )

    if model_cfg.loss_name == "physics_hybrid":
        if not physics_meta["target_is_indoor_temp"]:
            print("[PhysicsHybridLoss] train target is non-temperature. Data-only fallback will be used.")
        elif not physics_meta["valid_temperature_roles"]:
            print("[PhysicsHybridLoss] Missing temperature physics_roles metadata. Data-only fallback will be used.")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=is_cuda)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp and is_cuda))

    train_ds = getattr(loaders["train"], "dataset", None)
    train_use_transform = bool(getattr(train_ds, "use_transform", False))
    train_inv = (
        getattr(train_ds, "inverse_target_transform", None)
        if (train_use_transform and train_ds is not None)
        else None
    )
    da_ce_warned_inverse_train = False

    if model_cfg.loss_name == "quantile":
        loss_fn = QuantileLoss(quantiles=model_cfg.quantiles).to(device)
    elif model_cfg.loss_name == "da_ce":
        if da_ce_meta is None:
            da_ce_meta = _extract_da_ce_meta(loaders["train"])
        loss_fn = DistanceAwareCrossEntropyLoss(
            bin_min=da_ce_meta["bin_min"],
            bin_max=da_ce_meta["bin_max"],
            bin_delta=da_ce_meta["bin_delta"],
            sigma_bins=model_cfg.da_ce_sigma_bins,
        ).to(device)
    elif model_cfg.loss_name == "mse":
        loss_fn = mse
    else:
        raise ValueError(f"Unsupported loss_name: {model_cfg.loss_name}")


    # Cosine annealing
    num_train_batches = max(1, len(loaders["train"]))
    total_steps = epochs * num_train_batches
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=eta_min)

    print("Model Name:", model_name)
    if model_cfg.loss_name == "physics_hybrid":
        print("Skipping torch.compile for physics_hybrid model (uses forward aux cache).")
    else:
        print("Compiling the model...")
        # _configure_inductor_cache_guards()
        model = torch.compile(model)
        print("Compiled.")
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M | Device: {device}")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")


    time_taken_per_epoch = []

    best_val = float("inf")
    best_state = None

    model_dir_name = os.path.join(ROOT_DIR, "models", model_name + "_" + task_name)
    os.makedirs(model_dir_name, exist_ok=True)
    best_checkpoint_path = os.path.join(model_dir_name, f"{train_filter_name}_model_epoch_best.pth")

    for epoch in range(1, epochs + 1):
        best_updated_this_epoch = False
        model.train()
        running_mse_sum = torch.zeros((), device=device)
        running_mae_sum = torch.zeros((), device=device)
        seen_elems = 0

        print(f"\n--- Epoch {epoch:02d} ---")
        epoch_start_time = time.time()

        for batch_number, batch in enumerate(loaders["train"]):
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            batch = _apply_structured_masking(batch, masking_state)
            optimizer.zero_grad(set_to_none=True)

            use_amp_step = (amp and is_cuda and model_cfg.loss_name != "physics_hybrid")
            with torch.amp.autocast('cuda', enabled=use_amp_step):
                y = batch["target"]
                
                
                preds_raw  = model(
                    batch["prev_target"], batch["prev_weather"], batch["prev_hvac_setpoint"],
                    batch["fut_weather"], batch["fut_hvac_setpoint"], batch["house_properties"],
                )
                # loss = loss_fn(preds_for_metrics, y)
                if model_cfg.loss_name == "quantile":
                    loss = loss_fn(preds_raw, y)  # QuantileLoss expects [B,H,Q]
                    preds_for_metrics = pick_point_from_quantiles(preds_raw, model_cfg.quantiles, which=0.5)
                    y_for_metrics = y
                elif model_cfg.loss_name == "da_ce":
                    if train_inv is not None:
                        if not da_ce_warned_inverse_train:
                            print("[DA-CE] Applying inverse target transform for raw-unit training loss (CPU path).")
                            da_ce_warned_inverse_train = True
                        y_raw = _inverse_target_tensor(train_inv, y, device=device)
                    else:
                        y_raw = y
                    loss = loss_fn(preds_raw, y_raw)  # DA-CE expects [B,H,K] logits + raw [B,H]
                    preds_for_metrics = decode_da_ce_logits_to_point(preds_raw, loss_fn.bin_centers)
                    y_for_metrics = y_raw
                elif model_cfg.loss_name == "physics_hybrid":
                    model_aux = _extract_model_aux(model)
                    loss = loss_fn(preds_raw, y, model_aux=model_aux, physics_meta=physics_meta)
                    preds_for_metrics = preds_raw
                    y_for_metrics = y
                else:
                    loss = loss_fn(preds_raw, y)  # mse
                    preds_for_metrics = preds_raw
                    y_for_metrics = y

            # if not torch.isfinite(preds_for_metrics).all():
            #     pmin = float(torch.nan_to_num(preds_for_metrics).min().item())
            #     pmax = float(torch.nan_to_num(preds_for_metrics).max().item())
            #     raise ValueError(
            #         f"Non-finite predictions during training at epoch={epoch}, batch={batch_number}, "
            #         f"pred_range=[{pmin:.4f}, {pmax:.4f}]"
            #     )
            # if not torch.isfinite(loss):
            #     raise ValueError(
            #         f"Non-finite loss during training at epoch={epoch}, batch={batch_number}: {loss.item()}"
            #     )

            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Metrics
            with torch.no_grad():
                diff = preds_for_metrics - y_for_metrics
                running_mse_sum += (diff * diff).sum()
                running_mae_sum += diff.abs().sum()
                seen_elems += diff.numel()

            if (batch_number % 10) == 0:
                if model_cfg.loss_name == "physics_hybrid":
                    comps = getattr(loss_fn, "last_components", {})
                    l_data = float(comps.get("L_data", torch.zeros(())).item()) if comps else 0.0
                    l_roll = float(comps.get("L_rollout", torch.zeros(())).item()) if comps else 0.0
                    l_dir = float(comps.get("L_dir", torch.zeros(())).item()) if comps else 0.0
                    print(
                        f"\r  Epoch {epoch:02d} | Batch {batch_number:5d} | "
                        f"Loss: {loss.item():.4f} | L_data: {l_data:.4f} | L_roll: {l_roll:.4f} | L_dir: {l_dir:.4f}",
                        end='',
                        flush=True,
                    )
                else:
                    print(f"\r  Epoch {epoch:02d} | Batch {batch_number:5d} | Loss: {loss.item():.4f}", end='', flush=True)

            # ======================================================  
            # Do validation between epochs as epochs are quite long
            # ======================================================
            if (batch_number % 1000) == 0:
                
                # Switch to eval mode
                model.eval()
                
                train_mse = (running_mse_sum / max(1, seen_elems)).item()
                train_mae = (running_mae_sum / max(1, seen_elems)).item()

                print("\n\n Running validation...")
                val_metrics = run_eval(
                    model,
                    loaders["val"],
                    device,
                    model_name=model_name,
                    model_cfg=model_cfg,
                    max_batches=200,
                    masking_state=masking_state,
                    masked_tvt=masked_tvt,
                    masked_weather_prob=masked_weather_prob,
                    masked_hvac_pair_prob=masked_hvac_pair_prob,
                    masked_house_key_keep_prob=masked_house_key_keep_prob,
                    masked_house_other_drop_prob=masked_house_other_drop_prob,
                    masked_house_key_patterns=masked_house_key_patterns,
                )
                
                # print(f"\n[Epoch {epoch:02d}] Train MSE: {train_mse:.5f} || Val MSE: {val_metrics['MSE']:.5f}")

                crps_str = f" || Val CRPS: {val_metrics['CRPS']:.5f}" if "CRPS" in val_metrics else ""
                print(f"\n[Epoch {epoch:02d}] Train MSE: {train_mse:.5f} || Val MSE: {val_metrics['MSE']:.5f}{crps_str}")

                if val_metrics['MSE'] < best_val:
                    best_val = val_metrics['MSE']
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    best_updated_this_epoch = True

                # Revert to train mode
                model.train()

        # End of Epoch Stats
        train_mse = (running_mse_sum / max(1, seen_elems)).item()
        train_mae = (running_mae_sum / max(1, seen_elems)).item()
        epoch_end_time = time.time()
        time_taken_per_epoch.append(epoch_end_time - epoch_start_time)
        print(f"\nEpoch {epoch:02d} completed in {(epoch_end_time - epoch_start_time)/60:.2f} minutes. "
              f"Avg time/epoch: {np.mean(time_taken_per_epoch)/60:.2f} minutes.")

        print("\n\n Running validation...")
        val_metrics = run_eval(
            model,
            loaders["val"],
            device,
            model_name=model_name,
            model_cfg=model_cfg,
            max_batches=900,
            masking_state=masking_state,
            masked_tvt=masked_tvt,
            masked_weather_prob=masked_weather_prob,
            masked_hvac_pair_prob=masked_hvac_pair_prob,
            masked_house_key_keep_prob=masked_house_key_keep_prob,
            masked_house_other_drop_prob=masked_house_other_drop_prob,
            masked_house_key_patterns=masked_house_key_patterns,
        )
        
        print(f"\n[Epoch {epoch:02d}] Train MSE: {train_mse:.5f} || Val MSE: {val_metrics['MSE']:.5f}")

        if val_metrics['MSE'] < best_val:
            best_val = val_metrics['MSE']
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_updated_this_epoch = True

        if best_state is not None and (best_updated_this_epoch or not os.path.exists(best_checkpoint_path)):
            torch.save(best_state, best_checkpoint_path)
            print(f"Saved best checkpoint -> {best_checkpoint_path}")

    # Load best & Final Test
    if best_state is not None:
        model.load_state_dict(best_state)

    print("\n Running Final Test...")
    test_metrics = run_eval(
        model,
        loaders["test"],
        device,
        model_name=model_name,
        model_cfg=model_cfg,
        masking_state=masking_state,
        masked_tvt=masked_tvt,
        masked_weather_prob=masked_weather_prob,
        masked_hvac_pair_prob=masked_hvac_pair_prob,
        masked_house_key_keep_prob=masked_house_key_keep_prob,
        masked_house_other_drop_prob=masked_house_other_drop_prob,
        masked_house_key_patterns=masked_house_key_patterns,
    )
    print(
        f"\n[Test] MSE: {test_metrics['MSE']:.5f} | "
        f"MAE: {test_metrics['MAE']:.5f} | "
        f"RMSE: {test_metrics['RMSE']:.5f} | "
        f"NRMSE: {test_metrics['NRMSE (%)']:.2f}% | "
        f"MASE: {test_metrics['MASE']:.5f}"
    )

    return model

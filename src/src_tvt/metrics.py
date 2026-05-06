import torch
import torch.nn.functional as F

from src_tvt.losses import QuantileLoss
from src_tvt.losses import targets_to_bin_indices


def mse(pred, y):
    return F.mse_loss(pred, y)


def mae(pred, y):
    return torch.mean(torch.abs(pred - y))


def rmse(pred, y):
    return torch.sqrt(F.mse_loss(pred, y))


def nrmse(pred, y):
    """NRMSE with denominator = actual (mean of y), returned in %"""
    rmse_val = rmse(pred, y)
    denom = torch.mean(y)
    return (rmse_val / denom) * 100.0


def _reduce_non_batch_mean(values: torch.Tensor) -> torch.Tensor:
    if values.ndim <= 1:
        return values
    dims = tuple(range(1, values.ndim))
    return values.mean(dim=dims)


def per_sample_squared_error(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return _reduce_non_batch_mean((pred - y) ** 2)


def per_sample_absolute_error(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return _reduce_non_batch_mean(torch.abs(pred - y))


def per_sample_target_mean(y: torch.Tensor) -> torch.Tensor:
    return _reduce_non_batch_mean(y)


def mape(pred, y, eps=1e-8):
    return torch.mean(torch.abs((pred - y) / (y + eps))) * 100.00


def mase(pred, y, prev_target, seasonality_steps=96, eps=1e-8):
    """
    Seasonal MASE using context window as insample.
    pred, y: [B, H]
    prev_target: [B, T]  (T=384)
    seasonality_steps: seasonality in steps (daily=96 for 15-min data)
    """
    # scale per item in batch: mean |x_t - x_{t-m}|
    diffs = (prev_target[:, seasonality_steps:] - prev_target[:, :-seasonality_steps]).abs()
    scale = diffs.mean(dim=1)

    mae_h = (pred - y).abs().mean(dim=1)
    return (mae_h / (scale + eps)).mean()


def per_sample_mase(pred, y, prev_target, seasonality_steps=96, eps=1e-8):
    diffs = (prev_target[:, seasonality_steps:] - prev_target[:, :-seasonality_steps]).abs()
    scale = diffs.mean(dim=1)
    mae_h = (pred - y).abs().mean(dim=1)
    return mae_h / (scale + eps)


def r2_score(pred, y):
    y_mean = torch.mean(y)
    ss_tot = torch.sum((y - y_mean) ** 2)
    ss_res = torch.sum((y - pred) ** 2)
    return 1 - ss_res / ss_tot


@torch.no_grad()
def crps_from_quantiles(preds_q: torch.Tensor, y: torch.Tensor, quantiles: list[float]):
    # Discrete approximation: CRPS ≈ 2 * average pinball across provided quantiles
    return per_sample_crps_from_quantiles(preds_q, y, quantiles).mean()


@torch.no_grad()
def per_sample_crps_from_quantiles(
    preds_q: torch.Tensor,
    y: torch.Tensor,
    quantiles: list[float],
) -> torch.Tensor:
    if preds_q.ndim != 3:
        raise ValueError(f"Expected preds_q [B,H,Q], got shape={tuple(preds_q.shape)}")
    if y.ndim != 2:
        raise ValueError(f"Expected y [B,H], got shape={tuple(y.shape)}")
    if preds_q.shape[:2] != y.shape:
        raise ValueError(f"preds_q[:2]={tuple(preds_q.shape[:2])} must match y={tuple(y.shape)}")

    e = y.unsqueeze(-1) - preds_q
    q = torch.tensor(quantiles, device=preds_q.device, dtype=preds_q.dtype).view(1, 1, -1)
    pinball = torch.maximum(q * e, (q - 1) * e)
    return 2.0 * pinball.mean(dim=(1, 2))


@torch.no_grad()
def crps_from_discrete_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    bin_min: float,
    bin_max: float,
    bin_delta: float,
):
    """
    CRPS for a discrete predictive distribution on uniform bins.

    logits: [B, H, K]
    y:      [B, H] (continuous target in same physical units as bins)
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [B,H,K], got shape={tuple(logits.shape)}")
    if y.ndim != 2:
        raise ValueError(f"Expected y [B,H], got shape={tuple(y.shape)}")
    if logits.shape[:2] != y.shape:
        raise ValueError(f"logits[:2]={tuple(logits.shape[:2])} must match y={tuple(y.shape)}")
    if bin_delta <= 0:
        raise ValueError(f"bin_delta must be > 0, got {bin_delta}")

    probs = torch.softmax(logits, dim=-1)
    pred_cdf = torch.cumsum(probs, dim=-1)  # [B,H,K]
    num_bins = logits.shape[-1]

    idx = targets_to_bin_indices(
        y,
        bin_min=float(bin_min),
        bin_max=float(bin_max),
        bin_delta=float(bin_delta),
        num_bins=int(num_bins),
    )  # [B,H]

    k_axis = torch.arange(num_bins, device=logits.device, dtype=torch.long).view(1, 1, num_bins)
    obs_cdf = (k_axis >= idx.unsqueeze(-1)).to(dtype=pred_cdf.dtype)  # [B,H,K]

    # Riemann-sum approximation of the CRPS integral on a uniform bin grid.
    return per_sample_crps_from_discrete_logits(
        logits,
        y,
        bin_min=bin_min,
        bin_max=bin_max,
        bin_delta=bin_delta,
    ).mean()


@torch.no_grad()
def per_sample_crps_from_discrete_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    bin_min: float,
    bin_max: float,
    bin_delta: float,
) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [B,H,K], got shape={tuple(logits.shape)}")
    if y.ndim != 2:
        raise ValueError(f"Expected y [B,H], got shape={tuple(y.shape)}")
    if logits.shape[:2] != y.shape:
        raise ValueError(f"logits[:2]={tuple(logits.shape[:2])} must match y={tuple(y.shape)}")
    if bin_delta <= 0:
        raise ValueError(f"bin_delta must be > 0, got {bin_delta}")

    probs = torch.softmax(logits, dim=-1)
    pred_cdf = torch.cumsum(probs, dim=-1)
    num_bins = logits.shape[-1]

    idx = targets_to_bin_indices(
        y,
        bin_min=float(bin_min),
        bin_max=float(bin_max),
        bin_delta=float(bin_delta),
        num_bins=int(num_bins),
    )

    k_axis = torch.arange(num_bins, device=logits.device, dtype=torch.long).view(1, 1, num_bins)
    obs_cdf = (k_axis >= idx.unsqueeze(-1)).to(dtype=pred_cdf.dtype)
    per_horizon = float(bin_delta) * torch.sum((pred_cdf - obs_cdf) ** 2, dim=-1)
    return per_horizon.mean(dim=1)


def winsorize_per_sample(
    values: torch.Tensor,
    *,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> torch.Tensor:
    if values.ndim != 1:
        values = values.reshape(-1)
    if values.numel() == 0:
        return values
    if not (0.0 <= float(lower_percentile) < float(upper_percentile) <= 100.0):
        raise ValueError("Percentiles must satisfy 0 <= lower < upper <= 100.")

    quantiles = torch.tensor(
        [float(lower_percentile) / 100.0, float(upper_percentile) / 100.0],
        device=values.device,
        dtype=values.dtype,
    )
    lower, upper = torch.quantile(values, quantiles)
    return values.clamp(min=lower.item(), max=upper.item())

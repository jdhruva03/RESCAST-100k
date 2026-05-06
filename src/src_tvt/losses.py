import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def build_da_ce_bin_centers(bin_min: float, bin_max: float, bin_delta: float) -> torch.Tensor:
    if bin_delta <= 0:
        raise ValueError(f"bin_delta must be > 0, got {bin_delta}")
    if bin_max <= bin_min:
        raise ValueError(f"bin_max must be > bin_min, got {bin_min}..{bin_max}")

    n_steps_f = (float(bin_max) - float(bin_min)) / float(bin_delta)
    n_steps = int(round(n_steps_f))
    if abs(n_steps_f - n_steps) > 1e-8:
        raise ValueError(
            f"Invalid bin grid: (max-min)/delta must be integer; got {(bin_max-bin_min)}/{bin_delta}={n_steps_f}"
        )
    return torch.linspace(float(bin_min), float(bin_max), steps=n_steps + 1, dtype=torch.float32)


def clip_targets_to_range(targets: torch.Tensor, bin_min: float, bin_max: float) -> torch.Tensor:
    return torch.clamp(targets, min=float(bin_min), max=float(bin_max))


def targets_to_bin_indices(
    targets: torch.Tensor, bin_min: float, bin_max: float, bin_delta: float, num_bins: int
) -> torch.Tensor:
    clipped = clip_targets_to_range(targets, bin_min=bin_min, bin_max=bin_max)
    idx = torch.round((clipped - float(bin_min)) / float(bin_delta)).to(torch.long)
    return torch.clamp(idx, min=0, max=int(num_bins) - 1)


def build_soft_targets_from_indices(
    indices: torch.Tensor, num_bins: int, sigma_bins: float = 1.0
) -> torch.Tensor:
    if sigma_bins <= 0:
        raise ValueError(f"sigma_bins must be > 0, got {sigma_bins}")
    class_axis = torch.arange(num_bins, device=indices.device, dtype=torch.float32)
    shape = [1] * indices.ndim + [num_bins]
    class_axis = class_axis.view(*shape)
    center = indices.to(torch.float32).unsqueeze(-1)
    sq_dist = (class_axis - center) ** 2
    weights = torch.exp(-0.5 * sq_dist / (float(sigma_bins) ** 2))
    denom = torch.clamp(weights.sum(dim=-1, keepdim=True), min=1e-12)
    return weights / denom


def decode_da_ce_logits_to_point(logits: torch.Tensor, bin_centers: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    centers = bin_centers.to(device=logits.device, dtype=logits.dtype)
    return (probs * centers.view(*([1] * (logits.ndim - 1)), -1)).sum(dim=-1)


class DistanceAwareCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        bin_min: float,
        bin_max: float,
        bin_delta: float,
        sigma_bins: float = 1.0,
    ):
        super().__init__()
        self.bin_min = float(bin_min)
        self.bin_max = float(bin_max)
        self.bin_delta = float(bin_delta)
        self.sigma_bins = float(sigma_bins)
        centers = build_da_ce_bin_centers(self.bin_min, self.bin_max, self.bin_delta)
        self.register_buffer("bin_centers", centers)

    @property
    def num_bins(self) -> int:
        return int(self.bin_centers.numel())

    def forward(self, logits: torch.Tensor, targets_raw: torch.Tensor) -> torch.Tensor:
        # logits: [B, H, K], targets_raw: [B, H] in physical units.
        if logits.ndim != 3:
            raise ValueError(f"Expected logits with 3 dims [B,H,K], got shape={tuple(logits.shape)}")
        if targets_raw.ndim != 2:
            raise ValueError(f"Expected targets_raw with 2 dims [B,H], got shape={tuple(targets_raw.shape)}")
        if logits.shape[:2] != targets_raw.shape:
            raise ValueError(
                f"Shape mismatch: logits[:2]={tuple(logits.shape[:2])} vs targets={tuple(targets_raw.shape)}"
            )
        if logits.shape[-1] != self.num_bins:
            raise ValueError(f"Expected logits K={self.num_bins}, got K={logits.shape[-1]}")

        idx = targets_to_bin_indices(
            targets_raw,
            bin_min=self.bin_min,
            bin_max=self.bin_max,
            bin_delta=self.bin_delta,
            num_bins=self.num_bins,
        )
        soft = build_soft_targets_from_indices(idx, num_bins=self.num_bins, sigma_bins=self.sigma_bins)
        logp = torch.log_softmax(logits, dim=-1)
        return -(soft * logp).sum(dim=-1).mean()

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        return decode_da_ce_logits_to_point(logits, self.bin_centers)

# ============================
# QUANTILE LOSS
# ============================
class QuantileLoss(nn.Module):
    def __init__(self, quantiles: list[float]):
        super().__init__()
        self.register_buffer(
            "quantiles", torch.tensor(quantiles).view(1, 1, -1)
        )

    def forward(self, preds: torch.Tensor, y: torch.Tensor, orig_model=None):
        # preds: [B,Lf,Q], y: [B,Lf]
        e = y.unsqueeze(-1) - preds
        q = self.quantiles.to(preds.device, preds.dtype)
        return torch.maximum(q * e, (q - 1) * e).mean()


def pick_point_from_quantiles(
    preds_q: torch.Tensor, quantiles: list[float], which: float = 0.5
) -> torch.Tensor:
    # preds_q: [B,H,Q] -> [B,H]
    q_idx = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - which))
    return preds_q[..., q_idx]

# ///////////////////////////////////////

import math, os, random
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import yaml
from typing import Any, Dict, Tuple, Union, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import sqlite3
from pathlib import Path
from datetime import datetime

from src_utils.run_filters import run_filter_with_context
from src_utils.settings import ROOT_DIR
from src_tvt.losses import build_da_ce_bin_centers, decode_da_ce_logits_to_point


DB_PATH = os.path.join(ROOT_DIR, "results", "all_metrics.db")
DB_PATH = Path(DB_PATH)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    model TEXT NOT NULL,
    task TEXT NOT NULL,
    train_name TEXT NOT NULL,
    test_name TEXT NOT NULL,
    mse REAL,
    rmse REAL,
    mae REAL,
    nrmse REAL,
    mase REAL,
    crps REAL,
    extra_json TEXT,
    UNIQUE(task, model, train_name, test_name)
);
"""

def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(SCHEMA)
    return con

def log_metrics(model, task, train_name, test_name, 
                mse=None, rmse=None, mae=None, nrmse=None, mase=None, crps=None, extra_json=None, ts=None):
    ts = ts or datetime.utcnow().isoformat(timespec="seconds")
    with _conn() as con:
        con.execute(
            """INSERT INTO runs (ts, model, task, train_name, test_name, mse, rmse, mae, nrmse, mase, crps, extra_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(task, model, train_name, test_name) DO UPDATE SET
                   ts = excluded.ts,
                   mse = excluded.mse,
                   rmse = excluded.rmse,
                   mae = excluded.mae,
                   nrmse = excluded.nrmse,
                   mase = excluded.mase,
                   crps = excluded.crps,
                   extra_json = excluded.extra_json""",
            (ts, model, task, train_name, test_name, mse, rmse, mae, nrmse, mase, crps, extra_json),
        )

def get_filter_ids_and_time(
    filters_cfg_file: str,
    filter_name: str,
    *,
    max_id: int = 104420,
    n: Optional[int] = None,
    start: Union[str, pd.Timestamp] = "2007-01-01 00:30",
    end: Union[str, pd.Timestamp] = "2007-01-30 23:45",
    seed: Optional[int] = 0,
    return_context: bool = False,
) -> Union[
    Tuple[np.ndarray, Tuple[pd.Timestamp, pd.Timestamp]],
    Tuple[np.ndarray, Tuple[pd.Timestamp, pd.Timestamp], Dict[str, Any]],
]:
    """
    Run a single filter and return its building IDs along with a (start, end) time window.

    Args:
        filters_cfg_file: Path to the filters configuration file.
        filter_name: Name of the filter to run (must be resolvable by `run_filter`).
        max_id: Drop any IDs > max_id and any non-integer-ish values.
        n: If provided, deterministically subsample up to `n` IDs without replacement.
        start: Start time for the returned window (str or Timestamp).
        end: End time for the returned window (str or Timestamp).
        seed: RNG seed used when `n` is provided (set to None for nondeterministic).

    Returns:
        ids: np.ndarray of selected building IDs (dtype=int for resstock, object for external datasets).
        (t_start, t_end): Tuple[pd.Timestamp, pd.Timestamp] time window.
        context (optional): Metadata about filter/source selection.
    """

    def _sorted_ids(values: np.ndarray) -> np.ndarray:
        if len(values) == 0:
            return values
        if is_resstock:
            return np.asarray(sorted(values.tolist(), key=lambda value: int(value)), dtype=values.dtype)
        return np.asarray(sorted(values.tolist(), key=lambda value: str(value)), dtype=values.dtype)

    raw_ids, filter_context = run_filter_with_context(filters_cfg_file, filter_name, return_frame=False)

    source_dataset = str(filter_context.get("source_dataset", "resstock")).lower()
    is_resstock = source_dataset == "resstock"

    if is_resstock:
        clean_ids = [int(b) for b in raw_ids if str(b).isdigit() and int(b) <= max_id]
        ids = np.array(clean_ids, dtype=np.int64)
    else:
        clean_ids = [str(b).strip() for b in raw_ids if str(b).strip()]
        ids = np.array(clean_ids, dtype=object)

    if len(ids) > 0:
        ids = np.unique(ids)

    # Optional subsample
    if n is not None and len(ids) > 0:
        k = min(int(n), len(ids))
        if int(n) > len(ids):
            print(
                f"[Warning] Requested n={int(n)} buildings for filter='{filter_name}' "
                f"but only {len(ids)} are available. Using {k}."
            )
        rng = np.random.default_rng(seed)
        ids = rng.choice(ids, size=k, replace=False)

    ids = _sorted_ids(ids)

    # Time window
    t_start = pd.Timestamp(start)
    t_end = pd.Timestamp(end)

    if not return_context:
        return ids, (t_start, t_end)

    context = dict(filter_context)
    context["max_id"] = max_id
    context["requested_n"] = n
    context["selected_n"] = int(len(ids))
    context["is_resstock"] = is_resstock
    return ids, (t_start, t_end), context

@torch.no_grad()
def plot_prediction_grid(
    model: nn.Module,
    model_cfg,
    loader: DataLoader,
    model_name: str,
    N: int = 3,
    seed: int = 0,
    savepath: Optional[str] = "results_grid.pdf",
    dpi: int = 300,
    figsize_per: tuple = (8.0, 6.0),
    use_tex: bool = False,
    line_widths: dict = None,
    colors: dict = None,
    title: Optional[str] = None,
    n_std: float = 1.0,
    # ---- NEW (for quantile plotting) ----
    pi_levels: tuple = (0.50, 0.80, 0.90),   # central prediction intervals to shade
):
    """
    NxN grid of random samples from `loader`, plotting:
      - past/context target
      - future ground truth target
      - future prediction (median for quantile models, mean for Gaussian-style models)
      - If model_cfg.loss_name == "quantile": shaded prediction intervals from quantiles
      - Else if model_name indicates SQ-CFT: shaded mean +/- n_std * sigma
    """
    import math, os, random
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgb, to_hex
    from matplotlib.ticker import MaxNLocator

    # -------- helpers ------------------------
    def _blend(c1, c2, t):
        """Blend two matplotlib colors; t=0 -> c1, t=1 -> c2."""
        a = np.array(to_rgb(c1))
        b = np.array(to_rgb(c2))
        return to_hex((1 - t) * a + t * b)

    def _nearest_q_index(q_list, q):
        return min(range(len(q_list)), key=lambda i: abs(q_list[i] - q))

    def _get_quantile(preds_q_np, q_list, q):
        # preds_q_np: [H,Q] or [B,H,Q]
        idx = _nearest_q_index(q_list, q)
        return preds_q_np[..., idx]

    def slice_item(batch_np, i):
        return {
            "prev_target": batch_np["prev_target"][i],  # [T]
            "target":      batch_np["target"][i],       # [H]
            "pred":        batch_np["pred"][i],         # [H] (median/mean)
            "pred_q":      batch_np.get("pred_q", None)[i] if batch_np.get("pred_q", None) is not None else None,  # [H,Q]
            "sigma":       batch_np.get("sigma", None)[i] if batch_np.get("sigma", None) is not None else None,    # [H]
        }

    # -------- setup & data collection ------------------------
    rng = random.Random(seed)
    model_was_training = model.training
    model.eval()

    device = next(model.parameters()).device
    K = N * N

    is_quantile_model = getattr(model_cfg, "loss_name", None) == "quantile"
    is_da_ce_model = getattr(model_cfg, "loss_name", None) == "da_ce"
    quantiles = getattr(model_cfg, "quantiles", None) if is_quantile_model else None
    if is_quantile_model and (not quantiles or len(quantiles) < 2):
        raise ValueError("Quantile plotting requires model_cfg.quantiles with >= 2 levels.")

    # Keep your old SQ-CFT detection for Gaussian CI
    is_sq_cft = ("sq_cft" in model_name.lower())

    # Slightly heavier defaults for paper figures
    default_line_widths = {"past": 2.0, "true": 3.0, "pred": 3.0}
    if line_widths is None:
        line_widths = default_line_widths
    else:
        tmp = default_line_widths.copy()
        tmp.update(line_widths)
        line_widths = tmp

    # Colorblind-safe defaults with stronger contrast
    # True = blue, Prediction = orange-red, Context = neutral gray
    default_colors = {
        "past": "#6B7280",   # muted gray
        "true": "#0072B2",   # Okabe-Ito blue
        "pred": "#D55E00",   # Okabe-Ito vermillion
        "pi":   "#D55E00",   # quantile band base
        "ci":   "#CC79A7",   # magenta-ish for Gaussian CI
    }
    if colors is None:
        colors = default_colors
    else:
        tmp = default_colors.copy()
        tmp.update(colors)
        colors = tmp

    # reservoir sampling
    reservoir, seen = [], 0

    # optional inverse callable from the dataset
    inv = None
    ds = getattr(loader, "dataset", None)
    base_ds = ds
    while base_ds is not None and hasattr(base_ds, "dataset"):
        base_ds = getattr(base_ds, "dataset", None)
    base_ds = base_ds if base_ds is not None else ds

    da_ce_bin_centers = None
    if is_da_ce_model:
        cfg = getattr(base_ds, "config", {}) if base_ds is not None else {}
        cfg = cfg if isinstance(cfg, dict) else {}
        bin_cfg = cfg.get("target_binning", {}) if isinstance(cfg.get("target_binning", {}), dict) else {}
        for key in ("min", "max", "delta"):
            if key not in bin_cfg:
                raise ValueError(f"DA-CE plotting requires task config target_binning.{key}")
        da_ce_bin_centers = build_da_ce_bin_centers(
            float(bin_cfg["min"]), float(bin_cfg["max"]), float(bin_cfg["delta"])
        ).to(device=device)

    do_transform = getattr(ds, "use_transform", False)
    if (ds is not None) and do_transform:
        inv = ds.inverse_target_transform

    def inv_any(x: np.ndarray) -> np.ndarray:
        if inv is None:
            return x
        x_flat = x.reshape(-1, 1)
        try:
            y_flat = inv(x_flat)
        except Exception:
            y_flat = inv(x_flat.reshape(-1))
            y_flat = np.asarray(y_flat).reshape(-1, 1)
        return np.asarray(y_flat).reshape(x.shape)

    def get_scale_factor():
        scaler = getattr(ds, "target_scaler", None)
        if scaler is not None and hasattr(scaler, "scale_"):
            return float(np.asarray(scaler.scale_).reshape(-1)[0])
        return 1.0

    plotted_uncertainty = False

    for batch in loader:
        batch_dev = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        print(f"Processing batch for visualization; seen {seen} samples so far...", end="\r", flush=True)

        preds_mean = None
        preds_q = None
        sigma_denorm = None

        if is_quantile_model:
            preds_raw = model(
                batch_dev["prev_target"],
                batch_dev["prev_weather"],
                batch_dev["prev_hvac_setpoint"],
                batch_dev["fut_weather"],
                batch_dev["fut_hvac_setpoint"],
                batch_dev["house_properties"],
            )
            preds_q = preds_raw
            q_med = 0.5
            med_idx = _nearest_q_index(list(quantiles), q_med)
            preds_mean = preds_q[..., med_idx]
            plotted_uncertainty = True

        elif is_da_ce_model:
            preds_raw = model(
                batch_dev["prev_target"],
                batch_dev["prev_weather"],
                batch_dev["prev_hvac_setpoint"],
                batch_dev["fut_weather"],
                batch_dev["fut_hvac_setpoint"],
                batch_dev["house_properties"],
            )
            preds_mean = decode_da_ce_logits_to_point(preds_raw, da_ce_bin_centers)

        elif is_sq_cft:
            mu_denorm, mu_norm, log_sigma_norm = model(batch_dev)
            preds_mean = mu_denorm

            orig_model = getattr(model, "_orig_mod", model)
            revin_layer = getattr(orig_model, "revin", None)

            if revin_layer is not None and hasattr(revin_layer, "std"):
                scale = revin_layer.std.to(log_sigma_norm.device)
                sigma_norm = torch.exp(log_sigma_norm)
                sigma_denorm = sigma_norm * scale
            else:
                print("\nWarning: Could not find model.revin.std. Plotting unscaled sigma.")
                sigma_denorm = torch.exp(log_sigma_norm)

            plotted_uncertainty = True

        else:
            preds_mean = model(
                batch_dev["prev_target"],
                batch_dev["prev_weather"],
                batch_dev["prev_hvac_setpoint"],
                batch_dev["fut_weather"],
                batch_dev["fut_hvac_setpoint"],
                batch_dev["house_properties"],
            )

        prev_np = batch["prev_target"].detach().cpu().numpy()
        y_np    = batch["target"].detach().cpu().numpy()
        p_np    = preds_mean.detach().cpu().numpy()

        pred_q_np = preds_q.detach().cpu().numpy() if preds_q is not None else None
        sigma_np  = sigma_denorm.detach().cpu().numpy() if sigma_denorm is not None else None

        if is_da_ce_model:
            prev_inv = inv_any(prev_np)
            y_inv = inv_any(y_np)
            p_inv = p_np
        else:
            prev_inv = inv_any(prev_np)
            y_inv = inv_any(y_np)
            p_inv = inv_any(p_np)

        if pred_q_np is not None:
            pred_q_inv = inv_any(pred_q_np)
        else:
            pred_q_inv = None

        if sigma_np is not None:
            sigma_inv = sigma_np * get_scale_factor() if inv is not None else sigma_np
        else:
            sigma_inv = None

        b_np = {
            "prev_target": prev_inv,
            "target":      y_inv,
            "pred":        p_inv,
            "pred_q":      pred_q_inv,
            "sigma":       sigma_inv,
        }

        B = b_np["prev_target"].shape[0]
        for i in range(B):
            item = slice_item(b_np, i)
            if seen < K:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen)
                if j < K:
                    reservoir[j] = item
            seen += 1

        if seen >= 2000:
            break

    if len(reservoir) == 0:
        raise ValueError("Loader yielded no samples to visualize.")
    if len(reservoir) < K:
        K = len(reservoir)
        N = int(math.ceil(K ** 0.5))

    rng.shuffle(reservoir)

    # -------- paper-ready aesthetics --------------------------------
    # Larger text/legend for NeurIPS-style readability
    base_font = 13.0 if N <= 3 else 11.5
    title_font = base_font + 2.0
    legend_font = base_font + 1.0

    rc = {
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "font.size": base_font,
        "axes.labelsize": base_font + 0.5,
        "axes.titlesize": base_font + 1.0,
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "legend.fontsize": legend_font,
        "text.usetex": use_tex,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif" if not use_tex else mpl.rcParams.get("font.family"),
        "axes.edgecolor": "#111827",
        "axes.linewidth": 1.0,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": "#D8DEE9",
        "grid.linestyle": "-",
        "grid.linewidth": 0.8,
        "grid.alpha": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.minor.size": 0.0,
        "ytick.minor.size": 0.0,
        "legend.frameon": False,
    }

    W_fig = max(1, N) * figsize_per[0]
    H_fig = max(1, math.ceil(K / N)) * figsize_per[1]

    # Quantile-band styling:
    # draw widest band first, lighter; narrowest band last, darker
    pi_levels_sorted = tuple(sorted(pi_levels))              # e.g. (0.50, 0.80, 0.90)
    pi_levels_draw = tuple(sorted(pi_levels, reverse=True))  # e.g. (0.90, 0.80, 0.50)

    # More polished layered uncertainty colors
    # outer band = lighter, inner band = darker / slightly more opaque
    light_mix = np.linspace(0.78, 0.35, num=len(pi_levels_sorted))
    alpha_vals = np.linspace(0.16, 0.32, num=len(pi_levels_sorted))

    pi_color_map = {
        lvl: _blend(colors["pi"], "#FFFFFF", float(mix))
        for lvl, mix in zip(pi_levels_sorted[::-1], light_mix)
    }
    pi_alpha_map = {
        lvl: float(a)
        for lvl, a in zip(pi_levels_sorted[::-1], alpha_vals[::-1])
    }

    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            nrows=math.ceil(K / N),
            ncols=N,
            figsize=(W_fig, H_fig),
            squeeze=False,
            sharex=False,
            sharey=False,
        )

        for idx, item in enumerate(reservoir[:K]):
            r, c = divmod(idx, N)
            ax = axes[r][c]
            ax.set_facecolor("white")

            prev_t = item["prev_target"]
            true_f = item["target"]
            pred_f = item["pred"]
            pred_q = item["pred_q"]
            sigma_f = item["sigma"]

            T = prev_t.shape[0]
            Hh = true_f.shape[0]
            x_past = np.arange(T)
            x_fut  = np.arange(T, T + Hh)
            mark_every = max(1, Hh // 16)

            # history / context
            ax.plot(
                x_past, prev_t,
                linewidth=line_widths["past"],
                color=colors["past"],
                alpha=0.95,
                solid_capstyle="round",
                zorder=3,
            )

            # future truth
            ax.plot(
                x_fut, true_f,
                linewidth=line_widths["true"],
                color=colors["true"],
                marker="o",
                markersize=3.8,
                markerfacecolor="white",
                markeredgewidth=1.0,
                markevery=mark_every,
                solid_capstyle="round",
                zorder=5,
            )

            # ----- Uncertainty shading -----
            if pred_q is not None:
                q_list = list(quantiles)

                for lvl in pi_levels_draw:
                    lo = (1.0 - lvl) / 2.0
                    hi = 1.0 - lo
                    lo_band = _get_quantile(pred_q, q_list, lo)
                    hi_band = _get_quantile(pred_q, q_list, hi)
                    ax.fill_between(
                        x_fut,
                        lo_band,
                        hi_band,
                        color=pi_color_map[lvl],
                        alpha=pi_alpha_map[lvl],
                        zorder=1,
                        linewidth=0.0,
                    )

            elif sigma_f is not None:
                lower_bound = pred_f - n_std * sigma_f
                upper_bound = pred_f + n_std * sigma_f
                ax.fill_between(
                    x_fut,
                    lower_bound,
                    upper_bound,
                    color=_blend(colors["ci"], "#FFFFFF", 0.55),
                    alpha=0.28,
                    zorder=1,
                    linewidth=0.0,
                )

            # prediction line
            ax.plot(
                x_fut, pred_f,
                linewidth=line_widths["pred"],
                linestyle=(0, (7, 3)),
                color=colors["pred"],
                marker="^",
                markersize=3.8,
                markerfacecolor="white",
                markeredgewidth=1.0,
                markevery=mark_every,
                solid_capstyle="round",
                zorder=6,
            )

            # context / forecast split
            ax.axvline(
                T - 0.5,
                linestyle=":",
                linewidth=1.1,
                color="#9CA3AF",
                alpha=0.95,
                zorder=2,
            )

            # cosmetics
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune=None))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune=None))
            ax.tick_params(axis="both", which="both", length=4, pad=3)
            ax.margins(x=0.02, y=0.08)

        # Turn off any unused axes if K is not a perfect square
        total_axes = axes.shape[0] * axes.shape[1]
        for idx in range(K, total_axes):
            r, c = divmod(idx, N)
            axes[r][c].axis("off")

        # unified legend
        handles = [
            Line2D([0], [0], color=colors["past"], lw=line_widths["past"], label="Context"),
            Line2D(
                [0], [0],
                color=colors["true"], lw=line_widths["true"],
                marker="o", ms=6, markerfacecolor="white", markeredgewidth=1.0,
                label="True"
            ),
        ]

        pred_label = (
            "Predicted Median" if is_quantile_model
            else ("Predicted Mean" if is_sq_cft else "Prediction")
        )
        handles.append(
            Line2D(
                [0], [0],
                color=colors["pred"],
                lw=line_widths["pred"],
                ls=(0, (7, 3)),
                marker="^",
                ms=6,
                markerfacecolor="white",
                markeredgewidth=1.0,
                label=pred_label,
            )
        )

        if plotted_uncertainty:
            if is_quantile_model:
                # Legend from narrowest/darkest to widest/lightest reads best
                for lvl in pi_levels_sorted:
                    handles.append(
                        Patch(
                            facecolor=pi_color_map[lvl],
                            edgecolor="none",
                            alpha=pi_alpha_map[lvl],
                            label=f"PI {int(lvl * 100)}%",
                        )
                    )
            else:
                handles.append(
                    Patch(
                        facecolor=_blend(colors["ci"], "#FFFFFF", 0.55),
                        edgecolor="none",
                        alpha=0.28,
                        label=rf"Predicted $\pm {n_std}\sigma$",
                    )
                )

        fig.legend(
            handles=handles,
            loc="upper center",
            ncols=min(len(handles), 6),
            bbox_to_anchor=(0.5, 1.01),
            borderaxespad=0.0,
            handlelength=2.8,
            handletextpad=0.6,
            columnspacing=1.5,
            labelspacing=0.8,
            prop={"size": legend_font},
        )

        if title:
            fig.suptitle(title, y=1.05, fontsize=title_font)

        # Reserve space for legend / title
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90 if title else 0.93])

        if savepath is not None:
            dir_path = os.path.dirname(savepath)
            if dir_path != "":
                os.makedirs(dir_path, exist_ok=True)

            ext = os.path.splitext(savepath)[1].lower()
            if ext not in [".pdf", ".png"]:
                savepath = f"{savepath}.pdf"
            fig.savefig(savepath, bbox_inches="tight", transparent=False)
            plt.close(fig)
        else:
            plt.show()

    if model_was_training:
        model.train()

    print(
        f"\nPlotted {K} samples in a {math.ceil(K/N)}x{N} grid. "
        f"File saved to: {savepath if savepath else 'DISPLAYED ON SCREEN'}"
    )

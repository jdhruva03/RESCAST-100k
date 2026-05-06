from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde as _scipy_gaussian_kde
except Exception:  # pragma: no cover - optional dependency
    _scipy_gaussian_kde = None

try:
    from scipy.stats import wasserstein_distance as _scipy_wasserstein_distance
except Exception:  # pragma: no cover - optional dependency
    _scipy_wasserstein_distance = None

from src_dataset.dataset import (
    CANONICAL_ALIASES,
    DATASET_TIMESERIES_LOADERS,
    MODEL_COLUMN_TO_CANONICAL,
    TASK_TO_CANONICAL_TARGET,
)
from src_results.constants import FILTERS_CFG_PATH, RESULTS_DIR
from src_results.real_data_eval import REAL_DATASET_TASK_SUPPORT, resolve_real_datasets
from src_utils.run_filters import run_filter_with_context


SYNTHETIC_DATASETS: dict[str, str] = {
    "all_states": "states_from_all_climate_zones",
    "all_state_v2": "states_from_all_climate_zones_v2",
}

TASK_DISPLAY_NAMES = {
    "total_load_forecasting": "Total Load",
    "hvac_load_forecasting": "HVAC Load",
    "temperature_forecasting": "Indoor Temperature",
}

METRIC_SPECS = {
    "x": {
        "label": r"$y_t$",
        "title": "Target values",
        "filename": "target_values.pdf",
    },
    "delta": {
        "label": r"$y_t - y_{t-1}$",
        "title": "First differences",
        "filename": "first_differences.pdf",
    },
    "log_ratio": {
        "label": r"$\log(y_t / y_{t-1})$",
        "title": "Log ratios",
        "filename": "log_ratios.pdf",
    },
}

PLOT_X_RANGES = {
    "x": {
        "temperature_forecasting": (40.0, 100.0),
        "total_load_forecasting": (0.0, 1.5),
        "hvac_load_forecasting": (0.0, 1.0),
    },
    "delta": {
        "temperature_forecasting": (-1.0, 1.0),
        "total_load_forecasting": (-1.0, 1.0),
        "hvac_load_forecasting": (-1.0, 1.0),
    },
    "log_ratio": {
        "temperature_forecasting": (-0.02, 0.02),
        "total_load_forecasting": (-1.0, 1.0),
        "hvac_load_forecasting": (-1.0, 1.0),
    },
}

COLORS = {
    "real": "#1f77b4",
    "all_states": "#d62728",
    "all_state_v2": "#2ca02c",
}

plt = None


def _get_pyplot():
    global plt
    if plt is not None:
        return plt
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as pyplot
    except Exception as exc:  # pragma: no cover - depends on runtime env
        raise ImportError(
            "Matplotlib is required when COMPARE_REAL_VS_SYNTH is enabled because "
            "the real-vs-synthetic distribution comparison writes PDF plots."
        ) from exc
    plt = pyplot
    return plt


@dataclass(frozen=True)
class DistributionArrays:
    x: np.ndarray
    delta: np.ndarray
    log_ratio: np.ndarray


def _sanitize_filename(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(value).strip())


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _subsample(values: np.ndarray, max_points: int | None, rng: np.random.Generator) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if max_points is None or len(values) <= max_points:
        return values
    keep = rng.choice(len(values), size=max_points, replace=False)
    return values[np.sort(keep)]


def _clip_to_range(values: np.ndarray, plot_range: tuple[float, float] | None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if plot_range is None:
        return values
    lo, hi = plot_range
    return values[(values >= lo) & (values <= hi)]


def _plot_range(task: str, metric_name: str) -> tuple[float, float] | None:
    return PLOT_X_RANGES.get(metric_name, {}).get(task)


def _find_column(columns: Sequence[str], canonical_name: str) -> str | None:
    normalized = {_normalize_token(c): c for c in columns}
    for alias in (canonical_name, *CANONICAL_ALIASES.get(canonical_name, ())):
        found = normalized.get(_normalize_token(alias))
        if found is not None:
            return found
    return None


def _sort_by_time_if_present(df: pd.DataFrame) -> pd.DataFrame:
    time_col = _find_column(df.columns, "Time")
    if time_col is None:
        return df
    work = df.copy()
    work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
    work = work.dropna(subset=[time_col])
    if work.empty:
        return df
    return work.sort_values(time_col, kind="stable")


def _external_target_series(df: pd.DataFrame, task: str) -> pd.Series | None:
    df = _sort_by_time_if_present(df)
    canonical_target = TASK_TO_CANONICAL_TARGET.get(task)
    if canonical_target is None:
        return None
    target_col = _find_column(df.columns, canonical_target)
    if target_col is None:
        return None
    return _safe_numeric(df[target_col]).dropna()


def _resstock_target_series(df: pd.DataFrame, task: str) -> pd.Series | None:
    if len(df) <= 1:
        return None
    work = _sort_by_time_if_present(df.iloc[1:].reset_index(drop=True))

    if task == "hvac_load_forecasting":
        heating_col = "End Use: Electricity: Heating"
        cooling_col = "End Use: Electricity: Cooling"
        if heating_col not in work.columns and cooling_col not in work.columns:
            return None
        heating = _safe_numeric(work[heating_col]) if heating_col in work.columns else pd.Series(0.0, index=work.index)
        cooling = _safe_numeric(work[cooling_col]) if cooling_col in work.columns else pd.Series(0.0, index=work.index)
        return (heating.fillna(0.0) + cooling.fillna(0.0)).dropna()

    canonical_target = TASK_TO_CANONICAL_TARGET.get(task)
    if canonical_target is None:
        return None

    model_cols = [
        model_col
        for model_col, canonical_names in MODEL_COLUMN_TO_CANONICAL.items()
        if canonical_target in canonical_names
    ]
    for col in model_cols:
        if col in work.columns:
            return _safe_numeric(work[col]).dropna()
    target_col = _find_column(work.columns, canonical_target)
    if target_col is not None:
        return _safe_numeric(work[target_col]).dropna()
    return None


def _maybe_smooth_series(series: pd.Series, window: int | None) -> pd.Series:
    if window is None or window <= 1 or len(series) < 2:
        return series
    return series.rolling(window=window, center=True, min_periods=1).mean()


def _load_distribution_arrays(
    *,
    filter_name: str,
    task: str,
    filters_cfg_path: Path,
    max_buildings: int | None,
    max_points: int | None,
    seed: int,
    smooth_window: int | None = None,
) -> DistributionArrays:
    raw_ids, context = run_filter_with_context(filters_cfg_path, filter_name, return_frame=False)
    source_dataset = str(context.get("source_dataset", "resstock")).strip().lower()
    loader = DATASET_TIMESERIES_LOADERS[source_dataset]

    ids = np.asarray(list(raw_ids), dtype=object)
    rng = np.random.default_rng(seed + sum(ord(ch) for ch in f"{filter_name}:{task}"))
    if max_buildings is not None and len(ids) > max_buildings:
        ids = ids[np.sort(rng.choice(len(ids), size=max_buildings, replace=False))]

    x_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    log_ratio_parts: list[np.ndarray] = []
    for raw_id in ids:
        try:
            df, _, _ = loader(raw_id)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            print(f"[Warning] Skipping {filter_name}/{raw_id}: {exc}")
            continue
        except Exception as exc:
            print(f"[Warning] Failed to load {filter_name}/{raw_id}: {exc}")
            continue

        if source_dataset == "resstock":
            series = _resstock_target_series(df, task)
        else:
            series = _external_target_series(df, task)
        if series is None or series.empty:
            continue

        series = _maybe_smooth_series(series, smooth_window)
        values = series.to_numpy(dtype=np.float64, copy=False)
        values = values[np.isfinite(values)]
        arrays = _to_distribution_arrays(values)
        if len(arrays.x):
            x_parts.append(arrays.x)
        if len(arrays.delta):
            delta_parts.append(arrays.delta)
        if len(arrays.log_ratio):
            log_ratio_parts.append(arrays.log_ratio)

    def concat_and_sample(parts: list[np.ndarray], offset: int) -> np.ndarray:
        if not parts:
            return np.empty(0, dtype=np.float64)
        values = np.concatenate(parts).astype(np.float64, copy=False)
        metric_rng = np.random.default_rng(rng.integers(0, np.iinfo(np.int32).max) + offset)
        return _subsample(values, max_points=max_points, rng=metric_rng)

    return DistributionArrays(
        x=concat_and_sample(x_parts, 11),
        delta=concat_and_sample(delta_parts, 23),
        log_ratio=concat_and_sample(log_ratio_parts, 37),
    )


def _to_distribution_arrays(values: np.ndarray, *, eps: float = 1e-9) -> DistributionArrays:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return DistributionArrays(x=x, delta=np.empty(0), log_ratio=np.empty(0))

    prev = x[:-1]
    cur = x[1:]
    finite_pairs = np.isfinite(prev) & np.isfinite(cur)
    prev = prev[finite_pairs]
    cur = cur[finite_pairs]

    delta = cur - prev
    positive = (prev > eps) & (cur > eps)
    log_ratio = np.log(cur[positive] / prev[positive])
    log_ratio = log_ratio[np.isfinite(log_ratio)]
    return DistributionArrays(x=x, delta=delta[np.isfinite(delta)], log_ratio=log_ratio)


def _empirical_wasserstein(values_a: np.ndarray, values_b: np.ndarray) -> float:
    values_a = np.sort(np.asarray(values_a, dtype=np.float64))
    values_b = np.sort(np.asarray(values_b, dtype=np.float64))
    values_a = values_a[np.isfinite(values_a)]
    values_b = values_b[np.isfinite(values_b)]
    if len(values_a) == 0 or len(values_b) == 0:
        return float("nan")
    if _scipy_wasserstein_distance is not None:
        return float(_scipy_wasserstein_distance(values_a, values_b))

    quantiles = np.linspace(0.0, 1.0, max(len(values_a), len(values_b)))
    qa = np.quantile(values_a, quantiles)
    qb = np.quantile(values_b, quantiles)
    return float(np.mean(np.abs(qa - qb)))


def _compute_range(arrays: Iterable[np.ndarray]) -> tuple[float, float]:
    parts = [np.asarray(arr, dtype=np.float64) for arr in arrays if len(arr)]
    if not parts:
        return 0.0, 1.0
    pooled = np.concatenate(parts)
    pooled = pooled[np.isfinite(pooled)]
    if len(pooled) == 0:
        return 0.0, 1.0
    lo, hi = np.quantile(pooled, [0.005, 0.995])
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return 0.0, 1.0
    if math.isclose(lo, hi):
        pad = max(abs(lo) * 0.1, 0.5)
        return lo - pad, hi + pad
    pad = 0.08 * (hi - lo)
    return lo - pad, hi + pad


# def _kde_curve(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
#     values = np.asarray(values, dtype=np.float64)
#     values = values[np.isfinite(values)]
#     if len(values) == 0:
#         return np.zeros_like(grid)
#     if len(values) == 1 or np.allclose(values, values[0]):
#         density = np.zeros_like(grid)
#         density[np.argmin(np.abs(grid - values[0]))] = 1.0
#         return density
#     if _scipy_gaussian_kde is not None:
#         try:
#             density = _scipy_gaussian_kde(values)(grid)
#             density[~np.isfinite(density)] = 0.0
#             return density
#         except Exception:
#             pass

#     bins = min(120, max(20, int(np.sqrt(len(values)))))
#     hist, edges = np.histogram(values, bins=bins, range=(grid[0], grid[-1]), density=True)
#     centers = 0.5 * (edges[:-1] + edges[1:])
#     density = np.interp(grid, centers, hist, left=0.0, right=0.0)
#     kernel_size = 9
#     kernel_x = np.linspace(-2.5, 2.5, kernel_size)
#     kernel = np.exp(-0.5 * kernel_x**2)
#     kernel = kernel / kernel.sum()
#     density = np.convolve(density, kernel, mode="same")
#     density[~np.isfinite(density)] = 0.0
#     return density

def _kde_curve(
    values: np.ndarray,
    grid: np.ndarray,
    bin_width: float = 0.1,
    smooth_kernel_size: int = 21,
    smooth_sigma: float = 4.0,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.zeros_like(grid)

    if len(values) == 1 or np.allclose(values, values[0]):
        density = np.zeros_like(grid)
        density[np.argmin(np.abs(grid - values[0]))] = 1.0
        return density

    if _scipy_gaussian_kde is not None:
        try:
            density = _scipy_gaussian_kde(values)(grid)
            density[~np.isfinite(density)] = 0.0
            return density
        except Exception:
            pass

    if bin_width <= 0:
        raise ValueError("bin_width must be positive")

    bin_edges = np.arange(grid[0], grid[-1] + bin_width, bin_width)

    if len(bin_edges) < 2:
        return np.zeros_like(grid)

    hist, edges = np.histogram(values, bins=bin_edges, density=True)

    centers = 0.5 * (edges[:-1] + edges[1:])
    density = np.interp(grid, centers, hist, left=0.0, right=0.0)

    # Smooth the histogram-based density
    if smooth_kernel_size % 2 == 0:
        smooth_kernel_size += 1  # keep kernel size odd

    kernel_x = np.linspace(-smooth_sigma, smooth_sigma, smooth_kernel_size)
    kernel = np.exp(-0.5 * kernel_x**2)
    kernel = kernel / kernel.sum()

    density = np.convolve(density, kernel, mode="same")
    density[~np.isfinite(density)] = 0.0

    return density


def _empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(np.asarray(values, dtype=np.float64))
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    y = np.arange(1, len(x) + 1, dtype=np.float64) / len(x)
    return x, y


def _plot_metric(
    *,
    real_name: str,
    task: str,
    metric_name: str,
    values_by_name: dict[str, np.ndarray],
    output_path: Path,
    smoothed: bool,
) -> dict[str, float]:
    plt = _get_pyplot()
    spec = METRIC_SPECS[metric_name]
    plot_range = _plot_range(task, metric_name)
    plot_values_by_name = {name: _clip_to_range(values, plot_range) for name, values in values_by_name.items()}
    real_values = plot_values_by_name["real"]
    if plot_range is None:
        x_min, x_max = _compute_range(plot_values_by_name.values())
    else:
        x_min, x_max = plot_range
    grid = np.linspace(x_min, x_max, 350)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(4.8, 3.2))

    legend_labels = {
        "real": f"{real_name}".upper(),
        "all_states": "Synthetic: U.S States I",
        "all_state_v2": "Synthetic: U.S States II",
    }
    line_styles = {"real": "-", "all_states": "--", "all_state_v2": "-."}

    for name in ("real", "all_states", "all_state_v2"):

        if task == "total_load_forecasting":
            density = _kde_curve(
                plot_values_by_name[name],
                grid,
                bin_width=0.01,
                smooth_kernel_size=31,
                smooth_sigma=5.0,
            )

        elif task == "hvac_load_forecasting":
            density = _kde_curve(
                plot_values_by_name[name],
                grid,
                bin_width=0.01,
                smooth_kernel_size=31,
                smooth_sigma=5.0,
            )

        elif task == "temperature_forecasting":
            density = _kde_curve(
                plot_values_by_name[name],
                grid,
                bin_width=0.5,
                smooth_kernel_size=41,
                smooth_sigma=6.0,
            )

        ax.plot(
            grid,
            density,
            color=COLORS[name],
            linestyle=line_styles[name],
            linewidth=2.0,
            label=legend_labels[name],
        )
        if name == "real":
            ax.fill_between(grid, density, color=COLORS[name], alpha=0.12, linewidth=0)

    wd_all_states = _empirical_wasserstein(real_values, plot_values_by_name["all_states"])
    wd_all_state_v2 = _empirical_wasserstein(real_values, plot_values_by_name["all_state_v2"])

    # ax.set_title(f"{spec['title']} - {TASK_DISPLAY_NAMES.get(task, task)}")
    ax.set_xlabel(spec["label"])
    ax.set_ylabel("Density")
    ax.set_xlim(x_min, x_max)
    ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="best")
    # ax.text(
    #     0.02,
    #     0.98,
    #     f"W1 real/all_states = {wd_all_states:.3g}\nW1 real/all_state_v2 = {wd_all_state_v2:.3g}",
    #     transform=ax.transAxes,
    #     ha="left",
    #     va="top",
    #     fontsize=8,
    #     bbox={"facecolor": "white", "edgecolor": "#bdbdbd", "alpha": 0.9, "pad": 3.5},
    # )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "wasserstein_real_vs_all_states": wd_all_states,
        "wasserstein_real_vs_all_state_v2": wd_all_state_v2,
        "plot_x_min": x_min,
        "plot_x_max": x_max,
        "n_real_in_plot_range": len(plot_values_by_name["real"]),
        "n_all_states_in_plot_range": len(plot_values_by_name["all_states"]),
        "n_all_state_v2_in_plot_range": len(plot_values_by_name["all_state_v2"]),
    }


def _plot_metric_cdf(
    *,
    real_name: str,
    task: str,
    metric_name: str,
    values_by_name: dict[str, np.ndarray],
    output_path: Path,
    smoothed: bool,
) -> dict[str, float]:
    plt = _get_pyplot()
    spec = METRIC_SPECS[metric_name]
    plot_range = _plot_range(task, metric_name)
    plot_values_by_name = {name: _clip_to_range(values, plot_range) for name, values in values_by_name.items()}
    real_values = plot_values_by_name["real"]

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(4.8, 3.2))

    legend_labels = {
        "real": f"{real_name}".upper(),
        "all_states": "Synthetic: U.S States I",
        "all_state_v2": "Synthetic: U.S States II",
    }
    line_styles = {"real": "-", "all_states": "--", "all_state_v2": "-."}

    for name in ("real", "all_states", "all_state_v2"):
        x, y = _empirical_cdf(plot_values_by_name[name])
        ax.step(
            x,
            y,
            where="post",
            color=COLORS[name],
            linestyle=line_styles[name],
            linewidth=2.0,
            label=legend_labels[name],
        )

    wd_all_states = _empirical_wasserstein(real_values, plot_values_by_name["all_states"])
    wd_all_state_v2 = _empirical_wasserstein(real_values, plot_values_by_name["all_state_v2"])

    # ax.set_title(f"{spec['title']} CDF - {TASK_DISPLAY_NAMES.get(task, task)}")
    ax.set_xlabel(spec["label"])
    ax.set_ylabel("Cumulative probability")
    if plot_range is not None:
        ax.set_xlim(*plot_range)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, color="#d9d9d9", linewidth=0.6, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="best")
    # ax.text(
    #     0.02,
    #     0.98,
    #     f"W1 real/all_states = {wd_all_states:.3g}\nW1 real/all_state_v2 = {wd_all_state_v2:.3g}",
    #     transform=ax.transAxes,
    #     ha="left",
    #     va="top",
    #     fontsize=8,
    #     bbox={"facecolor": "white", "edgecolor": "#bdbdbd", "alpha": 0.9, "pad": 3.5},
    # )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "wasserstein_real_vs_all_states": wd_all_states,
        "wasserstein_real_vs_all_state_v2": wd_all_state_v2,
    }


def _save_dataset_summary(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, float_format="%.8f")


def compare_real_vs_synth_distributions(
    *,
    tasks: Sequence[str],
    real_dataset_names: Sequence[str] | None = None,
    synthetic_datasets: dict[str, str] | None = None,
    filters_cfg_path: Path = FILTERS_CFG_PATH,
    output_root: Path | None = None,
    max_buildings_per_dataset: int | None = 200,
    max_points_per_metric: int | None = 100_000,
    smooth_real_window: int = 4,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare real external datasets against two synthetic ResStock filters.

    Outputs are written as:
      results/real_vs_synth_dist/{raw_real,smoothed_real}/{dataset}/{task}/
    """
    output_root = output_root or (RESULTS_DIR / "real_vs_synth_dist")
    synthetic_datasets = synthetic_datasets or SYNTHETIC_DATASETS
    selected_tasks = list(tasks)
    selected_real_datasets = resolve_real_datasets(real_dataset_names, filters_cfg_path=filters_cfg_path)

    synthetic_by_task: dict[str, dict[str, DistributionArrays]] = {}
    for task in selected_tasks:
        synthetic_by_task[task] = {}
        for synth_label, filter_name in synthetic_datasets.items():
            print(f"Loading synthetic distribution: {synth_label} ({filter_name}) task={task}")
            arrays = _load_distribution_arrays(
                filter_name=filter_name,
                task=task,
                filters_cfg_path=filters_cfg_path,
                max_buildings=max_buildings_per_dataset,
                max_points=max_points_per_metric,
                seed=seed,
            )
            synthetic_by_task[task][synth_label] = arrays

    rows: list[dict] = []
    for real_name in selected_real_datasets:
        supported_tasks = set(REAL_DATASET_TASK_SUPPORT.get(real_name, ()))
        for task in selected_tasks:
            if task not in supported_tasks:
                print(f"Skipping unsupported real dataset/task: dataset={real_name} task={task}")
                continue

            # for smoothed in (False, True):
            for smoothed in [False]: # Not doing smooth vs raw comparison for now.
                mode = "smoothed_real" if smoothed else "raw_real"
                print(f"Loading real distribution: dataset={real_name} task={task} mode={mode}")
                real_arrays = _load_distribution_arrays(
                    filter_name=real_name,
                    task=task,
                    filters_cfg_path=filters_cfg_path,
                    max_buildings=max_buildings_per_dataset,
                    max_points=max_points_per_metric,
                    seed=seed,
                    smooth_window=smooth_real_window if smoothed else None,
                )
                task_dir = output_root / mode / _sanitize_filename(real_name) / _sanitize_filename(task)

                for metric_name, spec in METRIC_SPECS.items():
                    values_by_name = {
                        "real": getattr(real_arrays, metric_name),
                        "all_states": getattr(synthetic_by_task[task]["all_states"], metric_name),
                        "all_state_v2": getattr(synthetic_by_task[task]["all_state_v2"], metric_name),
                    }
                    plot_path = task_dir / spec["filename"]
                    distances = _plot_metric(
                        real_name=real_name,
                        task=task,
                        metric_name=metric_name,
                        values_by_name=values_by_name,
                        output_path=plot_path,
                        smoothed=smoothed,
                    )
                    cdf_plot_path = task_dir / spec["filename"].replace(".pdf", "_cdf.pdf")
                    _plot_metric_cdf(
                        real_name=real_name,
                        task=task,
                        metric_name=metric_name,
                        values_by_name=values_by_name,
                        output_path=cdf_plot_path,
                        smoothed=smoothed,
                    )
                    rows.append(
                        {
                            "mode": mode,
                            "dataset": real_name,
                            "task": task,
                            "metric": metric_name,
                            "n_real": len(values_by_name["real"]),
                            "n_all_states": len(values_by_name["all_states"]),
                            "n_all_state_v2": len(values_by_name["all_state_v2"]),
                            "plot_path": str(plot_path),
                            "cdf_plot_path": str(cdf_plot_path),
                            **distances,
                        }
                    )

                _save_dataset_summary(
                    [row for row in rows if row["mode"] == mode and row["dataset"] == real_name and row["task"] == task],
                    task_dir / "wasserstein_summary.csv",
                )

    summary_df = pd.DataFrame(rows)
    summary_path = output_root / "wasserstein_summary_all.csv"
    output_root.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False, float_format="%.8f")
    print(f"Saved real-vs-synthetic distribution summary to: {summary_path}")
    return summary_df

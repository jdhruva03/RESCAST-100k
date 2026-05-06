import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from src_results.constants import DB_PATH, HEATMAPS_ROOT_DIR, DOMAIN_PREFIXES, VALID_METRICS


def load_cross_split_metrics_from_db(
    task: str,
    metric: str,
    split_order: list[str],
    models: list[str],
) -> pd.DataFrame:
    """
    Load cross-split train/test metrics for one task from the runs DB.
    Returns columns: model, train_name, test_name, metric_value.
    """
    if metric not in VALID_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of: {VALID_METRICS}")
    if not split_order or not models:
        return pd.DataFrame(columns=["model", "train_name", "test_name", "metric_value"])
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database file not found at: {DB_PATH}")

    split_placeholders = ",".join(["?"] * len(split_order))
    model_placeholders = ",".join(["?"] * len(models))
    query = f"""
        SELECT model, train_name, test_name, {metric} AS metric_value
        FROM runs
        WHERE task = ?
          AND model IN ({model_placeholders})
          AND {metric} IS NOT NULL
          AND train_name IN ({split_placeholders})
          AND test_name IN ({split_placeholders})
    """
    params = [task, *models, *split_order, *split_order]

    con = sqlite3.connect(DB_PATH)
    try:
        raw_df = pd.read_sql_query(query, con, params=params)
    finally:
        con.close()

    if raw_df.empty:
        return pd.DataFrame(columns=["model", "train_name", "test_name", "metric_value"])

    grouped_df = (
        raw_df.groupby(["model", "train_name", "test_name"], dropna=False)["metric_value"]
        .mean()
        .reset_index()
    )
    return grouped_df


def _build_split_pair_matrix(model_df: pd.DataFrame, split_order: list[str]) -> np.ndarray:
    """
    Build a train-split x test-split matrix for one model from DB rows.
    """
    n = len(split_order)
    if model_df.empty:
        return np.full((n, n), np.nan, dtype=float)

    pivot = (
        model_df.pivot_table(index="train_name", columns="test_name", values="metric_value", aggfunc="mean")
        .reindex(index=split_order, columns=split_order)
    )
    return pivot.to_numpy(dtype=float)


def _abbreviate_split_name(split_name: str, max_len: int = 16) -> str:
    """
    Create a compact display label for split names used on heatmap ticks.
    """
    base = split_name
    for prefix in DOMAIN_PREFIXES.values():
        if base.startswith(prefix):
            base = base[len(prefix) :]
            break

    base = base.replace("_", " ").strip()
    if len(base) <= max_len:
        return base

    tokens = [tok for tok in base.split() if tok]
    initials = "".join(tok[0] for tok in tokens).upper()
    if 2 <= len(initials) <= max_len:
        return initials

    if max_len <= 3:
        return base[:max_len]
    return base[: max_len - 3].rstrip() + "..."


def _short_tick_labels(split_order: list[str], max_len: int = 16) -> list[str]:
    """
    Build readable, unique short labels for axis ticks.
    """
    labels = [_abbreviate_split_name(name, max_len=max_len) for name in split_order]
    used = {}
    unique_labels = []
    for label in labels:
        count = used.get(label, 0) + 1
        used[label] = count
        if count == 1:
            unique_labels.append(label)
            continue

        suffix = f" ({count})"
        trim_len = max(1, max_len - len(suffix))
        unique_labels.append(label[:trim_len].rstrip() + suffix)

    return unique_labels


def _compute_heatmap_color_limits(
    finite_values: list[float],
    *,
    iqr_multiplier: float = 1.5,
    min_values_for_robust_scaling: int = 8,
) -> tuple[float, float, bool, bool]:
    """
    Compute a shared heatmap color scale while ignoring extreme outliers.

    Uses Tukey fences (Q1/Q3 +/- iqr_multiplier * IQR) when there are enough
    values to estimate a stable distribution. Values beyond the fences are not
    removed from the matrix; they simply saturate at the ends of the colormap.
    """
    values = np.asarray(finite_values, dtype=float)
    if values.size == 0:
        raise ValueError("Expected at least one finite value to compute heatmap color limits.")

    raw_vmin = float(np.min(values))
    raw_vmax = float(np.max(values))
    if raw_vmin == raw_vmax:
        return raw_vmin, raw_vmin + 1e-9, False, False

    if values.size < min_values_for_robust_scaling:
        return raw_vmin, raw_vmax, False, False

    q1, q3 = np.quantile(values, [0.25, 0.75])
    iqr = float(q3 - q1)
    if not np.isfinite(iqr) or iqr <= 0:
        return raw_vmin, raw_vmax, False, False

    robust_vmin = max(raw_vmin, float(q1 - iqr_multiplier * iqr))
    robust_vmax = min(raw_vmax, float(q3 + iqr_multiplier * iqr))
    if robust_vmin >= robust_vmax:
        return raw_vmin, raw_vmax, False, False

    lower_clipped = robust_vmin > raw_vmin
    upper_clipped = robust_vmax < raw_vmax
    if not lower_clipped and not upper_clipped:
        return raw_vmin, raw_vmax, False, False

    return robust_vmin, robust_vmax, lower_clipped, upper_clipped


def _format_heatmap_value(value: float) -> str:
    """
    Keep cell annotations compact when a failed run produces a huge metric.
    """
    magnitude = abs(value)
    if magnitude >= 1_000 or (0 < magnitude < 0.001):
        return f"{value:.2e}"
    return f"{value:.3f}"


def create_domain_heatmap_pdf(
    domain: str,
    task: str,
    metric: str,
    split_order: list[str],
    models: list[str],
    output_file: Path,
) -> bool:
    """
    Create one (possibly multi-page) PDF for (domain, task, metric) containing
    one heatmap per model.
    """
    if metric not in VALID_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of: {VALID_METRICS}")
    db_df = load_cross_split_metrics_from_db(task=task, metric=metric, split_order=split_order, models=models)
    if db_df.empty:
        return False

    model_matrices = {}
    finite_values = []
    for model in models:
        model_df = db_df[db_df["model"] == model]
        matrix = _build_split_pair_matrix(model_df, split_order)
        model_matrices[model] = matrix
        finite_values.extend([float(v) for v in matrix[np.isfinite(matrix)]])

    if not finite_values:
        return False

    vmin, vmax, lower_clipped, upper_clipped = _compute_heatmap_color_limits(finite_values)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    cmap = plt.cm.OrRd.copy()
    cmap.set_bad(color="#efefef")
    split_idx = np.arange(len(split_order))
    tick_labels = _short_tick_labels(split_order, max_len=16)

    models_per_page = 6
    total_pages = max(1, math.ceil(len(models) / models_per_page))

    with PdfPages(output_file) as pdf:
        for page_idx in range(total_pages):
            start = page_idx * models_per_page
            end = start + models_per_page
            page_models = models[start:end]

            n_page_models = len(page_models)
            n_cols = 2 if n_page_models > 1 else 1
            n_rows = math.ceil(n_page_models / n_cols)

            # Scale figure size by both matrix width and subplot grid.
            cell_width = max(4.8, 0.6 * len(split_order) + 1.8)
            cell_height = max(3.8, 0.45 * len(split_order) + 1.4)
            fig_width = cell_width * n_cols + 1.4
            fig_height = cell_height * n_rows + 0.9

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_width, fig_height), squeeze=False)
            flat_axes = axes.flatten()
            used_axes = []
            last_im = None
            colorbar_extend = "neither"
            if lower_clipped and upper_clipped:
                colorbar_extend = "both"
            elif lower_clipped:
                colorbar_extend = "min"
            elif upper_clipped:
                colorbar_extend = "max"

            value_fontsize = 7 if len(split_order) <= 10 else 6
            tick_fontsize = 8 if len(split_order) <= 14 else 7

            for ax, model in zip(flat_axes, page_models):
                matrix = model_matrices[model]
                last_im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
                used_axes.append(ax)

                ax.set_title(model, fontsize=11, pad=6)
                ax.set_xticks(split_idx)
                ax.set_yticks(split_idx)
                ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=tick_fontsize)
                ax.set_yticklabels(tick_labels, fontsize=tick_fontsize)
                ax.set_xlabel("Test Split")
                ax.set_ylabel("Train Split")

                for i in split_idx:
                    for j in split_idx:
                        value = matrix[i, j]
                        if np.isfinite(value):
                            ax.text(
                                j,
                                i,
                                _format_heatmap_value(float(value)),
                                ha="center",
                                va="center",
                                fontsize=value_fontsize,
                                color="black",
                            )

            for ax in flat_axes[n_page_models:]:
                ax.axis("off")

            title = f"{domain} | {task} | {metric.upper()}"
            if lower_clipped or upper_clipped:
                title = f"{title} | robust scale"
            if total_pages > 1:
                title = f"{title} | page {page_idx + 1}/{total_pages}"
            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)

            if last_im is not None and used_axes:
                cbar = fig.colorbar(last_im, ax=used_axes, fraction=0.02, pad=0.015, extend=colorbar_extend)
                colorbar_label = metric.upper()
                if lower_clipped or upper_clipped:
                    colorbar_label = f"{colorbar_label} (outlier-clipped)"
                cbar.set_label(colorbar_label, rotation=90)

            plt.tight_layout(rect=[0, 0, 0.97, 0.98])
            pdf.savefig(fig, dpi=300)
            plt.close(fig)

    return True


def create_all_domain_heatmap_pdfs(
    domain_splits: dict,
    tasks: list[str],
    models: list[str],
    metrics: list[str],
) -> list[Path]:
    """
    Generate all requested domain/task/metric heatmap PDFs.
    """
    generated_files = []
    for domain, split_names in domain_splits.items():
        for task in tasks:
            for metric in metrics:
                outfile = HEATMAPS_ROOT_DIR / domain / task / f"{metric}.pdf"
                created = create_domain_heatmap_pdf(
                    domain=domain,
                    task=task,
                    metric=metric,
                    split_order=split_names,
                    models=models,
                    output_file=outfile,
                )
                if created:
                    generated_files.append(outfile)
    return generated_files

import math
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from src_utils.settings import ROOT_DIR


ATTENTION_MAPS_ROOT_DIR = Path(ROOT_DIR) / "results" / "attention_maps"


def _normalize_block_size(block_size: Optional[tuple[int, int] | int]) -> Optional[tuple[int, int]]:
    if block_size is None:
        return None
    if isinstance(block_size, int):
        if block_size <= 0:
            raise ValueError("block_size must be a positive integer.")
        return (block_size, block_size)
    if len(block_size) != 2:
        raise ValueError("block_size must be an int or a tuple of length 2.")
    block_h, block_w = int(block_size[0]), int(block_size[1])
    if block_h <= 0 or block_w <= 0:
        raise ValueError("block_size entries must be positive.")
    return (block_h, block_w)


def _load_attention_npz(npz_path: Path) -> tuple[np.ndarray, int]:
    with np.load(npz_path, allow_pickle=False) as payload:
        if "avg_attention" not in payload:
            raise KeyError(f"Missing 'avg_attention' in {npz_path}")
        avg_attention = np.asarray(payload["avg_attention"], dtype=np.float32)

        if "num_samples" in payload:
            num_samples = int(np.asarray(payload["num_samples"]).item())
        else:
            num_samples = 0

    if avg_attention.ndim != 3:
        raise ValueError(f"Expected avg_attention shape [H, K, K], got {avg_attention.shape} in {npz_path}")
    return avg_attention, num_samples


def _block_average(matrix: np.ndarray, block_size: tuple[int, int]) -> np.ndarray:
    block_h, block_w = block_size
    rows, cols = matrix.shape
    out_rows = math.ceil(rows / block_h)
    out_cols = math.ceil(cols / block_w)
    reduced = np.full((out_rows, out_cols), np.nan, dtype=np.float32)

    for out_i in range(out_rows):
        r0 = out_i * block_h
        r1 = min((out_i + 1) * block_h, rows)
        for out_j in range(out_cols):
            c0 = out_j * block_w
            c1 = min((out_j + 1) * block_w, cols)
            block = matrix[r0:r1, c0:c1]
            finite = block[np.isfinite(block)]
            if finite.size:
                reduced[out_i, out_j] = float(finite.mean())
    return reduced


def _convolve_axis(values: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    return np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="same"), axis, values)


def _gaussian_blur_nan_safe(matrix: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return matrix

    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(xs ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
    kernel /= np.sum(kernel)

    finite_mask = np.isfinite(matrix)
    data = np.where(finite_mask, matrix, 0.0).astype(np.float32)
    weights = finite_mask.astype(np.float32)

    smooth_data = _convolve_axis(_convolve_axis(data, kernel, axis=0), kernel, axis=1)
    smooth_weights = _convolve_axis(_convolve_axis(weights, kernel, axis=0), kernel, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        smoothed = np.where(smooth_weights > 1e-8, smooth_data / smooth_weights, np.nan)
    return smoothed.astype(np.float32)


def _apply_aggregation(
    matrix: np.ndarray,
    block_size: Optional[tuple[int, int] | int] = (4, 4),
    gaussian_sigma: Optional[float] = None,
) -> np.ndarray:
    aggregated = np.asarray(matrix, dtype=np.float32)
    block = _normalize_block_size(block_size)
    if block is not None:
        aggregated = _block_average(aggregated, block)
    if gaussian_sigma is not None:
        aggregated = _gaussian_blur_nan_safe(aggregated, float(gaussian_sigma))
    return aggregated


def _compute_dominant_token_cap(
    matrices: list[np.ndarray],
    dominant_token_index: int,
    dominant_token_quantile: float,
    dominant_token_margin: float,
) -> tuple[Optional[float], Optional[float]]:
    """
    Compute a robust cap based on non-dominant-token values across matrices.
    Returns (base_upper, cap). If unavailable/invalid, returns (None, None).
    """
    non_dominant_values = []
    for matrix in matrices:
        if matrix.ndim != 2:
            continue
        if not (0 <= dominant_token_index < matrix.shape[1]):
            continue
        if matrix.shape[1] <= 1:
            continue

        non_dominant = np.delete(matrix, dominant_token_index, axis=1)
        finite = non_dominant[np.isfinite(non_dominant)]
        if finite.size:
            non_dominant_values.append(finite.astype(np.float32, copy=False))

    if not non_dominant_values:
        return None, None

    all_non_dominant = np.concatenate(non_dominant_values, axis=0)
    if all_non_dominant.size == 0:
        return None, None

    base_upper = float(np.nanquantile(all_non_dominant, dominant_token_quantile))
    if (not np.isfinite(base_upper)) or (base_upper <= 0):
        fallback_upper = float(np.nanmax(all_non_dominant))
        if (not np.isfinite(fallback_upper)) or (fallback_upper <= 0):
            return None, None
        base_upper = fallback_upper

    cap = base_upper * (1.0 + dominant_token_margin)
    if (not np.isfinite(cap)) or (cap <= 0):
        return None, None

    return base_upper, cap


def _apply_dominant_token_display_cap(
    matrix: np.ndarray,
    dominant_token_index: int,
    cap_value: float,
) -> np.ndarray:
    """
    Return a display matrix where only one token column is clipped.
    """
    if matrix.ndim != 2:
        return matrix
    if not (0 <= dominant_token_index < matrix.shape[1]):
        return matrix

    display_matrix = matrix.copy()
    np.minimum(display_matrix[:, dominant_token_index], cap_value, out=display_matrix[:, dominant_token_index])
    return display_matrix


def _short_split_label(split_name: str, max_len: int = 22) -> str:
    label = split_name
    for prefix in ("state_", "cz_", "wall_", "heat_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
            break
    label = label.replace("_", " ").strip()
    if len(label) <= max_len:
        return label
    return label[: max_len - 3].rstrip() + "..."


def create_attention_head_pdfs(
    domain_splits: dict,
    task: str,
    model: str,
    train_filter: str,
    block_size: Optional[tuple[int, int] | int] = (4, 4),
    gaussian_sigma: Optional[float] = None,
    attention_root_dir: Optional[Path] = None,
    output_root_dir: Optional[Path] = None,
    cmap: str = "viridis", # "OrRd",
    apply_dominant_token_cap: bool = True,
    dominant_token_index: int = 0,
    dominant_token_quantile: float = 0.99,
    dominant_token_margin: float = 0.15,
) -> list[Path]:
    """
    Generate one PDF per attention head for a single (task, model, train_filter) scope.
    Input NPZs are expected at:
      results/attention_maps/{task}/{model}/{train_filter}/{test_split}.npz
    """
    if not domain_splits:
        return []

    attention_root = Path(attention_root_dir) if attention_root_dir is not None else ATTENTION_MAPS_ROOT_DIR
    output_root = Path(output_root_dir) if output_root_dir is not None else (ATTENTION_MAPS_ROOT_DIR / "pdfs")
    if not (0.0 <= float(dominant_token_quantile) <= 1.0):
        raise ValueError("dominant_token_quantile must be in [0, 1].")
    if float(dominant_token_margin) < 0.0:
        raise ValueError("dominant_token_margin must be >= 0.")

    domain_items = list(domain_splits.items())
    max_splits = max((len(splits) for _, splits in domain_items), default=0)
    if max_splits == 0:
        return []

    split_payloads = {}
    expected_heads = None
    for domain, splits in domain_items:
        for split_name in splits:
            npz_path = attention_root / task / model / train_filter / f"{split_name}.npz"
            if not npz_path.exists():
                continue
            avg_attention, num_samples = _load_attention_npz(npz_path)
            n_heads = int(avg_attention.shape[0])
            if expected_heads is None:
                expected_heads = n_heads
            if n_heads != expected_heads:
                print(
                    f"[AttentionPlot] Skipping {npz_path} due to nhead mismatch "
                    f"(expected={expected_heads}, got={n_heads})"
                )
                continue

            split_payloads[(domain, split_name)] = {
                "avg_attention": avg_attention,
                "num_samples": num_samples,
            }

    if not split_payloads:
        print(
            f"[AttentionPlot] No attention maps found for task={task}, model={model}, "
            f"train_filter={train_filter}"
        )
        return []

    assert expected_heads is not None
    output_dir = output_root / task / model / train_filter
    output_dir.mkdir(parents=True, exist_ok=True)

    generated_files = []
    for head_idx in range(expected_heads):
        processed_maps = {}
        for split_key, payload in split_payloads.items():
            matrix = payload["avg_attention"][head_idx]
            matrix = _apply_aggregation(matrix, block_size=block_size, gaussian_sigma=gaussian_sigma)
            processed_maps[split_key] = matrix

        if not processed_maps:
            continue

        display_maps = {}
        base_upper = None
        token_cap = None
        if apply_dominant_token_cap:
            base_upper, token_cap = _compute_dominant_token_cap(
                matrices=list(processed_maps.values()),
                dominant_token_index=dominant_token_index,
                dominant_token_quantile=dominant_token_quantile,
                dominant_token_margin=dominant_token_margin,
            )

        for split_key, matrix in processed_maps.items():
            if apply_dominant_token_cap and token_cap is not None:
                display_maps[split_key] = _apply_dominant_token_display_cap(
                    matrix=matrix,
                    dominant_token_index=dominant_token_index,
                    cap_value=token_cap,
                )
            else:
                display_maps[split_key] = matrix

        finite_values = []
        for matrix in display_maps.values():
            finite = matrix[np.isfinite(matrix)]
            if finite.size:
                finite_values.extend(finite.tolist())

        if not finite_values:
            continue

        vmin = float(np.min(finite_values))
        if apply_dominant_token_cap and (base_upper is not None) and (token_cap is not None):
            vmax = float(max(base_upper, token_cap))
        else:
            vmax = float(np.max(finite_values))
        if vmin == vmax:
            vmax = vmin + 1e-9

        n_domains = len(domain_items)
        fig_width = max(8.0, 2.8 * max_splits)
        fig_height = max(6.0, 2.8 * n_domains)
        fig, axes = plt.subplots(n_domains, max_splits, figsize=(fig_width, fig_height), squeeze=False)
        last_im = None

        for row_idx, (domain, splits) in enumerate(domain_items):
            for col_idx in range(max_splits):
                ax = axes[row_idx, col_idx]

                if col_idx >= len(splits):
                    ax.axis("off")
                    continue

                split_name = splits[col_idx]
                split_key = (domain, split_name)
                matrix = display_maps.get(split_key)

                if matrix is None:
                    ax.set_facecolor("#f4f4f4")
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=8, color="#666666")
                else:
                    last_im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(_short_split_label(split_name), fontsize=9, pad=4)
                if col_idx == 0:
                    ax.set_ylabel(domain, fontsize=10)

        if last_im is not None:
            colorbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01)
            colorbar.set_label("Attention Weight")

        fig.suptitle(
            f"Head {head_idx} | {task} | {model} | train={train_filter}",
            fontsize=12,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout(rect=[0, 0, 0.96, 0.98])

        output_file = output_dir / f"head_{head_idx}.pdf"
        fig.savefig(output_file, dpi=300)
        plt.close(fig)
        generated_files.append(output_file)

    return generated_files

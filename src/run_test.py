import os
import re
import yaml
import random
import math
from pathlib import Path
import time
from typing import Optional, Dict, List, Tuple
import hashlib
import json
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pyarrow as pa
import pyarrow.parquet as pq

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


import src_dataset.dataset as ds_mod
import src_models.models as models_mod
import src_tvt.train_val_test as tvt_mod
from src_models.model_configs import get_model_cfg, VALID_MODEL_NAMES

# from src_utils.run_filters import run_filter
import src_utils.utils as utils_mod
from src_utils.utils import plot_prediction_grid
from src_utils.settings import ROOT_DIR, TASKS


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


def _sanitize_filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")


def _save_error_distribution_plots(
    *,
    error_distributions: Dict[str, np.ndarray],
    model_name: str,
    task_name: str,
    train_filter_name: str,
    test_filter_name: str,
) -> list[str]:
    out_dir = os.path.join(
        ROOT_DIR,
        "figures",
        "error_distributions",
        _sanitize_filename_part(model_name),
        _sanitize_filename_part(task_name),
    )
    os.makedirs(out_dir, exist_ok=True)

    written_paths: list[str] = []
    for metric_name, values in error_distributions.items():
        arr = np.asarray(values, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        bins = min(50, max(10, int(np.sqrt(arr.size))))
        ax.hist(arr, bins=bins, color="#3b82f6", edgecolor="white", alpha=0.9)
        ax.set_title(f"{model_name} | {task_name} | {metric_name.upper()} error distribution")
        ax.set_xlabel(metric_name.upper())
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)

        save_name = (
            f"{_sanitize_filename_part(train_filter_name)}_"
            f"{_sanitize_filename_part(test_filter_name)}_"
            f"{_sanitize_filename_part(metric_name)}_dist.png"
        )
        save_path = os.path.join(out_dir, save_name)
        fig.tight_layout()
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written_paths.append(save_path)

    return written_paths

def run_test(
    model_cfg: models_mod.ModelCfg,
    current_task: str,
    train_filter_name: str,
    test_filter_name: str,
    num_buildings: int = 100,
    max_testing_samples: Optional[int] = None,
    test_loader: Optional[DataLoader] = None,
    device: Optional[str] = None,
    masked_tvt: bool = False,
    masked_weather_prob: float = 0.6,
    masked_hvac_pair_prob: float = 0.9,
    masked_house_key_keep_prob: float = 0.9,
    masked_house_other_drop_prob: float = 0.9,
    masked_house_key_patterns: Optional[List[str]] = None,
):

    # Create local variables
    MODEL_CFG = model_cfg
    CURRENT_TASK = current_task
    TRAIN_FILTER_NAME = train_filter_name
    TEST_FILTER_NAME = test_filter_name
    NUM_TEST_BUILDINGS = num_buildings
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if test_loader is None:
        filters_cfg_file = os.path.join(ROOT_DIR, "config", "filters.yaml")
        test_ids, test_times, test_filter_context = utils_mod.get_filter_ids_and_time(
            filters_cfg_file,
            TEST_FILTER_NAME,
            n=NUM_TEST_BUILDINGS,
            return_context=True,
        )

        task_config_file = ds_mod.get_config_file_name(task_name=CURRENT_TASK)
        test_loader = ds_mod.get_single_dataloader(
            model_cfg,
            ids=test_ids,
            time_range=test_times,
            config_path=task_config_file,
            TASKS=TASKS,
            task_name=CURRENT_TASK,
            # split_name="test",
            split_name="train",
            cache_tag=TEST_FILTER_NAME,
            source_dataset=str(test_filter_context.get("source_dataset", "resstock")),
            filter_context=test_filter_context,
            max_testing_samples=max_testing_samples,
        )
    else:
        print("Using provided test loader.")


    # ===================================================
    # -------- Evaluate and plot a trained model --------
    # ===================================================
    print("\nEvaluating and plotting a trained model...")
    # Load a trained model (Transformer or LSTM)
    test_loader_sample = next(iter(test_loader))
    n_weather = test_loader_sample["prev_weather"].shape[-1]
    n_hvac    = test_loader_sample["prev_hvac_setpoint"].shape[-1]
    n_house   = test_loader_sample["house_properties"].shape[-1]
    n_enc_in = 1 + n_weather + n_hvac
    n_fut_in = n_weather + n_hvac

    # *** NEW: Infer context/pred lengths ***
    ctx_len = test_loader_sample["prev_target"].shape[1]
    pred_len = test_loader_sample["target"].shape[1]

    if MODEL_CFG.loss_name == "da_ce":
        da_ce_meta = tvt_mod._extract_da_ce_meta(test_loader)
        MODEL_CFG.da_ce_num_bins = int(da_ce_meta["num_bins"])
        print(
            f"[DA-CE] Using bins from task config: min={da_ce_meta['bin_min']}, "
            f"max={da_ce_meta['bin_max']}, delta={da_ce_meta['bin_delta']}, "
            f"num_bins={da_ce_meta['num_bins']}"
        )

    trained_model = models_mod.build_model(
        model_name=MODEL_CFG.model_name,   # or "LSTM"
        model_cfg=MODEL_CFG,               # pass the entire config to the model builder
        n_enc_in=n_enc_in,         # 1 target + 3 weather + 1 hvac
        n_fut_in=n_fut_in,             # 3 weather + 1 hvac
        
        n_house=n_house,                   # number of house properties

        # SQ-CFT specific args
        d_exo=n_weather,
        d_ctrl=n_hvac,
        ctx_len=ctx_len,      # context length
        pred_len=pred_len,    # prediction horizon
        patch_len=MODEL_CFG.patch_len,  # patch length

        d_model=MODEL_CFG.d_model,
        nhead=MODEL_CFG.nhead,
        enc_layers=MODEL_CFG.enc_layers,
        dec_layers=MODEL_CFG.dec_layers,
        dim_feedforward=MODEL_CFG.dim_feedforward,
        dropout=MODEL_CFG.dropout
    )
    trained_model.to(resolved_device)
    # _configure_inductor_cache_guards()
    trained_model = torch.compile(trained_model)
    
    model_dir_name = MODEL_CFG.model_name+"_"+CURRENT_TASK
    # model_epoch_num = 5
    # # trained_model_load_path = os.path.join(ROOT_DIR, "models", model_dir_name, f"model_epoch_{str(model_epoch_num)}.pth")
    trained_model_load_path = os.path.join(ROOT_DIR, "models", model_dir_name, f"{TRAIN_FILTER_NAME}_model_epoch_best.pth")
    trained_model.load_state_dict(torch.load(trained_model_load_path, map_location=resolved_device))

    print("\n")
    print("==================================================")
    print("        Evaluating metrics on test dataset."      )
    print("==================================================")

    # === Attention capture during test eval (optional, hook-based) ===
    # --- Capture only if the underlying model exposes the attention API. ---
    base_model = getattr(trained_model, "_orig_mod", trained_model)
    supports_attention_capture = hasattr(base_model, "enable_last_encoder_attn_capture") and hasattr(
        base_model, "get_last_encoder_attn_average"
    )
    if supports_attention_capture:
        base_model.enable_last_encoder_attn_capture(enabled=True, reset=True)

    # Run evaluation
    results = tvt_mod.run_eval(
        trained_model,
        test_loader,
        model_name=MODEL_CFG.model_name,
        model_cfg=MODEL_CFG,
        device=resolved_device,
        masked_tvt=masked_tvt,
        masked_weather_prob=masked_weather_prob,
        masked_hvac_pair_prob=masked_hvac_pair_prob,
        masked_house_key_keep_prob=masked_house_key_keep_prob,
        masked_house_other_drop_prob=masked_house_other_drop_prob,
        masked_house_key_patterns=masked_house_key_patterns,
        return_error_distributions=True,
    )

    attention_payload = None
    if supports_attention_capture:
        attention_payload = base_model.get_last_encoder_attn_average()
        base_model.enable_last_encoder_attn_capture(enabled=False, reset=False)
        base_model.reset_last_encoder_attn_capture()

    # === Persist averaged attention maps ===
    # --- Saved as one NPZ per test split: results/attention_maps/{task}/{model}/{train}/{test}.npz ---
    if attention_payload is not None:
        avg_attention = attention_payload["avg_attention"].detach().cpu().numpy().astype(np.float32)
        num_samples = int(attention_payload["num_samples"])
        attention_save_path = os.path.join(
            ROOT_DIR,
            "results",
            "attention_maps",
            CURRENT_TASK,
            MODEL_CFG.model_name,
            TRAIN_FILTER_NAME,
            f"{TEST_FILTER_NAME}.npz",
        )
        os.makedirs(os.path.dirname(attention_save_path), exist_ok=True)
        np.savez_compressed(
            attention_save_path,
            avg_attention=avg_attention,
            num_samples=np.int64(num_samples),
            task=np.array(CURRENT_TASK),
            model=np.array(MODEL_CFG.model_name),
            train_filter=np.array(TRAIN_FILTER_NAME),
            test_filter=np.array(TEST_FILTER_NAME),
        )
        print(f"Attention maps saved to: {attention_save_path}")

    # Save results to a text file
    # Formate: Task, Model, MSE, MAE, RMSE, NRMSE (%), MASE
    results_save_path = os.path.join(ROOT_DIR, "results", TRAIN_FILTER_NAME, "evaluation_results.txt")
    os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
    with open(results_save_path, "a") as f:
        f.write(
            f"{CURRENT_TASK}, {MODEL_CFG.model_name}, "
            f"{results['MSE']:.4f}, {results['MAE']:.4f}, {results['RMSE']:.4f}, "
            f"{results['NRMSE (%)']:.2f}, {results['MASE']:.4f}"
        )
        if MODEL_CFG.loss_name in {"quantile", "da_ce"}:
            f.write(f", {results['CRPS']:.4f}")
        f.write("\n")
    print(f"Results saved to: {results_save_path}")

    error_distribution_paths = _save_error_distribution_plots(
        error_distributions=results.get("error_distributions", {}),
        model_name=MODEL_CFG.model_name,
        task_name=CURRENT_TASK,
        train_filter_name=TRAIN_FILTER_NAME,
        test_filter_name=TEST_FILTER_NAME,
    )
    if error_distribution_paths:
        print("Saved error distribution plots:")
        for path in error_distribution_paths:
            print(f"  - {path}")

    # Save results to DB
    # ... compute metrics
    utils_mod.log_metrics(
        model=MODEL_CFG.model_name,
        task=CURRENT_TASK,
        train_name=TRAIN_FILTER_NAME,
        test_name=TEST_FILTER_NAME,
        mse=results['MSE'],
        rmse=results['RMSE'],
        mae=results['MAE'],
        nrmse=results['NRMSE (%)'],
        mase=results['MASE'],
        crps=results.get('CRPS', None),
        # extra_json='{"epochs": 50, "lr": 1e-3}'
    )

    # plot_save_dir = os.path.join(ROOT_DIR, "figures", TRAIN_FILTER_NAME)
    plot_save_dir = os.path.join(ROOT_DIR, "figures", MODEL_CFG.model_name)
    os.makedirs(plot_save_dir, exist_ok=True)
    plot_prediction_grid(
        model=trained_model,
        model_cfg=MODEL_CFG,
        loader=test_loader,
        model_name=MODEL_CFG.model_name,
        N=2,                          # NxN grid
        seed=33,
        savepath=os.path.join(plot_save_dir, f"{MODEL_CFG.model_name}_{CURRENT_TASK}_{TRAIN_FILTER_NAME}_{TEST_FILTER_NAME}_actual_v_pred.pdf"),  # or None to display
        use_tex=False,                # True if your LaTeX setup is available
        title=f"{MODEL_CFG.model_name}_{CURRENT_TASK}_{TRAIN_FILTER_NAME}_{TEST_FILTER_NAME}_actual_v_pred.pdf"
    )
    # ===================================================
    # ===================================================

    return 


def parse_args():
    parser = argparse.ArgumentParser(description="Forecasting experiments")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, choices=VALID_MODEL_NAMES)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--test_filter", "--test-filter", dest="test_filter", type=str, required=True, help="Name of the testing filter from filters.yaml")
    parser.add_argument("--train_filter", "--train-filter", dest="train_filter", type=str, required=True, help="Name of the training filter from filters.yaml")
    parser.add_argument("--masked-tvt", action="store_true", help="Enable covariate and house-property masking during evaluation (robust model only).")
    parser.add_argument("--masked-weather-prob", type=float, default=0.6, help="Per-sample per-weather-channel masking probability.")
    parser.add_argument("--masked-hvac-pair-prob", type=float, default=0.9, help="Per-sample tandem masking probability for both HVAC setpoints.")
    parser.add_argument("--masked-house-key-keep-prob", type=float, default=0.9, help="Per-sample keep probability for key house properties.")
    parser.add_argument("--masked-house-other-drop-prob", type=float, default=0.9, help="Per-sample drop probability for non-key house properties.")
    parser.add_argument(
        "--masked-house-key-patterns",
        nargs="*",
        default=None,
        help="Optional regex patterns to identify key house features (default: lat, lon|long, state, sqft|sq_ft|floor_area).",
    )

    return parser.parse_args()


def main():

    args = parse_args()

    MODEL_CFG = get_model_cfg(args.model, batch_size=args.batch_size)
    masked_tvt_cfg = bool(MODEL_CFG.do_mask_training)
    print("Name of the model", MODEL_CFG.model_name)
    CURRENT_TASK = args.task
    TEST_FILTER_NAME = args.test_filter
    TRAIN_FILTER_NAME = args.train_filter

    print(f"Running task: {CURRENT_TASK}")
    print(f"Using model: {MODEL_CFG.model_name}")
    print(f"Batch size: {MODEL_CFG.batch_size}")
    print(f"Using test filter: {TEST_FILTER_NAME}")
    print(f"Assuming trained on filter: {TRAIN_FILTER_NAME}")
    print(f"masked_tvt (cli): {args.masked_tvt}")
    print(f"masked_tvt (cfg override): {masked_tvt_cfg}")

    run_test(
        model_cfg=MODEL_CFG,
        current_task=CURRENT_TASK,
        train_filter_name=TRAIN_FILTER_NAME,
        test_filter_name=TEST_FILTER_NAME,
        num_buildings=100,
        masked_tvt=masked_tvt_cfg,
        masked_weather_prob=args.masked_weather_prob,
        masked_hvac_pair_prob=args.masked_hvac_pair_prob,
        masked_house_key_keep_prob=args.masked_house_key_keep_prob,
        masked_house_other_drop_prob=args.masked_house_other_drop_prob,
        masked_house_key_patterns=args.masked_house_key_patterns,
    )

    return 0 # Success exit code


if __name__ == "__main__":
    main()

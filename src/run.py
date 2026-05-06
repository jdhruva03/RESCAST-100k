import os
import time
from typing import Any, Dict, Tuple
import argparse

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader
import torch.backends.cuda as cuda_backend


import src_dataset.dataset as ds_mod
import src_tvt.train_val_test as tvt_mod
import src_models.models as models_mod
from src_models.model_configs import get_model_cfg, VALID_MODEL_NAMES
from run_test import run_test

from src_utils.settings import ROOT_DIR, TASKS
from src_utils.utils import get_filter_ids_and_time

cuda_backend.enable_flash_sdp(False)
cuda_backend.enable_mem_efficient_sdp(True)
cuda_backend.enable_math_sdp(True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")  # TF32 on Ampere+

NUM_TRAIN_BUILDINGS = 400
NUM_TEST_BUILDINGS = 100

# ---------------------------
# Debug Utilites
# ---------------------------
def print_and_validate_shapes(loaders: Dict[str, DataLoader]):
        """
        Validate that all input features and targets have consistent shapes within each split.
        Prints the shape counts per feature/target per split.
        """
        from collections import Counter
        # Check dimensions of all inputs/outputs and count occurrences per shape (excluding batch dim)
        splits = ["train", "val", "test"]

        # Per-split shape counters (excluding batch dim)
        input_shape_counts = {
            split: {
                k: Counter()
                for k in ["prev_target", "prev_weather", "prev_hvac_setpoint",
                        "fut_weather", "fut_hvac_setpoint", "house_properties"]
            }
            for split in splits
        }
        target_shape_counts = {split: Counter() for split in splits}

        # Tally shapes per split
        for split in splits:
            for _, batch in enumerate(loaders[split]):
                for k in input_shape_counts[split].keys():
                    shape_wo_batch = tuple(batch[k].shape)
                    input_shape_counts[split][k][shape_wo_batch] += 1
                tgt_shape_wo_batch = tuple(batch["target"].shape)
                target_shape_counts[split][tgt_shape_wo_batch] += 1

        # Validate per split and print
        print("\nInput feature/target shape counts per split (excluding batch dim):")
        for split in splits:
            # Ensure consistency within each split
            for k, counter in input_shape_counts[split].items():
                if len(counter) != 1:
                    print(f"⚠️ Warning: [{split}] Input feature '{k}' has inconsistent shapes across batches: {dict(counter)}")
                    # raise ValueError(f"[{split}] Input feature '{k}' has inconsistent shapes across batches: {dict(counter)}")
            if len(target_shape_counts[split]) != 1:
                print(f"⚠️ Warning: [{split}] Target has inconsistent shapes across batches: {dict(target_shape_counts[split])}")
                # raise ValueError(f"[{split}] Target has inconsistent shapes across batches: {dict(target_shape_counts[split])}")

            # Report
            print(f"  Split: {split}")
            for k, counter in input_shape_counts[split].items():
                print(f"    {k:<20} {dict(counter)}")
            print(f"    {'target':<20} {dict(target_shape_counts[split])}")
        print("\nAll input features and targets have consistent shapes within each split.\n")

        return


def _sample_ids_with_warning(
    ids: np.ndarray,
    *,
    requested_count: int,
    split_name: str,
    filter_name: str,
    seed: int,
) -> np.ndarray:
    available = int(len(ids))
    if available == 0:
        raise ValueError(f"Filter '{filter_name}' yielded zero IDs for split='{split_name}'.")

    used = min(int(requested_count), available)
    if used != int(requested_count):
        print(
            f"[Warning] split='{split_name}' filter='{filter_name}': requested {int(requested_count)} buildings "
            f"but only {available} are available. Using {used}."
        )

    rng = np.random.default_rng(seed)
    sampled = ids if used == available else rng.choice(ids, size=used, replace=False)
    sampled = np.asarray(sampled)
    try:
        sampled = np.sort(sampled)
    except Exception:
        pass
    return sampled


def prepare_train_test_data_splits(
    filters_cfg_file: str,
    train_filter_name: str,
    test_filter_name: str,
    max_id: int = 104420,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, Tuple[pd.Timestamp, pd.Timestamp]],
    Dict[str, Dict[str, Any]],
]:
    """
    Prepare data splits for training and testing.

    Args:
        filters_cfg (str): Path to the filters configuration file.
        max_id (int): Maximum allowable building ID.

    Returns:
        Tuple[Dict[str, np.ndarray], Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]]:
        A tuple containing loader IDs and loader time ranges.
    """
    train_ids_raw, train_times, train_context = get_filter_ids_and_time(
        filters_cfg_file,
        train_filter_name,
        max_id=max_id,
        n=None,
        return_context=True,
    )
    test_ids_raw, test_times, test_context = get_filter_ids_and_time(
        filters_cfg_file,
        test_filter_name,
        max_id=max_id,
        n=None,
        return_context=True,
    )

    train_bldg_ids = np.unique(np.asarray(train_ids_raw))
    test_bldg_ids = np.unique(np.asarray(test_ids_raw))

    train_ids = _sample_ids_with_warning(
        train_bldg_ids,
        requested_count=NUM_TRAIN_BUILDINGS,
        split_name="train",
        filter_name=train_filter_name,
        seed=0,
    )

    train_source = str(train_context.get("source_dataset", "resstock"))
    test_source = str(test_context.get("source_dataset", "resstock"))
    if train_source == test_source:
        # Remove overlap against the sampled train IDs (actual train split),
        # not the full train candidate pool.
        train_set = {str(x) for x in train_ids.tolist()}
        filtered_test = np.asarray(
            [x for x in test_bldg_ids.tolist() if str(x) not in train_set],
            dtype=test_bldg_ids.dtype,
        )
        removed = len(test_bldg_ids) - len(filtered_test)
        if removed > 0:
            print(
                f"[Info] Removed {removed} overlapping test IDs with sampled train IDs "
                f"for source='{train_source}'."
            )
        test_bldg_ids = filtered_test

    test_ids = _sample_ids_with_warning(
        test_bldg_ids,
        requested_count=NUM_TEST_BUILDINGS,
        split_name="test",
        filter_name=test_filter_name,
        seed=1,
    )


    loader_ids = {"train": train_ids, "test": test_ids}
    loader_times = {
        "train": train_times,
        "test": test_times,
    }
    loader_contexts = {
        "train": train_context,
        "test": test_context,
    }

    return loader_ids, loader_times, loader_contexts


def build_dataloaders(model_cfg: models_mod.ModelCfg,
                      loader_ids: Dict[str, np.ndarray],
                      loader_times: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]],
                      loader_contexts: Dict[str, Dict[str, Any]],
                      task_name: str,
                      train_filter_name: str,
                      test_filter_name: str) -> Dict[str, DataLoader]:
    """
    Build dataloaders for training, validation, and testing.

    Args:
        loader_ids (Dict[str, np.ndarray]): Dictionary of loader IDs for each split.
        loader_times (Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]): Dictionary of time ranges for each split.
        task_name (str): Name of the task.

    Returns:
        Dict[str, DataLoader]: Dictionary of dataloaders for each split.
    """
    task_config_file = ds_mod.get_config_file_name(task_name=task_name)
    print("\nBuilding dataloaders...")
    loaders = ds_mod.get_dataloaders(
        model_cfg,
        loader_ids,
        loader_times,
        task_config_file,
        TASKS,
        task_name,
        train_filter_name=train_filter_name,
        test_filter_name=test_filter_name,
        loader_contexts=loader_contexts,
    )
    print("Dataloaders built.")

    for split in ["train", "val", "test"]:
        print(f"Length of {split} loader: {len(loaders[split])} batches")

    t1 = time.perf_counter()
    for i, batch in enumerate(loaders["test"]):
        t0 = time.perf_counter()
        elapsed = (t0 - t1) * 1000
        print(f"\n⏱️ Batch {i} loaded in {elapsed:.2f} ms")
        for k, v in batch.items():
            if hasattr(v, "shape"):
                shape_desc = tuple(v.shape)
            elif isinstance(v, (list, tuple)):
                shape_desc = f"{type(v).__name__}(len={len(v)})"
            else:
                shape_desc = type(v).__name__
            print(f"  {k:<20} {shape_desc}")
        t1 = time.perf_counter()
        if i >= 5:
            break

    return loaders


def parse_args():
    parser = argparse.ArgumentParser(description="Forecasting experiments")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, choices=VALID_MODEL_NAMES)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--test-only", action="store_true", help="If set, only run evaluation on a pre-trained model.")
    parser.add_argument("--train_filter", "--train-filter", dest="train_filter", type=str, required=True, help="Name of the training filter from filters.yaml")
    parser.add_argument("--test_filter", "--test-filter", dest="test_filter", type=str, required=True, help="Name of the testing filter from filters.yaml")
    parser.add_argument("--masked-tvt", action="store_true", help="Enable covariate and house-property masking in train/val/test (robust model only).")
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

    # ---------------------------
    # train filter example: ky_any
    # test filter example: tn_oh_in_il_wv
    # ---------------------------
    
    return parser.parse_args()

# ---------------------------
# Main script
# ---------------------------
def main():

    args = parse_args()

    BATCH_SIZE = args.batch_size
    CURRENT_TASK = args.task
    DO_TRAINING = not args.test_only
    TRAIN_FILTER_NAME = args.train_filter
    TEST_FILTER_NAME  = args.test_filter
    MASKED_TVT_CLI = args.masked_tvt
    MASKED_WEATHER_PROB = args.masked_weather_prob
    MASKED_HVAC_PAIR_PROB = args.masked_hvac_pair_prob
    MASKED_HOUSE_KEY_KEEP_PROB = args.masked_house_key_keep_prob
    MASKED_HOUSE_OTHER_DROP_PROB = args.masked_house_other_drop_prob
    MASKED_HOUSE_KEY_PATTERNS = args.masked_house_key_patterns

    MODEL_CFG = get_model_cfg(args.model, batch_size=BATCH_SIZE)
    MASKED_TVT = bool(MODEL_CFG.do_mask_training)

    print(f"Running task: {CURRENT_TASK}")
    print(f"Using model: {MODEL_CFG.model_name}")
    print(f"Model Loss Type: {MODEL_CFG.loss_name}")
    print(f"Batch size: {MODEL_CFG.batch_size}")
    print(f"masked_tvt (cli): {MASKED_TVT_CLI}")
    print(f"masked_tvt (cfg override): {MASKED_TVT}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # LEARNING_RATE = 6e-4 # Last working LR: 6e-4

    # TODO: Select Learning rate based on BATCH_SIZE
    if MODEL_CFG.batch_size >= 512:
        LEARNING_RATE = 1e-3
    elif MODEL_CFG.batch_size >= 256:
        LEARNING_RATE = 6e-4
    elif MODEL_CFG.batch_size >= 128:
        LEARNING_RATE = 3e-4
    else:
        LEARNING_RATE = 1e-4

    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-2
    TRAIN_EPOCHS = 3 
    
    train_filter_name = TRAIN_FILTER_NAME
    test_filter_name  = TEST_FILTER_NAME


    # Replace the placeholder with the modularized code
    filters_cfg = os.path.join(ROOT_DIR, "config", "filters.yaml")
    loader_ids, loader_times, loader_contexts = prepare_train_test_data_splits(
        filters_cfg,
        train_filter_name,
        test_filter_name,
    )
    loaders = build_dataloaders(
        MODEL_CFG,
        loader_ids,
        loader_times,
        loader_contexts,
        CURRENT_TASK,
        train_filter_name=train_filter_name,
        test_filter_name=test_filter_name,
    )

    # Plot example testing (or train or val) samples
    plot_samples = False
    if plot_samples:
        ds_mod.plot_random_from_loader(loaders["test"], n=20, seed=42, save_dir=f"{CURRENT_TASK}_test_loader_samples", file_fmt="pdf")



    # ===================================================
    # ---------- Train a Model --------------------------
    # ===================================================
    if (DO_TRAINING):
        trained_model = tvt_mod.train_val_test(
            loaders,
            d_model=MODEL_CFG.d_model,
            nhead=MODEL_CFG.nhead,
            enc_layers=MODEL_CFG.enc_layers,
            dec_layers=MODEL_CFG.dec_layers,
            dim_feedforward=MODEL_CFG.dim_feedforward,
            dropout=MODEL_CFG.dropout,
            epochs=TRAIN_EPOCHS, lr=LEARNING_RATE, 
            weight_decay=WEIGHT_DECAY, grad_clip=1.0, amp=(MODEL_CFG.model_name.lower() not in {"autoformer", "fedformer"}),
            model_name=MODEL_CFG.model_name,
            task_name=CURRENT_TASK,
            model_cfg=MODEL_CFG,
            train_filter_name=TRAIN_FILTER_NAME,
            masked_tvt=MASKED_TVT,
            masked_weather_prob=MASKED_WEATHER_PROB,
            masked_hvac_pair_prob=MASKED_HVAC_PAIR_PROB,
            masked_house_key_keep_prob=MASKED_HOUSE_KEY_KEEP_PROB,
            masked_house_other_drop_prob=MASKED_HOUSE_OTHER_DROP_PROB,
            masked_house_key_patterns=MASKED_HOUSE_KEY_PATTERNS,
        )

    # ===================================================
    # ===================================================



    run_test(
        model_cfg=MODEL_CFG,
        current_task=CURRENT_TASK,
        train_filter_name=TRAIN_FILTER_NAME,
        test_filter_name=TEST_FILTER_NAME,
        num_buildings=100,
        test_loader=loaders["test"],
        device=device,
        masked_tvt=MASKED_TVT,
        masked_weather_prob=MASKED_WEATHER_PROB,
        masked_hvac_pair_prob=MASKED_HVAC_PAIR_PROB,
        masked_house_key_keep_prob=MASKED_HOUSE_KEY_KEEP_PROB,
        masked_house_other_drop_prob=MASKED_HOUSE_OTHER_DROP_PROB,
        masked_house_key_patterns=MASKED_HOUSE_KEY_PATTERNS,
    )



if __name__ == "__main__":
    main()




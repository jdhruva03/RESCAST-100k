import os
import sqlite3

import numpy as np
import pandas as pd

from src_models.model_configs import get_model_cfg
from src_results.attention_plotting import create_attention_head_pdfs
from src_results.constants import ATTENTION_MAPS_ROOT_DIR, DB_PATH, FILTERS_CFG_PATH, HEATMAPS_ROOT_DIR, RESULTS_DIR
from src_results.domain_heatmaps import create_all_domain_heatmap_pdfs
from src_results.domain_splits import (
    discover_attention_splits_for_scope,
    discover_attention_train_filters,
    load_domain_splits,
)
from src_results.domain_transfer_tables import print_and_save_domain_transfer_tables
from src_results.metrics_io import aggregate_domain_metrics, collect_domain_metrics, save_domain_metric_summaries
from src_results.model_competition import run_model_competition
from src_results.real_data_eval import run_real_data_evaluation_and_print_tables
from src_results.real_vs_synth_dist import compare_real_vs_synth_distributions
from src_results.state_maps import create_state_map
from src_utils.settings import TASKS as ALL_TASKS


def _print_terminal_rule(char: str = "=", width: int = 120) -> None:
    print(char * width)


def _format_metric_value(value: object, decimals: int = 4) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.{decimals}f}"


def _fetch_filter_comparison_metrics(
    tasks: list[str],
    models: list[str],
    trained_on_filters: list[str],
    tested_on_filters: list[str],
) -> pd.DataFrame:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database file not found at: {DB_PATH}")

    task_placeholders = ", ".join(["?"] * len(tasks))
    model_placeholders = ", ".join(["?"] * len(models))
    train_placeholders = ", ".join(["?"] * len(trained_on_filters))
    test_placeholders = ", ".join(["?"] * len(tested_on_filters))

    query = f"""
        SELECT
            task,
            model,
            train_name,
            test_name,
            AVG(mse) AS mse,
            AVG(rmse) AS rmse,
            AVG(mae) AS mae,
            AVG(nrmse) AS nrmse,
            AVG(mase) AS mase,
            AVG(crps) AS crps
        FROM runs
        WHERE task IN ({task_placeholders})
          AND model IN ({model_placeholders})
          AND train_name IN ({train_placeholders})
          AND test_name IN ({test_placeholders})
        GROUP BY task, model, train_name, test_name
        ORDER BY task, model, train_name, test_name
    """
    params = [*tasks, *models, *trained_on_filters, *tested_on_filters]

    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query(query, con, params=params)


def _print_filter_comparison_results(
    metrics_df: pd.DataFrame,
    tasks: list[str],
    models: list[str],
    metrics: list[str],
    trained_on_filters: list[str],
    tested_on_filters: list[str],
) -> None:
    _print_terminal_rule()
    print("FILTER COMPARISON RESULTS")
    print(f"Train filters: {', '.join(trained_on_filters)}")
    print(f"Test filters : {', '.join(tested_on_filters)}")
    _print_terminal_rule()

    if metrics_df.empty:
        print("No matching runs were found in the metrics database for the requested train/test filter comparison.")
        _print_terminal_rule()
        return

    expected_pairs = {(train_filter, test_filter) for train_filter in trained_on_filters for test_filter in tested_on_filters}

    for task in tasks:
        task_df = metrics_df[metrics_df["task"] == task].copy()
        if task_df.empty:
            print(f"\nTask: {task}")
            print("  No matching rows found.")
            continue

        print(f"\nTask: {task}")
        _print_terminal_rule("-")

        available_pairs = {
            (row.train_name, row.test_name)
            for row in task_df[["train_name", "test_name"]].itertuples(index=False)
        }
        missing_pairs = sorted(expected_pairs - available_pairs)
        if missing_pairs:
            print("Missing filter pairs in DB:")
            for train_filter, test_filter in missing_pairs:
                print(f"  - train={train_filter} | test={test_filter}")
            _print_terminal_rule("-")

        for metric in metrics:
            metric_table = (
                task_df.pivot_table(index="model", columns="test_name", values=metric, aggfunc="mean")
                .reindex(index=models)
                .dropna(how="all")
            )

            if metric_table.empty:
                continue

            ordered_test_filters = [flt for flt in tested_on_filters if flt in metric_table.columns]
            metric_table = metric_table.reindex(columns=ordered_test_filters)

            pretty_table = pd.DataFrame(index=metric_table.index)
            for test_filter in ordered_test_filters:
                pretty_table[test_filter] = metric_table[test_filter].map(_format_metric_value)

            if len(ordered_test_filters) == 2:
                baseline_filter = ordered_test_filters[0]
                compare_filter = ordered_test_filters[1]
                delta_col = f"delta({compare_filter} - {baseline_filter})"
                pretty_table[delta_col] = (
                    metric_table[compare_filter] - metric_table[baseline_filter]
                ).map(_format_metric_value)

            pretty_table = pretty_table.reset_index(names="model")

            print(f"\nMetric: {metric}")
            print(pretty_table.to_string(index=False))

        _print_terminal_rule("-")


if __name__ == "__main__":
    TASKS = [
        "total_load_forecasting",
        "hvac_load_forecasting",
        "temperature_forecasting",
    ]

    MODELS = [

        # # Non-robust models
        "baseline_lstm",
        "robust_lstm_unmasked",
        "robust_concat_transformer_unmasked",
        "TimeXer",
        "TSMixer",
        "PatchTST",

        # # Robust models
        "robust_lstm",
        "robust_concat_transformer",
        "robust_tsmixer",
        "robust_timexer",
        

    ]

    ROBUST_MODELS = [
        "robust_lstm",
        "robust_concat_transformer",
        "robust_tsmixer",
        "robust_timexer",
    ]

    NON_ROBUST_MODELS = [model for model in MODELS if model not in ROBUST_MODELS]

    # METRICS = ["mse", "rmse", "mae", "nrmse", "mase", "crps"]
    METRICS = ["nrmse", "crps"]

    # =========================================================
    # Get domain splits
    # =========================================================
    TASKS = list(ALL_TASKS)

    for model in MODELS:
        _ = get_model_cfg(model)

    domain_splits = load_domain_splits(FILTERS_CFG_PATH)
    print("\nDetected domains and split counts:")
    for domain, splits in domain_splits.items():
        print(f"  - {domain}: {len(splits)} splits")
       
    # =========================================================
    # EXPERIMENT-1 RESULTS: Print the results of the models tested on the given filter names
    # =========================================================
    trained_on_filters = ["states_from_all_climate_zones"]
    tested_on_filters = ["states_from_all_climate_zones", "states_from_all_climate_zones_v2"]
    DO_COMPARE_FOR_FILTERS = True
    if DO_COMPARE_FOR_FILTERS:
        filter_metrics_df = _fetch_filter_comparison_metrics(
            tasks=TASKS,
            # models=NON_ROBUST_MODELS,
            models=MODELS,
            trained_on_filters=trained_on_filters,
            tested_on_filters=tested_on_filters,
        )
        _print_filter_comparison_results(
            metrics_df=filter_metrics_df,
            tasks=TASKS,
            # models=NON_ROBUST_MODELS,
            models=MODELS,
            metrics=["nrmse", "crps"],
            trained_on_filters=trained_on_filters,
            tested_on_filters=tested_on_filters,
        )


    # =========================================================
    # EXPERIMENT-2 RESULTS: Print and save domain transfer summary tables
    # =========================================================
    DO_DOMAIN_TRANSFER_TABLES = True
    if DO_DOMAIN_TRANSFER_TABLES:
        print_and_save_domain_transfer_tables(
            tasks=TASKS,
            models=ROBUST_MODELS,
            metrics=["nrmse", "crps"],
            domain_splits=domain_splits,
        )


    # =========================================================
    # EXPERIMENT-3 RESULTS: Evaluate models on external real datasets and print tables
    # =========================================================
    DO_TEST_ON_REAL_DATA = False
    if DO_TEST_ON_REAL_DATA:
        REAL_DATA_TRAIN_FILTER = "states_from_all_climate_zones"
        REAL_DATA_MODELS = ROBUST_MODELS
        # REAL_DATA_MODELS = ["robust_my_timexer_residual"]
        REAL_DATA_TASKS = [
            "total_load_forecasting",
            "hvac_load_forecasting",
            "temperature_forecasting",
        ]
        REAL_DATA_DATASETS = None
        REAL_DATA_MAX_TESTING_SAMPLES = 100_000

        run_real_data_evaluation_and_print_tables(
            train_filter_name=REAL_DATA_TRAIN_FILTER,
            models=REAL_DATA_MODELS,
            tasks=REAL_DATA_TASKS,
            dataset_names=REAL_DATA_DATASETS,
            max_testing_samples=REAL_DATA_MAX_TESTING_SAMPLES,
        )



    # =========================================================
    # Miscellaneous experiments, plottings, and anlyses can be added below as needed, 
    # following the same pattern of:
    # 1) Set a flag to enable/disable the experiment
    # 2) Define any specific parameters for the experiment
    # 3) Run the experiment and print/save results
    # =========================================================

    # =========================================================
    # Create heatmaps for each task/model/metric combination (if enabled)
    # =========================================================
    CREATE_HEATMAPS = False
    if CREATE_HEATMAPS:
        generated_heatmaps = create_all_domain_heatmap_pdfs(
            domain_splits=domain_splits,
            tasks=TASKS,
            models=MODELS,
            metrics=METRICS,
        )
        if generated_heatmaps:
            print(f"\nSaved {len(generated_heatmaps)} heatmap PDFs under: {HEATMAPS_ROOT_DIR}")
        else:
            print("\nNo heatmap PDFs generated (no matching domain/task/metric values found).")

    # =========================================================
    # Run model competition and save results (if enabled)
    # =========================================================
    DO_COMPETITION = False
    if DO_COMPETITION:
        competition_df, metric_winners_df = run_model_competition(
            tasks=TASKS,
            models=MODELS,
            metrics=METRICS,
            domain_splits=domain_splits,
        )
        competition_path = RESULTS_DIR / "model_competition_by_metric.csv"
        metric_winners_path = RESULTS_DIR / "model_metric_winners.csv"
        overall_points_path = RESULTS_DIR / "model_competition_overall_points.csv"

        competition_df.to_csv(competition_path, index=False)
        metric_winners_df.to_csv(metric_winners_path, index=False)
        print(f"\nSaved model competition table to: {competition_path}")
        print(f"Saved metric winner table to: {metric_winners_path}")

        if competition_df.empty:
            print("No model competition results were generated from the DB.")
        else:
            overall_points_df = (
                competition_df.groupby("model", dropna=False)["win_points"]
                .sum()
                .reset_index()
                .sort_values("win_points", ascending=False)
            )
            overall_points_df.to_csv(overall_points_path, index=False)
            print(f"Saved overall model win points to: {overall_points_path}")

            top_points = overall_points_df["win_points"].max()
            top_models = overall_points_df[np.isclose(overall_points_df["win_points"], top_points)]["model"].tolist()
            print(f"Overall top model(s) across all metrics by win points: {', '.join(top_models)} ({top_points:.3f})")

    # =========================================================
    # Compare real vs synthetic target distributions (if enabled)
    # =========================================================
    COMPARE_REAL_VS_SYNTH = False
    if COMPARE_REAL_VS_SYNTH:
        REAL_VS_SYNTH_TASKS = [
            "total_load_forecasting",
            "hvac_load_forecasting",
            "temperature_forecasting",
        ]
        REAL_VS_SYNTH_DATASETS = None
        REAL_VS_SYNTH_MAX_BUILDINGS_PER_DATASET = 500
        REAL_VS_SYNTH_MAX_POINTS_PER_METRIC = 20_000
        REAL_VS_SYNTH_SMOOTH_REAL_WINDOW = 4

        real_vs_synth_df = compare_real_vs_synth_distributions(
            tasks=REAL_VS_SYNTH_TASKS,
            real_dataset_names=REAL_VS_SYNTH_DATASETS,
            max_buildings_per_dataset=REAL_VS_SYNTH_MAX_BUILDINGS_PER_DATASET,
            max_points_per_metric=REAL_VS_SYNTH_MAX_POINTS_PER_METRIC,
            smooth_real_window=REAL_VS_SYNTH_SMOOTH_REAL_WINDOW,
        )
        print(
            f"\nSaved real-vs-synthetic distribution plots and Wasserstein tables under: "
            f"{RESULTS_DIR / 'real_vs_synth_dist'}"
        )
        print(f"Generated {len(real_vs_synth_df)} distribution comparison rows.")

    # =========================================================
    # Create attention heatmaps for each task/model/split combination (if enabled)
    # =========================================================
    CREATE_ATTENTION_HEATMAPS = False
    if CREATE_ATTENTION_HEATMAPS:
        ATTN_MODEL = "cross_attn_transformer_quantile"
        ATTN_BLOCK_SIZE = (4, 4)
        ATTN_GAUSSIAN_SIGMA = None

        scopes_attempted = 0
        scopes_with_outputs = 0
        total_pdfs_generated = 0

        for attn_task in TASKS:
            all_train_filters = discover_attention_train_filters(
                task=attn_task,
                model=ATTN_MODEL,
            )
            if not all_train_filters:
                print(f"\nNo attention train-filter directories found for task={attn_task}, model={ATTN_MODEL}")
                continue

            for attn_train_filter in all_train_filters:
                scopes_attempted += 1
                scoped_splits = discover_attention_splits_for_scope(
                    domain_splits=domain_splits,
                    task=attn_task,
                    model=ATTN_MODEL,
                    train_filter=attn_train_filter,
                )
                if not scoped_splits:
                    print(
                        f"\nNo attention NPZ files found for task={attn_task}, "
                        f"train_filter={attn_train_filter}"
                    )
                    continue

                attention_pdfs = create_attention_head_pdfs(
                    domain_splits=scoped_splits,
                    task=attn_task,
                    model=ATTN_MODEL,
                    train_filter=attn_train_filter,
                    block_size=ATTN_BLOCK_SIZE,
                    gaussian_sigma=ATTN_GAUSSIAN_SIGMA,
                )

                if attention_pdfs:
                    scopes_with_outputs += 1
                    total_pdfs_generated += len(attention_pdfs)
                    print(
                        f"\nSaved {len(attention_pdfs)} attention PDFs | "
                        f"task={attn_task} | train_filter={attn_train_filter}"
                    )
                    print(f"Output directory: {attention_pdfs[0].parent}")
                else:
                    print(
                        f"\nNo attention PDFs for task={attn_task}, "
                        f"train_filter={attn_train_filter}"
                    )

        print("\nAttention PDF generation summary:")
        print(f"  Scopes attempted: {scopes_attempted}")
        print(f"  Scopes with outputs: {scopes_with_outputs}")
        print(f"  Total PDFs generated: {total_pdfs_generated}")

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import yaml

from run_test import run_test
from src_models.model_configs import get_model_cfg
from src_results.constants import DB_PATH, FILTERS_CFG_PATH
from src_utils.settings import ROOT_DIR


DEFAULT_REAL_DATASET_TASKS = [
    "total_load_forecasting",
    "hvac_load_forecasting",
    "temperature_forecasting",
]

REAL_DATASET_TASK_SUPPORT: dict[str, tuple[str, ...]] = {
    "ecobee": ("temperature_forecasting",),
    "nest": ("temperature_forecasting", "hvac_load_forecasting", "total_load_forecasting",),
    "heapo": ("total_load_forecasting",),
    "ideal": ("temperature_forecasting", "total_load_forecasting",),
    "refit": ("total_load_forecasting",),
}

CRPS_COMPATIBLE_LOSSES = {"quantile", "da_ce"}


def _print_terminal_rule(char: str = "=", width: int = 120) -> None:
    print(char * width)


def _load_filters_cfg(path: Path) -> dict:
    with open(path, "r") as f:
        payload = yaml.safe_load(f) or {}
    filters = payload.get("filters", {})
    if not isinstance(filters, dict):
        raise ValueError(f"Invalid filters payload at {path}. Expected mapping under key 'filters'.")
    return filters


def discover_external_real_datasets(path: Path = FILTERS_CFG_PATH) -> list[str]:
    discovered: list[str] = []
    for filter_name, cfg in _load_filters_cfg(path).items():
        if not isinstance(cfg, dict):
            continue
        source = str(cfg.get("source_dataset", "resstock")).strip().lower()
        if source != "resstock":
            discovered.append(filter_name)
    return discovered


def resolve_real_datasets(
    dataset_names: Sequence[str] | None = None,
    *,
    filters_cfg_path: Path = FILTERS_CFG_PATH,
) -> list[str]:
    discovered = discover_external_real_datasets(filters_cfg_path)
    if dataset_names is None:
        return discovered

    requested = list(dataset_names)
    missing = [name for name in requested if name not in discovered]
    if missing:
        raise ValueError(
            f"Unknown real dataset filter(s): {missing}. Available external datasets: {discovered}"
        )
    return requested


def checkpoint_path(model_name: str, task: str, train_filter_name: str) -> Path:
    return Path(ROOT_DIR) / "models" / f"{model_name}_{task}" / f"{train_filter_name}_model_epoch_best.pth"


def query_real_data_metrics(
    db_path: Path,
    *,
    train_filter_name: str,
    tasks: Iterable[str],
    models: Iterable[str],
    datasets: Iterable[str],
) -> pd.DataFrame:
    columns = ["task", "model", "test_name", "nrmse", "crps"]
    if not db_path.exists():
        return pd.DataFrame(columns=columns)

    tasks = list(tasks)
    models = list(models)
    datasets = list(datasets)
    if not tasks or not models or not datasets:
        return pd.DataFrame(columns=columns)

    task_placeholders = ",".join(["?"] * len(tasks))
    model_placeholders = ",".join(["?"] * len(models))
    dataset_placeholders = ",".join(["?"] * len(datasets))
    query = f"""
        SELECT task, model, test_name, AVG(nrmse) AS nrmse, AVG(crps) AS crps
        FROM runs
        WHERE train_name = ?
          AND task IN ({task_placeholders})
          AND model IN ({model_placeholders})
          AND test_name IN ({dataset_placeholders})
        GROUP BY task, model, test_name
        ORDER BY model, test_name, task
    """
    params = [train_filter_name, *tasks, *models, *datasets]
    with sqlite3.connect(db_path) as con:
        return pd.read_sql_query(query, con, params=params)


def build_metric_table(
    metrics_df: pd.DataFrame,
    *,
    metric: str,
    models: Sequence[str],
    datasets: Sequence[str],
    tasks: Sequence[str],
    dataset_task_support: dict[str, Sequence[str]] = REAL_DATASET_TASK_SUPPORT,
    model_loss_names: dict[str, str] | None = None,
    decimals: int = 4,
) -> pd.DataFrame:
    if metric not in {"nrmse", "crps"}:
        raise ValueError(f"Unsupported metric table requested: {metric}")

    columns = pd.MultiIndex.from_tuples(
        [(dataset, task) for dataset in datasets for task in tasks],
        names=["dataset", "task"],
    )
    table = pd.DataFrame(index=list(models), columns=columns, dtype=object)
    metric_lookup: dict[tuple[str, str, str], object] = {}

    if not metrics_df.empty:
        for row in metrics_df.itertuples(index=False):
            metric_lookup[(str(row.model), str(row.test_name), str(row.task))] = getattr(row, metric)

    for model_name in models:
        loss_name = None if model_loss_names is None else model_loss_names.get(model_name)
        for dataset_name in datasets:
            supported_tasks = set(dataset_task_support.get(dataset_name, ()))
            for task_name in tasks:
                if task_name not in supported_tasks:
                    table.loc[model_name, (dataset_name, task_name)] = "n/a"
                    continue
                if metric == "crps" and loss_name not in CRPS_COMPATIBLE_LOSSES:
                    table.loc[model_name, (dataset_name, task_name)] = "n/a"
                    continue

                value = metric_lookup.get((model_name, dataset_name, task_name))
                if pd.isna(value):
                    table.loc[model_name, (dataset_name, task_name)] = "-"
                else:
                    table.loc[model_name, (dataset_name, task_name)] = f"{float(value):.{decimals}f}"

    table.index.name = "model"
    return table


def _task_display_name(task_name: str) -> str:
    mapping = {
        "total_load_forecasting": "total_load",
        "hvac_load_forecasting": "hvac_load",
        "temperature_forecasting": "temperature",
    }
    return mapping.get(task_name, task_name)


def _format_metric_table_lines(table: pd.DataFrame) -> list[str]:
    dataset_task_pairs = list(table.columns)
    model_header = table.index.name or "model"
    model_width = max(len(model_header), *(len(str(idx)) for idx in table.index), 5)

    column_widths: list[int] = []
    for dataset_name, task_name in dataset_task_pairs:
        task_label = _task_display_name(str(task_name))
        values = [str(table.loc[row_idx, (dataset_name, task_name)]) for row_idx in table.index]
        column_widths.append(max(len(str(dataset_name)), len(task_label), *(len(v) for v in values), 3))

    dataset_row_parts = [model_header.ljust(model_width)]
    cursor = 0
    while cursor < len(dataset_task_pairs):
        dataset_name = str(dataset_task_pairs[cursor][0])
        span = 0
        span_width = 0
        while cursor + span < len(dataset_task_pairs) and dataset_task_pairs[cursor + span][0] == dataset_name:
            span_width += column_widths[cursor + span] + (1 if span > 0 else 0)
            span += 1
        dataset_row_parts.append(dataset_name.center(span_width))
        cursor += span

    task_row_parts = [" " * model_width]
    for (dataset_name, task_name), width in zip(dataset_task_pairs, column_widths):
        del dataset_name
        task_row_parts.append(_task_display_name(str(task_name)).center(width))

    separator_parts = ["-" * model_width]
    separator_parts.extend("-" * width for width in column_widths)

    lines = [
        " | ".join(dataset_row_parts),
        " | ".join(task_row_parts),
        "-+-".join(separator_parts),
    ]

    for row_idx in table.index:
        row_parts = [str(row_idx).ljust(model_width)]
        for (dataset_name, task_name), width in zip(dataset_task_pairs, column_widths):
            value = str(table.loc[row_idx, (dataset_name, task_name)])
            row_parts.append(value.center(width))
        lines.append(" | ".join(row_parts))

    return lines


def _print_metric_table(metric: str, table: pd.DataFrame) -> None:
    _print_terminal_rule()
    print(f"REAL-DATA {metric.upper()} RESULTS")
    _print_terminal_rule()
    for line in _format_metric_table_lines(table):
        print(line)


def run_real_data_evaluation_and_print_tables(
    *,
    train_filter_name: str,
    models: Sequence[str],
    tasks: Sequence[str] | None = None,
    dataset_names: Sequence[str] | None = None,
    max_testing_samples: int | None = None,
    num_buildings: int = 100,
    filters_cfg_path: Path = FILTERS_CFG_PATH,
) -> dict[str, pd.DataFrame]:
    selected_tasks = list(tasks) if tasks is not None else list(DEFAULT_REAL_DATASET_TASKS)
    selected_datasets = resolve_real_datasets(dataset_names, filters_cfg_path=filters_cfg_path)
    model_names = list(models)
    model_cfgs = {model_name: get_model_cfg(model_name) for model_name in model_names}
    model_loss_names = {
        model_name: str(model_cfg.loss_name) for model_name, model_cfg in model_cfgs.items()
    }

    print("\nRunning real-data evaluation sweep...")
    print(f"Train filter        : {train_filter_name}")
    print(f"Datasets            : {', '.join(selected_datasets)}")
    print(f"Tasks               : {', '.join(selected_tasks)}")
    print(f"Models              : {', '.join(model_names)}")
    print(f"Max testing samples : {max_testing_samples if max_testing_samples is not None else 'None'}")

    for model_name in model_names:
        model_cfg = model_cfgs[model_name]
        for dataset_name in selected_datasets:
            supported_tasks = set(REAL_DATASET_TASK_SUPPORT.get(dataset_name, ()))
            for task_name in selected_tasks:
                if task_name not in supported_tasks:
                    print(f"Skipping unsupported pair: dataset={dataset_name} task={task_name}")
                    continue

                ckpt_path = checkpoint_path(model_name, task_name, train_filter_name)
                if not ckpt_path.exists():
                    print(
                        f"Skipping missing checkpoint: model={model_name} task={task_name} "
                        f"train_filter={train_filter_name} path={ckpt_path}"
                    )
                    continue

                print(f"Evaluating model={model_name} dataset={dataset_name} task={task_name}")
                run_test(
                    model_cfg=model_cfg,
                    current_task=task_name,
                    train_filter_name=train_filter_name,
                    test_filter_name=dataset_name,
                    num_buildings=num_buildings,
                    max_testing_samples=max_testing_samples,
                    masked_tvt=bool(getattr(model_cfg, "do_mask_training", False)),
                    masked_weather_prob=0.6,
                    masked_hvac_pair_prob=0.9,
                    masked_house_key_keep_prob=0.9,
                    masked_house_other_drop_prob=0.9,
                    masked_house_key_patterns=None,
                )

    metrics_df = query_real_data_metrics(
        DB_PATH,
        train_filter_name=train_filter_name,
        tasks=selected_tasks,
        models=model_names,
        datasets=selected_datasets,
    )

    nrmse_table = build_metric_table(
        metrics_df,
        metric="nrmse",
        models=model_names,
        datasets=selected_datasets,
        tasks=selected_tasks,
        model_loss_names=model_loss_names,
    )
    crps_table = build_metric_table(
        metrics_df,
        metric="crps",
        models=model_names,
        datasets=selected_datasets,
        tasks=selected_tasks,
        model_loss_names=model_loss_names,
    )

    _print_metric_table("nrmse", nrmse_table)
    _print_metric_table("crps", crps_table)
    _print_terminal_rule()

    return {"nrmse": nrmse_table, "crps": crps_table}

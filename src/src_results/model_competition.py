import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from src_results.constants import DB_PATH, VALID_METRICS


def _load_metric_competition_rows(
    metric: str,
    tasks: list[str],
    models: list[str],
    domain_splits: dict,
    db_path: Path,
) -> pd.DataFrame:
    """
    Load DB rows for one metric, restricted to known domain splits and model/task lists.
    """
    if metric not in VALID_METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of: {VALID_METRICS}")
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found at: {db_path}")

    split_to_domain = {}
    for domain, splits in domain_splits.items():
        for split in splits:
            split_to_domain[split] = domain

    all_splits = sorted(split_to_domain.keys())
    if not all_splits:
        return pd.DataFrame(columns=["domain", "task", "train_name", "test_name", "model", "metric_value"])

    task_placeholders = ",".join(["?"] * len(tasks))
    model_placeholders = ",".join(["?"] * len(models))
    split_placeholders = ",".join(["?"] * len(all_splits))
    query = f"""
        SELECT task, model, train_name, test_name, {metric} AS metric_value
        FROM runs
        WHERE task IN ({task_placeholders})
          AND model IN ({model_placeholders})
          AND {metric} IS NOT NULL
          AND train_name IN ({split_placeholders})
          AND test_name IN ({split_placeholders})
    """
    params = [*tasks, *models, *all_splits, *all_splits]

    con = sqlite3.connect(db_path)
    try:
        raw_df = pd.read_sql_query(query, con, params=params)
    finally:
        con.close()

    if raw_df.empty:
        return pd.DataFrame(columns=["domain", "task", "train_name", "test_name", "model", "metric_value"])

    raw_df["train_domain"] = raw_df["train_name"].map(split_to_domain)
    raw_df["test_domain"] = raw_df["test_name"].map(split_to_domain)
    raw_df = raw_df[
        raw_df["train_domain"].notna()
        & raw_df["test_domain"].notna()
        & (raw_df["train_domain"] == raw_df["test_domain"])
    ].copy()
    if raw_df.empty:
        return pd.DataFrame(columns=["domain", "task", "train_name", "test_name", "model", "metric_value"])

    raw_df["domain"] = raw_df["train_domain"]

    # The DB schema enforces one row per (task, model, train_name, test_name).
    # Keep first defensively in case older/manual DBs are loaded.
    dedup_df = raw_df.drop_duplicates(
        subset=["domain", "task", "train_name", "test_name", "model"],
        keep="first",
    )
    return dedup_df[["domain", "task", "train_name", "test_name", "model", "metric_value"]]


def run_model_competition(
    tasks: list[str],
    models: list[str],
    metrics: list[str],
    domain_splits: dict,
    use_latest_ts: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each metric, count model wins across all domain/task/train/test comparisons.

    Lower metric value wins; ties split points equally.

    Note: `use_latest_ts` is retained for backward compatibility, but is ignored
    because the `runs` table now stores a single canonical row per
    (task, model, train_name, test_name).
    """
    _ = use_latest_ts

    per_metric_rows = []
    winner_rows = []

    for metric in metrics:
        metric_df = _load_metric_competition_rows(
            metric=metric,
            tasks=tasks,
            models=models,
            domain_splits=domain_splits,
            db_path=DB_PATH,
        )
        if metric_df.empty:
            continue

        metric_df = metric_df.copy()
        group_cols = ["domain", "task", "train_name", "test_name"]
        metric_df["best_value"] = metric_df.groupby(group_cols)["metric_value"].transform("min")
        metric_df["is_winner"] = np.isclose(metric_df["metric_value"], metric_df["best_value"], equal_nan=False)
        metric_df["n_winners"] = metric_df.groupby(group_cols)["is_winner"].transform("sum")
        metric_df["win_points"] = np.where(
            metric_df["is_winner"],
            1.0 / metric_df["n_winners"].clip(lower=1),
            0.0,
        )

        scoreboard = (
            metric_df.groupby("model", dropna=False)
            .agg(
                win_points=("win_points", "sum"),
                outright_wins=("is_winner", "sum"),
                mean_metric=("metric_value", "mean"),
            )
            .reset_index()
            .sort_values(["win_points", "outright_wins", "mean_metric"], ascending=[False, False, True])
        )
        scoreboard["metric"] = metric
        scoreboard["comparison_units"] = len(metric_df[group_cols].drop_duplicates())
        per_metric_rows.append(scoreboard)

        top_points = scoreboard["win_points"].max()
        top_models = scoreboard[np.isclose(scoreboard["win_points"], top_points)]["model"].tolist()
        winner_rows.append(
            {
                "metric": metric,
                "winning_model": ", ".join(top_models),
                "win_points": float(top_points),
                "comparison_units": int(scoreboard["comparison_units"].iloc[0]),
            }
        )

    if per_metric_rows:
        per_metric_df = pd.concat(per_metric_rows, ignore_index=True)
    else:
        per_metric_df = pd.DataFrame(
            columns=["metric", "model", "win_points", "outright_wins", "mean_metric", "comparison_units"]
        )

    if winner_rows:
        winners_df = pd.DataFrame(winner_rows)
    else:
        winners_df = pd.DataFrame(columns=["metric", "winning_model", "win_points", "comparison_units"])

    return per_metric_df, winners_df

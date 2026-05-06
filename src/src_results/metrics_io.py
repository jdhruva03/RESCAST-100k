import sqlite3
from pathlib import Path

import pandas as pd

from src_results.constants import DB_PATH, RESULTS_DIR, VALID_METRICS


def load_metrics_data(task: str, model: str, metric_name: str) -> pd.DataFrame:
    """
    Loads and processes metrics from the SQLite database.

    Returns:
        A pandas DataFrame with 'state_abbr' and 'metric_value' columns.
    """
    if metric_name not in VALID_METRICS:
        raise ValueError(f"Invalid metric name: '{metric_name}'. Must be one of {VALID_METRICS}")

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database file not found at: {DB_PATH}")

    print(f"Loading data for task='{task}', model='{model}', metric='{metric_name}'...")
    con = sqlite3.connect(DB_PATH)
    query = f"""
        SELECT test_name, {metric_name}
        FROM runs
        WHERE task = ? AND model = ? AND {metric_name} IS NOT NULL
    """
    params = (task, model)

    try:
        df = pd.read_sql_query(query, con, params=params)
    except sqlite3.Error as e:
        print(f"An error occurred while querying the database: {e}")
        return pd.DataFrame(columns=["state_abbr", "metric_value"])
    finally:
        con.close()

    if df.empty:
        print(f"Warning: No data found for task='{task}', model='{model}'")
        return pd.DataFrame(columns=["state_abbr", "metric_value"])

    df["state_abbr"] = df["test_name"].str.split("_").str[0].str.upper()
    df = df.rename(columns={metric_name: "metric_value"})
    df_processed = df.groupby("state_abbr")["metric_value"].mean().reset_index()

    print(f"Found and processed data for {len(df_processed)} states.")
    return df_processed[["state_abbr", "metric_value"]]


def parse_split_evaluation_file(file_path: Path, split_name: str, domain: str) -> list:
    """
    Parse one results/<split>/evaluation_results.txt into metric rows.
    """
    if not file_path.exists():
        return []

    rows = []
    with open(file_path, "r") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue

            parts = [x.strip() for x in raw.split(",")]
            if len(parts) < 7:
                continue

            row = {
                "domain": domain,
                "split": split_name,
                "task": parts[0],
                "model": parts[1],
                "mse": pd.to_numeric(parts[2], errors="coerce"),
                "mae": pd.to_numeric(parts[3], errors="coerce"),
                "rmse": pd.to_numeric(parts[4], errors="coerce"),
                "nrmse": pd.to_numeric(parts[5], errors="coerce"),
                "mase": pd.to_numeric(parts[6], errors="coerce"),
                "crps": pd.to_numeric(parts[7], errors="coerce") if len(parts) > 7 else pd.NA,
            }
            rows.append(row)

    return rows


def collect_domain_metrics(domain_splits: dict) -> pd.DataFrame:
    """
    Collect all split-level metric records for all configured domains.
    """
    all_rows = []
    for domain, splits in domain_splits.items():
        for split in splits:
            split_file = RESULTS_DIR / split / "evaluation_results.txt"
            all_rows.extend(parse_split_evaluation_file(split_file, split, domain))

    if not all_rows:
        return pd.DataFrame(
            columns=["domain", "split", "task", "model", "mse", "mae", "rmse", "nrmse", "mase", "crps"]
        )

    return pd.DataFrame(all_rows)


def aggregate_domain_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate duplicate runs into per-(domain, split, task, model) means.
    """
    if metrics_df.empty:
        return metrics_df

    grouped = (
        metrics_df.groupby(["domain", "split", "task", "model"], dropna=False)
        .agg(
            n_runs=("model", "size"),
            mse=("mse", "mean"),
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            nrmse=("nrmse", "mean"),
            mase=("mase", "mean"),
            crps=("crps", "mean"),
        )
        .reset_index()
        .sort_values(["domain", "split", "task", "model"])
    )
    return grouped


def save_domain_metric_summaries(agg_df: pd.DataFrame) -> tuple[Path, Path]:
    """
    Save long-form and wide-form summaries to results/.
    """
    long_path = RESULTS_DIR / "average_metrics_by_domain_split_long.csv"
    wide_path = RESULTS_DIR / "average_metrics_by_domain_split_wide.csv"

    agg_df.to_csv(long_path, index=False)

    if agg_df.empty:
        pd.DataFrame().to_csv(wide_path, index=False)
        return long_path, wide_path

    wide_df = (
        agg_df.pivot_table(
            index=["domain", "split", "task"],
            columns="model",
            values=["mse", "mae", "rmse", "nrmse", "mase", "crps"],
            aggfunc="mean",
        )
        .sort_index(axis=1)
    )
    wide_df.columns = [f"{metric}_{model}" for metric, model in wide_df.columns]
    wide_df = wide_df.reset_index()
    wide_df.to_csv(wide_path, index=False)

    return long_path, wide_path


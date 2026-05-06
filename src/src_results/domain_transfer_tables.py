import sqlite3
from pathlib import Path

import pandas as pd

from src_results.constants import DB_PATH, RESULTS_DIR, VALID_METRICS


DOMAIN_TRANSFER_ROW_COLUMNS = ["task", "metric", "model", "domain", "train_name", "test_name", "metric_value"]
DOMAIN_ORDER = ["state", "climate_zone", "wall", "heating_type"]
DOMAIN_LABELS = {
    "state": "state",
    "climate_zone": "cz",
    "wall": "wall",
    "heating_type": "heating_type",
}


def _print_terminal_rule(char: str = "=", width: int = 120) -> None:
    print(char * width)


def _build_split_to_domain(domain_splits: dict[str, list[str]]) -> dict[str, str]:
    split_to_domain = {}
    for domain, splits in domain_splits.items():
        for split in splits:
            split_to_domain[split] = domain
    return split_to_domain


def _load_domain_transfer_rows(
    tasks: list[str],
    models: list[str],
    metrics: list[str],
    domain_splits: dict[str, list[str]],
    db_path: Path,
) -> pd.DataFrame:
    invalid_metrics = [metric for metric in metrics if metric not in VALID_METRICS]
    if invalid_metrics:
        raise ValueError(f"Unsupported metrics: {invalid_metrics}. Expected one of: {VALID_METRICS}")
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found at: {db_path}")

    split_to_domain = _build_split_to_domain(domain_splits)
    all_splits = sorted(split_to_domain.keys())
    if not all_splits:
        return pd.DataFrame(columns=DOMAIN_TRANSFER_ROW_COLUMNS)

    task_placeholders = ", ".join(["?"] * len(tasks))
    model_placeholders = ", ".join(["?"] * len(models))
    split_placeholders = ", ".join(["?"] * len(all_splits))
    metric_columns = ", ".join(metrics)
    query = f"""
        SELECT task, model, train_name, test_name, {metric_columns}
        FROM runs
        WHERE task IN ({task_placeholders})
          AND model IN ({model_placeholders})
          AND train_name IN ({split_placeholders})
          AND test_name IN ({split_placeholders})
    """
    params = [*tasks, *models, *all_splits, *all_splits]

    with sqlite3.connect(db_path) as con:
        raw_df = pd.read_sql_query(query, con, params=params)

    if raw_df.empty:
        return pd.DataFrame(columns=DOMAIN_TRANSFER_ROW_COLUMNS)

    raw_df["train_domain"] = raw_df["train_name"].map(split_to_domain)
    raw_df["test_domain"] = raw_df["test_name"].map(split_to_domain)
    raw_df = raw_df[
        raw_df["train_domain"].notna()
        & raw_df["test_domain"].notna()
        & (raw_df["train_domain"] == raw_df["test_domain"])
    ].copy()
    if raw_df.empty:
        return pd.DataFrame(columns=DOMAIN_TRANSFER_ROW_COLUMNS)

    raw_df["domain"] = raw_df["train_domain"]
    long_df = raw_df.melt(
        id_vars=["task", "model", "domain", "train_name", "test_name"],
        value_vars=metrics,
        var_name="metric",
        value_name="metric_value",
    )
    long_df["metric_value"] = pd.to_numeric(long_df["metric_value"], errors="coerce")
    long_df = long_df.dropna(subset=["metric_value"])
    return long_df[DOMAIN_TRANSFER_ROW_COLUMNS]


def _summarize_domain_transfer_rows(rows_df: pd.DataFrame) -> pd.DataFrame:
    if rows_df.empty:
        return pd.DataFrame(columns=["task", "metric", "model", "domain", "mean", "std", "n"])

    summary_df = (
        rows_df.groupby(["task", "metric", "model", "domain"], dropna=False)
        .agg(
            mean=("metric_value", "mean"),
            std=("metric_value", "std"),
            n=("metric_value", "size"),
        )
        .reset_index()
    )
    summary_df["std"] = summary_df["std"].fillna(0.0)
    return summary_df.sort_values(["task", "metric", "model", "domain"]).reset_index(drop=True)


def build_domain_transfer_summary(
    tasks: list[str],
    models: list[str],
    metrics: list[str],
    domain_splits: dict[str, list[str]],
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """
    Summarize same-domain transfer results across all train/test split pairs.
    """
    rows_df = _load_domain_transfer_rows(
        tasks=tasks,
        models=models,
        metrics=metrics,
        domain_splits=domain_splits,
        db_path=db_path,
    )
    return _summarize_domain_transfer_rows(rows_df)


def _format_mean_std(mean_value: float, std_value: float, decimals: int) -> str:
    return f"{mean_value:.{decimals}f} +/- {std_value:.{decimals}f}"


def _format_metric_value(value: object, decimals: int) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.{decimals}f}"


def build_pretty_domain_transfer_table(
    summary_df: pd.DataFrame,
    task: str,
    metric: str,
    models: list[str],
    domain_order: list[str] | None = None,
    decimals: int = 4,
) -> pd.DataFrame:
    """
    Build one report-ready table with models as rows and domains as columns.
    """
    if domain_order is None:
        domain_order = DOMAIN_ORDER

    domain_labels = [DOMAIN_LABELS.get(domain, domain) for domain in domain_order]
    table_df = pd.DataFrame({"model": models})
    for label in domain_labels:
        table_df[label] = "-"

    scoped_df = summary_df[(summary_df["task"] == task) & (summary_df["metric"] == metric)]
    if scoped_df.empty:
        return table_df

    lookup = {
        (row.model, row.domain): _format_mean_std(row.mean, row.std, decimals)
        for row in scoped_df.itertuples(index=False)
    }
    for domain, label in zip(domain_order, domain_labels, strict=True):
        table_df[label] = [lookup.get((model, domain), "-") for model in models]

    return table_df


def build_domain_category_transfer_table(
    rows_df: pd.DataFrame,
    task: str,
    metric: str,
    domain: str,
    models: list[str],
    split_order: list[str],
    decimals: int = 4,
) -> pd.DataFrame:
    """
    Build one same-domain transfer table for a single domain category.
    Rows are train/test split pairs and columns are models.
    """
    pair_index = pd.MultiIndex.from_product(
        [split_order, split_order],
        names=["train_name", "test_name"],
    )
    table_df = pair_index.to_frame(index=False)
    for model in models:
        table_df[model] = "-"

    scoped_df = rows_df[
        (rows_df["task"] == task)
        & (rows_df["metric"] == metric)
        & (rows_df["domain"] == domain)
    ]
    if scoped_df.empty:
        return table_df

    value_df = (
        scoped_df.pivot_table(
            index=["train_name", "test_name"],
            columns="model",
            values="metric_value",
            aggfunc="mean",
        )
        .reindex(index=pair_index, columns=models)
        .reset_index()
    )

    for model in models:
        value_df[model] = value_df[model].map(lambda value: _format_metric_value(value, decimals))

    return value_df[["train_name", "test_name", *models]]


def print_and_save_domain_transfer_tables(
    tasks: list[str],
    models: list[str],
    metrics: list[str],
    domain_splits: dict[str, list[str]],
    output_dir: Path | None = None,
    db_path: Path = DB_PATH,
    decimals: int = 4,
) -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    """
    Print task/metric domain-transfer tables and save summary + per-domain CSV outputs.
    """
    if output_dir is None:
        output_dir = RESULTS_DIR / "domain_transfer_tables"

    output_dir.mkdir(parents=True, exist_ok=True)
    domain_order = [domain for domain in DOMAIN_ORDER if domain in domain_splits]

    rows_df = _load_domain_transfer_rows(
        tasks=tasks,
        models=models,
        metrics=metrics,
        domain_splits=domain_splits,
        db_path=db_path,
    )
    summary_df = _summarize_domain_transfer_rows(rows_df)
    summary_path = output_dir / "domain_transfer_summary_long.csv"
    summary_df.to_csv(summary_path, index=False)

    pretty_tables = {}
    _print_terminal_rule()
    print("DOMAIN TRANSFER TABLES")
    print(f"Values are mean +/- std across same-domain train/test pairs. Saved summary to: {summary_path}")
    _print_terminal_rule()

    for task in tasks:
        for metric in metrics:
            pretty_table = build_pretty_domain_transfer_table(
                summary_df=summary_df,
                task=task,
                metric=metric,
                models=models,
                domain_order=domain_order,
                decimals=decimals,
            )
            pretty_tables[(task, metric)] = pretty_table

            table_path = output_dir / f"{task}_{metric}.csv"
            pretty_table.to_csv(table_path, index=False)

            print(f"\nTask: {task} | Metric: {metric}")
            _print_terminal_rule("-")
            print(pretty_table.to_string(index=False))
            print(f"Saved table to: {table_path}")

    by_domain_dir = output_dir / "by_domain_category"
    category_table_count = 0
    for domain in domain_order:
        split_order = domain_splits.get(domain, [])
        domain_dir = by_domain_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)

        for task in tasks:
            for metric in metrics:
                category_table = build_domain_category_transfer_table(
                    rows_df=rows_df,
                    task=task,
                    metric=metric,
                    domain=domain,
                    models=models,
                    split_order=split_order,
                    decimals=decimals,
                )
                category_path = domain_dir / f"{task}_{metric}.csv"
                category_table.to_csv(category_path, index=False)
                category_table_count += 1

    print(f"\nSaved {category_table_count} per-domain-category tables under: {by_domain_dir}")

    _print_terminal_rule()
    return summary_df, pretty_tables

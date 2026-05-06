import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Union

import pandas as pd
import yaml

from src_utils.settings import ROOT_DIR


def _read_csv_auto(csv_path: str, *, usecols: List[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(csv_path, sep=None, engine="python", usecols=usecols, dtype=str)


def _default_id_column(source_dataset: str) -> str:
    return "building_id" if str(source_dataset).lower() == "resstock" else "bldg_id"


def _resolve_csv_path(relative_or_abs_path: str) -> str:
    if os.path.isabs(relative_or_abs_path):
        return relative_or_abs_path
    return os.path.join(ROOT_DIR, relative_or_abs_path)


def filter_building_ids(
    csv_path: str,
    filters: Dict[str, Union[Iterable[str], str]],
    *,
    id_column: str = "building_id",
    case_sensitive: bool = True,
    dropna: bool = True,
    return_frame: bool = False,
) -> Union[List[str], pd.DataFrame]:
    """Return IDs from `id_column` that match column filters."""
    if not isinstance(filters, dict) or not filters:
        raise ValueError("`filters` must be a non-empty dict of {column: allowed_values}.")

    norm_filters: Dict[str, set[str]] = {}
    for col, vals in filters.items():
        if isinstance(vals, (str, bytes)):
            vals = [vals]
        values = [str(v) for v in vals]
        if not case_sensitive:
            values = [v.lower() for v in values]
        norm_filters[col] = set(values)

    usecols = {id_column, *norm_filters.keys()}
    df = _read_csv_auto(csv_path, usecols=list(usecols))

    if dropna:
        df = df.dropna(subset=list(norm_filters.keys()))

    mask = pd.Series(True, index=df.index)
    for col, allowed in norm_filters.items():
        col_values = df[col].astype(str)
        if not case_sensitive:
            col_values = col_values.str.lower()
        mask &= col_values.isin(allowed)

    filtered = df.loc[mask].copy()

    if return_frame:
        cols_out = [id_column] + [c for c in norm_filters.keys()]
        cols_out = [c for c in cols_out if c in filtered.columns]
        out = filtered[cols_out].reset_index(drop=True)
        if id_column != "building_id":
            out = out.rename(columns={id_column: "building_id"})
        return out

    return filtered[id_column].dropna().astype(str).tolist()


def load_filter_config(cfg_path: Union[str, Path], filter_name: str) -> Dict[str, Any]:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    defaults = cfg.get("defaults", {}) or {}
    all_filters = cfg.get("filters", {}) or {}
    selected = all_filters.get(filter_name)
    if selected is None:
        raise KeyError(f"Filter '{filter_name}' not found in {cfg_path}")

    merged = {**defaults, **selected}

    if "csv_path" not in merged:
        raise KeyError(f"'csv_path' must be set in defaults or filter '{filter_name}'")

    has_filters = isinstance(merged.get("filters"), dict) and len(merged.get("filters") or {}) > 0
    select_all_ids = bool(merged.get("select_all_ids", False))
    if not has_filters and not select_all_ids:
        raise KeyError(
            f"Filter '{filter_name}' must define either non-empty 'filters' or set 'select_all_ids: true'."
        )

    source_dataset = str(merged.get("source_dataset", "resstock")).strip().lower()
    merged["source_dataset"] = source_dataset
    merged["id_column"] = str(merged.get("id_column", _default_id_column(source_dataset)))
    merged["select_all_ids"] = select_all_ids

    return merged


def run_filter_with_context(
    cfg_path: Union[str, Path],
    filter_name: str,
    *,
    return_frame: bool = False,
) -> Tuple[Union[List[str], pd.DataFrame], Dict[str, Any]]:
    cfg = load_filter_config(cfg_path, filter_name)

    csv_path = _resolve_csv_path(str(cfg["csv_path"]))
    id_column = str(cfg["id_column"])
    source_dataset = str(cfg.get("source_dataset", "resstock"))

    context: Dict[str, Any] = {
        "filter_name": filter_name,
        "csv_path": csv_path,
        "id_column": id_column,
        "source_dataset": source_dataset,
        "select_all_ids": bool(cfg.get("select_all_ids", False)),
        "case_sensitive": bool(cfg.get("case_sensitive", True)),
        "dropna": bool(cfg.get("dropna", True)),
    }

    if bool(cfg.get("select_all_ids", False)):
        frame = _read_csv_auto(csv_path, usecols=[id_column])
        frame = frame.dropna(subset=[id_column]).reset_index(drop=True)
        if return_frame:
            out = frame.copy()
            if id_column != "building_id":
                out = out.rename(columns={id_column: "building_id"})
            return out, context
        return frame[id_column].astype(str).tolist(), context

    filters = cfg.get("filters", {})
    result = filter_building_ids(
        csv_path=csv_path,
        filters=filters,
        id_column=id_column,
        case_sensitive=bool(cfg.get("case_sensitive", True)),
        dropna=bool(cfg.get("dropna", True)),
        return_frame=return_frame,
    )
    return result, context


def run_filter(
    cfg_path: Union[str, Path],
    filter_name: str,
    *,
    return_frame: bool = False,
) -> Union[List[str], pd.DataFrame]:
    result, _ = run_filter_with_context(cfg_path, filter_name, return_frame=return_frame)
    return result


if __name__ == "__main__":
    cfg = r"../config/filters.yaml"

    ids, meta = run_filter_with_context(cfg, "tx_south")
    print("tx_south IDs:", len(ids), "meta:", meta)

    df, _ = run_filter_with_context(cfg, "ky_tn_any", return_frame=True)
    print(df.head())
    print("ky_tn_any DataFrame:", df.shape)

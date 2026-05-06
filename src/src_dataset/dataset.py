import calendar
import os
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from sklearn.preprocessing import PowerTransformer
from torch.utils.data import DataLoader, Dataset, Subset

from src_utils.settings import DATASET_SOURCES, ROOT_DIR, TASKS


try:
    import matplotlib.pyplot as plt

    _HAS_PLT = True
except Exception:
    _HAS_PLT = False


HOUSE_SCHEMA_PATH = os.path.join(ROOT_DIR, "config", "metadata_cols.yaml")
DATASET_CACHE_VERSION = "__" # two dashes to show v2 

SUPPORTED_EXTERNAL_TASKS = {
    "total_load_forecasting",
    "hvac_load_forecasting",
    "temperature_forecasting",
}

TASK_TO_CANONICAL_TARGET = {
    "total_load_forecasting": "Total Load",
    "hvac_load_forecasting": "HVAC Load",
    "temperature_forecasting": "Indoor Temp",
}

CANONICAL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Time": (
        "Time",
        "time",
        "timestamp",
        "datetime",
        "date_time",
        "date",
    ),
    "HVAC Load": (
        "HVAC Load",
        "HVAC load",
        "hvac_load",
        "hvacload",
    ),
    "Total Load": (
        "Total Load",
        "Total load",
        "total_load",
        "totalload",
    ),
    "Indoor Temp": (
        "Indoor Temp",
        "Indoor Temperature",
        "indoor_temp",
        "temperature_conditioned_space",
    ),
    "Heating Setpoint": (
        "Heating Setpoint",
        "heating_setpoint",
        "Temperature: Heating Setpoint",
    ),
    "Cooling Setpoint": (
        "Cooling Setpoint",
        "cooling_setpoint",
        "Temperature: Cooling Setpoint",
    ),
    "Outdoor Temp": (
        "Outdoor Temp",
        "Outdoor Temperature",
        "outdoor_temp",
        "Weather: Drybulb Temperature",
        "drybulb",
    ),
    "Solar Irradiation": (
        "Solar Irradiation",
        "Solar Radiation",
        "solar_irradiation",
        "Weather: Diffuse Solar Radiation",
        "Weather: Direct Solar Radiation",
    ),
    "Relative Humidity": (
        "Relative Humidity",
        "relative_humidity",
        "humidity",
        "Weather: Relative Humidity",
    ),
    "Wind Speed": (
        "Wind Speed",
        "Windspeed",
        "wind_speed",
        "Weather: Wind Speed",
    ),
}

MODEL_COLUMN_TO_CANONICAL = {
    "Weather: Drybulb Temperature": ("Outdoor Temp",),
    "Weather: Wetbulb Temperature": ("Outdoor Temp",),
    "Weather: Relative Humidity": ("Relative Humidity",),
    "Weather: Wind Speed": ("Wind Speed",),
    "Weather: Diffuse Solar Radiation": ("Solar Irradiation",),
    "Weather: Direct Solar Radiation": ("Solar Irradiation",),
    "Temperature: Heating Setpoint": ("Heating Setpoint",),
    "Temperature: Cooling Setpoint": ("Cooling Setpoint",),
    "Fuel Use: Electricity: Total": ("Total Load",),
    "HVAC Load: Total": ("HVAC Load",),
    "Temperature: Conditioned Space": ("Indoor Temp",),
}


def _warn(message: str) -> None:
    print(f"[Warning] {message}")


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _normalize_building_id_for_source(raw_id: Any, source_dataset: str) -> str:
    value = str(raw_id).strip()
    source = str(source_dataset).lower()

    if source == "refit" and value.startswith("retrofit_"):
        value = value.replace("retrofit_", "refit_", 1)
    if source == "nest" and value == "UMAR":
        value = "nest_home_1"

    if value.endswith(".parquet"):
        value = value[: -len(".parquet")]
    return value


def _parse_numeric_suffix(value: str) -> Optional[int]:
    m = re.search(r"(\d+)$", str(value))
    if m is None:
        return None
    return int(m.group(1))


def _parse_resstock_building_number(building_id: Any) -> Optional[int]:
    raw = str(building_id).strip()
    if raw.isdigit():
        return int(raw)
    if raw.startswith("run") and raw[3:].isdigit():
        return int(raw[3:])
    return _parse_numeric_suffix(raw)


def _sort_building_ids_for_source(building_ids: Any, source_dataset: str) -> np.ndarray:
    ids = np.asarray(building_ids)
    if len(ids) == 0:
        return ids

    source = _resolve_source_dataset(source_dataset)
    values = ids.tolist()
    if source == "resstock":
        def sort_key(value):
            building_num = _parse_resstock_building_number(value)
            return building_num is None, building_num or 0, str(value)

        values = sorted(values, key=sort_key)
    else:
        values = sorted(values, key=lambda value: str(value))

    try:
        return np.asarray(values, dtype=ids.dtype)
    except (TypeError, ValueError):
        return np.asarray(values)


def _replace_year_safe(ts: pd.Timestamp, year: int) -> pd.Timestamp:
    day = min(int(ts.day), calendar.monthrange(year, int(ts.month))[1])
    return pd.Timestamp(
        year=year,
        month=int(ts.month),
        day=day,
        hour=int(ts.hour),
        minute=int(ts.minute),
        second=int(ts.second),
        microsecond=int(ts.microsecond),
    )


def _to_tz_naive_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


def _nearest_timestamp(index: pd.DatetimeIndex, target: pd.Timestamp) -> pd.Timestamp:
    pos = int(index.searchsorted(target, side="left"))
    if pos <= 0:
        return pd.Timestamp(index[0])
    if pos >= len(index):
        return pd.Timestamp(index[-1])
    before = pd.Timestamp(index[pos - 1])
    after = pd.Timestamp(index[pos])
    if abs((after - target).total_seconds()) < abs((target - before).total_seconds()):
        return after
    return before


def _resolve_source_dataset(source_dataset: str) -> str:
    key = str(source_dataset).strip().lower()
    if key not in DATASET_SOURCES:
        raise KeyError(
            f"Unknown source_dataset '{source_dataset}'. Valid options: {sorted(DATASET_SOURCES.keys())}"
        )
    return key


def _load_house_schema() -> tuple[list[str], list[str], list[str]]:
    with open(HOUSE_SCHEMA_PATH, "r") as f:
        schema = yaml.safe_load(f)
    id_cols = list(schema.get("id_cols", ["bldg_id"]))
    numeric_cols = list(schema.get("numeric_cols", []))
    categorical_cols = list(schema.get("categorical_cols", []))
    return id_cols, numeric_cols, categorical_cols


def load_house_properties_for_source(
    source_dataset: str,
    *,
    override_path: Optional[str] = None,
) -> pd.DataFrame:
    source = _resolve_source_dataset(source_dataset)
    source_cfg = DATASET_SOURCES[source]
    house_path = override_path or source_cfg["house_properties_path"]
    if not os.path.exists(house_path):
        raise FileNotFoundError(
            f"House-properties parquet not found for source='{source}': {house_path}. "
            "Run src_embeddings/create_house_prop.py first."
        )

    house_props = pq.read_table(house_path).to_pandas()
    id_col = None
    for candidate in ("bldg_id", "building_id"):
        if candidate in house_props.columns:
            id_col = candidate
            break
    if id_col is None:
        raise KeyError(f"House-properties file {house_path} must contain 'bldg_id' or 'building_id'.")

    house_props[id_col] = house_props[id_col].map(lambda x: _normalize_building_id_for_source(x, source))
    house_props = house_props.dropna(subset=[id_col]).set_index(id_col)
    house_props.index = house_props.index.astype(str)

    _, _, categorical_cols = _load_house_schema()
    house_props.attrs["categorical_columns"] = [c for c in categorical_cols if c in house_props.columns]
    return house_props


@lru_cache(maxsize=8)
def _load_resstock_manifest(timeseries_dir: str) -> dict[int, tuple[Path, int]]:
    manifest_path = Path(timeseries_dir) / "manifest.parquet"
    manifest = pq.read_table(manifest_path).to_pandas()
    required_cols = {"building_id", "shard_file", "row_group_index"}
    missing = required_cols.difference(manifest.columns)
    if missing:
        raise KeyError(f"Resstock manifest {manifest_path} is missing required columns: {sorted(missing)}")

    lookup: dict[int, tuple[Path, int]] = {}
    for row in manifest[["building_id", "shard_file", "row_group_index"]].itertuples(index=False):
        lookup[int(row.building_id)] = (Path(timeseries_dir) / str(row.shard_file), int(row.row_group_index))
    return lookup


def _resolve_resstock_location(building_id: Any) -> tuple[Path, str, Optional[int]]:
    source_cfg = DATASET_SOURCES["resstock"]
    timeseries_dir = Path(source_cfg["timeseries_dir_path"])
    bnum = _parse_resstock_building_number(building_id)

    if bnum is None:
        raise FileNotFoundError(
            f"Could not resolve a numeric resstock building id from '{building_id}'."
        )

    path = timeseries_dir / f"run{bnum}.parquet"
    if path.exists():
        return path, str(bnum), None

    manifest_path = timeseries_dir / "manifest.parquet"
    if manifest_path.exists():
        manifest = _load_resstock_manifest(str(timeseries_dir))
        if bnum in manifest:
            shard_path, row_group_index = manifest[bnum]
            if not shard_path.exists():
                raise FileNotFoundError(
                    f"Resstock manifest entry for building {bnum} points to missing shard: {shard_path}"
                )
            return shard_path, str(bnum), row_group_index

    raise FileNotFoundError(
        f"Missing resstock timeseries for building {bnum}. Tried flat file {path}"
        + (f" and sharded manifest {manifest_path}" if manifest_path.exists() else "")
    )


def _resolve_resstock_path(building_id: Any) -> tuple[Path, str]:
    path, canonical_id, _ = _resolve_resstock_location(building_id)
    return path, canonical_id


def _resolve_external_path(source_dataset: str, building_id: Any) -> tuple[Path, str]:
    source = _resolve_source_dataset(source_dataset)
    source_cfg = DATASET_SOURCES[source]
    timeseries_dir = Path(source_cfg["timeseries_dir_path"])
    prefix = str(source_cfg.get("file_id_prefix", ""))

    base_id = _normalize_building_id_for_source(building_id, source)
    candidates: list[str] = [base_id]

    if base_id.isdigit() and prefix:
        candidates.append(f"{prefix}{base_id}")

    if source == "refit" and base_id.startswith("retrofit_"):
        candidates.append(base_id.replace("retrofit_", "refit_", 1))
    if source == "nest" and base_id == "UMAR":
        candidates.append("nest_home_1")

    deduped: list[str] = []
    seen = set()
    for c in candidates:
        if c not in seen:
            seen.add(c)
            deduped.append(c)

    for candidate in deduped:
        path = timeseries_dir / f"{candidate}.parquet"
        if path.exists():
            return path, candidate

    attempted = ", ".join(str(timeseries_dir / f"{c}.parquet") for c in deduped)
    raise FileNotFoundError(f"No timeseries file found for '{building_id}' in source='{source}'. Tried: {attempted}")


def _load_parquet(path: Path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas()


def load_resstock_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id, row_group_index = _resolve_resstock_location(building_id)
    if row_group_index is None:
        return _load_parquet(path), canonical_id, str(path)
    df = pq.ParquetFile(path).read_row_group(row_group_index).to_pandas()
    return df, canonical_id, f"{path}#row_group={row_group_index}"


def load_ecobee_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id = _resolve_external_path("ecobee", building_id)
    return _load_parquet(path), canonical_id, str(path)


def load_heapo_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id = _resolve_external_path("heapo", building_id)
    return _load_parquet(path), canonical_id, str(path)


def load_ideal_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id = _resolve_external_path("ideal", building_id)
    return _load_parquet(path), canonical_id, str(path)


def load_nest_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id = _resolve_external_path("nest", building_id)
    return _load_parquet(path), canonical_id, str(path)


def load_refit_timeseries(building_id: Any) -> tuple[pd.DataFrame, str, str]:
    path, canonical_id = _resolve_external_path("refit", building_id)
    return _load_parquet(path), canonical_id, str(path)


DATASET_TIMESERIES_LOADERS = {
    "resstock": load_resstock_timeseries,
    "ecobee": load_ecobee_timeseries,
    "heapo": load_heapo_timeseries,
    "ideal": load_ideal_timeseries,
    "nest": load_nest_timeseries,
    "refit": load_refit_timeseries,
}


class BuildingUnifiedDataset(Dataset):
    """
    Unified dataset that supports:
      - legacy resstock parquet files
      - external datasets selected by filter/source_dataset

    For external datasets, missing covariates are filled with NaN and *_mask tensors are emitted.
    """

    def __init__(
        self,
        building_ids,
        config,
        ctx_len,
        pred_len,
        house_props,
        task_name,
        split_name,
        start_datetime=None,
        end_datetime=None,
        cache_tag: Optional[str] = None,
        source_dataset: str = "resstock",
    ):
        super().__init__()

        if (start_datetime is None) or (end_datetime is None):
            raise NotImplementedError("start_datetime and end_datetime must be provided.")

        self.source_dataset = _resolve_source_dataset(source_dataset)
        self.config = config
        self.building_ids = np.asarray(building_ids)
        self.house_props = house_props
        self.context_len = int(ctx_len)
        self.pred_len = int(pred_len)
        self.task_name = task_name
        self.split_name = split_name
        self.requested_start = _to_tz_naive_timestamp(start_datetime)
        self.requested_end = _to_tz_naive_timestamp(end_datetime)

        self.weather_cols = list(config["features"]["weather"])
        self.hvac_cols = list(config["features"]["hvac_setpoint"])
        self.target_col = config["features"]["target"]

        self.heating_enduse_col = "End Use: Electricity: Heating"
        self.cooling_enduse_col = "End Use: Electricity: Cooling"

        preproc_cfg = config.get("preproc", {})
        self.use_transform = bool(preproc_cfg.get("transform_target", True))
        self.transform_standardize = bool(
            preproc_cfg.get("transform_standardize", preproc_cfg.get("do_transform_standardize", True))
        )

        if self.task_name == "emissions_forecasting" and self.source_dataset != "resstock":
            raise ValueError(
                f"Task '{self.task_name}' is not supported for dataset '{self.source_dataset}'. "
                f"Supported tasks for external datasets: {sorted(SUPPORTED_EXTERNAL_TASKS)}"
            )
        if self.source_dataset != "resstock" and self.task_name not in SUPPORTED_EXTERNAL_TASKS:
            raise ValueError(
                f"Task '{self.task_name}' is not supported for dataset '{self.source_dataset}'. "
                f"Supported tasks: {sorted(SUPPORTED_EXTERNAL_TASKS)}"
            )

        self._weather_mask_cols = [f"__weather_mask_{i}" for i in range(len(self.weather_cols))]
        self._hvac_mask_cols = [f"__hvac_mask_{i}" for i in range(len(self.hvac_cols))]

        self._warned_missing_feature: set[str] = set()
        self._warned_missing_house: set[str] = set()
        self._building_id_to_int: dict[str, int] = {}
        self._int_to_building_id: dict[int, str] = {}
        self._next_auto_building_id = 1_000_000

        cat_cols = list(self.house_props.attrs.get("categorical_columns", [])) if hasattr(self.house_props, "attrs") else []
        self._house_categorical_idx = np.asarray(
            [self.house_props.columns.get_loc(c) for c in cat_cols if c in self.house_props.columns],
            dtype=np.int64,
        )
        self.house_dim = int(len(self.house_props.columns))

        cache_dir = os.path.join(ROOT_DIR, "cache", task_name)
        os.makedirs(cache_dir, exist_ok=True)
        cache_tag_part = ""
        if cache_tag:
            cache_tag_part = "_" + self._sanitize_cache_tag(cache_tag)
        cache_key = f"_{self.source_dataset}_{task_name}_{split_name}{cache_tag_part}_{DATASET_CACHE_VERSION}_dataset"
        cache_file = os.path.join(cache_dir, cache_key + "_cache.npz")
        scaler_file = os.path.join(cache_dir, f"_{self.source_dataset}_{task_name}_transform.pkl")
        stats_file = os.path.join(cache_dir, f"_{self.source_dataset}_{task_name}_transform_stats.csv")

        self.transformer = None
        self.transform_shift = 0.0
        self.y_transformed_min = None
        self.y_transformed_max = None

        if os.path.exists(cache_file):
            try:
                npz = np.load(cache_file)
                self.values = npz["values"]
                self.weather_masks = npz["weather_masks"]
                self.hvac_masks = npz["hvac_masks"]
                self.target_masks = npz["target_masks"]
                self.row_building_ids_int = npz["row_building_ids_int"].astype(np.int64)
                self.row_building_ids_str = npz["row_building_ids_str"].astype(str)
                self._starts = npz["starts"].astype(np.int64).tolist()
                print(f"[Cache] Loaded values + masks + starts from {cache_file}")

                if os.path.exists(scaler_file):
                    payload = joblib.load(scaler_file)
                    self.transformer = payload["transformer"]
                    self.transform_shift = float(payload["shift"])
                    print(f"[Cache] Loaded transformer from {scaler_file}")
                    if os.path.exists(stats_file):
                        sdf = pd.read_csv(stats_file)
                        if "y_transformed_min" in sdf.columns and "y_transformed_max" in sdf.columns:
                            self.y_transformed_min = float(sdf["y_transformed_min"].iloc[0])
                            self.y_transformed_max = float(sdf["y_transformed_max"].iloc[0])
                return
            except KeyError:
                print(f"[Cache] Incompatible cache format at {cache_file}; rebuilding dataset.")

        records = []
        requested_count = int(len(self.building_ids))
        resolved_timeseries_count = 0
        used_building_ids: set[str] = set()
        skipped_missing_target = 0

        loader_fn = DATASET_TIMESERIES_LOADERS[self.source_dataset]
        for raw_bid in self.building_ids:
            try:
                raw_df, canonical_bid, fpath = loader_fn(raw_bid)
            except FileNotFoundError as exc:
                _warn(str(exc))
                continue

            resolved_timeseries_count += 1
            canonical_bid = _normalize_building_id_for_source(canonical_bid, self.source_dataset)

            if self.source_dataset == "resstock":
                prepared, reason = self._prepare_resstock_frame(raw_df, canonical_bid, fpath)
            else:
                prepared, reason = self._prepare_external_frame(raw_df, canonical_bid, fpath)

            if prepared is None:
                if reason == "missing_target":
                    skipped_missing_target += 1
                continue

            records.append(prepared)
            used_building_ids.add(canonical_bid)

        if requested_count != resolved_timeseries_count:
            _warn(
                f"source={self.source_dataset}: requested {requested_count} buildings but found "
                f"timeseries for {resolved_timeseries_count}."
            )

        used_count = len(used_building_ids)
        if requested_count != used_count:
            _warn(
                f"source={self.source_dataset}: requested {requested_count} buildings, using {used_count} "
                f"after applying task/date/target availability checks."
            )

        if not records:
            if skipped_missing_target > 0:
                raise ValueError(
                    f"All selected buildings were skipped for source='{self.source_dataset}' and "
                    f"task='{self.task_name}' because target columns are unavailable."
                )
            raise ValueError(
                f"No usable records were loaded for source='{self.source_dataset}', task='{self.task_name}'."
            )

        self.data = pd.concat(records, ignore_index=True)
        self.data = self.data.sort_values(["building_id", "__time"], kind="stable").reset_index(drop=True)

        self._fit_or_apply_transform(cache_dir, scaler_file, stats_file)

        feature_cols = [self.target_col] + self.weather_cols + self.hvac_cols
        self.data.loc[:, feature_cols] = self.data[feature_cols].astype(np.float32)

        self.row_building_ids_int = self.data["building_id"].astype(np.int64).to_numpy()
        self.row_building_ids_str = self.data["building_id_str"].astype(str).to_numpy()

        building_float = self.row_building_ids_int.astype(np.float32)[:, None]
        self.values = np.concatenate([self.data[feature_cols].to_numpy(np.float32), building_float], axis=1)
        self.weather_masks = self.data[self._weather_mask_cols].to_numpy(np.float32)
        self.hvac_masks = self.data[self._hvac_mask_cols].to_numpy(np.float32)
        self.target_masks = self.data["__target_mask"].astype(np.float32).to_numpy()

        self.data_df = self.data[feature_cols + ["building_id", "building_id_str"]]

        self._starts = self._build_starts(self.row_building_ids_int, self.context_len, self.pred_len)
        if len(self._starts) == 0:
            raise ValueError(
                f"No valid samples were created for source='{self.source_dataset}'. "
                f"Check date range [{self.requested_start}, {self.requested_end}] and context/pred lengths "
                f"({self.context_len}, {self.pred_len})."
            )

        np.savez_compressed(
            cache_file,
            values=self.values,
            weather_masks=self.weather_masks,
            hvac_masks=self.hvac_masks,
            target_masks=self.target_masks,
            row_building_ids_int=self.row_building_ids_int,
            row_building_ids_str=self.row_building_ids_str.astype("U"),
            starts=np.asarray(self._starts, dtype=np.int64),
        )

    @staticmethod
    def _sanitize_cache_tag(tag: str) -> str:
        return re.sub(r"[^0-9a-zA-Z_\-]+", "_", str(tag))

    def _to_numeric_building_id(self, building_id_str: str) -> int:
        bstr = str(building_id_str)
        if bstr in self._building_id_to_int:
            return self._building_id_to_int[bstr]

        candidate = None
        if self.source_dataset == "resstock" and bstr.isdigit():
            candidate = int(bstr)
        else:
            suffix = _parse_numeric_suffix(bstr)
            if suffix is not None:
                candidate = suffix

        if candidate is None or (candidate in self._int_to_building_id and self._int_to_building_id[candidate] != bstr):
            candidate = self._next_auto_building_id
            while candidate in self._int_to_building_id:
                candidate += 1
            self._next_auto_building_id = candidate + 1

        self._building_id_to_int[bstr] = candidate
        self._int_to_building_id[candidate] = bstr
        return candidate

    def _find_time_column(self, columns: Sequence[str]) -> Optional[str]:
        normalized = {_normalize_token(c): c for c in columns}
        for alias in CANONICAL_ALIASES["Time"]:
            found = normalized.get(_normalize_token(alias))
            if found is not None:
                return found
        return None

    def _clamp_time_window(self, index: pd.DatetimeIndex, canonical_bid: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        available_start = pd.Timestamp(index.min())
        available_end = pd.Timestamp(index.max())

        unique_years = sorted({int(y) for y in index.year})
        best_pair = None
        best_score = None

        # Year-agnostic fallback: match by MM-DD (+ time) and choose nearest
        # available timestamps.
        for year in unique_years:
            req_start_same_year = _replace_year_safe(self.requested_start, year)
            req_end_same_year = _replace_year_safe(self.requested_end, year)

            cand_start = _nearest_timestamp(index, req_start_same_year)
            cand_end = _nearest_timestamp(index, req_end_same_year)

            if cand_end < cand_start:
                later_idx = index[index >= cand_start]
                if len(later_idx) > 0:
                    cand_end = _nearest_timestamp(later_idx, req_end_same_year)
                if cand_end < cand_start:
                    cand_end = cand_start

            score = abs((cand_start - req_start_same_year).total_seconds()) + abs(
                (cand_end - req_end_same_year).total_seconds()
            )
            if best_score is None or score < best_score:
                best_score = score
                best_pair = (cand_start, cand_end)

        if best_pair is None:
            used_start = min(max(self.requested_start, available_start), available_end)
            used_end = min(max(self.requested_end, available_start), available_end)
        else:
            used_start, used_end = best_pair

        if used_start != self.requested_start or used_end != self.requested_end:
            _warn(
                f"source={self.source_dataset}, building='{canonical_bid}': requested date range "
                f"[{self.requested_start}, {self.requested_end}] adjusted to "
                f"[{used_start}, {used_end}] based on available range "
                f"[{available_start}, {available_end}]."
            )
        return used_start, used_end

    def _coerce_time_index(self, df: pd.DataFrame, canonical_bid: str, fpath: str) -> Optional[pd.DataFrame]:
        time_col = self._find_time_column(df.columns)
        if time_col is None:
            _warn(f"Skipping {fpath} (building='{canonical_bid}') due to missing time column.")
            return None

        work = df.copy()
        work[time_col] = pd.to_datetime(work[time_col], errors="coerce")
        work = work.dropna(subset=[time_col])
        if work.empty:
            _warn(f"Skipping {fpath} (building='{canonical_bid}') because all timestamps are invalid.")
            return None

        work = work.sort_values(time_col).set_index(time_col)
        if not isinstance(work.index, pd.DatetimeIndex):
            _warn(f"Skipping {fpath} (building='{canonical_bid}') because time index is not datetime.")
            return None
        if work.index.tz is not None:
            work.index = work.index.tz_localize(None)

        start_ts, end_ts = self._clamp_time_window(work.index, canonical_bid)
        work = work[(work.index >= start_ts) & (work.index <= end_ts)]
        if work.empty:
            _warn(
                f"Skipping {fpath} (building='{canonical_bid}') because no rows remain after date filtering "
                f"[{start_ts}, {end_ts}]."
            )
            return None
        return work

    @staticmethod
    def _has_non_null_numeric(df: pd.DataFrame, col: str) -> bool:
        if col not in df.columns:
            return False
        return pd.to_numeric(df[col], errors="coerce").notna().any()

    @staticmethod
    def _masked_feature_values(values: pd.Series) -> pd.Series:
        return pd.to_numeric(values, errors="coerce").fillna(0.0).astype(np.float32)

    def _ensure_hvac_setpoints(self, df: pd.DataFrame, canonical_bid: str, fpath: str) -> bool:
        hvac_cfg = self.hvac_cols
        heat_cols = [c for c in hvac_cfg if re.search(r"heat", c, re.IGNORECASE)]
        cool_cols = [c for c in hvac_cfg if re.search(r"cool", c, re.IGNORECASE)]
        heating_col = heat_cols[0] if heat_cols else None
        cooling_col = cool_cols[0] if cool_cols else None

        if heating_col and cooling_col:
            has_heat = self._has_non_null_numeric(df, heating_col)
            has_cool = self._has_non_null_numeric(df, cooling_col)
            if not has_heat and not has_cool:
                _warn(
                    f"Skipping {fpath} (building='{canonical_bid}') due to missing HVAC setpoint columns "
                    f"('{heating_col}', '{cooling_col}')."
                )
                return False
            if not has_heat and has_cool:
                df[heating_col] = df[cooling_col]
            elif has_heat and not has_cool:
                df[cooling_col] = df[heating_col]
        return True

    def _extract_resstock_feature(self, df: pd.DataFrame, model_col: str) -> tuple[pd.Series, pd.Series]:
        if model_col in df.columns:
            values = pd.to_numeric(df[model_col], errors="coerce")
            mask = (~values.isna()).astype(np.float32)
            return values, mask

        if model_col not in self._warned_missing_feature:
            self._warned_missing_feature.add(model_col)
            _warn(
                f"source={self.source_dataset}: model feature '{model_col}' is missing in one or more files; "
                "filling with NaN and mask=0."
            )
        values = pd.Series(np.nan, index=df.index, dtype=np.float32)
        mask = pd.Series(0.0, index=df.index, dtype=np.float32)
        return values, mask

    def _find_external_column(self, columns: Sequence[str], canonical_name: str) -> Optional[str]:
        normalized = {_normalize_token(c): c for c in columns}
        aliases = CANONICAL_ALIASES.get(canonical_name, ())
        for alias in (canonical_name, *aliases):
            found = normalized.get(_normalize_token(alias))
            if found is not None:
                return found
        return None

    def _extract_external_feature(self, df: pd.DataFrame, model_col: str) -> tuple[pd.Series, pd.Series]:
        if model_col in df.columns:
            values = pd.to_numeric(df[model_col], errors="coerce")
            mask = (~values.isna()).astype(np.float32)
            return values, mask

        canonical_keys = MODEL_COLUMN_TO_CANONICAL.get(model_col, ())
        source_col = None
        for key in canonical_keys:
            source_col = self._find_external_column(df.columns, key)
            if source_col is not None:
                break

        if source_col is None:
            if model_col not in self._warned_missing_feature:
                self._warned_missing_feature.add(model_col)
                _warn(
                    f"source={self.source_dataset}: model feature '{model_col}' is unavailable; "
                    "filling with NaN and mask=0."
                )
            values = pd.Series(np.nan, index=df.index, dtype=np.float32)
            mask = pd.Series(0.0, index=df.index, dtype=np.float32)
            return values, mask

        values = pd.to_numeric(df[source_col], errors="coerce")
        mask = (~values.isna()).astype(np.float32)
        return values, mask

    def _prepare_resstock_frame(
        self,
        raw_df: pd.DataFrame,
        canonical_bid: str,
        fpath: str,
    ) -> tuple[Optional[pd.DataFrame], str]:
        df = raw_df.iloc[1:].reset_index(drop=True)
        df = self._coerce_time_index(df, canonical_bid, fpath)
        if df is None:
            return None, "bad_time"

        if not self._ensure_hvac_setpoints(df, canonical_bid, fpath):
            return None, "missing_hvac"

        if self.task_name == "hvac_load_forecasting":
            has_heating_enduse = self._has_non_null_numeric(df, self.heating_enduse_col)
            has_cooling_enduse = self._has_non_null_numeric(df, self.cooling_enduse_col)
            if not has_heating_enduse and not has_cooling_enduse:
                _warn(
                    f"Skipping {fpath} (building='{canonical_bid}') because both HVAC end-use columns are missing."
                )
                return None, "missing_target"

            heating_raw = (
                df[self.heating_enduse_col]
                if has_heating_enduse
                else pd.Series(0.0, index=df.index)
            )
            cooling_raw = (
                df[self.cooling_enduse_col]
                if has_cooling_enduse
                else pd.Series(0.0, index=df.index)
            )
            heating = pd.to_numeric(heating_raw, errors="coerce").fillna(0.0)
            cooling = pd.to_numeric(cooling_raw, errors="coerce").fillna(0.0)
            target = (heating + cooling).astype(np.float32)
        else:
            if self.target_col not in df.columns:
                _warn(
                    f"Skipping {fpath} (building='{canonical_bid}') because target column '{self.target_col}' is missing."
                )
                return None, "missing_target"
            target = pd.to_numeric(df[self.target_col], errors="coerce")

        weather_vals = []
        weather_masks = []
        for col in self.weather_cols:
            val, m = self._extract_resstock_feature(df, col)
            weather_vals.append(val)
            weather_masks.append(m)

        hvac_vals = []
        hvac_masks = []
        for col in self.hvac_cols:
            val, m = self._extract_resstock_feature(df, col)
            hvac_vals.append(val)
            hvac_masks.append(m)

        target_mask = (~target.isna()).astype(np.float32)
        keep = target_mask > 0
        if not keep.any():
            _warn(f"Skipping {fpath} (building='{canonical_bid}') because target is all-NaN.")
            return None, "missing_target"

        out = pd.DataFrame(index=df.index[keep])
        out[self.target_col] = target.loc[keep].astype(np.float32)
        for i, col in enumerate(self.weather_cols):
            out[col] = self._masked_feature_values(weather_vals[i].loc[keep])
            out[self._weather_mask_cols[i]] = weather_masks[i].loc[keep].astype(np.float32)
        for i, col in enumerate(self.hvac_cols):
            out[col] = self._masked_feature_values(hvac_vals[i].loc[keep])
            out[self._hvac_mask_cols[i]] = hvac_masks[i].loc[keep].astype(np.float32)

        out["__target_mask"] = np.ones(len(out), dtype=np.float32)
        out["building_id_str"] = canonical_bid
        out["building_id"] = self._to_numeric_building_id(canonical_bid)
        out["__time"] = out.index
        out = out.reset_index(drop=True)
        return out, "ok"

    def _prepare_external_frame(
        self,
        raw_df: pd.DataFrame,
        canonical_bid: str,
        fpath: str,
    ) -> tuple[Optional[pd.DataFrame], str]:
        df = self._coerce_time_index(raw_df, canonical_bid, fpath)
        if df is None:
            return None, "bad_time"

        target_key = TASK_TO_CANONICAL_TARGET.get(self.task_name)
        if target_key is None:
            return None, "missing_target"

        target_col = self._find_external_column(df.columns, target_key)
        if target_col is None:
            _warn(
                f"Skipping {fpath} (building='{canonical_bid}') because source='{self.source_dataset}' "
                f"does not provide target '{target_key}' needed for task='{self.task_name}'."
            )
            return None, "missing_target"

        target = pd.to_numeric(df[target_col], errors="coerce")

        weather_vals = []
        weather_masks = []
        for col in self.weather_cols:
            val, m = self._extract_external_feature(df, col)
            weather_vals.append(val)
            weather_masks.append(m)

        hvac_vals = []
        hvac_masks = []
        for col in self.hvac_cols:
            val, m = self._extract_external_feature(df, col)
            hvac_vals.append(val)
            hvac_masks.append(m)

        target_mask = (~target.isna()).astype(np.float32)
        keep = target_mask > 0
        if not keep.any():
            _warn(f"Skipping {fpath} (building='{canonical_bid}') because target is all-NaN.")
            return None, "missing_target"

        out = pd.DataFrame(index=df.index[keep])
        out[self.target_col] = target.loc[keep].astype(np.float32)
        for i, col in enumerate(self.weather_cols):
            out[col] = self._masked_feature_values(weather_vals[i].loc[keep])
            out[self._weather_mask_cols[i]] = weather_masks[i].loc[keep].astype(np.float32)
        for i, col in enumerate(self.hvac_cols):
            out[col] = self._masked_feature_values(hvac_vals[i].loc[keep])
            out[self._hvac_mask_cols[i]] = hvac_masks[i].loc[keep].astype(np.float32)

        out["__target_mask"] = np.ones(len(out), dtype=np.float32)
        out["building_id_str"] = canonical_bid
        out["building_id"] = self._to_numeric_building_id(canonical_bid)
        out["__time"] = out.index
        out = out.reset_index(drop=True)
        return out, "ok"

    def _get_house_properties(self, building_id_str: str, building_id_int: int) -> tuple[np.ndarray, np.ndarray]:
        if self.house_dim == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        row = None
        lookup_keys = [
            str(building_id_str),
            str(building_id_int),
        ]
        for key in lookup_keys:
            if key in self.house_props.index:
                row = self.house_props.loc[key]
                break

        if row is None:
            if building_id_str not in self._warned_missing_house:
                self._warned_missing_house.add(building_id_str)
                _warn(
                    f"source={self.source_dataset}: missing house properties for building '{building_id_str}'. "
                    "Filling house_properties with zeros and house_properties_mask with zeros."
                )
            vec = np.zeros((self.house_dim,), dtype=np.float32)
            mask = np.zeros((self.house_dim,), dtype=np.float32)
            return vec, mask

        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        vec = row.to_numpy(dtype=np.float32, copy=True)
        mask = np.isfinite(vec).astype(np.float32)
        if self._house_categorical_idx.size > 0:
            cat_values = vec[self._house_categorical_idx]
            bad = (~np.isfinite(cat_values)) | (cat_values < 0)
            if np.any(bad):
                mask[self._house_categorical_idx[bad]] = 0.0
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return vec, mask

    def __len__(self):
        return len(self._starts)

    @staticmethod
    def _float_tensor(array: Any) -> torch.Tensor:
        return torch.as_tensor(np.array(array, copy=True), dtype=torch.float32)

    def __getitem__(self, idx):
        start = self._starts[idx]
        end_ctx = start + self.context_len
        end_all = end_ctx + self.pred_len

        context = self.values[start:end_ctx]
        future = self.values[end_ctx:end_all]

        building_id_int = int(self.row_building_ids_int[start])
        building_id_str = str(self.row_building_ids_str[start])

        w_len = len(self.weather_cols)
        h_len = len(self.hvac_cols)

        prev_target = context[:, 0]
        prev_weather = context[:, 1 : 1 + w_len]
        fut_weather = future[:, 1 : 1 + w_len]
        prev_hvac = context[:, 1 + w_len : 1 + w_len + h_len]
        fut_hvac = future[:, 1 + w_len : 1 + w_len + h_len]
        target = future[:, 0]

        prev_weather_mask = self.weather_masks[start:end_ctx]
        fut_weather_mask = self.weather_masks[end_ctx:end_all]
        prev_hvac_mask = self.hvac_masks[start:end_ctx]
        fut_hvac_mask = self.hvac_masks[end_ctx:end_all]
        target_mask = self.target_masks[end_ctx:end_all]

        house_prop, house_prop_mask = self._get_house_properties(building_id_str, building_id_int)

        return {
            "prev_target": self._float_tensor(prev_target),
            "prev_weather": self._float_tensor(prev_weather),
            "fut_weather": self._float_tensor(fut_weather),
            "prev_hvac_setpoint": self._float_tensor(prev_hvac),
            "fut_hvac_setpoint": self._float_tensor(fut_hvac),
            "house_properties": self._float_tensor(house_prop),
            "target": self._float_tensor(target),
            "building_id": torch.as_tensor(building_id_int, dtype=torch.int64),
            "building_id_str": building_id_str,
            "prev_weather_mask": self._float_tensor(prev_weather_mask),
            "fut_weather_mask": self._float_tensor(fut_weather_mask),
            "prev_hvac_setpoint_mask": self._float_tensor(prev_hvac_mask),
            "fut_hvac_setpoint_mask": self._float_tensor(fut_hvac_mask),
            "house_properties_mask": self._float_tensor(house_prop_mask),
            "target_mask": self._float_tensor(target_mask),
        }

    def inverse_target_transform(self, y_transformed: np.ndarray) -> np.ndarray:
        if (self.transformer is None) or (not self.use_transform):
            return y_transformed
        y_transformed = np.asarray(y_transformed).reshape(-1, 1)
        if (self.y_transformed_min is not None) and (self.y_transformed_max is not None):
            y_transformed = np.clip(y_transformed, self.y_transformed_min, self.y_transformed_max)
        y_pos = self.transformer.inverse_transform(y_transformed).ravel()
        return y_pos - self.transform_shift

    def _fit_or_apply_transform(self, cache_dir, scaler_file, stats_file):
        self.y_transformed_min = None
        self.y_transformed_max = None
        if not self.use_transform:
            return

        y = self.data[self.target_col].astype(np.float64).values
        min_y = np.nanmin(y)
        eps = 1e-6
        shift = 0.0 if min_y > 0 else (-min_y + eps)

        if os.path.exists(scaler_file):
            payload = joblib.load(scaler_file)
            self.transformer = payload["transformer"]
            self.transform_shift = float(payload["shift"])
            y_pos = y + self.transform_shift
            y_transformed = self.transformer.transform(y_pos.reshape(-1, 1)).astype(np.float32).ravel()

            if os.path.exists(stats_file):
                sdf = pd.read_csv(stats_file)
                if "y_transformed_min" in sdf.columns and "y_transformed_max" in sdf.columns:
                    self.y_transformed_min = float(sdf["y_transformed_min"].iloc[0])
                    self.y_transformed_max = float(sdf["y_transformed_max"].iloc[0])
        else:
            if self.split_name != "train":
                raise ValueError(f"No saved transformer found at {scaler_file} while loading split={self.split_name}.")

            pt = PowerTransformer(method="yeo-johnson", standardize=self.transform_standardize)
            y_pos = y + shift
            y_transformed = pt.fit_transform(y_pos.reshape(-1, 1)).astype(np.float32).ravel()

            self.transformer = pt
            self.transform_shift = float(shift)
            self.y_transformed_min = float(y_transformed.min())
            self.y_transformed_max = float(y_transformed.max())

            joblib.dump(
                {
                    "transformer": self.transformer,
                    "shift": self.transform_shift,
                    "target_col": self.target_col,
                },
                scaler_file,
            )
            with open(stats_file, "w") as f:
                f.write("y_transformed_min,y_transformed_max\n")
                f.write(f"{self.y_transformed_min},{self.y_transformed_max}\n")

            if _HAS_PLT:
                try:
                    plt.figure(figsize=(10, 4))
                    plt.hist(y, bins=60, alpha=0.6, label="Original")
                    plt.hist(y_pos, bins=60, alpha=0.6, label="Shifted")
                    plt.title(f"Target Before Transform (shift={self.transform_shift:.4f})")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(cache_dir, f"{self.split_name}_target_transform_before.png"))
                    plt.close()

                    plt.figure(figsize=(5, 4))
                    plt.hist(y_transformed, bins=60, alpha=0.7, label="Transformed")
                    plt.title("Target After Transform")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(os.path.join(cache_dir, f"{self.split_name}_target_transform_after.png"))
                    plt.close()
                except Exception:
                    pass

        self.data[self.target_col] = y_transformed.astype(np.float32)

    @staticmethod
    def _build_starts(bcol: np.ndarray, ctx_len: int, pred_len: int):
        N = len(bcol)
        span = ctx_len + pred_len
        starts = []
        i = 0
        while i + span <= N:
            b = bcol[i]
            if bcol[i + span - 1] == b and (bcol[i : i + span] == b).all():
                starts.append(i)
                i += 1
            else:
                j = i + 1
                while j < N and bcol[j] == b:
                    j += 1
                i = j
        return starts


def get_dataloaders(
    model_cfg,
    loader_ids,
    loader_times,
    config_path,
    TASKS,
    task_name=None,
    return_datasets=False,
    train_filter_name: Optional[str] = None,
    test_filter_name: Optional[str] = None,
    val_fraction: float = 0.1,
    split_seed: int = 0,
    loader_contexts: Optional[Dict[str, Dict[str, Any]]] = None,
):
    if (task_name not in TASKS) or (task_name is None):
        raise ValueError(f"task must be one of {TASKS}, got '{task_name}'")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if "train" not in loader_ids or "test" not in loader_ids:
        raise KeyError("loader_ids must contain 'train' and 'test' keys.")
    if "train" not in loader_times or "test" not in loader_times:
        raise KeyError("loader_times must contain 'train' and 'test' keys.")
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    loader_contexts = loader_contexts or {}
    train_source = _resolve_source_dataset(loader_contexts.get("train", {}).get("source_dataset", "resstock"))
    test_source = _resolve_source_dataset(loader_contexts.get("test", {}).get("source_dataset", "resstock"))
    train_ids = _sort_building_ids_for_source(loader_ids["train"], train_source)
    test_ids = _sort_building_ids_for_source(loader_ids["test"], test_source)

    train_house_props = load_house_properties_for_source(train_source)
    print(f"Loaded house properties for source={train_source} with shape {train_house_props.shape}")
    if test_source == train_source:
        test_house_props = train_house_props
    else:
        test_house_props = load_house_properties_for_source(test_source)
        print(f"Loaded house properties for source={test_source} with shape {test_house_props.shape}")

    num_workers = config.get("dataloader", {}).get("num_workers", 0)
    prefetch_factor = config.get("dataloader", {}).get("prefetch_factor", None)
    pin_memory = config.get("dataloader", {}).get("pin_memory", False)
    persistent_workers = config.get("dataloader", {}).get("persistent_workers", False)

    batch_size = int(model_cfg.batch_size)
    ctx_len = int(model_cfg.context_len)
    pred_len = int(model_cfg.pred_len)

    train_start_dt, train_end_dt = loader_times["train"]
    test_start_dt, test_end_dt = loader_times["test"]

    train_full_dataset = BuildingUnifiedDataset(
        train_ids,
        config,
        ctx_len,
        pred_len,
        train_house_props,
        task_name=task_name,
        split_name="train",
        start_datetime=train_start_dt,
        end_datetime=train_end_dt,
        cache_tag=train_filter_name,
        source_dataset=train_source,
    )

    n_total = len(train_full_dataset)
    if n_total < 2:
        raise ValueError(f"Need at least 2 training samples to split train/val; got {n_total}.")

    n_val = max(1, int(round(n_total * val_fraction)))
    n_val = min(n_val, n_total - 1)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n_total)
    val_indices = perm[:n_val].tolist()
    train_indices = perm[n_val:].tolist()

    train_dataset = Subset(train_full_dataset, train_indices)
    val_dataset = Subset(train_full_dataset, val_indices)
    for split_dataset in (train_dataset, val_dataset):
        split_dataset.use_transform = train_full_dataset.use_transform
        split_dataset.inverse_target_transform = train_full_dataset.inverse_target_transform

    test_dataset = BuildingUnifiedDataset(
        test_ids,
        config,
        ctx_len,
        pred_len,
        test_house_props,
        task_name=task_name,
        split_name="test",
        start_datetime=test_start_dt,
        end_datetime=test_end_dt,
        cache_tag=test_filter_name,
        source_dataset=test_source,
    )

    datasets = {
        "train": train_dataset,
        "val": val_dataset,
        "test": test_dataset,
    }

    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=True,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=True,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=True,
        ),
    }

    if not return_datasets:
        return loaders
    return loaders, datasets


def get_config_file_name(task_name, root=ROOT_DIR, config_dir="config"):
    cfg_map = {
        "total_load_forecasting": os.path.join(root, config_dir, "config_total_load.yaml"),
        "hvac_load_forecasting": os.path.join(root, config_dir, "config_hvac_load.yaml"),
        "temperature_forecasting": os.path.join(root, config_dir, "config_temperature.yaml"),
        "emissions_forecasting": os.path.join(root, config_dir, "config_emissions.yaml"),
    }
    if task_name not in cfg_map:
        raise ValueError(f"Unknown task '{task_name}'. Valid tasks: {list(cfg_map.keys())}")
    return cfg_map[task_name]


def get_single_dataloader(
    model_cfg,
    ids: np.ndarray,
    time_range: Tuple[pd.Timestamp, pd.Timestamp],
    config_path: str,
    TASKS: Sequence[str],
    task_name: str,
    *,
    split_name: str = "train",
    cache_tag: Optional[str] = None,
    house_prop_representations_path: Optional[str] = None,
    source_dataset: Optional[str] = None,
    filter_context: Optional[Dict[str, Any]] = None,
    max_testing_samples: Optional[int] = None,
):
    if task_name not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got '{task_name}'")
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"split_name must be 'train', 'val', or 'test', got '{split_name}'")

    context_source = None
    if filter_context is not None:
        context_source = filter_context.get("source_dataset")
    dataset_source = _resolve_source_dataset(source_dataset or context_source or "resstock")

    start_dt, end_dt = map(pd.Timestamp, time_range)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    house_props = load_house_properties_for_source(
        dataset_source,
        override_path=house_prop_representations_path,
    )

    dl_cfg = config.get("dataloader", {})
    num_workers = dl_cfg.get("num_workers", 0)
    prefetch_factor = dl_cfg.get("prefetch_factor", None)
    pin_memory = dl_cfg.get("pin_memory", False)
    persistent_workers = dl_cfg.get("persistent_workers", False)

    batch_size = int(model_cfg.batch_size)
    ctx_len = int(model_cfg.context_len)
    pred_len = int(model_cfg.pred_len)

    dataset = BuildingUnifiedDataset(
        ids,
        config,
        ctx_len,
        pred_len,
        house_props,
        task_name=task_name,
        split_name=split_name,
        start_datetime=start_dt,
        end_datetime=end_dt,
        cache_tag=cache_tag,
        source_dataset=dataset_source,
    )

    if max_testing_samples is not None:
        capped_size = min(int(max_testing_samples), len(dataset))
        dataset = Subset(dataset, range(capped_size))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split_name == "train"),
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        drop_last=True,
    )

    return loader


def plot_random_from_loader(
    loader,
    n=20,
    seed=0,
    save_dir="neurips_plots",
    file_fmt="png",
    dpi=300,
    figsize=(9, 7),
    weather_labels=None,
    hvac_labels=None,
):
    rng = random.Random(seed)

    if weather_labels is None and hasattr(loader, "dataset"):
        weather_labels = getattr(loader.dataset, "weather_cols", None)
    if hvac_labels is None and hasattr(loader, "dataset"):
        hvac_labels = getattr(loader.dataset, "hvac_cols", None)

    reservoir = []
    seen = 0

    def slice_item(batch, i):
        def _to_np(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy()
            return np.asarray(x)

        return {
            "prev_target": _to_np(batch["prev_target"][i]),
            "target": _to_np(batch["target"][i]),
            "prev_weather": _to_np(batch["prev_weather"][i]),
            "fut_weather": _to_np(batch["fut_weather"][i]),
            "prev_hvac_setpoint": _to_np(batch["prev_hvac_setpoint"][i]),
            "fut_hvac_setpoint": _to_np(batch["fut_hvac_setpoint"][i]),
        }

    for batch in loader:
        B = batch["prev_target"].shape[0]
        for i in range(B):
            item = slice_item(batch, i)
            if seen < n:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen)
                if j < n:
                    reservoir[j] = item
            seen += 1
        if seen > 10000:
            break

    if not reservoir:
        raise ValueError("Loader yielded no samples.")

    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)

    rc = {
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 15,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.dpi": dpi,
    }

    with plt.rc_context(rc):
        for k, item in enumerate(reservoir[:n], start=1):
            prev_t = item["prev_target"]
            tgt = item["target"]
            prev_w = item["prev_weather"]
            fut_w = item["fut_weather"]
            prev_h = item["prev_hvac_setpoint"]
            fut_h = item["fut_hvac_setpoint"]

            T = prev_t.shape[0]
            H = tgt.shape[0]
            W = prev_w.shape[1] if prev_w.ndim == 2 else 0
            Hc = prev_h.shape[1] if prev_h.ndim == 2 else 0

            x = np.arange(T + H)
            full_t = np.concatenate([prev_t, tgt], axis=0)
            full_w = np.concatenate([prev_w, fut_w], axis=0) if W > 0 else None
            full_h = np.concatenate([prev_h, fut_h], axis=0) if Hc > 0 else None

            fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
            ax_w, ax_h, ax_t = axes

            if full_w is not None:
                for j in range(W):
                    label = weather_labels[j] if (weather_labels and j < len(weather_labels)) else f"weather_{j}"
                    ax_w.plot(x, full_w[:, j], linewidth=1.8, label=label)
            ax_w.axvline(T - 0.5, linestyle=":", linewidth=1.5)
            ax_w.set_ylabel("Weather")
            if full_w is not None and W > 0:
                ax_w.legend(loc="best", ncols=min(W, 3), frameon=False)
            ax_w.grid(True, alpha=0.3)

            if full_h is not None:
                for j in range(Hc):
                    label = hvac_labels[j] if (hvac_labels and j < len(hvac_labels)) else f"hvac_{j}"
                    ax_h.plot(x, full_h[:, j], linewidth=1.8, label=label)
            ax_h.axvline(T - 0.5, linestyle=":", linewidth=1.5)
            ax_h.set_ylabel("HVAC setpoint")
            if full_h is not None and Hc > 0:
                ax_h.legend(loc="best", ncols=min(Hc, 3), frameon=False)
            ax_h.grid(True, alpha=0.3)

            ax_t.plot(x, full_t, linewidth=2.2)
            ax_t.axvline(T - 0.5, linestyle=":", linewidth=1.5)
            ax_t.set_ylabel("Target")
            ax_t.set_xlabel("Time step")
            ax_t.grid(True, alpha=0.3)

            for ax in axes:
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)

            fig.suptitle(f"Random sample #{k}", y=0.995)
            fig.tight_layout(rect=(0, 0, 1, 0.98))

            if save_dir is not None:
                out = Path(save_dir) / f"sample_{k:02d}.{file_fmt}"
                fig.savefig(out, dpi=dpi, bbox_inches="tight", transparent=True)
                plt.close(fig)
            else:
                plt.show()

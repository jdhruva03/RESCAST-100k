import os

PROJECT_PATH = os.environ["PROJECT"]
PSRATCH_PATH = os.environ["PSCRATCH"]
HOME_PATH = os.environ["HOME"]
SCRATCH_PATH = os.environ["SCRATCH"]

ROOT_DIR = os.path.join(".", "src")
PROJECT_ROOT_DIR = os.path.dirname(ROOT_DIR)
DATASETS_ROOT_DIR = os.path.join(PROJECT_ROOT_DIR, "datasets")

TASKS = (
    "total_load_forecasting",
    "hvac_load_forecasting",
    "temperature_forecasting",
)

DEFAULT_RESSTOCK_DATA_PATH = os.path.join(
    DATASETS_ROOT_DIR,
    "RESCAST-100k-sharded",
)
RESSTOCK_DATA_PATH = os.environ.get("RESCAST_RESSTOCK_DATA_PATH", DEFAULT_RESSTOCK_DATA_PATH)

RESSTOCK_METADATA_PATH = os.environ.get(
    "RESCAST_RESSTOCK_METADATA_PATH",
    os.path.join(RESSTOCK_DATA_PATH, "results-Baseline-100k.csv"),
)


# RESSTOCK_HOUSE_PROPERTIES_PATH = os.path.join(ROOT_DIR, "data", "house_features.parquet")
DEFAULT_RESSTOCK_HOUSE_PROPERTIES_PATH = os.path.join(DATASETS_ROOT_DIR, "RESCAST-100k-sharded", "house_features_rescast-100k.parquet")
RESSTOCK_HOUSE_PROPERTIES_PATH = os.environ.get(
    "RESCAST_RESSTOCK_HOUSE_PROPERTIES_PATH",
    (
        os.path.join(RESSTOCK_DATA_PATH, "house_features_rescast-100k.parquet")
        if RESSTOCK_DATA_PATH != DEFAULT_RESSTOCK_DATA_PATH
        and os.path.exists(os.path.join(RESSTOCK_DATA_PATH, "house_features_rescast-100k.parquet"))
        else DEFAULT_RESSTOCK_HOUSE_PROPERTIES_PATH
    ),
)

DATASET_SOURCES = {
    "resstock": {
        "metadata_csv_path": RESSTOCK_METADATA_PATH,
        "timeseries_dir_path": RESSTOCK_DATA_PATH,
        "house_properties_path": RESSTOCK_HOUSE_PROPERTIES_PATH,
        "id_column": "building_id",
        "file_id_prefix": "run",
    },
    "ecobee": {
        "metadata_csv_path": os.path.join(DATASETS_ROOT_DIR, "ECOBEE", "ecobee_processed_metadata.csv"),
        # NOTE: spelling is "timseries_data" in the current directory layout.
        "timeseries_dir_path": os.path.join(DATASETS_ROOT_DIR, "ECOBEE", "timseries_data"),
        "house_properties_path": os.path.join(DATASETS_ROOT_DIR, "ECOBEE", "house_features_ecobee.parquet"),
        "id_column": "bldg_id",
        "file_id_prefix": "ecobee_home_",
    },
    "heapo": {
        "metadata_csv_path": os.path.join(DATASETS_ROOT_DIR, "HEAPO", "heapo_processed_metadata.csv"),
        "timeseries_dir_path": os.path.join(DATASETS_ROOT_DIR, "HEAPO", "timeseries_data"),
        "house_properties_path": os.path.join(DATASETS_ROOT_DIR, "HEAPO", "house_features_heapo.parquet"),
        "id_column": "bldg_id",
        "file_id_prefix": "heapo_home_",
    },
    "ideal": {
        "metadata_csv_path": os.path.join(DATASETS_ROOT_DIR, "IDEAL", "ideal_processed_metadata.csv"),
        "timeseries_dir_path": os.path.join(DATASETS_ROOT_DIR, "IDEAL", "timeseries_data"),
        "house_properties_path": os.path.join(DATASETS_ROOT_DIR, "IDEAL", "house_features_ideal.parquet"),
        "id_column": "bldg_id",
        "file_id_prefix": "ideal_home_",
    },
    "nest": {
        "metadata_csv_path": os.path.join(DATASETS_ROOT_DIR, "NEST", "nest_processed_metadata.csv"),
        "timeseries_dir_path": os.path.join(DATASETS_ROOT_DIR, "NEST", "timeseries_data"),
        "house_properties_path": os.path.join(DATASETS_ROOT_DIR, "NEST", "house_features_nest.parquet"),
        "id_column": "bldg_id",
        "file_id_prefix": "nest_home_",
    },
    "refit": {
        "metadata_csv_path": os.path.join(DATASETS_ROOT_DIR, "REFIT", "refit_processed_metadata.csv"),
        "timeseries_dir_path": os.path.join(DATASETS_ROOT_DIR, "REFIT", "timeseries_data"),
        "house_properties_path": os.path.join(DATASETS_ROOT_DIR, "REFIT", "house_features_refit.parquet"),
        "id_column": "bldg_id",
        "file_id_prefix": "refit_home_",
    },
}

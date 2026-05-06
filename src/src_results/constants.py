import os
from pathlib import Path

from src_utils.settings import ROOT_DIR


DB_PATH = Path(os.path.join(ROOT_DIR, "results", "all_metrics.db"))

US_STATES_GEOJSON_URL = (
    "https://raw.githubusercontent.com/python-visualization/folium/main/examples/data/us-states.json"
)

VALID_METRICS = ["mse", "rmse", "mae", "nrmse", "mase", "crps"]
RESULTS_DIR = Path(ROOT_DIR) / "results"
DWBA_RESULTS_DIR = RESULTS_DIR / "dwba_results"
DWBA_ANALYSIS_DIR = DWBA_RESULTS_DIR / "analysis"
FILTERS_CFG_PATH = Path(ROOT_DIR) / "config" / "filters.yaml"
HEATMAPS_ROOT_DIR = Path(ROOT_DIR) / "results" / "heatmaps"
ATTENTION_MAPS_ROOT_DIR = Path(ROOT_DIR) / "results" / "attention_maps"

DOMAIN_PREFIXES = {
    "state": "state_",
    "climate_zone": "cz_",
    "wall": "wall_",
    "heating_type": "heat_",
}


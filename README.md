# ResCast-100k

ResCast-100k is a forecasting benchmark for cross domain residential building energy and indoor temperature time series. It combines a large synthetic ResStock-derived dataset with processed real-world residential datasets, then evaluates how forecasting models transfer across geography, climate, envelope, heating-system, and real-data domains.

The code in this repo trains and evaluates models for:

- `total_load_forecasting`
- `hvac_load_forecasting`
- `temperature_forecasting`

It also includes utilities for domain-transfer analysis, filter-based train/test splits, result tables, and more.

![ResCast overview](/images/CompleteSystemDiagram_v2.png)

## Repository Layout

```text
ResCast-100k/
├── datasets/                    # Downloaded Hugging Face datasets live here
├── requirements.txt             # Main runtime dependencies
├── scripts/                      # Batch and convenience scripts
├── src/
│   ├── run.py                    # Train, then evaluate
│   ├── run_test.py               # Evaluate an existing checkpoint
│   ├── results.py                # Result aggregation and analysis driver
│   ├── config/
│   │   ├── filters.yaml          # Train/test filter definitions
│   │   ├── model_configs.yaml    # Model presets
│   │   ├── config_total_load.yaml
│   │   ├── config_hvac_load.yaml
│   │   └── config_temperature.yaml
│   ├── src_dataset/              # Dataset and dataloader code
│   ├── src_models/               # Model definitions and adapters
│   ├── src_results/              # Analysis, plotting, and table utilities
│   ├── src_tvt/                  # Train/validation/test loop and losses
│   ├── src_utils/                # Settings, filters, shared helpers
│   ├── models/                   # Saved checkpoints
│   ├── results/                  # Metrics DB, tables, attention maps, heatmaps
│   └── figures/                  # Prediction plots and other generated figures
└── tests/                        # Focused tests and regression checks
```

## Installation

Start from the repository root:

```bash
cd ResCast-100k
```

Create and activate a Python environment. Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the main ResCast dependencies:

```bash
pip install -r requirements.txt
```

For fuller Time-Series-Library backbone support, install the optional nested dependencies as well:

```bash
pip install -r src/Time-Series-Library/requirements.txt
```

If you are using a CUDA GPU, install the PyTorch build that matches your CUDA version before or after the main requirements, following the official PyTorch install selector.

## Download Datasets

Datasets are expected under `ResCast-100k/datasets/`. The repo uses the Hugging Face CLI, provided by `huggingface_hub`.

```bash
cd ResCast-100k
mkdir -p datasets
```

Download the synthetic ResCast/ResStock dataset:

```bash
hf download Jainam03/RESCAST-100k \
  --repo-type dataset \
  --local-dir datasets/RESCAST-100k-sharded
```

Download the processed external real datasets:

```bash
hf download Jainam03/RESCAST-100k-ECOBEE --repo-type dataset --local-dir datasets/ECOBEE
hf download Jainam03/RESCAST-100k-HEAPO  --repo-type dataset --local-dir datasets/HEAPO
hf download Jainam03/RESCAST-100k-IDEAL  --repo-type dataset --local-dir datasets/IDEAL
hf download Jainam03/RESCAST-100k-NEST   --repo-type dataset --local-dir datasets/NEST
hf download Jainam03/RESCAST-100k-REFIT  --repo-type dataset --local-dir datasets/REFIT
```

Expected dataset directories:

```text
datasets/
├── RESCAST-100k-sharded/
│   ├── timeseries/*.parquet
│   ├── manifest.parquet
│   ├── house_features_rescast-100k.parquet
│   └── results-Baseline-100k.csv
├── ECOBEE/
├── HEAPO/
├── IDEAL/
├── NEST/
└── REFIT/
```

## Configure Paths

Global paths are defined in `src/src_utils/settings.py`.

The current settings file expects these environment variables to exist:

```bash
export PROJECT=/path/to/project/root
export PSCRATCH=/path/to/pscratch
export SCRATCH=/path/to/scratch
```

`HOME` is read from your shell environment automatically.

By default, `settings.py` builds:

```text
$./src
```

as `ROOT_DIR`, and uses:

```text
ResCast-100k/datasets/
```

as the dataset root. If your checkout is somewhere else, either update `src/src_utils/settings.py` or set the environment variables so `ROOT_DIR` resolves to this repo.

You can override the synthetic ResStock dataset paths without editing code:

```bash
export RESCAST_RESSTOCK_DATA_PATH=/abs/path/to/RESCAST-100k-sharded
export RESCAST_RESSTOCK_METADATA_PATH=/abs/path/to/results-Baseline-100k.csv
export RESCAST_RESSTOCK_HOUSE_PROPERTIES_PATH=/abs/path/to/house_features_rescast-100k.parquet
```

External real dataset locations are configured in the `DATASET_SOURCES` dictionary in `src/src_utils/settings.py`. Update those entries if your `ECOBEE`, `HEAPO`, `IDEAL`, `NEST`, or `REFIT` folders live outside `datasets/`.

## Supported Models

Model presets live in `src/config/model_configs.yaml` and are selected with `--model`.

Current presets include:

- `baseline_lstm`
- `robust_lstm_unmasked`
- `robust_concat_transformer_unmasked`
- `TimeXer`
- `TSMixer`
- `PatchTST`
- `robust_lstm`
- `robust_concat_transformer`
- `robust_timexer`
- `robust_tsmixer`


Each preset defines context length, prediction length, hidden sizes, batch size, loss type, and robust masking behavior where applicable.

## Train And Evaluate

Use `src/run.py` for the main train-then-test workflow.

Required arguments:

- `--task`: one of `total_load_forecasting`, `hvac_load_forecasting`, `temperature_forecasting`
- `--model`: one of the presets in `src/config/model_configs.yaml`
- `--train-filter`: a filter name from `src/config/filters.yaml`
- `--test-filter`: a filter name from `src/config/filters.yaml`

Example:

```bash
cd ResCast-100k/src
python run.py \
  --task total_load_forecasting \
  --model robust_concat_transformer \
  --train-filter states_from_all_climate_zones \
  --test-filter states_from_all_climate_zones_v2 \
  --batch-size 128
```

`run.py` will:

- resolve train/test building IDs from `config/filters.yaml`
- sample up to 400 training buildings and 100 test buildings
- build train/validation/test dataloaders
- train for the configured run settings
- save the best checkpoint under `src/models/{model}_{task}/`
- call `run_test.py` logic to evaluate and write outputs

Useful optional arguments:

- `--batch-size`: override the preset batch size
- `--test-only`: skip training and evaluate an existing checkpoint
- `--masked-tvt`: CLI flag for masked train/validation/test behavior
- `--masked-weather-prob`: per-sample weather-channel masking probability
- `--masked-hvac-pair-prob`: probability of masking heating and cooling setpoints together
- `--masked-house-key-keep-prob`: keep probability for key house properties
- `--masked-house-other-drop-prob`: drop probability for other house properties
- `--masked-house-key-patterns`: regex patterns for key house-property features

For robust model presets, the model config can override masking through `do_mask_training`.

## Evaluation Only

Use `src/run_test.py` when a model has already been trained.

```bash
cd ResCast-100k/src
python run_test.py \
  --task total_load_forecasting \
  --model robust_concat_transformer \
  --train-filter states_from_all_climate_zones \
  --test-filter states_from_all_climate_zones_v2 \
  --batch-size 128
```

`run_test.py` loads:

```text
src/models/{model}_{task}/{train_filter}_model_epoch_best.pth
```

For example:

```text
src/models/robust_concat_transformer_total_load_forecasting/states_from_all_climate_zones_model_epoch_best.pth
```

Evaluation writes:

- text metrics to `src/results/{train_filter}/evaluation_results.txt`
- upserted metrics to `src/results/all_metrics.db`
- prediction grids to `src/figures/{model}/`
- error distribution plots to `src/figures/error_distributions/`
- attention maps to `src/results/attention_maps/` when the model supports attention capture

## Results And Analysis

Use `src/results.py` as the result aggregation and plotting driver.

```bash
cd ResCast-100k/src
python results.py
```

This file is intentionally flag-driven. Open it, choose the experiment block you want, set its boolean flag to `True`, and adjust the task/model/filter lists near the relevant block.

Common analysis blocks include:

- filter comparison tables from `src/results/all_metrics.db`
- domain-transfer summary tables
- real-data evaluation tables
- domain heatmap PDFs
- attention-head PDFs
- state-level maps
- model competition summaries
- real-vs-synthetic distribution comparisons

The domain utilities read domain groups from `src/config/filters.yaml` and write generated tables and figures under `src/results/`.

## Filters

Train/test splits are defined in `src/config/filters.yaml`.

The file has a `defaults` section and then named filters:

```yaml
defaults:
  case_sensitive: false
  dropna: true
  csv_path: ../datasets/RESCAST-100k-sharded/results-Baseline-100k.csv

filters:
  ky_any:
    description: "KY homes"
    filters:
      build_existing_model.state: ["KY"]
```

Filter rules:

- Each named filter is selected by passing its name to `--train-filter` or `--test-filter`.
- `filters:` maps metadata column names to allowed values.
- Multiple values in one column are OR.
- Multiple columns in one filter are AND.
- Values are case-insensitive by default because `defaults.case_sensitive` is `false`.
- Rows with missing filtered columns are dropped by default because `defaults.dropna` is `true`.
- Relative `csv_path` values are resolved relative to `src/`.

A multi-state filter:

```yaml
ky_tn_any:
  description: "KY or TN homes"
  filters:
    build_existing_model.state: ["KY", "TN"]
```

A multi-column filter:

```yaml
tx_south:
  description: "TX homes in the South region"
  filters:
    build_existing_model.state: ["TX"]
    build_existing_model.census_region: ["South"]
```

An external dataset filter can select every ID in that dataset:

```yaml
ecobee:
  description: "ECOBEE dataset (all homes)"
  source_dataset: ecobee
  csv_path: ../datasets/ECOBEE/ecobee_processed_metadata.csv
  id_column: bldg_id
  select_all_ids: true
```

Use `source_dataset`, `csv_path`, and `id_column` when a filter should read from a dataset other than the default synthetic ResCast metadata file.

## Existing Domain Filters

`src/results.py` and the `src/src_results/` helpers treat filters with known prefixes as domain groups.

### State

- `state_northeast_core`: Northeast and Mid-Atlantic states
- `state_great_lakes_midwest`: Great Lakes and Upper Midwest
- `state_southeast_humid`: humid Southeast
- `state_south_central`: South-Central and Gulf-adjacent states
- `state_mountain_west`: Mountain and Intermountain West

### Climate Zone

- `cz_hot_humid`: hot-humid climates
- `cz_hot_or_mixed_dry`: hot-dry and mixed-dry climates
- `cz_marine`: marine climates
- `cz_mixed_humid`: mixed-humid climates
- `cz_cold_to_very_cold`: cold and very cold climates

### Wall Construction

- `wall_wood_siding`: wood-framed walls with siding
- `wall_brick_veneer`: wood frame with brick veneer
- `wall_masonry_block`: masonry or concrete block walls
- `wall_stucco`: stucco exteriors
- `wall_structural_brick`: structural brick walls

### Heating Type

- `heat_electric_furnace`: electric furnace homes
- `heat_hp_electric`: air-source and mini-split heat pump homes
- `heat_electric_resistance_zonal`: electric resistance baseboard or wall furnace homes
- `heat_electric_boiler`: electric boiler homes

Other filters, such as `states_from_all_climate_zones`, `states_from_all_climate_zones_v2`, `all_50_states`, and single-state filters, are also available for quick experiments.

## Outputs

The main generated artifacts are:

```text
src/models/                         # model checkpoints
src/results/all_metrics.db          # SQLite metrics database
src/results/{train_filter}/          # appended text metrics
src/results/domain_transfer_tables/  # saved transfer tables
src/results/attention_maps/          # averaged attention maps
src/results/heatmaps/                # heatmap outputs
src/figures/{model}/                 # prediction grids
src/figures/error_distributions/     # metric distribution plots
```

Metrics logged to SQLite include MSE, RMSE, MAE, NRMSE, MASE, and CRPS when available.

## Development Notes

- Run commands from `src/` unless a command explicitly says to run from the repo root.
- Keep filter names descriptive; they become part of checkpoint and output filenames.
- When adding a model, add its preset to `src/config/model_configs.yaml` and make sure `src/src_models/models.py` can build it.
- When adding a dataset, add its files under `datasets/`, then update `DATASET_SOURCES` in `src/src_utils/settings.py` and add one or more filters in `src/config/filters.yaml`.
- The synthetic ResCast/ResStock ID column is `building_id`; external datasets generally use `bldg_id`.

## Citation

If you use this repo or the processed datasets in a paper or report, please cite the dataset paper as below, and any original data sources relevant to your experiment. Dataset-specific README files under `datasets/` include source citations for the processed external real datasets.

```
@inproceedings{dhruva2026rescast,
  title     = {{RESCAST-100K}: A Comprehensive Dataset for Cross-Domain
               Residential Load and Indoor Temperature Forecasting},
  author    = {Dhruva, Jainam and Raza, Yousaf and Siddique, A. B.
               and Silvestri, Simone},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {Evaluations and Datasets Track},
  url       = {https://neurips.cc/virtual/2026/poster/139420}
}
```

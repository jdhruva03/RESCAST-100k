#!/bin/bash
# # SBATCH...
# # SBATCH...
# # SBATCH... 


# Activate your environment if needed:
source ~/.bashrc
conda activate ml-project


python ../../src/run.py --task total_load_forecasting --model robust_my_timexer_residual  --train_filter states_from_all_climate_zones --test_filter states_from_all_climate_zones_v2
python ../../src/run.py --task hvac_load_forecasting --model robust_my_timexer_residual  --train_filter states_from_all_climate_zones --test_filter states_from_all_climate_zones_v2
python ../../src/run.py --task temperature_forecasting --model robust_my_timexer_residual  --train_filter states_from_all_climate_zones --test_filter states_from_all_climate_zones_v2

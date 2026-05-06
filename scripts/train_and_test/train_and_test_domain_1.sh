#!/bin/bash
# # SBATCH...
# # SBATCH...
# # SBATCH... 

# Activate your environment if needed:
source ~/.bashrc
conda activate ml-project

mkdir -p logs

# Per-job torch.compile caches to avoid cross-job cache collisions/corruption.
JOB_CACHE_BASE="/tmp/${USER}/torch-cache/${SLURM_JOB_ID:-manual_$$}"
mkdir -p "${JOB_CACHE_BASE}/"{inductor,triton,xdg}
export TORCHINDUCTOR_CACHE_DIR="${JOB_CACHE_BASE}/inductor"
export TRITON_CACHE_DIR="${JOB_CACHE_BASE}/triton"
export XDG_CACHE_HOME="${JOB_CACHE_BASE}/xdg"
echo "Using per-job cache dir: ${JOB_CACHE_BASE}"

DO_TESTING_ONLY=false   # set to true to skip training

TASKS=(
  "total_load_forecasting"
  "hvac_load_forecasting"
  "temperature_forecasting"
)

MODELS=(
  # # Robust models
  
  "robust_lstm"
  "robust_concat_transformer"
  "robust_tsmixer"
  "robust_timexer"

)


TRAIN_FILTERS=(
  "state_northeast_core"
  "state_great_lakes_midwest"
  "state_southeast_humid"
  "state_south_central"
  "state_mountain_west"
)

TEST_FILTERS=(
  "state_northeast_core"
  "state_great_lakes_midwest"
  "state_southeast_humid"
  "state_south_central"
  "state_mountain_west"
)

timestamp() { date +"%Y-%m-%d %H:%M:%S"; }

echo "[$(timestamp)] Starting grid..."


# ----------------------
# TRAIN LOOP
# ----------------------
if [ "$DO_TESTING_ONLY" = false ]; then
  echo "[$(timestamp)] Training enabled."

  for task in "${TASKS[@]}"; do
    echo "[$(timestamp)] === Task: ${task} ==="
    for train_filter in "${TRAIN_FILTERS[@]}"; do
      echo "[$(timestamp)]     * Train filter: ${train_filter}"
      for model in "${MODELS[@]}"; do
        echo "[$(timestamp)]  -> Model: ${model}"

        python ../../src/run.py \
          --task "${task}" \
          --model "${model}" \
          --train_filter "${train_filter}" \
          --test_filter "${train_filter}"
      done
    done
  done

else
  echo "[$(timestamp)] DO_TESTING_ONLY=true → Skipping training."
fi

echo "[$(timestamp)] Clearing stale test caches before evaluation sweep..."
# python ../../src/src_utils/tbd__clear_test_cache_files.py


# ----------------------
# TEST LOOP
# ----------------------
# Test Loop - For ALL TASKS > FOR ALL TEST FILTERS > FOR ALL MODELS
for task in "${TASKS[@]}"; do
  echo "[$(timestamp)] === Task: ${task} ==="
  for train_filter in "${TRAIN_FILTERS[@]}"; do
    echo "[$(timestamp)]     * Train filter: ${train_filter}"
    for i in "${!TEST_FILTERS[@]}"; do
      filter="${TEST_FILTERS[$i]}"
      echo "[$(timestamp)]     * Test filter: ${filter}"

      for model in "${MODELS[@]}"; do
        echo "[$(timestamp)]  -> Model: ${model}"

        python ../../src/run_test.py \
          --task "${task}" \
          --model "${model}" \
          --train_filter "${train_filter}" \
          --test_filter "${filter}"
      done

      if (( i < ${#TEST_FILTERS[@]} - 1 )); then
        echo "[$(timestamp)]     * Clearing Test cache before next test filter..."
        # python ../../src/src_utils/tbd__clear_test_cache_files.py
      fi
    done
  done
done



echo "[$(timestamp)] Grid complete."

import os
import glob

from settings import ROOT_DIR

# Base directory where the cache folders are located
base_dir = "cache"

# Folders to target
folders = [
    "hvac_load_forecasting",
    "total_load_forecasting",
    "temperature_forecasting",
    "emissions_forecasting"
]

# Patterns of files to delete
patterns = ["_test*.npz", "_test*.parquet"]

# Loop through each folder and pattern
for folder in folders:
    folder_path = os.path.join(ROOT_DIR, base_dir, folder)
    for pattern in patterns:
        # Construct the full search path
        search_path = os.path.join(folder_path, pattern)
        # Find matching files
        for file_path in glob.glob(search_path):
            try:
                os.remove(file_path)
                print(f"Deleted: {file_path}")
            except Exception as e:
                print(f"Failed to delete {file_path}: {e}")

print("Cleanup complete.")

---
description: Stage 2 — Merge MODIS, ERA5, and AQI station data, deduplicate stations, and impute gaps
---

# Stage 2: Merge, Deduplicate, and Impute

1. Read `bangladesh-pm25-ml/GEMINI.md` and follow all project rules (`.venv` execution and station deduplication rules).
2. Implement or verify `bangladesh-pm25-ml/src/03_merge_and_impute.py`:
   - Load extracted MODIS AOD, ERA5 meteorology, and ground station data from `data/raw/aqi/` (`AQI Bangladesh.csv` and `cities.csv`).
   - Apply station deduplication: map **Gazipur** -> **Tungi** (`ID 8`) and **Chattogram** -> **Chittagong** (`ID 78`).
   - Align features to the 1 km / daily grid, impute missing values, and write merged parquet files to `bangladesh-pm25-ml/data/processed/`.
3. Execute the script using `.venv`:
   - `bangladesh-pm25-ml/.venv/Scripts/python.exe bangladesh-pm25-ml/src/03_merge_and_impute.py`
4. Verify the output parquet file(s) in `bangladesh-pm25-ml/data/processed/` (schema, row count, null checks, and deduplicated station IDs).

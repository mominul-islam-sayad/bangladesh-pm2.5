---
description: Stage 1 — Extract MODIS MCD19A2 AOD and ERA5 meteorological features
---

# Stage 1: Data Extraction (MODIS + ERA5)

1. Read `bangladesh-pm25-ml/GEMINI.md` and follow all project rules (especially `.venv` execution, MODIS `0.001` scaling + `AOD_QA` filtering, and ERA5 Kelvin-to-Celsius conversion).
2. Verify that `bangladesh-pm25-ml/.venv` exists and has dependencies from `bangladesh-pm25-ml/requirements.txt` installed.
3. Implement or verify:
   - `bangladesh-pm25-ml/src/01_extract_modis.py` (processes `data/raw/modis/` `.hdf` files with `0.001` scaling and `AOD_QA` filtering).
   - `bangladesh-pm25-ml/src/02_extract_era5.py` (processes `data/raw/era5/era5_bangladesh_*.nc` files with Kelvin-to-Celsius `T_K - 273.15` conversion).
4. Execute both scripts using the `.venv` Python interpreter:
   - `bangladesh-pm25-ml/.venv/Scripts/python.exe bangladesh-pm25-ml/src/01_extract_modis.py`
   - `bangladesh-pm25-ml/.venv/Scripts/python.exe bangladesh-pm25-ml/src/02_extract_era5.py`
5. Verify intermediate outputs are written cleanly and summarize extracted row/grid counts and any warnings.

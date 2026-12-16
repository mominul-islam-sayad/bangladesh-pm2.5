# Bangladesh PM2.5 Estimation Pipeline (`bangladesh-pm25-ml`)

## 1. Project Architecture

```text
bangladesh-pm25-ml/
├── data/
│   ├── raw/
│   │   ├── modis/          # MCD19A2 .hdf files
│   │   ├── era5/           # era5_bangladesh_*.nc files
│   │   └── aqi/            # AQI Bangladesh.csv & cities.csv
│   └── processed/          # Aligned 1 km / daily merged parquet files
├── src/
│   ├── 01_extract_modis.py
│   ├── 02_extract_era5.py
│   ├── 03_merge_and_impute.py
│   ├── 04_train_models.py
│   └── 05_evaluate_spatial.py
├── models/                 # Saved Random Forest, XGBoost, SVR, LSTM weights
├── outputs/                # Metrics tables, SHAP/feature plots, PM2.5 maps
├── requirements.txt
└── .gitignore              # Ignores data/ and models/
```

### Pipeline Stages
1. **Stage 1 — Extraction (`01_extract_modis.py`, `02_extract_era5.py`)**: Extract daily 1 km MODIS AOD and ERA5 meteorological variables over Bangladesh.
2. **Stage 2 — Merge & Impute (`03_merge_and_impute.py`)**: Align MODIS AOD, ERA5 meteorology, and ground AQI/PM2.5 station data to a 1 km / daily grid, apply station deduplication, impute missing values, and export parquet files to `data/processed/`.
3. **Stage 3 — Model Training (`04_train_models.py`)**: Train Random Forest, XGBoost, SVR, and LSTM models on the processed dataset and save trained weights/artifacts to `models/`.
4. **Stage 4 — Spatial Evaluation (`05_evaluate_spatial.py`)**: Evaluate spatial generalization, generate metrics tables, SHAP/feature importance plots, and PM2.5 concentration maps in `outputs/`.

---

## 2. `.venv` Execution Rule

- **Always** execute Python scripts, tests, and package installations using the project's virtual environment (`.venv`).
- On Windows: `.\.venv\Scripts\python.exe <script.py>` (or `.\.venv\Scripts\pip.exe`).
- On Linux/macOS: `./.venv/bin/python <script.py>`.
- **Never** run scripts with global `python` or install packages with global `pip install`.

---

## 3. Data Processing & Domain Rules

### MODIS (`MCD19A2` `.hdf`)
- **Scaling**: Apply the `0.001` scale factor to raw AOD integer values (`Optical_Depth_047`, `Optical_Depth_055`) after masking fill values:
  `AOD = raw_AOD * 0.001`
- **Quality Filtering (`AOD_QA`)**: Decode the `AOD_QA` bitmask and filter out low-quality, cloudy, or invalid retrievals, retaining only valid high-quality/best-quality AOD pixels.

### ERA5 (`era5_bangladesh_*.nc`)
- **Temperature Conversion**: Convert all temperature variables (e.g., `t2m`, `d2m`, `skt`) from Kelvin to degrees Celsius:
  `T_C = T_K - 273.15`

### Ground Station Deduplication (`AQI Bangladesh.csv` & `cities.csv`)
- Standardize and deduplicate station names/IDs before merging with satellite and reanalysis grids:
  - Map **Gazipur** -> **Tungi** (`ID 8`)
  - Map **Chattogram** -> **Chittagong** (`ID 78`)

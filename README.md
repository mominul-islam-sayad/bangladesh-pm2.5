# Emulating CAMS PM2.5 over Bangladesh (1 km grid)

A pipeline that trains machine learning models to reproduce daily PM2.5 from the CAMS global atmospheric model, using satellite aerosol data (MODIS MCD19A2) and ERA5 weather, and maps the result on a 1 km grid across Bangladesh.

> **The PM2.5 values are CAMS model output, not ground measurements.** Every score below shows how closely a model reproduces CAMS, not how accurate it is for real air pollution. See [Data](#data) and [Limitations](#limitations).

![Winter mean PM2.5](bangladesh-pm25-ml/outputs/map_pm25_mean_winter.png)

## Pipeline

| Script | What it does |
|---|---|
| `00_download_era5.py` | Downloads monthly ERA5 files from the Copernicus Climate Data Store |
| `01_extract_modis.py` | Extracts quality-filtered 1 km AOD from MODIS HDF files |
| `02_extract_era5.py` | Builds daily weather variables from ERA5 |
| `03_merge_and_impute.py` | Joins PM2.5 locations, AOD and weather; fills AOD gaps |
| `04_train_models.py` | Trains and tests Random Forest, XGBoost, SVR and LSTM, with 90% prediction intervals |
| `05_evaluate_spatial.py` | Scores locations out of sample, maps PM2.5 on a 1 km grid, computes SHAP importance |

## Setup

Developed on Windows with Python 3.12. Run everything from the `bangladesh-pm25-ml` folder.

```powershell
cd bangladesh-pm25-ml
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Data

Data is not included in the repository. Place it as follows:

| Folder | Contents |
|---|---|
| `data/raw/modis/` | MCD19A2 v061 `.hdf` files (tiles h25v06 and h26v06), from NASA Earthdata |
| `data/raw/era5/` | `era5_bangladesh_YYYY_MM.nc` files |
| `data/raw/aqi/` | `AQI Bangladesh.csv` (hourly CAMS values at 103 towns) and `cities.csv` (town coordinates) |

### Source of the PM2.5 values

The values are from the [CAMS](https://atmosphere.copernicus.eu) global atmospheric composition forecasts, as served by the [Open-Meteo air quality API](https://open-meteo.com/en/docs/air-quality-api). This was checked by requesting the same hours from the API for five of the 103 towns (one week each in August 2022, January 2023 and March 2025): PM2.5, PM10, carbon monoxide and ozone matched in every hour.

- The "stations" in this project are town coordinates, not monitors.
- Timestamps are UTC.
- CAMS global has a resolution of roughly 45 km, so nearby towns often share identical values.
- Dhaka records before August 2022 are not from this source, look artificial, and are not used.

To download ERA5, create a [CDS account](https://cds.climate.copernicus.eu), accept the ERA5 licence, put your API key in `~/.cdsapirc`, then run:

```powershell
.\.venv\Scripts\python.exe src\00_download_era5.py --start 2022-08 --end 2023-04
```

The country boundary (Natural Earth) is downloaded automatically by Stage 5.

## Run

```powershell
.\.venv\Scripts\python.exe src\01_extract_modis.py
.\.venv\Scripts\python.exe src\02_extract_era5.py
.\.venv\Scripts\python.exe src\03_merge_and_impute.py
.\.venv\Scripts\python.exe src\04_train_models.py
.\.venv\Scripts\python.exe src\05_evaluate_spatial.py
```

## Results

Period: 4 August 2022 to 30 April 2023. RMSE and MAE are in µg/m³.

The target is CAMS PM2.5. Models are trained on 60 locations, one for each distinct PM2.5 series. Chittagong and the two locations with identical data are never used in training.

### New places: held-out locations

| Model | Random location groups: R² / RMSE | Whole regions: R² / RMSE |
|---|---|---|
| Random Forest | **0.90 / 9.6** | **0.85 / 11.9** |
| LSTM | 0.85 / 11.9 | 0.80 / 13.6 |
| SVR | 0.82 / 13.0 | 0.68 / 17.2 |
| XGBoost | 0.81 / 13.1 | 0.78 / 14.2 |
| Training mean (baseline) | 0.00 / 30.3 | -0.02 / 30.5 |

### Chittagong

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Random Forest | **0.78** | 9.6 | 6.5 |
| SVR | 0.70 | 11.4 | 7.3 |
| LSTM | 0.67 | 11.9 | 8.2 |
| XGBoost | 0.67 | 11.9 | 8.3 |
| Training mean (baseline) | -0.23 | 23.0 | 19.4 |

Both tests use dates that are also in the training data. They measure how well CAMS is reproduced at new places, not forecasting.

### Later time periods (weak)

5-fold forward-chaining CV on Dhaka, Tungi and Narayanganj:

| Model | Trained on 3 locations: R² | Trained on all training locations: R² |
|---|---|---|
| XGBoost | -0.27 | 0.11 |
| Random Forest | -0.22 | -0.06 |
| LSTM | -0.89 | -0.53 |
| SVR | -0.56 | -1.11 |
| Training mean (baseline) | -0.67 | -1.02 |

This test needs more than one year of ERA5 data. With nine months, every test period is a season the model has not seen.

![Monthly mean PM2.5](bangladesh-pm25-ml/outputs/map_pm25_monthly_all_dates.png)

All tables, maps and SHAP plots are in [`bangladesh-pm25-ml/outputs/`](bangladesh-pm25-ml/outputs/).

## Limitations

- **No ground truth.** Agreement with real PM2.5 has not been tested.
- **High scores are partly built in.** CAMS assimilates satellite aerosol observations, including MODIS, and runs on weather from ECMWF, which also produces ERA5.
- **No forecasting skill demonstrated.**
- **Optimistic near other locations.** Neighbouring locations have very similar values, so the regional hold-out is the safer guide.
- **Design chosen after earlier tests.** Nationwide training and the latitude/longitude inputs were added after seeing poor results, so the Chittagong score is not fully blind.
- **Coarse detail.** The target is about 45 km and the weather inputs about 25 km, so the 1 km maps do not carry true 1 km information.
- **Map artifacts.** Faint straight-edged bands come from splits on latitude and longitude.
- **Gap-filled satellite data.** AOD was observed on about half of land cell-days; the rest is filled.

## Acknowledgements

CAMS (Copernicus Atmosphere Monitoring Service) via Open-Meteo.com (CC BY 4.0), MODIS MCD19A2 (NASA LP DAAC), ERA5 (Copernicus Climate Change Service) and Natural Earth.

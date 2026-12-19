# Daily PM2.5 Estimation over Bangladesh (1 km grid)

A pipeline that combines satellite aerosol data (MODIS MCD19A2), ERA5 weather reanalysis and station PM2.5 records to train machine learning models and map daily PM2.5 across Bangladesh.

> **Status: research prototype.** The models estimate PM2.5 well at new places for dates represented in training. They do not yet forecast later periods. The source of the PM2.5 records has not been verified. See [Limitations](#limitations).

![Winter mean PM2.5](bangladesh-pm25-ml/outputs/map_pm25_mean_winter.png)

## Pipeline

| Script | What it does |
|---|---|
| `00_download_era5.py` | Downloads monthly ERA5 files from the Copernicus Climate Data Store |
| `01_extract_modis.py` | Extracts quality-filtered 1 km AOD from MODIS HDF files |
| `02_extract_era5.py` | Builds daily weather variables from ERA5 |
| `03_merge_and_impute.py` | Joins stations, AOD and weather; fills AOD gaps |
| `04_train_models.py` | Trains and tests Random Forest, XGBoost, SVR and LSTM, with 90% prediction intervals |
| `05_evaluate_spatial.py` | Scores stations out of sample, maps PM2.5 on a 1 km grid, computes SHAP importance |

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
| `data/raw/aqi/` | `AQI Bangladesh.csv` (hourly air quality) and `cities.csv` (station locations) |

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

Models are trained on 60 stations, one for each distinct PM2.5 series. Chittagong and the two stations with identical data are never used in training.

### New places: held-out stations

| Model | Random station groups: R² / RMSE | Whole regions: R² / RMSE |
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

Both tests use dates that are also in the training data. They measure estimation at new places, not forecasting.

### Later time periods (weak)

5-fold forward-chaining CV on Dhaka, Tungi and Narayanganj:

| Model | Trained on 3 stations: R² | Trained on all training stations: R² |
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

- **Source of PM2.5 not verified.** Only 61 of the 103 station series are distinct, which suggests modelled data rather than ground measurements.
- **No forecasting skill demonstrated.**
- **Optimistic near other stations.** Neighbouring stations have very similar values, so the regional hold-out is the safer guide.
- **Design chosen after earlier tests.** Nationwide training and the latitude/longitude inputs were added after seeing poor results, so the Chittagong score is not fully blind.
- **Coarse detail.** Weather inputs are about 25 km resolution, so the 1 km maps do not carry true 1 km information.
- **Map artifacts.** Faint straight-edged bands come from splits on latitude and longitude.
- **Gap-filled satellite data.** AOD was observed on about half of land cell-days; the rest is filled.

## Acknowledgements

MODIS MCD19A2 (NASA LP DAAC), ERA5 (Copernicus Climate Change Service) and Natural Earth.

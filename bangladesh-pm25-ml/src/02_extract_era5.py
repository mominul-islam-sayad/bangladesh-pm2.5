"""
Stage 1b: Extract daily ERA5 meteorological features over Bangladesh.

Rules enforced (from GEMINI.md):
- Convert all temperature variables (t2m, d2m, and skt if present) from
  Kelvin to Celsius: T_C = T_K - 273.15.
- Supports both CDS ZIP-packaged NetCDF4 archives and plain NetCDF4 files.
- Aggregates hourly fields to daily means (t2m_c, d2m_c, u10, v10, sp, blh)
  and daily sum (tp), plus derived wind_speed and relative humidity (rh).
- Saves to data/processed/era5_daily.parquet.
"""

from __future__ import annotations

import glob
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ERA5_DIR = PROJECT_ROOT / "data" / "raw" / "era5"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "era5_daily.parquet"


def open_era5_file(nc_path: str) -> xr.Dataset:
    if zipfile.is_zipfile(nc_path):
        datasets = []
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(nc_path, "r") as zf:
                zf.extractall(tmpdir)
                for member in sorted(zf.namelist()):
                    if member.endswith(".nc"):
                        with xr.open_dataset(os.path.join(tmpdir, member), engine="netcdf4") as ds_part:
                            datasets.append(ds_part.load())
        if not datasets:
            raise ValueError(f"No .nc members found inside zip archive: {nc_path}")
        return xr.merge(datasets, compat="override")
    return xr.open_dataset(nc_path, engine="netcdf4").load()


def process_era5_file(nc_path: str) -> pd.DataFrame:
    ds = open_era5_file(nc_path)
    try:
        time_dim = "valid_time" if "valid_time" in ds.dims else "time"

        # Convert Kelvin to Celsius
        if "t2m" in ds:
            ds["t2m_c"] = ds["t2m"] - 273.15
        if "d2m" in ds:
            ds["d2m_c"] = ds["d2m"] - 273.15
        if "skt" in ds:
            ds["skt_c"] = ds["skt"] - 273.15

        mean_vars = [v for v in ["t2m_c", "d2m_c", "skt_c", "u10", "v10", "sp", "blh"] if v in ds]
        daily_mean = ds[mean_vars].resample({time_dim: "1D"}).mean()

        if "tp" in ds:
            daily_tp = ds[["tp"]].resample({time_dim: "1D"}).sum()
            daily = xr.merge([daily_mean, daily_tp])
        else:
            daily = daily_mean

        df = daily.to_dataframe().reset_index()
    finally:
        ds.close()

    df = df.rename(columns={time_dim: "date", "latitude": "lat", "longitude": "lon"})
    df["date"] = pd.to_datetime(df["date"]).dt.date

    # Derived meteorological features
    if "u10" in df.columns and "v10" in df.columns:
        df["wind_speed"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2).astype(np.float32)

    if "t2m_c" in df.columns and "d2m_c" in df.columns:
        # Magnus-Tetens approximation for relative humidity (%)
        es = np.exp((17.625 * df["t2m_c"]) / (243.04 + df["t2m_c"]))
        e = np.exp((17.625 * df["d2m_c"]) / (243.04 + df["d2m_c"]))
        df["rh"] = np.clip(100.0 * (e / es), 0.0, 100.0).astype(np.float32)

    float_cols = [c for c in df.columns if c not in ("date",)]
    for col in float_cols:
        df[col] = df[col].astype(np.float32)

    return df


def main() -> None:
    nc_files = sorted(glob.glob(str(RAW_ERA5_DIR / "era5_bangladesh_*.nc")))
    if not nc_files:
        raise FileNotFoundError(f"No era5_bangladesh_*.nc files found in {RAW_ERA5_DIR}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dfs: list[pd.DataFrame] = []
    for idx, fpath in enumerate(nc_files, start=1):
        df = process_era5_file(fpath)
        dfs.append(df)
        if idx % 10 == 0 or idx == len(nc_files):
            print(f"Processed {idx}/{len(nc_files)} ERA5 files")

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df.sort_values(["date", "lat", "lon"]).reset_index(drop=True)
    full_df.to_parquet(OUT_PATH, index=False, compression="snappy")

    print(
        f"\nERA5 extraction complete -> {OUT_PATH}\n"
        f"  Files processed: {len(nc_files)}\n"
        f"  Date range: {full_df['date'].min()} to {full_df['date'].max()}\n"
        f"  Grid points per day: {full_df[['lat', 'lon']].drop_duplicates().shape[0]}\n"
        f"  Total daily grid rows: {len(full_df):,}\n"
        f"  t2m_c range: [{full_df['t2m_c'].min():.2f}, {full_df['t2m_c'].max():.2f}] °C"
    )


if __name__ == "__main__":
    main()

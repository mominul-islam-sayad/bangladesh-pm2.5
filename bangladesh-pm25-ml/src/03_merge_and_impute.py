"""
Stage 2: Merge station PM2.5, MODIS AOD and ERA5 meteorology into one station-day table.

One row per station per day, with features sampled from the 1 km MODIS grid and
bilinearly interpolated from the 0.25 deg ERA5 grid at the station location.

Rules enforced:
- Station deduplication: Gazipur -> Tungi (ID 8), Chattogram -> Chittagong (ID 78).
- The target (pm2_5) is never imputed.
- ERA5 is never imputed outside its date coverage: those rows keep NaN and has_era5 = False.
- AOD gaps are filled hierarchically without using PM2.5; aod_source records the tier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xarray as xr
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AQI_DIR = PROJECT_ROOT / "data" / "raw" / "aqi"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODIS_PATH = PROCESSED_DIR / "modis_daily_1km.parquet"
ERA5_PATH = PROCESSED_DIR / "era5_daily.parquet"
OUT_PATH = PROCESSED_DIR / "unified_dataset.parquet"

STATION_ALIASES = {"Gazipur": "Tungi", "Chattogram": "Chittagong"}
FIXED_IDS = {"Tungi": 8, "Chittagong": 78}

MIN_HOURS_PER_DAY = 18
PIXEL_RADIUS_KM = 0.75      # the station's own 1 km pixel
WINDOW_RADIUS_KM = 10.0     # same-day local window
REGION_RADIUS_KM = 50.0     # same-day regional window
TEMPORAL_LIMIT_DAYS = 3     # longest gap filled by interpolation
CELL_DEG = 0.1              # aggregation cell for the regional window
LAT0, LON0 = 20.0, 88.0
N_LAT, N_LON = 71, 51

AOD_COLS = ["aod_047", "aod_055"]
ERA5_COLS = ["t2m_c", "d2m_c", "u10", "v10", "sp", "blh", "tp", "wind_speed", "rh"]


def to_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Equirectangular projection, accurate enough over Bangladesh."""
    return np.column_stack(
        [np.asarray(lon) * 111.32 * np.cos(np.radians(23.7)), np.asarray(lat) * 110.57]
    )


def load_stations_daily() -> tuple[pd.DataFrame, pd.DataFrame]:
    cities = pd.read_csv(AQI_DIR / "cities.csv")
    cities["station_name"] = cities["Name"].str.strip().replace(STATION_ALIASES)
    stations = (
        cities.sort_values("ID")
        .drop_duplicates("station_name")
        .rename(columns={"ID": "station_id", "Latitude": "lat", "Longitude": "lon"})
        [["station_id", "station_name", "lat", "lon"]]
        .reset_index(drop=True)
    )
    for name, station_id in FIXED_IDS.items():
        found = stations.loc[stations["station_name"] == name, "station_id"].tolist()
        if found != [station_id]:
            raise ValueError(f"{name} should have ID {station_id}, found {found}")

    aqi = pd.read_csv(AQI_DIR / "AQI Bangladesh.csv", usecols=["city_name", "datetime", "pm2_5"])
    aqi["station_name"] = aqi["city_name"].str.strip().replace(STATION_ALIASES)
    unknown = sorted(set(aqi["station_name"]) - set(stations["station_name"]))
    if unknown:
        raise ValueError(f"AQI stations missing from cities.csv: {unknown}")

    # Collapse aliased duplicates to one value per station-hour before the daily mean
    hourly = aqi.groupby(["station_name", "datetime"], as_index=False)["pm2_5"].mean()
    hourly["date"] = pd.to_datetime(hourly["datetime"].str[:10])
    daily = hourly.groupby(["station_name", "date"], as_index=False).agg(
        pm2_5=("pm2_5", "mean"), n_hours=("pm2_5", "count")
    )
    daily = daily[daily["n_hours"] >= MIN_HOURS_PER_DAY]
    return stations, daily


def sample_modis(stations: pd.DataFrame, first_day: pd.Timestamp, n_days: int) -> dict[str, np.ndarray]:
    """
    Stream the MODIS parquet and accumulate per-day sums and counts for
    (a) each station's own pixel and 10 km window, and (b) a 0.1 deg cell grid.
    """
    n_st, n_cells = len(stations), N_LAT * N_LON
    sizes = {"pixel": n_days * n_st, "window": n_days * n_st, "cell": n_days * n_cells}
    acc = {f"{k}_{what}_{c}": np.zeros(n) for k, n in sizes.items() for c in AOD_COLS for what in ("sum", "cnt")}

    tree = cKDTree(to_km(stations["lat"], stations["lon"]))
    origin = pa.scalar(first_day.date(), type=pa.date32()).cast(pa.int32()).as_py()

    def add(prefix: str, index: np.ndarray, values: dict[str, np.ndarray]) -> None:
        for col, v in values.items():
            ok = np.isfinite(v)
            n = sizes[prefix]
            acc[f"{prefix}_sum_{col}"] += np.bincount(index[ok], weights=v[ok], minlength=n)
            acc[f"{prefix}_cnt_{col}"] += np.bincount(index[ok], minlength=n)

    parquet = pq.ParquetFile(MODIS_PATH)
    seen = 0
    for i, batch in enumerate(parquet.iter_batches(batch_size=2_000_000, columns=["date", "lat", "lon", *AOD_COLS]), 1):
        seen += batch.num_rows
        day = pc.cast(batch.column("date"), pa.int32()).to_numpy() - origin
        in_range = (day >= 0) & (day < n_days)
        if not in_range.any():
            continue
        day = day[in_range].astype(np.int64)
        lat = batch.column("lat").to_numpy(zero_copy_only=False)[in_range]
        lon = batch.column("lon").to_numpy(zero_copy_only=False)[in_range]
        values = {c: batch.column(c).to_numpy(zero_copy_only=False)[in_range].astype(np.float64) for c in AOD_COLS}

        ci = np.clip(((lat - LAT0) / CELL_DEG).astype(np.int64), 0, N_LAT - 1)
        cj = np.clip(((lon - LON0) / CELL_DEG).astype(np.int64), 0, N_LON - 1)
        add("cell", day * n_cells + ci * N_LON + cj, values)

        # Pixel coordinates repeat across days, so query the tree once per unique pixel
        key = (lat.view(np.uint32).astype(np.uint64) << np.uint64(32)) | lon.view(np.uint32).astype(np.uint64)
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        pixels = to_km(lat[first], lon[first])
        pairs = cKDTree(pixels).sparse_distance_matrix(tree, WINDOW_RADIUS_KM, output_type="ndarray")

        # Expand (pixel, station) pairs to (row, station)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=len(first))
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        rep = counts[pairs["i"]]
        offsets = np.arange(rep.sum()) - np.repeat(np.cumsum(rep) - rep, rep)
        rows = order[np.repeat(starts[pairs["i"]], rep) + offsets]
        index = day[rows] * n_st + np.repeat(pairs["j"], rep)
        near = np.repeat(pairs["v"] <= PIXEL_RADIUS_KM, rep)

        add("window", index, {c: v[rows] for c, v in values.items()})
        add("pixel", index[near], {c: v[rows][near] for c, v in values.items()})

        if i % 10 == 0:
            print(f"  MODIS rows scanned: {seen:,} / {parquet.metadata.num_rows:,}", flush=True)
    return acc


def build_aod(stations: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    n_days, n_st = len(days), len(stations)
    acc = sample_modis(stations, days[0], n_days)

    cell_lat = LAT0 + (np.arange(N_LAT) + 0.5) * CELL_DEG
    cell_lon = LON0 + (np.arange(N_LON) + 0.5) * CELL_DEG
    glon, glat = np.meshgrid(cell_lon, cell_lat)
    neighbours = cKDTree(to_km(glat.ravel(), glon.ravel())).query_ball_point(
        to_km(stations["lat"], stations["lon"]), REGION_RADIUS_KM
    )
    membership = np.zeros((N_LAT * N_LON, n_st))
    for j, cells in enumerate(neighbours):
        membership[cells, j] = 1.0

    def mean(prefix: str, col: str) -> np.ndarray:
        total = acc[f"{prefix}_sum_{col}"].reshape(n_days, -1)
        count = acc[f"{prefix}_cnt_{col}"].reshape(n_days, -1)
        if prefix == "cell":
            total, count = total @ membership, count @ membership
        return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)

    out = pd.DataFrame(
        {
            "date": np.repeat(days.values, n_st),
            "station_id": np.tile(stations["station_id"].values, n_days),
        }
    )
    month = pd.Series(np.repeat(days.month.values, n_st))

    for col in AOD_COLS:
        pixel = mean("pixel", col)
        filled = pixel.copy()
        source = np.where(np.isfinite(pixel), "pixel_1km", "").astype(object)

        def fill(candidate: np.ndarray, label: str) -> None:
            use = np.isnan(filled) & np.isfinite(candidate)
            filled[use] = candidate[use]
            source[use] = label

        fill(mean("window", col), "window_10km")
        fill(mean("cell", col), "region_50km")

        # Interpolate only gaps that are fully bounded and at most TEMPORAL_LIMIT_DAYS long
        frame = pd.DataFrame(filled)
        missing = frame.isna()
        gap_size = missing.apply(lambda s: s.groupby((~s).cumsum()).transform("sum"))
        interp = frame.interpolate(limit_area="inside").where(missing & (gap_size <= TEMPORAL_LIMIT_DAYS))
        fill(interp.to_numpy(), "temporal")

        # Climatology from observed pixel/window values, never from other filled values
        observed = pd.Series(np.where(np.isin(source, ["pixel_1km", "window_10km"]), filled, np.nan).ravel())
        station = out["station_id"]
        for keys, label in (([station, month], "station_month"), ([month], "month")):
            clim = observed.groupby(keys).transform("median").to_numpy().reshape(n_days, n_st)
            fill(clim, label)

        out[f"{col}_observed"] = pixel.ravel().astype(np.float32)
        out[col] = filled.ravel().astype(np.float32)
        out[f"{col}_source"] = source.ravel()

    out["aod_window_pixels"] = acc["window_cnt_aod_055"].astype(np.int32)
    return out


def sample_era5(stations: pd.DataFrame) -> pd.DataFrame:
    era5 = pd.read_parquet(ERA5_PATH, columns=["date", "lat", "lon", *ERA5_COLS])
    era5["date"] = pd.to_datetime(era5["date"])
    grid = xr.Dataset.from_dataframe(era5.set_index(["date", "lat", "lon"]))
    ids = stations["station_id"].values
    points = grid.interp(
        lat=xr.DataArray(stations["lat"].values, dims="station_id", coords={"station_id": ids}),
        lon=xr.DataArray(stations["lon"].values, dims="station_id", coords={"station_id": ids}),
        method="linear",
    )
    df = points[ERA5_COLS].to_dataframe().reset_index()[["date", "station_id", *ERA5_COLS]]
    df[ERA5_COLS] = df[ERA5_COLS].astype(np.float32)
    return df


def main() -> None:
    stations, daily = load_stations_daily()

    modis_dates = pq.read_table(MODIS_PATH, columns=["date"]).column("date")
    bounds = pc.min_max(modis_dates).as_py()
    del modis_dates
    start = max(pd.Timestamp(bounds["min"]), daily["date"].min())
    end = min(pd.Timestamp(bounds["max"]), daily["date"].max())
    days = pd.date_range(start, end, freq="D")
    print(f"Stations: {len(stations)} | PM2.5 + MODIS period: {start.date()} to {end.date()} ({len(days)} days)")

    merged = daily[daily["date"].between(start, end)].merge(stations, on="station_name", validate="many_to_one")
    merged = merged.merge(build_aod(stations, days), on=["date", "station_id"], how="left", validate="one_to_one")

    era5 = sample_era5(stations)
    merged = merged.merge(era5, on=["date", "station_id"], how="left", validate="one_to_one")
    merged["has_era5"] = merged[ERA5_COLS].notna().all(axis=1)

    merged["month"] = merged["date"].dt.month.astype(np.int8)
    angle = 2 * np.pi * merged["date"].dt.day_of_year / 365.25
    merged["doy_sin"] = np.sin(angle).astype(np.float32)
    merged["doy_cos"] = np.cos(angle).astype(np.float32)
    merged["pm2_5"] = merged["pm2_5"].astype(np.float32)

    first_cols = ["station_id", "station_name", "date", "lat", "lon", "pm2_5", "n_hours"]
    merged = merged[first_cols + [c for c in merged.columns if c not in first_cols]]
    merged = merged.sort_values(["date", "station_id"]).reset_index(drop=True)
    merged.to_parquet(OUT_PATH, index=False, compression="snappy")

    print(f"\nWrote {OUT_PATH}\n  Rows: {len(merged):,} | Stations: {merged['station_id'].nunique()}")
    print(f"  Rows with ERA5: {merged['has_era5'].sum():,} ({merged['has_era5'].mean():.1%})")
    print("  aod_055 fill tiers (share of rows):")
    print(merged["aod_055_source"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()

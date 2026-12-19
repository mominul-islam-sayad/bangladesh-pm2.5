"""
Stage 4: Spatial evaluation and 1 km daily PM2.5 maps for every date with ERA5.

- Scores each station out of sample: training stations from the Stage 3 grouped
  CV predictions, Chittagong and its identical stations from the saved model.
- Predicts a ~1 km grid over Bangladesh with the model Stage 3 selected and
  writes maps to outputs/ and the daily grid to data/processed/.
- Explains that model with SHAP and impurity importance.

Grid AOD is gap-filled with the same tiers as Stage 2. One difference: the
climatology tiers here use only the mapped window, not all years.
"""

from __future__ import annotations

import importlib.util
import json
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs"
GRID_PATH = PROJECT_ROOT / "data" / "processed" / "pm25_grid_daily.nc"
BOUNDARY_PATH = PROJECT_ROOT / "data" / "raw" / "boundary" / "ne_10m_admin_0_countries.geojson"
BOUNDARY_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                "ne_10m_admin_0_countries.geojson")

# Reuse Stage 2 paths, column names and gap-filling limits
_spec = importlib.util.spec_from_file_location("stage2", Path(__file__).parent / "03_merge_and_impute.py")
stage2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage2)

LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 20.6, 26.7, 88.0, 92.7
PAD_LAT, PAD_LON = (20.1, 27.0), (88.0, 93.0)  # room for the 50 km AOD window
D_LAT = 1.0 / 110.57
D_LON = 1.0 / (111.32 * np.cos(np.radians(23.7)))

SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fff4ec", "#fdd5bd", "#f9ad82", "#eb6834", "#b8461c", "#6b2409"])
DIV = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
BLUE = "#2a78d6"
MAP_MODEL = ""  # set from models/metadata.json
SCHEME = "random station groups"
SHAP_ROWS = 1000
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": "#c9c8c3", "font.size": 10,
})


# ---------------------------------------------------------------- grid inputs
def axis(lo: float, hi: float, step: float) -> np.ndarray:
    return lo + step * (np.arange(int(np.ceil((hi - lo) / step))) + 0.5)


def boundary_geometry() -> dict:
    if not BOUNDARY_PATH.exists():
        BOUNDARY_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BOUNDARY_URL, BOUNDARY_PATH)
    features = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))["features"]
    return next(f["geometry"] for f in features if f["properties"].get("ADM0_A3") == "BGD")


def grid_pixel_aod(days: pd.DatetimeIndex, lat: np.ndarray, lon: np.ndarray) -> dict[str, np.ndarray]:
    """AOD of the nearest valid MODIS pixel within 0.75 km of each cell, per day."""
    table = pq.read_table(
        stage2.MODIS_PATH, columns=["date", "lat", "lon", *stage2.AOD_COLS],
        filters=[("date", ">=", days[0].date()), ("date", "<=", days[-1].date())],
    )
    dates = table.column("date").to_numpy().astype("datetime64[D]")
    cols = {c: table.column(c).to_numpy(zero_copy_only=False) for c in ["lat", "lon", *stage2.AOD_COLS]}
    glon, glat = np.meshgrid(lon, lat)
    cells = stage2.to_km(glat.ravel(), glon.ravel())

    out = {c: np.full((len(days), cells.shape[0]), np.nan, np.float32) for c in stage2.AOD_COLS}
    for i, day in enumerate(days):
        rows = np.flatnonzero(dates == np.datetime64(day.date()))
        if rows.size == 0:
            continue
        tree = cKDTree(stage2.to_km(cols["lat"][rows], cols["lon"][rows]))
        dist, near = tree.query(cells, distance_upper_bound=stage2.PIXEL_RADIUS_KM, workers=-1)
        hit = np.isfinite(dist)
        for c in stage2.AOD_COLS:
            out[c][i, hit] = cols[c][rows][near[hit]]
    return out


def disk_mean(field: np.ndarray, radius_km: float) -> np.ndarray:
    """Mean of the valid cells inside a circle (cells are about 1 km)."""
    r = int(radius_km)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = (xx**2 + yy**2 <= radius_km**2).astype(np.float64)
    valid = np.isfinite(field)
    total = fftconvolve(np.where(valid, field, 0.0), kernel, mode="same")
    count = np.rint(fftconvolve(valid.astype(np.float64), kernel, mode="same"))
    return np.divide(total, count, out=np.full(field.shape, np.nan), where=count > 0).astype(np.float32)


def fill_aod(pixel: np.ndarray, shape: tuple[int, int], months: np.ndarray) -> np.ndarray:
    n_days = pixel.shape[0]
    filled = pixel.copy()

    def fill(day: int, candidate: np.ndarray) -> None:
        use = np.isnan(filled[day]) & np.isfinite(candidate)
        filled[day, use] = candidate[use]

    for d in range(n_days):
        field = pixel[d].reshape(shape)
        if np.isfinite(field).any():
            fill(d, disk_mean(field, stage2.WINDOW_RADIUS_KM).ravel())
    local = filled.copy()  # pixel + window values only, the basis for climatology
    for d in range(n_days):
        field = pixel[d].reshape(shape)
        if np.isfinite(field).any():
            fill(d, disk_mean(field, stage2.REGION_RADIUS_KM).ravel())

    # Linear interpolation across bounded gaps of at most TEMPORAL_LIMIT_DAYS
    valid = np.isfinite(filled)
    index = np.arange(n_days, dtype=np.int16)[:, None]
    prev = np.maximum.accumulate(np.where(valid, index, -1), axis=0)
    nxt = np.minimum.accumulate(np.where(valid, index, n_days)[::-1], axis=0)[::-1]
    gap = ~valid & (prev >= 0) & (nxt < n_days) & (nxt - prev - 1 <= stage2.TEMPORAL_LIMIT_DAYS)
    d, c = np.nonzero(gap)
    a, b = prev[d, c], nxt[d, c]
    filled[d, c] = filled[a, c] + (filled[b, c] - filled[a, c]) * (d - a) / (b - a)

    for month in np.unique(months):
        sel = np.flatnonzero(months == month)
        block = local[sel]
        has = np.isfinite(block).any(axis=0)
        cell_median = np.full(block.shape[1], np.nan, np.float32)
        cell_median[has] = np.nanmedian(block[:, has], axis=0)
        overall = np.nanmedian(block)
        for day in sel:
            fill(day, cell_median)
            fill(day, np.full(block.shape[1], overall, np.float32))
    return filled


# ---------------------------------------------------------------- evaluation
def scores(y, p, half: float) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": len(y),
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "bias": float(np.mean(p - y)),
        "PI90_coverage": float(np.mean((y >= p - half) & (y <= p + half))),
    }


def evaluate_stations(meta: dict, model) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Out-of-sample prediction per station-day, then per-station and per-month scores."""
    name = meta["map_model"]
    data = pd.read_parquet(stage2.OUT_PATH)
    data = data[data["has_era5"]].copy()
    data["aod_on_pixel"] = (data["aod_055_source"] == "pixel_1km").astype(np.float32)

    cv = pd.read_csv(OUT_DIR / "predictions_spatial_cv.csv", encoding="utf-8-sig", parse_dates=["date"])
    oof = cv[(cv["model"] == name) & (cv["scheme"] == SCHEME)][["station_id", "date", "predicted"]]
    never = data.loc[data["station_id"].isin(meta["excluded_station_ids"]), ["station_id", "date"]].copy()
    never["predicted"] = model.predict(data.loc[never.index, meta["features"]].to_numpy(np.float64))
    scored = data.merge(pd.concat([oof, never]), on=["station_id", "date"], validate="one_to_one")

    half = meta["pi90_halfwidth"][name]
    per_station = []
    for sid, g in scored.groupby("station_id"):
        per_station.append({
            "station_id": sid, "station_name": g["station_name"].iloc[0], "lat": g["lat"].iloc[0],
            "lon": g["lon"].iloc[0],
            "role": "never trained" if sid in meta["excluded_station_ids"] else "training",
            "observed_mean": g["pm2_5"].mean(), "predicted_mean": g["predicted"].mean(),
            **scores(g["pm2_5"], g["predicted"], half),
        })

    by_month = []
    for scheme, block in cv.groupby("scheme"):
        base = block[block["model"] == "TrainMean"]
        base_month = base.groupby(base["date"].dt.to_period("M"))
        chosen = block[block["model"] == name]
        for month, g in chosen.groupby(chosen["date"].dt.to_period("M")):
            b = base_month.get_group(month)
            row = scores(g["observed"], g["predicted"], 0.0)
            row["PI90_coverage"] = float(((g["observed"] >= g["lower_90"]) & (g["observed"] <= g["upper_90"])).mean())
            by_month.append({"scheme": scheme, "month": str(month), "observed_mean": g["observed"].mean(), **row,
                             "baseline_RMSE": scores(b["observed"], b["predicted"], 0.0)["RMSE"]})
    return pd.DataFrame(per_station), pd.DataFrame(by_month), data


# ---------------------------------------------------------------- plotting
def draw_map(ax, field, extent, geometry, **kwargs):
    image = ax.imshow(field, origin="lower", extent=extent, interpolation="nearest", **kwargs)
    for polygon in geometry["coordinates"]:
        ring = np.asarray(polygon[0])
        ax.plot(ring[:, 0], ring[:, 1], color=INK_2, lw=0.5)
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_aspect(1 / np.cos(np.radians(23.7)))
    return image


def save(fig, name: str, dpi: int = 300) -> None:
    fig.savefig(OUT_DIR / name, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def map_axes_labels(ax):
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")


def mean_map(pm, days, extent, geometry, stations, station_data, title: str, name: str) -> None:
    """Mean predicted surface over `days`, with observed station means over the same days."""
    field = pm.mean(axis=0)
    observed = station_data[station_data["date"].isin(days)].groupby("station_id")["pm2_5"].mean()
    values = stations["station_id"].map(observed)
    lo = min(np.floor(np.nanpercentile(field, 1)), np.floor(values.min()))
    hi = max(np.ceil(np.nanpercentile(field, 99)), np.ceil(values.max()))

    fig, ax = plt.subplots(figsize=(7.5, 9))
    img = draw_map(ax, field, extent, geometry, cmap=SEQ, vmin=lo, vmax=hi)
    for role, marker, text in (("training", "o", "training location (CAMS mean)"),
                               ("never trained", "D", "never trained on (CAMS mean)")):
        sel = stations["role"] == role
        ax.scatter(stations.loc[sel, "lon"], stations.loc[sel, "lat"], c=values[sel], cmap=SEQ, vmin=lo,
                   vmax=hi, marker=marker, s=28, edgecolors=INK,
                   linewidths=0.6, label=text, zorder=3)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.colorbar(img, ax=ax, shrink=0.7, label="CAMS PM2.5 (µg/m³)")
    ax.set_title(f"{title}\n{MAP_MODEL}, 1 km grid; points show CAMS values at locations", loc="left")
    map_axes_labels(ax)
    save(fig, name)


def span(days: pd.DatetimeIndex) -> str:
    return f"{days[0]:%d %b %Y} to {days[-1]:%d %b %Y}"


def make_plots(pm, obs_frac, days, extent, geometry, stations, station_data):
    label = "CAMS PM2.5 (µg/m³)"
    mean_map(pm, days, extent, geometry, stations, station_data,
             f"Predicted mean CAMS PM2.5, {span(days)}", "map_pm25_mean_all_dates.png")
    winter = days.month.isin([12, 1, 2])
    if winter.any():
        mean_map(pm[winter], days[winter], extent, geometry, stations, station_data,
                 f"Predicted winter (Dec-Feb) mean CAMS PM2.5, {span(days[winter])}", "map_pm25_mean_winter.png")

    periods = days.to_period("M")
    months = periods.unique()
    # One colour scale for every monthly and daily panel, so seasons compare directly
    top = np.ceil(np.nanpercentile(pm[:, np.isfinite(pm[0])], 99))

    ncols = 3
    nrows = int(np.ceil(len(months) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.8 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, month in zip(axes.ravel(), months):
        sel = periods == month
        img = draw_map(ax, pm[sel].mean(axis=0), extent, geometry, cmap=SEQ, vmin=0, vmax=top)
        ax.set_title(f"{month.strftime('%B %Y')} ({sel.sum()} days)", loc="left")
    fig.suptitle(f"Monthly mean predicted CAMS PM2.5 ({MAP_MODEL}, 1 km grid)", y=0.91)
    fig.colorbar(img, ax=axes, shrink=0.5, label=label, extend="max")
    save(fig, "map_pm25_monthly_all_dates.png", dpi=250)

    for month in months:
        index = np.flatnonzero(periods == month)
        fig, axes = plt.subplots(5, 7, figsize=(14, 13), squeeze=False)
        for i, ax in enumerate(axes.ravel()):
            ax.axis("off")
            if i < len(index):
                img = draw_map(ax, pm[index[i]], extent, geometry, cmap=SEQ, vmin=0, vmax=top)
                ax.set_title(days[index[i]].strftime("%d %b"), fontsize=9)
        fig.suptitle(f"Daily predicted CAMS PM2.5, {month.strftime('%B %Y')} ({MAP_MODEL}, 1 km grid)", y=0.91)
        fig.colorbar(img, ax=axes, shrink=0.5, label=label, extend="max")
        save(fig, f"map_pm25_daily_{month.year}_{month.month:02d}.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7.5, 9))
    coverage = LinearSegmentedColormap.from_list("cov", ["#f0efec", "#86b6ef", "#2a78d6", "#0d366b"])
    img = draw_map(ax, 100 * obs_frac, extent, geometry, cmap=coverage, vmin=0,
                   vmax=np.ceil(100 * np.nanpercentile(obs_frac, 99)))
    fig.colorbar(img, ax=ax, shrink=0.7, label="Days with a satellite AOD retrieval (%)")
    ax.set_title(f"How often AOD was actually observed, {span(days)}\nAll other cell-days are gap-filled",
                 loc="left")
    map_axes_labels(ax)
    save(fig, "map_aod_observed_fraction.png")

    fig, ax = plt.subplots(figsize=(7.5, 9))
    draw_map(ax, np.full(pm.shape[1:], np.nan), extent, geometry)
    limit = np.ceil(stations["bias"].abs().max())
    img = ax.scatter(stations["lon"], stations["lat"], c=stations["bias"], cmap=DIV,
                     norm=TwoSlopeNorm(0, -limit, limit), s=55, edgecolors=INK_2, linewidths=0.5)
    unseen = stations[stations["role"] == "never trained"]
    ax.scatter(unseen["lon"], unseen["lat"], marker="s", s=130, facecolors="none", edgecolors=INK,
               label="never trained on")
    ax.legend(loc="lower left", frameon=False)
    fig.colorbar(img, ax=ax, shrink=0.7, label="Mean predicted minus CAMS (µg/m³)")
    ax.set_title(f"Out-of-sample bias against CAMS by location, {span(days)}\nRed: predicts too high. Blue: too low.", loc="left")
    map_axes_labels(ax)
    save(fig, "map_station_bias.png")


def monthly_scores(data: pd.DataFrame, meta: dict, per_station: pd.DataFrame) -> pd.DataFrame:
    """Held-out station skill for each month, against the training-mean baseline."""
    ids = per_station.loc[per_station["role"] == "held-out", "station_id"]
    held = data[data["station_id"].isin(ids)]
    half = meta["pi90_halfwidth"]["RandomForest"]
    rows = []
    for month, g in held.groupby(held["date"].dt.to_period("M")):
        base = scores(g["pm2_5"], g["pred_TrainMean"], 0.0)
        rows.append({"month": str(month), "observed_mean": g["pm2_5"].mean(),
                     **scores(g["pm2_5"], g["pred_RandomForest"], half),
                     "baseline_RMSE": base["RMSE"]})
    return pd.DataFrame(rows)


def explain(model, x: np.ndarray, features: list[str]) -> None:
    if len(x) > SHAP_ROWS:
        x = x[np.random.default_rng(42).choice(len(x), SHAP_ROWS, replace=False)]
    values = shap.TreeExplainer(model).shap_values(x)
    table = pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(values).mean(axis=0),
                          "impurity_importance": model.feature_importances_})
    table = table.sort_values("mean_abs_shap", ascending=False)
    table.to_csv(OUT_DIR / "feature_importance.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(7, 5))
    ordered = table.iloc[::-1]
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color=BLUE, height=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Mean |SHAP value| (µg/m³)")
    ax.set_title(f"{MAP_MODEL} feature importance for CAMS PM2.5 ({len(x):,} sampled rows)", loc="left")
    save(fig, "feature_importance.png")

    shap.summary_plot(values, x, feature_names=features, show=False, rng=np.random.default_rng(42))
    plt.gca().set_title(f"SHAP values, {MAP_MODEL} predicting CAMS PM2.5", loc="left")
    save(plt.gcf(), "shap_summary.png")


# ---------------------------------------------------------------- main
def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    features = meta["features"]
    global MAP_MODEL
    MAP_MODEL = meta["map_model"]
    model = joblib.load(MODEL_DIR / f"{MAP_MODEL.lower()}.joblib")

    print("Scoring stations...", flush=True)
    per_station, by_month, station_data = evaluate_stations(meta, model)
    per_station.to_csv(OUT_DIR / "metrics_spatial_by_station.csv", index=False, float_format="%.4f",
                       encoding="utf-8-sig")
    by_month.to_csv(OUT_DIR / "metrics_spatial_by_month.csv", index=False, float_format="%.4f")

    print("Gridding MODIS AOD...", flush=True)
    days = pd.DatetimeIndex(np.sort(station_data["date"].unique()))  # rows with has_era5
    start, end = days[0], days[-1]
    if len(days) != (end - start).days + 1:
        raise ValueError("ERA5 dates are not consecutive; a month may be missing")
    aod_days = pd.date_range(start, end + pd.Timedelta(days=stage2.TEMPORAL_LIMIT_DAYS), freq="D")
    pad_lat, pad_lon = axis(*PAD_LAT, D_LAT), axis(*PAD_LON, D_LON)
    i0, j0 = np.searchsorted(pad_lat, LAT_MIN), np.searchsorted(pad_lon, LON_MIN)
    i1, j1 = np.searchsorted(pad_lat, LAT_MAX, "right"), np.searchsorted(pad_lon, LON_MAX, "right")
    lat, lon = pad_lat[i0:i1], pad_lon[j0:j1]

    pixel = grid_pixel_aod(aod_days, pad_lat, pad_lon)
    shape = (len(pad_lat), len(pad_lon))

    def crop(a: np.ndarray) -> np.ndarray:
        return a.reshape(-1, *shape)[: len(days), i0:i1, j0:j1]

    aod = {}
    for col in stage2.AOD_COLS:
        aod[col] = crop(fill_aod(pixel[col], shape, aod_days.month.values)).copy()
    observed = np.isfinite(crop(pixel["aod_055"]))
    del pixel

    geometry = boundary_geometry()
    west, north = lon[0] - D_LON / 2, lat[-1] + D_LAT / 2
    inside = geometry_mask([geometry], (len(lat), len(lon)), from_origin(west, north, D_LON, D_LAT),
                           invert=True)[::-1]
    extent = [west, lon[-1] + D_LON / 2, lat[0] - D_LAT / 2, north]
    glon, glat = np.meshgrid(lon, lat)
    ys, xs = np.nonzero(inside)
    print(f"Grid {len(lat)} x {len(lon)} | cells inside Bangladesh: {len(ys):,} | days: {len(days)}")

    era5 = pd.read_parquet(stage2.ERA5_PATH, columns=["date", "lat", "lon", *stage2.ERA5_COLS])
    era5["date"] = pd.to_datetime(era5["date"])
    era5 = xr.Dataset.from_dataframe(era5[era5["date"].between(start, end)].set_index(["date", "lat", "lon"]))
    points = {"lat": xr.DataArray(glat[inside], dims="cell"), "lon": xr.DataArray(glon[inside], dims="cell")}

    train = station_data[station_data["station_id"].isin(meta["train_station_ids"])]
    low, high = train[features].min(), train[features].max()
    outside = pd.Series(0.0, index=features)

    pm = np.full((len(days), len(lat), len(lon)), np.nan, np.float32)
    for d, day in enumerate(days):
        met = era5.sel(date=day).interp(method="linear", **points)
        angle = 2 * np.pi * day.day_of_year / 365.25
        columns = {c: met[c].values for c in stage2.ERA5_COLS}
        columns.update({c: aod[c][d][inside] for c in stage2.AOD_COLS})
        columns["aod_on_pixel"] = observed[d][inside].astype(np.float32)
        columns["doy_sin"] = np.full(len(ys), np.sin(angle), np.float32)
        columns["doy_cos"] = np.full(len(ys), np.cos(angle), np.float32)
        columns["lat"], columns["lon"] = glat[inside], glon[inside]
        x = np.column_stack([columns[f] for f in features]).astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Missing grid features on {day.date()}")
        pred = model.predict(x)
        pm[d][inside] = pred
        outside += ((x < low.values - 1e-4) | (x > high.values + 1e-4)).mean(axis=0) / len(days)

        if (d + 1) % 10 == 0:
            print(f"  predicted {d + 1}/{len(days)} days", flush=True)

    obs_frac = np.where(inside, observed.mean(axis=0), np.nan)
    xr.Dataset(
        {"pm25": (("date", "lat", "lon"), pm, {"units": "ug m-3"}),
         "aod_observed": (("date", "lat", "lon"), observed.astype(np.int8))},
        coords={"date": days, "lat": lat, "lon": lon},
        attrs={"model": MAP_MODEL, "pi90_halfwidth_ug_m3": meta["pi90_halfwidth"][MAP_MODEL]},
    ).to_netcdf(GRID_PATH, encoding={v: {"zlib": True, "complevel": 4} for v in ("pm25", "aod_observed")})

    print("Plotting...", flush=True)
    make_plots(pm, obs_frac, days, extent, geometry, per_station, station_data)
    explain(model, train[features].to_numpy(np.float64), features)
    outside.rename("share_of_cell_days_outside_training_range").sort_values(ascending=False).to_csv(
        OUT_DIR / "grid_extrapolation.csv", index_label="feature", float_format="%.4f")

    print(f"\nMap model: {MAP_MODEL}")
    print(per_station[["observed_mean", "predicted_mean", "bias", "RMSE"]].describe().round(2).to_string())
    print(f"\nGrid PM2.5: min {np.nanmin(pm):.1f}, mean {np.nanmean(pm):.1f}, max {np.nanmax(pm):.1f}")
    print(f"AOD observed share of land cell-days: {np.nanmean(obs_frac):.1%}")
    print("\nUnseen stations by month\n" + by_month.round(2).to_string(index=False))
    print("\nOutside training range\n" + outside.sort_values(ascending=False).round(2).head(6).to_string())


if __name__ == "__main__":
    main()

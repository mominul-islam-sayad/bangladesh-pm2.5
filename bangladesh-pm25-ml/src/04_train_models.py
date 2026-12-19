"""
Stage 3: Benchmark Random Forest, XGBoost, SVR and LSTM for daily PM2.5.

Uses only rows with has_era5 == True.

Training stations are one per distinct PM2.5 series, nationwide. Chittagong and
every station with a series identical to Chittagong's are never trained on.

(1) Grouped spatial CV: hold out groups of stations, both random groups and whole
    geographic regions. Training and test share the same dates.
(2) Out-of-domain test: final models predict Chittagong (78).
(3) Forward-time 5-fold CV on Dhaka (49), Tungi (8) and Narayanganj (26), with
    training on either those three or all training stations. This test NEEDS MORE
    THAN ONE YEAR OF ERA5 to be meaningful: with less, every test fold is a season
    the model has never seen.

90% prediction intervals are split-conformal. For spatial tests the half-width
comes from grouped-CV residuals (for a CV fold, from the other folds); for the
forward-time test, from forward-chaining residuals inside each training window.
Exchangeability does not strictly hold, so read the empirical coverage.

Hyperparameters are fixed in advance; nothing is tuned on test data. The model
used for mapping is chosen on regional CV, not on the Chittagong test.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unified_dataset.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "outputs"

DEV_STATIONS = [49, 8, 26]  # Dhaka, Tungi, Narayanganj
OOD_STATION = 78            # Chittagong
FEATURES = [
    "aod_047", "aod_055", "aod_on_pixel",
    "t2m_c", "d2m_c", "u10", "v10", "sp", "blh", "tp", "wind_speed", "rh",
    "doy_sin", "doy_cos",
    "lat", "lon",
]
SEED = 42
SEQ_LEN = 7
ALPHA = 0.10
N_FOLDS = 5
INNER_FOLDS = 3
STATION_FOLDS = 10
REGIONS = 8
LSTM_STEPS = 2000
LSTM_BATCH = 128


class LSTMRegressor(torch.nn.Module):
    def __init__(self, n_features: int, hidden: int = 16):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_features, hidden, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)


def make_sequences(df: pd.DataFrame) -> np.ndarray:
    """
    For every row, the SEQ_LEN days of features ending on that day, at that station.
    Only features are used (never PM2.5). The first days repeat the earliest record.
    """
    seqs = np.zeros((len(df), SEQ_LEN, len(FEATURES)), dtype=np.float32)
    for _, group in df.groupby("station_id"):
        group = group.sort_values("date")
        if not (group["date"].diff().dropna() == pd.Timedelta(days=1)).all():
            raise ValueError("LSTM sequences need consecutive days per station")
        x = group[FEATURES].to_numpy(np.float32)
        padded = np.vstack([np.repeat(x[:1], SEQ_LEN - 1, axis=0), x])
        for k, row in enumerate(group.index):
            seqs[row] = padded[k : k + SEQ_LEN]
    return seqs


def fit_lstm(seqs: np.ndarray, y: np.ndarray) -> dict:
    torch.manual_seed(SEED)
    x_mean, x_std = seqs[:, -1].mean(0), seqs[:, -1].std(0)
    x_std = np.where(x_std < 1e-6, 1.0, x_std)
    y_mean, y_std = float(y.mean()), float(y.std())
    x = torch.from_numpy(((seqs - x_mean) / x_std).astype(np.float32))
    t = torch.from_numpy(((y - y_mean) / y_std).astype(np.float32))

    net = LSTMRegressor(len(FEATURES))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
    batch_size = min(LSTM_BATCH, len(x))
    for _ in range(LSTM_STEPS):  # fixed number of updates, whatever the data size
        batch = torch.randint(len(x), (batch_size,))
        opt.zero_grad()
        torch.nn.functional.mse_loss(net(x[batch]), t[batch]).backward()
        opt.step()
    net.eval()
    return {"net": net, "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def predict_lstm(model: dict, seqs: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(((seqs - model["x_mean"]) / model["x_std"]).astype(np.float32))
    with torch.no_grad():
        return model["net"](x).numpy() * model["y_std"] + model["y_mean"]


def make_tabular(name: str):
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5,
                                     random_state=SEED, n_jobs=-1)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED, n_jobs=4)
    if name == "SVR":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1, gamma="scale")),
            transformer=StandardScaler(),
        )
    raise ValueError(name)


MODELS = ["RandomForest", "XGBoost", "SVR", "LSTM", "TrainMean"]


def fit_predict(name: str, data: pd.DataFrame, seqs: np.ndarray, train: np.ndarray, test: np.ndarray):
    """Fit on the row indices `train`, return (model, predictions for `test`)."""
    y = data["pm2_5"].to_numpy(np.float64)
    if name == "TrainMean":  # reference: a model has to beat this to be useful
        return None, np.full(len(test), y[train].mean())
    if name == "LSTM":
        model = fit_lstm(seqs[train], y[train])
        return model, predict_lstm(model, seqs[test])
    x = data[FEATURES].to_numpy(np.float64)
    model = make_tabular(name).fit(x[train], y[train])
    return model, model.predict(x[test])


def date_folds(data: pd.DataFrame, rows: np.ndarray, n_splits: int):
    """Expanding-window folds on unique dates, so one date is never on both sides."""
    dates = data.loc[rows, "date"]
    unique = np.sort(dates.unique())
    for tr, te in TimeSeriesSplit(n_splits=n_splits).split(unique):
        yield rows[dates.isin(unique[tr]).to_numpy()], rows[dates.isin(unique[te]).to_numpy()]


def conformal_halfwidth(residuals: np.ndarray) -> float:
    r = np.sort(np.abs(residuals))
    k = min(int(np.ceil((len(r) + 1) * (1 - ALPHA))), len(r))
    return float(r[k - 1])


def metrics(frame: pd.DataFrame) -> dict:
    y, p = frame["observed"], frame["predicted"]
    covered = (y >= frame["lower_90"]) & (y <= frame["upper_90"])
    return {
        "n": len(frame),
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "PI90_coverage": covered.mean(),
        "PI90_mean_width": (frame["upper_90"] - frame["lower_90"]).mean(),
    }


def prediction_frame(data: pd.DataFrame, rows: np.ndarray, pred: np.ndarray, half: float) -> pd.DataFrame:
    out = data.loc[rows, ["station_id", "station_name", "date"]].copy()
    out["observed"] = data.loc[rows, "pm2_5"].to_numpy()
    out["predicted"] = pred
    out["lower_90"] = np.clip(pred - half, 0.0, None)
    out["upper_90"] = pred + half
    return out


def distinct_series(data: pd.DataFrame) -> pd.Series:
    """station_id -> id of its PM2.5 series; identical series share the id."""
    wide = data.pivot(index="date", columns="station_id", values="pm2_5")
    codes = pd.factorize(wide.T.round(4).apply(tuple, axis=1))[0]
    return pd.Series(codes, index=wide.columns)


def station_folds(data: pd.DataFrame, rows: np.ndarray) -> dict[str, list]:
    """Two ways of holding out stations: random groups, and whole geographic regions."""
    ids = data.loc[rows, "station_id"].to_numpy()
    random_groups = GroupKFold(STATION_FOLDS, shuffle=True, random_state=SEED)
    out = {"random station groups": [(rows[tr], rows[te]) for tr, te in random_groups.split(rows, groups=ids)]}
    stations = data.loc[rows].drop_duplicates("station_id")
    labels = KMeans(REGIONS, n_init=20, random_state=SEED).fit_predict(
        np.column_stack([stations["lat"] * 110.57, stations["lon"] * 101.9]))
    region = data.loc[rows, "station_id"].map(dict(zip(stations["station_id"], labels))).to_numpy()
    out["geographic regions"] = [(rows[region != k], rows[region == k]) for k in range(REGIONS)]
    return out


def main() -> None:
    torch.set_num_threads(1)  # reproducible, and fastest for a network this small
    np.random.seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    data = pd.read_parquet(DATA_PATH)
    data = data[data["has_era5"]].sort_values(["date", "station_id"]).reset_index(drop=True)
    data["aod_on_pixel"] = (data["aod_055_source"] == "pixel_1km").astype(np.float32)
    if data[FEATURES + ["pm2_5"]].isna().any().any():
        raise ValueError("Unexpected missing values in the modelling rows")
    seqs = make_sequences(data)

    series = distinct_series(data)
    excluded = sorted(int(i) for i in series.index[series == series[OOD_STATION]])
    # One station per distinct series, keeping the three original stations where possible
    preferred = sorted(series.index, key=lambda i: (i not in DEV_STATIONS, DEV_STATIONS.index(i) if i in DEV_STATIONS else i))
    train_ids = sorted(int(i) for i in series.loc[preferred].drop_duplicates().index if i not in excluded)

    pool = data.index[data["station_id"].isin(train_ids)].to_numpy()
    dev = data.index[data["station_id"].isin(DEV_STATIONS)].to_numpy()
    ood = data.index[data["station_id"] == OOD_STATION].to_numpy()
    folds = station_folds(data, pool)
    n_days = data["date"].nunique()
    print(f"Training stations: {len(train_ids)} ({len(pool):,} rows) | excluded with Chittagong: {excluded} "
          f"| days: {n_days}")
    if n_days <= 366:
        print("WARNING: forward-time test needs more than one year of ERA5; treat its scores as unreliable.")

    spatial_rows, spatial_preds, ood_rows, ood_preds = [], [], [], []
    time_rows, fold_rows, station_rows, time_preds, halfwidths = [], [], [], [], {}

    for name in MODELS:
        # (1) grouped spatial CV
        for scheme, splits in folds.items():
            parts = []
            for fold, (train, test) in enumerate(splits, start=1):
                pred = fit_predict(name, data, seqs, train, test)[1]
                parts.append(prediction_frame(data, test, pred, 0.0).assign(fold=fold))
            cv = pd.concat(parts, ignore_index=True)
            residual = (cv["observed"] - cv["predicted"]).to_numpy()
            for fold in cv["fold"].unique():
                own = (cv["fold"] == fold).to_numpy()
                half = conformal_halfwidth(residual[~own])
                cv.loc[own, "lower_90"] = np.clip(cv.loc[own, "predicted"] - half, 0.0, None)
                cv.loc[own, "upper_90"] = cv.loc[own, "predicted"] + half
            spatial_preds.append(cv.assign(model=name, scheme=scheme))
            spatial_rows.append({"model": name, "scheme": scheme, "stations": len(train_ids), **metrics(cv)})
            if scheme == "random station groups":
                half_new_station = conformal_halfwidth(residual)

        # (2) final model on all training stations, tested on Chittagong
        model, pred = fit_predict(name, data, seqs, pool, ood)
        frame = prediction_frame(data, ood, pred, half_new_station)
        ood_preds.append(frame.assign(model=name))
        ood_rows.append({"model": name, **metrics(frame)})

        # (3) forward-time CV on the three original stations
        for trained_on, rows in (("3 stations", dev), ("all training stations", pool)):
            parts = []
            candidates = np.union1d(rows, dev)
            for fold, (train, test) in enumerate(date_folds(data, candidates, N_FOLDS), start=1):
                train, test = np.intersect1d(train, rows), np.intersect1d(test, dev)
                inner = []
                for tr, te in date_folds(data, train, INNER_FOLDS):
                    te = te[data.loc[te, "station_id"].isin(train_ids if len(rows) == len(pool) else DEV_STATIONS)]
                    inner.append(data.loc[te, "pm2_5"].to_numpy() - fit_predict(name, data, seqs, tr, te)[1])
                pred = fit_predict(name, data, seqs, train, test)[1]
                frame = prediction_frame(data, test, pred, conformal_halfwidth(np.concatenate(inner)))
                parts.append(frame.assign(fold=fold))
                fold_rows.append({
                    "model": name, "trained_on": trained_on, "fold": fold, "n_train": len(train),
                    "test_start": frame["date"].min().date(), "test_end": frame["date"].max().date(),
                    **metrics(frame),
                })
            cv = pd.concat(parts, ignore_index=True)
            time_preds.append(cv.assign(model=name, trained_on=trained_on))
            time_rows.append({"model": name, "trained_on": trained_on, **metrics(cv)})
            station_rows += [{"model": name, "trained_on": trained_on, "station_name": st, **metrics(g)}
                             for st, g in cv.groupby("station_name")]

        if name != "TrainMean":
            halfwidths[name] = half_new_station
            if name == "LSTM":
                torch.save(
                    {"state_dict": model["net"].state_dict(), "seq_len": SEQ_LEN, "features": FEATURES,
                     "x_mean": model["x_mean"].tolist(), "x_std": model["x_std"].tolist(),
                     "y_mean": model["y_mean"], "y_std": model["y_std"]},
                    MODEL_DIR / "lstm.pt",
                )
            else:
                joblib.dump(model, MODEL_DIR / f"{name.lower()}.joblib", compress=3)
        print(f"  {name} done", flush=True)

    spatial = pd.DataFrame(spatial_rows)
    regional = spatial[(spatial["scheme"] == "geographic regions") & spatial["model"].isin(["RandomForest", "XGBoost"])]
    map_model = regional.loc[regional["R2"].idxmax(), "model"]

    (MODEL_DIR / "metadata.json").write_text(json.dumps({
        "features": FEATURES,
        "train_station_ids": train_ids,
        "excluded_station_ids": excluded,
        "ood_station_id": OOD_STATION,
        "train_start": str(data["date"].min().date()),
        "train_end": str(data["date"].max().date()),
        "map_model": map_model,
        "pi90_halfwidth": halfwidths,
    }, indent=2))

    tables = {
        "metrics_spatial_grouped_cv": spatial,
        "metrics_spatial_chittagong": pd.DataFrame(ood_rows),
        "metrics_temporal_cv": pd.DataFrame(time_rows),
        "metrics_temporal_folds": pd.DataFrame(fold_rows),
        "metrics_temporal_by_station": pd.DataFrame(station_rows),
        "predictions_spatial_cv": pd.concat(spatial_preds, ignore_index=True),
        "predictions_spatial_chittagong": pd.concat(ood_preds, ignore_index=True),
        "predictions_temporal_cv": pd.concat(time_preds, ignore_index=True),
    }
    for stem, table in tables.items():
        table.to_csv(OUT_DIR / f"{stem}.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

    for title, stem in (("Grouped spatial CV", "metrics_spatial_grouped_cv"),
                        ("Chittagong", "metrics_spatial_chittagong"),
                        ("Forward-time CV", "metrics_temporal_cv")):
        print(f"\n{title}\n" + tables[stem].round(3).to_string(index=False))
    print(f"\nModel for mapping (best regional CV): {map_model}")


if __name__ == "__main__":
    main()

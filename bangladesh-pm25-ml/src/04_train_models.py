"""
Stage 3: Benchmark Random Forest, XGBoost, SVR and LSTM for daily PM2.5.

Uses only rows with has_era5 == True.

(1) Temporal 5-fold CV (expanding window, split by date) on Dhaka (49),
    Tungi (8) and Narayanganj (26).
(2) Out-of-domain spatial test: train on those three, predict Chittagong (78).

90% prediction intervals are split-conformal: the half-width is the finite-sample
90% quantile of absolute residuals from forward-chaining predictions inside the
training data. Time order and a new site break the exchangeability assumption,
so always read the empirical coverage next to the nominal 90%.

Hyperparameters are fixed in advance; nothing is tuned on test data.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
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
]
SEED = 42
SEQ_LEN = 7
ALPHA = 0.10
N_FOLDS = 5
INNER_FOLDS = 3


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
    for _ in range(150):
        for batch in torch.randperm(len(x)).split(32):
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
        return RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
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


def main() -> None:
    torch.set_num_threads(1)  # reproducible, and fastest for a network this small
    np.random.seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    data = pd.read_parquet(DATA_PATH)
    data = data[data["has_era5"] & data["station_id"].isin(DEV_STATIONS + [OOD_STATION])]
    data = data.sort_values(["date", "station_id"]).reset_index(drop=True)
    data["aod_on_pixel"] = (data["aod_055_source"] == "pixel_1km").astype(np.float32)
    if data[FEATURES + ["pm2_5"]].isna().any().any():
        raise ValueError("Unexpected missing values in the modelling rows")
    seqs = make_sequences(data)

    dev = data.index[data["station_id"].isin(DEV_STATIONS)].to_numpy()
    ood = data.index[data["station_id"] == OOD_STATION].to_numpy()
    print(f"Development rows: {len(dev)} | Chittagong rows: {len(ood)}")

    fold_rows, cv_rows, station_rows, spatial_rows = [], [], [], []
    cv_preds, spatial_preds, halfwidths = [], [], {}

    for name in MODELS:
        # (1) temporal CV, with interval calibration nested inside each training window
        parts, residuals = [], []
        for fold, (train, test) in enumerate(date_folds(data, dev, N_FOLDS), start=1):
            inner = [data.loc[te, "pm2_5"].to_numpy() - fit_predict(name, data, seqs, tr, te)[1]
                     for tr, te in date_folds(data, train, INNER_FOLDS)]
            half = conformal_halfwidth(np.concatenate(inner))
            _, pred = fit_predict(name, data, seqs, train, test)
            frame = prediction_frame(data, test, pred, half)
            frame["fold"] = fold
            parts.append(frame)
            residuals.append(frame["observed"].to_numpy() - pred)
            fold_rows.append({
                "model": name, "fold": fold, "n_train": len(train),
                "test_start": frame["date"].min().date(), "test_end": frame["date"].max().date(),
                **metrics(frame),
            })
        cv = pd.concat(parts, ignore_index=True)
        cv_preds.append(cv.assign(model=name))
        cv_rows.append({"model": name, **metrics(cv)})
        station_rows += [{"model": name, "station_name": s, **metrics(g)} for s, g in cv.groupby("station_name")]

        # (2) spatial: fit on all development rows, calibrate on the CV residuals
        half = conformal_halfwidth(np.concatenate(residuals))
        model, pred = fit_predict(name, data, seqs, dev, ood)
        frame = prediction_frame(data, ood, pred, half)
        spatial_preds.append(frame.assign(model=name))
        spatial_rows.append({"model": name, **metrics(frame)})

        if name != "TrainMean":
            halfwidths[name] = half
            if name == "LSTM":
                torch.save(
                    {"state_dict": model["net"].state_dict(), "seq_len": SEQ_LEN, "features": FEATURES,
                     "x_mean": model["x_mean"].tolist(), "x_std": model["x_std"].tolist(),
                     "y_mean": model["y_mean"], "y_std": model["y_std"]},
                    MODEL_DIR / "lstm.pt",
                )
            else:
                joblib.dump(model, MODEL_DIR / f"{name.lower()}.joblib")
        print(f"  {name} done", flush=True)

    (MODEL_DIR / "metadata.json").write_text(json.dumps({
        "features": FEATURES,
        "train_station_ids": DEV_STATIONS,
        "ood_station_id": OOD_STATION,
        "train_start": str(data["date"].min().date()),
        "train_end": str(data["date"].max().date()),
        "pi90_halfwidth": halfwidths,
    }, indent=2))

    tables = {
        "metrics_temporal_cv": pd.DataFrame(cv_rows),
        "metrics_temporal_folds": pd.DataFrame(fold_rows),
        "metrics_temporal_by_station": pd.DataFrame(station_rows),
        "metrics_spatial_chittagong": pd.DataFrame(spatial_rows),
        "predictions_temporal_cv": pd.concat(cv_preds, ignore_index=True),
        "predictions_spatial_chittagong": pd.concat(spatial_preds, ignore_index=True),
    }
    for stem, table in tables.items():
        table.to_csv(OUT_DIR / f"{stem}.csv", index=False, float_format="%.4f", encoding="utf-8-sig")

    print("\nTemporal CV (pooled out-of-fold)")
    print(tables["metrics_temporal_cv"].round(3).to_string(index=False))
    print("\nPer-fold R2")
    print(tables["metrics_temporal_folds"].pivot(index="fold", columns="model", values="R2").round(2).to_string())
    print("\nSpatial: Chittagong")
    print(tables["metrics_spatial_chittagong"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

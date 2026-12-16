"""
Stage 1a: Extract daily 1 km MODIS MCD19A2 AOD over Bangladesh.

Rules enforced (from GEMINI.md):
- Apply 0.001 scale factor to raw AOD integer values after masking fill/invalid values.
- Filter pixels using the AOD_QA bitmask to retain only Clear (bits 0-2 == 1)
  and Best Quality AOD (bits 8-11 == 0) retrievals.
- Clip to Bangladesh bounding box (lat 20.0..27.0, lon 88.0..93.0).
- Save aligned daily 1 km records to data/processed/modis_daily_1km.parquet.
"""

from __future__ import annotations

import glob
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyhdf.SD import SD, SDC
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_MODIS_DIR = PROJECT_ROOT / "data" / "raw" / "modis"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "modis_daily_1km.parquet"

# Bangladesh bounding box (matches ERA5 domain)
LAT_MIN, LAT_MAX = 20.0, 27.0
LON_MIN, LON_MAX = 88.0, 93.0

SCALE_FACTOR = 0.001
FILL_VALUE = -28672
VALID_MIN, VALID_MAX = -100, 6000

SINU_PROJ = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"

PARQUET_SCHEMA = pa.schema(
    [
        ("date", pa.date32()),
        ("tile", pa.string()),
        ("lat", pa.float32()),
        ("lon", pa.float32()),
        ("aod_047", pa.float32()),
        ("aod_055", pa.float32()),
    ]
)


def parse_filename(filepath: str) -> tuple[datetime.date, str]:
    name = os.path.basename(filepath)
    m = re.search(r"\.A(\d{4})(\d{3})\.(h\d+v\d+)\.", name)
    if not m:
        raise ValueError(f"Cannot parse MODIS date/tile from filename: {name}")
    year, doy, tile = int(m.group(1)), int(m.group(2)), m.group(3)
    dt = (datetime(year, 1, 1) + timedelta(days=doy - 1)).date()
    return dt, tile


def compute_tile_grid(sd: SD, transformer: Transformer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    meta = sd.attributes()["StructMetadata.0"]
    ul = [float(x) for x in re.search(r"UpperLeftPointMtrs=\(([^)]+)\)", meta).group(1).split(",")]
    lr = [float(x) for x in re.search(r"LowerRightMtrs=\(([^)]+)\)", meta).group(1).split(",")]
    xdim = int(re.search(r"XDim=(\d+)", meta).group(1))
    ydim = int(re.search(r"YDim=(\d+)", meta).group(1))

    dx = (lr[0] - ul[0]) / xdim
    dy = (lr[1] - ul[1]) / ydim
    xs = ul[0] + (np.arange(xdim) + 0.5) * dx
    ys = ul[1] + (np.arange(ydim) + 0.5) * dy
    xx, yy = np.meshgrid(xs, ys)

    lon, lat = transformer.transform(xx, yy)
    bbox_mask = (lat >= LAT_MIN) & (lat <= LAT_MAX) & (lon >= LON_MIN) & (lon <= LON_MAX)
    return lat[bbox_mask].astype(np.float32), lon[bbox_mask].astype(np.float32), bbox_mask


def extract_file(
    filepath: str,
    tile_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    transformer: Transformer,
) -> pd.DataFrame | None:
    dt, tile = parse_filename(filepath)
    sd = SD(filepath, SDC.READ)
    try:
        if tile not in tile_cache:
            tile_cache[tile] = compute_tile_grid(sd, transformer)
        lat_sub, lon_sub, bbox_mask = tile_cache[tile]
        if lat_sub.size == 0:
            return None

        # Read 3D arrays (Orbits, YDim, XDim) and slice Bangladesh pixels immediately
        aod47_raw = sd.select("Optical_Depth_047").get()[:, bbox_mask]
        aod55_raw = sd.select("Optical_Depth_055").get()[:, bbox_mask]
        qa = sd.select("AOD_QA").get()[:, bbox_mask]
    finally:
        sd.end()

    # AOD_QA bitmask filtering:
    # Bits 0-2: Cloud Mask == 1 (001 = Clear)
    # Bits 8-11: QA AOD == 0 (0000 = Best quality)
    qa_uint = qa.astype(np.uint16)
    cloud_clear = (qa_uint & 0x07) == 1
    best_quality = ((qa_uint >> 8) & 0x0F) == 0
    qa_valid = cloud_clear & best_quality

    # Valid range & fill value masking + 0.001 scaling
    valid_47 = qa_valid & (aod47_raw != FILL_VALUE) & (aod47_raw >= VALID_MIN) & (aod47_raw <= VALID_MAX)
    valid_55 = qa_valid & (aod55_raw != FILL_VALUE) & (aod55_raw >= VALID_MIN) & (aod55_raw <= VALID_MAX)

    aod47_scaled = np.where(valid_47, aod47_raw.astype(np.float32) * SCALE_FACTOR, np.nan)
    aod55_scaled = np.where(valid_55, aod55_raw.astype(np.float32) * SCALE_FACTOR, np.nan)

    # Daily mean across orbits per pixel (suppress all-NaN slice warnings)
    with np.errstate(invalid="ignore"):
        count47 = np.sum(valid_47, axis=0)
        sum47 = np.nansum(aod47_scaled, axis=0)
        mean47 = np.where(count47 > 0, sum47 / np.maximum(count47, 1), np.nan).astype(np.float32)

        count55 = np.sum(valid_55, axis=0)
        sum55 = np.nansum(aod55_scaled, axis=0)
        mean55 = np.where(count55 > 0, sum55 / np.maximum(count55, 1), np.nan).astype(np.float32)

    keep = np.isfinite(mean47) | np.isfinite(mean55)
    if not np.any(keep):
        return None

    return pd.DataFrame(
        {
            "date": np.full(int(np.sum(keep)), dt, dtype="object"),
            "tile": tile,
            "lat": lat_sub[keep],
            "lon": lon_sub[keep],
            "aod_047": mean47[keep],
            "aod_055": mean55[keep],
        }
    )


def main() -> None:
    hdf_files = sorted(glob.glob(str(RAW_MODIS_DIR / "*.hdf")))
    if not hdf_files:
        raise FileNotFoundError(f"No .hdf files found in {RAW_MODIS_DIR}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        OUT_PATH.unlink()

    transformer = Transformer.from_crs(SINU_PROJ, "EPSG:4326", always_xy=True)
    tile_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    total_rows = 0
    files_with_data = 0
    errors = 0
    batch_dfs: list[pd.DataFrame] = []

    writer = pq.ParquetWriter(OUT_PATH, PARQUET_SCHEMA, compression="snappy")
    try:
        for idx, fpath in enumerate(hdf_files, start=1):
            try:
                df = extract_file(fpath, tile_cache, transformer)
                if df is not None and not df.empty:
                    batch_dfs.append(df)
                    files_with_data += 1
                    total_rows += len(df)
            except Exception as exc:
                errors += 1
                print(f"[WARN] Failed {os.path.basename(fpath)}: {exc}")

            if len(batch_dfs) >= 50 or (idx == len(hdf_files) and batch_dfs):
                combined = pd.concat(batch_dfs, ignore_index=True)
                table = pa.Table.from_pandas(combined, schema=PARQUET_SCHEMA, preserve_index=False)
                writer.write_table(table)
                batch_dfs.clear()

            if idx % 250 == 0 or idx == len(hdf_files):
                print(f"Processed {idx}/{len(hdf_files)} HDF files | valid rows so far: {total_rows:,}")
    finally:
        writer.close()

    print(
        f"\nMODIS extraction complete -> {OUT_PATH}\n"
        f"  Files scanned: {len(hdf_files)} | Files with valid AOD: {files_with_data} | Errors: {errors}\n"
        f"  Total valid 1km pixel-days: {total_rows:,}"
    )


if __name__ == "__main__":
    main()

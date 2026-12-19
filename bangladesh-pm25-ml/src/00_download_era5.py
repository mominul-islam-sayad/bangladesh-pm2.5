"""
Download monthly ERA5 single-level files from the Copernicus Climate Data Store.

Matches the existing files in data/raw/era5: same variables, area (20-27N, 88-93E),
hourly steps, ZIP-packaged NetCDF4. Months already on disk are skipped, so the
script can be rerun after an interruption.

Requires a CDS account, a key in ~/.cdsapirc and the ERA5 licence accepted.
"""

from __future__ import annotations

import argparse
import calendar
from pathlib import Path

import cdsapi
import pandas as pd

RAW_ERA5_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "era5"

VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "boundary_layer_height",
    "total_precipitation",
]
AREA = [27.0, 88.0, 20.0, 93.0]  # north, west, south, east


def build_request(year: int, month: int) -> dict:
    return {
        "product_type": ["reanalysis"],
        "variable": VARIABLES,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, calendar.monthrange(year, month)[1] + 1)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf",
        "download_format": "zip",
        "area": AREA,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2022-10", help="first month, YYYY-MM")
    parser.add_argument("--end", default="2025-11", help="last month, YYYY-MM")
    args = parser.parse_args()

    months = pd.period_range(args.start, args.end, freq="M")
    targets = [(m, RAW_ERA5_DIR / f"era5_bangladesh_{m.year}_{m.month:02d}.nc") for m in months]
    missing = [(m, path) for m, path in targets if not path.exists()]
    print(f"{len(months)} months requested, {len(missing)} to download")
    if not missing:
        return

    RAW_ERA5_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for i, (m, path) in enumerate(missing, start=1):
        print(f"[{i}/{len(missing)}] {m}", flush=True)
        part = path.with_suffix(".part")
        client.retrieve("reanalysis-era5-single-levels", build_request(m.year, m.month), str(part))
        part.replace(path)


if __name__ == "__main__":
    main()

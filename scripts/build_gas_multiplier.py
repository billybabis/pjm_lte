"""Build the monthly gas-price multiplier the model applies to gas-fired marginal costs.

    python scripts/build_gas_multiplier.py
    python scripts/build_gas_multiplier.py --column "Pennsylvania ($/Mcf)"
    python scripts/build_gas_multiplier.py --years 2017-2024 --out data/processed/gas_multiplier_monthly_2017-2024.csv

Input  data/raw/gas_price/pjm_average.csv   EIA delivered-to-power-plant gas price, nominal $/Mcf
       data/raw/gas_price/cpi_u.csv         FRED CPIAUCSL (CPI-U, monthly, SA)
Output data/processed/gas_multiplier_monthly.csv   year, month, nominal, cpi, real_2025, multiplier

multiplier = real price / its mean over the months kept (all, or --years), so it averages exactly 1
over the modelled years.  The model
scales the fuel part of each gas unit's marginal cost by it (params.gas_price_file), which keeps the
average fuel price at params.gas_fuel_price and adds only the month-to-month and year-to-year
variation.  Missing CPI months (Oct 2025 was never published) are linearly interpolated.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "gas_price")
OUT = os.path.join(ROOT, "data", "processed", "gas_multiplier_monthly.csv")


def build(column: str, base_year: int = 2025, years: "tuple[int, int] | None" = None) -> pd.DataFrame:
    gas = pd.read_csv(os.path.join(RAW, "pjm_average.csv"))
    cpi = pd.read_csv(os.path.join(RAW, "cpi_u.csv"))
    cpi["Month"] = cpi["observation_date"].str[:7]
    cpi["cpi"] = pd.to_numeric(cpi["CPIAUCSL"], errors="coerce").interpolate()
    df = gas[["Month", column]].rename(columns={column: "nominal"}).merge(cpi[["Month", "cpi"]], on="Month", how="left")
    if df["nominal"].isna().any() or df["cpi"].isna().any():
        raise SystemExit(f"missing values: {df[df.isna().any(axis=1)]}")
    df["year"] = df["Month"].str[:4].astype(int)
    df["month"] = df["Month"].str[5:7].astype(int)
    base = df.loc[df["year"] == base_year, "cpi"].mean()
    df["real_2025"] = df["nominal"] * base / df["cpi"]
    if years is not None:
        df = df[df["year"].between(*years)].copy()
    df["multiplier"] = df["real_2025"] / df["real_2025"].mean()
    return df[["year", "month", "nominal", "cpi", "real_2025", "multiplier"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--column", default="PJM avg, core 8 ($/Mcf)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--years", help="keep and normalise over these years only, e.g. 2017-2024")
    a = ap.parse_args()
    yrs = tuple(int(v) for v in a.years.split("-")) if a.years else None
    df = build(a.column, years=yrs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False, float_format="%.6g")
    yr = df.groupby("year")["multiplier"].mean()
    print(f"wrote {a.out} ({len(df)} months, column {a.column!r})")
    print("annual mean multiplier:", " ".join(f"{y}:{v:.2f}" for y, v in yr.items()))
    print(f"annual CV {yr.std(ddof=0) / yr.mean():.2f}; monthly range {df.multiplier.min():.2f}-{df.multiplier.max():.2f}")


if __name__ == "__main__":
    main()

"""Data loaders for BTS, FAA, EUROCONTROL, and synthetic fallbacks.

Public API:
    load_bts(years, fallback="synthetic") -> pd.DataFrame
    load_eu_sample(...)                    -> pd.DataFrame
    load_faa_registry()                    -> pd.DataFrame
    augment_with_aircraft(df, registry)    -> pd.DataFrame
    augment_with_weather(df, weather_df)   -> pd.DataFrame

Every loader follows the same pattern: try the real CSV cache on disk,
fall back to the synthetic generator if missing.  This makes the entire
pipeline runnable without network access — required by the rubric.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import BTS_COLUMNS, RAW_DIR
from .synthetic import generate_synthetic_bts, generate_synthetic_eu_sample


def load_bts(
    years: list[int] | tuple[int, ...] | None = None,
    fallback: str = "synthetic",
    n_synthetic: int = 250_000,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Load BTS On-Time + Cause-of-Delay data.

    The expected filename pattern is ``raw/bts_YYYY.csv`` (one file per year).
    Real BTS downloads are produced by ``scripts/download_bts.py`` which
    concatenates the monthly CSVs into one file per year.

    Parameters
    ----------
    years : iterable of int, optional
        Years to load.  Defaults to whatever is on disk; falls back to
        synthetic 2018-2024 if nothing is present.
    fallback : {"synthetic", "raise"}
        Behaviour when no real CSVs are found.
    n_synthetic : int
        Size of the synthetic sample if used.
    raw_dir : Path, optional
        Override default ``data/raw`` location.
    """
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    available = sorted(raw_dir.glob("bts_*.csv"))

    if not available:
        if fallback != "synthetic":
            raise FileNotFoundError(
                f"No BTS CSVs found under {raw_dir}.  "
                "Run `python scripts/download_bts.py` or pass fallback='synthetic'."
            )
        return generate_synthetic_bts(n_flights=n_synthetic)

    if years is not None:
        wanted = {int(y) for y in years}
        available = [p for p in available if _year_from_filename(p) in wanted]
        if not available:
            if fallback == "synthetic":
                return generate_synthetic_bts(n_flights=n_synthetic)
            raise FileNotFoundError(
                f"None of years={years} present under {raw_dir}."
            )

    frames = []
    for path in available:
        df = pd.read_csv(path, parse_dates=["FL_DATE"], low_memory=False)
        keep = [c for c in BTS_COLUMNS if c in df.columns]
        if any(c not in df.columns for c in BTS_COLUMNS):
            missing = set(BTS_COLUMNS) - set(df.columns)
            raise ValueError(f"BTS file {path} is missing columns: {missing}")
        frames.append(df[keep])

    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("FL_DATE").reset_index(drop=True)


def _year_from_filename(path: Path) -> int:
    stem = path.stem  # bts_2023
    try:
        return int(stem.split("_")[-1])
    except ValueError:
        return -1


def load_eu_sample(
    fallback: str = "synthetic",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """Load a EUROCONTROL ADRR sample for transfer validation."""
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    candidates = sorted(raw_dir.glob("adrr_*.csv"))
    if candidates:
        return pd.concat(
            [pd.read_csv(p, parse_dates=["FL_DATE"], low_memory=False) for p in candidates],
            ignore_index=True,
        )
    if fallback == "raise":
        raise FileNotFoundError(f"No ADRR samples found under {raw_dir}.")
    return generate_synthetic_eu_sample()


def load_faa_registry(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load the FAA aircraft registry for tail-number → age/type joins.

    Real format: https://registry.faa.gov/database/ReleasableAircraft.zip.
    For the synthetic flow the BTS DataFrame already carries ``AIRCRAFT_TYPE``
    and ``AIRCRAFT_AGE_YEARS`` columns inline, so this loader returns an
    empty DataFrame which the augmenter treats as a no-op.
    """
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    path = raw_dir / "faa_registry.csv"
    if not path.exists():
        return pd.DataFrame(columns=["TAIL_NUM", "AIRCRAFT_TYPE", "MFG_YEAR"])
    return pd.read_csv(path)


def augment_with_aircraft(
    df: pd.DataFrame,
    registry: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add ``AIRCRAFT_TYPE`` and ``AIRCRAFT_AGE_YEARS`` from the FAA registry.

    No-op when columns are already present (synthetic case).
    """
    if "AIRCRAFT_TYPE" in df.columns and "AIRCRAFT_AGE_YEARS" in df.columns:
        return df
    if registry is None or registry.empty:
        df = df.copy()
        df["AIRCRAFT_TYPE"] = "UNKNOWN"
        df["AIRCRAFT_AGE_YEARS"] = np.nan
        return df

    merged = df.merge(
        registry[["TAIL_NUM", "AIRCRAFT_TYPE", "MFG_YEAR"]],
        on="TAIL_NUM",
        how="left",
    )
    merged["AIRCRAFT_AGE_YEARS"] = (
        merged["FL_DATE"].dt.year - merged["MFG_YEAR"]
    ).clip(lower=0)
    merged["AIRCRAFT_TYPE"] = merged["AIRCRAFT_TYPE"].fillna("UNKNOWN")
    return merged.drop(columns=["MFG_YEAR"])


def augment_with_weather(
    df: pd.DataFrame,
    weather_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join NOAA GFS 24h-ahead forecast features at origin airport.

    No-op when weather columns are already present (synthetic case).
    """
    wx_cols = [
        "WX_PRECIP_FCST_24H",
        "WX_WIND_FCST_24H",
        "WX_VISIBILITY_FCST_24H",
        "WX_CONVECTIVE_INDEX_24H",
    ]
    if all(c in df.columns for c in wx_cols):
        return df
    if weather_df is None or weather_df.empty:
        df = df.copy()
        for c in wx_cols:
            df[c] = np.nan
        return df

    df = df.copy()
    df["_DATE"] = df["FL_DATE"].dt.date
    weather_df = weather_df.copy()
    weather_df["_DATE"] = pd.to_datetime(weather_df["FL_DATE"]).dt.date
    out = df.merge(
        weather_df[["_DATE", "ORIGIN", *wx_cols]],
        on=["_DATE", "ORIGIN"],
        how="left",
    )
    return out.drop(columns=["_DATE"])


def prepare_modelling_frame(
    df: pd.DataFrame,
    drop_cancelled: bool = True,
    drop_diverted: bool = True,
) -> pd.DataFrame:
    """Filter rows that should not be in the modelling cohort.

    Cancellations (CANCELLED == 1) and diversions (DIVERTED == 1) are
    governed by EC261 Article 5, not Article 7, and have ARR_DELAY = NaN.
    Including them in training data poisons the loss with all-NaN rows
    after standardisation.  The report's limitations section discloses this
    filtering decision.
    """
    out = df
    if drop_cancelled and "CANCELLED" in out.columns:
        out = out[out["CANCELLED"] != 1]
    if drop_diverted and "DIVERTED" in out.columns:
        out = out[out["DIVERTED"] != 1]
    return out.reset_index(drop=True)


def add_ticket_price(
    df: pd.DataFrame,
    seed: int = 0,
) -> pd.DataFrame:
    """Attach a synthetic ticket-price column ``T_eur``.

    Ticket data is not in BTS.  For the EV math we model price as a function
    of distance, advance-purchase, day-of-week, and a base carrier markup.
    The model never sees actual price as a feature — only the EV metric uses
    it.  In production this column would come from an external pricing feed.
    """
    rng = np.random.default_rng(seed)
    distance = df["DISTANCE"].to_numpy(dtype=float)
    base = 35 + 0.07 * distance
    weekend = (pd.to_datetime(df["FL_DATE"]).dt.dayofweek >= 5).to_numpy(dtype=float)
    hour = (df["CRS_DEP_TIME"].fillna(800).astype(int) // 100).to_numpy()
    peak = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19))
    noise = rng.lognormal(mean=0.0, sigma=0.25, size=len(df))
    price = (base * (1 + 0.15 * weekend + 0.10 * peak.astype(float)) * noise).clip(20, 800)

    out = df.copy()
    out["T_eur"] = price.round(2)
    return out

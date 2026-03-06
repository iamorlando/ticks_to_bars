from __future__ import annotations

from datetime import datetime
from typing import Literal, Union
import warnings
from pydantic import BaseModel, Field
import polars as pl


def plot_bars(
    bars: pl.DataFrame,
    *,
    title: str | None = None,
    show_volume: bool = True,
    style: str = "yahoo",
    mav: tuple[int, ...] | None = None,
    day_separators: bool = False,
    day_sep_tz: str = "America/New_York",
) -> tuple:
    """Plot OHLCV bars with mplfinance.

    Expects the invariant bar schema produced by this module, i.e.
    columns including: open, high, low, close, volume and a chronological time column.

    Preferred time column is `bar_start_time` (UTC). If it is missing, this falls back to
    using the row index as a synthetic time axis (primarily for quick debugging).

    Supports optional vertical lines at day boundaries using `day_separators` (default False),
    with day boundaries detected in the timezone given by `day_sep_tz` (default "America/New_York").

    Returns (fig, axes) from mplfinance.
    """
    try:
        import mplfinance as mpf
    except ImportError as e:
        raise ImportError(
            "mplfinance is required for plot_bars. Install with: pip install mplfinance"
        ) from e

    # Convert to pandas only at the very end (tiny; bars are already reduced)
    import pandas as pd

    cols_needed = ["open", "high", "low", "close"]
    missing = [c for c in cols_needed if c not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required columns: {missing}")

    time_col = "bar_start_time" if "bar_start_time" in bars.columns else None

    if time_col is None:
        # Synthetic time axis for debugging (1-second spacing)
        pdf = bars.select(["open", "high", "low", "close", "volume"]).to_pandas()
        idx = pd.to_datetime(
            pd.RangeIndex(start=0, stop=len(pdf), step=1), unit="s", utc=True
        )
        pdf.index = idx
        vlines_list = None
    else:
        # Use actual bar start time
        select_cols = [time_col, "open", "high", "low", "close"]
        if "volume" in bars.columns:
            select_cols.append("volume")
        pdf = bars.select(select_cols).to_pandas()
        pdf[time_col] = pd.to_datetime(pdf[time_col], utc=True)
        pdf = pdf.set_index(time_col)

        vlines_list = None
        if day_separators:
            import numpy as np

            idx_utc = pdf.index  # tz-aware UTC
            idx_local = idx_utc.tz_convert(day_sep_tz)
            days = idx_local.normalize()

            # Find indices where the day changes
            day_values = days.to_numpy()
            changed = np.empty(len(day_values), dtype=bool)
            changed[0] = False
            changed[1:] = day_values[1:] != day_values[:-1]
            cut_idxs = np.flatnonzero(changed)

            # mplfinance expects datetimes compatible with the index (it uses naive dates internally)
            vlines_list = [
                idx_utc[i].to_pydatetime().replace(tzinfo=None) for i in cut_idxs
            ]

    # mplfinance expects these exact column names
    pdf = pdf.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )

    # Ensure mplfinance sees a pure numeric dtype for Volume
    if "Volume" in pdf.columns:
        pdf["Volume"] = pd.to_numeric(pdf["Volume"], errors="coerce")

    plot_kwargs: dict = {
        "type": "candle",
        "style": style,
        "title": title,
        "volume": show_volume and ("Volume" in pdf.columns),
        "returnfig": True,
    }
    if mav is not None:
        plot_kwargs["mav"] = mav
    if vlines_list is not None and len(vlines_list) > 0:
        plot_kwargs["vlines"] = dict(vlines=vlines_list, linewidths=1, alpha=0.5)

    fig, axes = mpf.plot(pdf, **plot_kwargs)
    return fig, axes

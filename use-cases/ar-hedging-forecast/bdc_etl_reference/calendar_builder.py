"""Build ``ARCF_DP_CYCLE_CALENDAR`` from a user-provided CSV or automatically from invoice dates."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

CALENDAR_COLUMNS = ["COMPANY_CODE", "ORIGIN_CYCLE", "CUTOFF_DATE", "DOWNLOAD_DATE", "CUTOFF_MODE"]


def build_cycle_calendar(
    company_code: str,
    *,
    calendar_csv: Optional[Path] = None,
    dp_invoice: Optional[pd.DataFrame] = None,
    cutoff_mode: str = "cut",
    default_cutoff_day: int = 24,
) -> pd.DataFrame:
    """Return ``ARCF_DP_CYCLE_CALENDAR`` rows for ``company_code``.

    When ``calendar_csv`` is provided, accepts columns:
    * ``ORIGIN_CYCLE`` (or ``CYCLE_MONTH`` / ``CYCLE``): ``YYYY-MM``
    * ``CUTOFF_DATE``: ``YYYY-MM-DD`` (optional if ``DOWNLOAD_DATE`` is provided -> ``DOWNLOAD_DATE - 1d``)
    * ``DOWNLOAD_DATE``: ``YYYY-MM-DD`` (optional)
    * ``CUTOFF_MODE``: ``cut`` or ``eom`` (optional, defaults to ``cutoff_mode``)

    When omitted, generates one monthly cycle row for every calendar month present in
    ``dp_invoice`` (using month-end in ``eom`` mode or ``default_cutoff_day`` in ``cut`` mode).
    """
    co = company_code.strip().upper()
    mode_default = cutoff_mode.strip().lower()

    if calendar_csv is not None and Path(calendar_csv).exists():
        raw = pd.read_csv(calendar_csv, dtype=str, keep_default_na=False)
        raw.columns = [c.strip().upper() for c in raw.columns]
        if "COMPANY_CODE" in raw.columns:
            has_co = raw["COMPANY_CODE"].str.strip().str.upper() == co
            if has_co.any():
                raw = raw[has_co].copy()
        cycle_col = next((c for c in ("ORIGIN_CYCLE", "CYCLE_MONTH", "CYCLE", "MONTH") if c in raw.columns), None)
        if cycle_col is None:
            raise ValueError(f"{calendar_csv}: missing ORIGIN_CYCLE / CYCLE_MONTH column")

        dl_dt = pd.to_datetime(raw["DOWNLOAD_DATE"], errors="coerce") if "DOWNLOAD_DATE" in raw.columns else pd.Series(pd.NaT, index=raw.index)
        if "CUTOFF_DATE" in raw.columns:
            cut_dt = pd.to_datetime(raw["CUTOFF_DATE"], errors="coerce")
        else:
            cut_dt = pd.Series(pd.NaT, index=raw.index)
        cut_dt = cut_dt.fillna(dl_dt - pd.Timedelta(days=1))
        modes = (
            raw["CUTOFF_MODE"].str.strip().str.lower().replace("", mode_default)
            if "CUTOFF_MODE" in raw.columns
            else pd.Series(mode_default, index=raw.index)
        )
        out = pd.DataFrame(
            {
                "COMPANY_CODE": co,
                "ORIGIN_CYCLE": raw[cycle_col].str.strip().str[:7],
                "CUTOFF_DATE": cut_dt.dt.strftime("%Y-%m-%d"),
                "DOWNLOAD_DATE": dl_dt.dt.strftime("%Y-%m-%d").where(dl_dt.notna(), None),
                "CUTOFF_MODE": modes,
            }
        )
        out = out.dropna(subset=["ORIGIN_CYCLE", "CUTOFF_DATE"]).drop_duplicates("ORIGIN_CYCLE", keep="last")
        return out[CALENDAR_COLUMNS].sort_values("ORIGIN_CYCLE").reset_index(drop=True)

    if dp_invoice is None or dp_invoice.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    w = dp_invoice.copy()
    if "IN_WINDOW" in w.columns:
        w = w[w["IN_WINDOW"].astype(bool)]
    if w.empty:
        w = dp_invoice
    dates = pd.to_datetime(w["POSTING_DATE"], errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)

    start_p = dates.min().to_period("M")
    end_p = dates.max().to_period("M")
    periods = pd.period_range(start_p, end_p, freq="M")
    rows = []
    for p in periods:
        m_end = p.end_time.normalize()
        if mode_default == "eom":
            cut_dt = m_end
            dl_dt = m_end + pd.Timedelta(days=5)
        else:
            day = min(int(default_cutoff_day), int(m_end.day))
            cut_dt = pd.Timestamp(year=p.year, month=p.month, day=day)
            dl_dt = cut_dt + pd.Timedelta(days=1)
        rows.append(
            {
                "COMPANY_CODE": co,
                "ORIGIN_CYCLE": str(p),
                "CUTOFF_DATE": cut_dt.strftime("%Y-%m-%d"),
                "DOWNLOAD_DATE": dl_dt.strftime("%Y-%m-%d"),
                "CUTOFF_MODE": mode_default,
            }
        )
    return pd.DataFrame(rows, columns=CALENDAR_COLUMNS)

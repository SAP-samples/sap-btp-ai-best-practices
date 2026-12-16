"""Totals over several currencies, in EUR, with their own uncertainty.

Adding up the P10 and P90 of each currency assumes that all of them miss in the same direction, so the
range of the total comes out too wide. The total has its own deviation: the parts that do not move together
across currencies are combined in quadrature, and the unlinked receipts use the spread of their joint total.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd

from .uncertainty import combine_total_sd, quadrature

SEGMENT_HEDGED = "TOTAL_FX_EUR"
SEGMENT_ALL = "ALL_INCL_EUR"
SD_PARTS: List[str] = ["SD_A", "SD_F_RATE", "SD_F_VOL_B", "SD_F_VOL_C"]
SEGMENT_COLUMNS: List[str] = ["TARGET_MONTH", "H", "SEGMENT", "FORECAST", *SD_PARTS, "SD_U", "IND_SD"]


def segment_currencies(currencies: Sequence[str], hedged: Sequence[str]) -> Dict[str, List[str]]:
    """Currencies of each total.

    Args:
        currencies: currencies of the forecast.
        hedged: hedged currencies of the company.

    Returns:
        {segment: currencies}.
    """
    return {SEGMENT_HEDGED: [c for c in currencies if c in set(hedged)], SEGMENT_ALL: list(currencies)}


def segment_rows(lines: pd.DataFrame, currencies_of: Dict[str, List[str]], u_eur_sd: Dict[str, float]) -> pd.DataFrame:
    """Forecast and deviation of each total, month and horizon.

    Args:
        lines: per currency rows with TARGET_MONTH, H, CCY, FX, TOTAL_EUR and the deviations in document
            currency (SD_A, SD_F_RATE, SD_F_VOL_B, SD_F_VOL_C, SD_F_TOT).
        currencies_of: ``segment_currencies`` output.
        u_eur_sd: deviation of the unlinked receipts of each total in EUR.

    Returns:
        DataFrame ``SEGMENT_COLUMNS`` in EUR.
    """
    rows = []
    for segment, ccys in currencies_of.items():
        sub = lines[lines["CCY"].isin(ccys)]
        for (month, h), g in sub.groupby(["TARGET_MONTH", "H"]):
            row = {"TARGET_MONTH": month, "H": int(h), "SEGMENT": segment, "FORECAST": round(float(g["TOTAL_EUR"].sum()), 2)}
            row.update({part: quadrature(g[part] * g["FX"]) for part in SD_PARTS})
            row["SD_U"] = float(u_eur_sd.get(segment, 0.0))
            row["IND_SD"] = round(float(combine_total_sd(row["SD_A"], quadrature(g["SD_F_TOT"] * g["FX"]), row["SD_U"])), 2)
            rows.append(row)
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)

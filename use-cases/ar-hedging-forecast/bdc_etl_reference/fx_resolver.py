"""Resolve the exchange rate SAP applies, from the rate tables TCURF, TCURR and TCURV.

Pure pandas logic with no database access, so it can be unit-tested on small frames.
The same rule is implemented in the Databricks notebook
``requests/databricks_fx_rates_extract.py`` (validation cell); keep both in step.
See ``docs/fx-rates.md`` section 4 for the rule in words.

Input frames use upper-case SAP column names:

* ``tcurf``: KURST, FCURR, TCURR, EFFECTIVE_DATE (datetime), FFACT, TFACT, ABWCT, ABWGA_DATE (datetime or NaT)
* ``tcurr``: KURST, FCURR, TCURR, EFFECTIVE_DATE (datetime), UKURS
* ``tcurv``: KURST, XINVR ('X' when inversion is allowed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class ResolvedRate:
    """One resolved rate: how many units of the to-currency one unit of the from-currency is worth.

    Attributes:
        effective_rate_type: rate type whose TCURR row was used (after the ABWCT redirect).
        value: to-currency units per 1 from-currency unit, or None when no rate exists.
        valid_from: valid-from date of the TCURR row used, or None.
        method: DIRECT_PAIR, INVERTED_PAIR or MISSING.
    """

    effective_rate_type: str
    value: Optional[float]
    valid_from: Optional[pd.Timestamp]
    method: str


def _latest(frame: pd.DataFrame, day: pd.Timestamp) -> Optional[pd.Series]:
    """Return the row with the latest EFFECTIVE_DATE on or before ``day``, or None."""
    valid = frame[frame["EFFECTIVE_DATE"] <= day]
    if valid.empty:
        return None
    return valid.loc[valid["EFFECTIVE_DATE"].idxmax()]


def _pair(frame: pd.DataFrame, kurst: str, fcurr: str, tcurr: str) -> pd.DataFrame:
    """Rows of one rate type and currency pair."""
    return frame[(frame["KURST"] == kurst) & (frame["FCURR"] == fcurr) & (frame["TCURR"] == tcurr)]


def _ratio(tcurf: pd.DataFrame, kurst: str, fcurr: str, tcurr: str, day: pd.Timestamp) -> Optional[Tuple[float, float]]:
    """Return (FFACT, TFACT) of a rate type for a pair on ``day``; None when missing or zero."""
    row = _latest(_pair(tcurf, kurst, fcurr, tcurr), day)
    if row is None:
        return None
    ffact = pd.to_numeric(row["FFACT"], errors="coerce")
    tfact = pd.to_numeric(row["TFACT"], errors="coerce")
    if pd.isna(ffact) or pd.isna(tfact) or ffact == 0 or tfact == 0:
        return None
    return float(ffact), float(tfact)


def convert_one(ukurs: float, ffact: float, tfact: float) -> float:
    """To-currency units for 1 from-currency unit, from one TCURR rate and the matching TCURF ratios.

    The ratios to pass depend on the sign of UKURS (see :func:`_pair_factor`, which picks them):

    * Positive UKURS = direct quotation, priced in the to-currency. ``ffact`` / ``tfact`` are the
      ratios of the pair itself: FFACT from-units = UKURS x TFACT to-units.
      Example: UKURS 13.38 with ratios 100:1 -> 1 from-unit = 0.1338 to-units.
    * Negative UKURS = indirect quotation, priced in the from-currency: the same number as a
      direct quotation of the REVERSE pair. ``ffact`` / ``tfact`` are then the ratios of the
      reverse pair (FFACT = to-currency units, TFACT = from-currency units):
      FFACT to-units = |UKURS| x TFACT from-units.
      Example (July 2026): CHF -> EUR has UKURS -0.92219; the pair CHF -> EUR has ratios
      100:1 but the reverse pair EUR -> CHF has 1:1, so 1 CHF = 1 / 0.92219 = 1.084375 EUR,
      exactly the rate SAP posted on the invoices. Applying the 100:1 ratio of the pair itself
      would give 0.010844, one hundredth of the real rate.

    Args:
        ukurs: TCURR.UKURS (non-zero).
        ffact: FFACT of the pair (direct quotation) or of the reverse pair (indirect quotation).
        tfact: TFACT of the same TCURF entry.

    Returns:
        The conversion factor.

    Raises:
        ValueError: when ``ukurs`` is zero.
    """
    if ukurs == 0:
        raise ValueError("TCURR.UKURS is zero")
    if ukurs > 0:
        return ukurs * tfact / ffact
    return ffact / (abs(ukurs) * tfact)


def _pair_factor(
    tcurf: pd.DataFrame,
    rate_types: Tuple[str, ...],
    fcurr: str,
    tcurr_ccy: str,
    day: pd.Timestamp,
    ukurs: float,
) -> float:
    """To-currency units per from-currency unit for one TCURR row of the pair ``fcurr -> tcurr_ccy``.

    Picks the TCURF ratios that belong to the quotation: those of the pair for a direct quotation
    (UKURS > 0), those of the reverse pair for an indirect quotation (UKURS < 0). The first rate
    type in ``rate_types`` that has an entry is used; 1:1 when none has.

    Args:
        tcurf: TCURF rows (all rate types).
        rate_types: rate types to try in order (effective type first, then the base type).
        fcurr: from-currency of the TCURR row.
        tcurr_ccy: to-currency of the TCURR row.
        day: translation date.
        ukurs: TCURR.UKURS of the row.

    Returns:
        The conversion factor (see :func:`convert_one`).
    """
    ratio_from, ratio_to = (fcurr, tcurr_ccy) if ukurs > 0 else (tcurr_ccy, fcurr)
    ratio = None
    for kurst in rate_types:
        ratio = _ratio(tcurf, kurst, ratio_from, ratio_to, day)
        if ratio is not None:
            break
    return convert_one(ukurs, *(ratio or (1.0, 1.0)))


def resolve_rate(
    tcurf: pd.DataFrame,
    tcurr: pd.DataFrame,
    inversion_allowed: Dict[str, bool],
    base_rate_type: str,
    fcurr: str,
    tcurr_ccy: str,
    day: pd.Timestamp,
) -> ResolvedRate:
    """Resolve the rate SAP uses to translate ``fcurr`` into ``tcurr_ccy`` on ``day``.

    Steps: TCURF entry of the base type -> ABWCT redirect (if valid on ``day``) -> latest TCURR
    row of the effective type -> its value with the TCURF ratios of the effective type (else of
    the base type, else 1:1), taken from the pair for a direct quotation and from the reverse
    pair for an indirect quotation -> if no row and inversion is allowed for that type, the
    inverted reverse pair.

    Args:
        tcurf: TCURF rows (all rate types).
        tcurr: TCURR rows (all rate types), UKURS numeric.
        inversion_allowed: rate type -> TCURV.XINVR == 'X'.
        base_rate_type: rate type on the documents (normally 'M').
        fcurr: from-currency (document currency).
        tcurr_ccy: to-currency (local currency).
        day: translation date.

    Returns:
        A :class:`ResolvedRate`.
    """
    effective = base_rate_type
    entry = _latest(_pair(tcurf, base_rate_type, fcurr, tcurr_ccy), day)
    if entry is not None:
        alt = entry.get("ABWCT")
        alt_from = entry.get("ABWGA_DATE")
        if isinstance(alt, str) and alt.strip() and (pd.isna(alt_from) or alt_from <= day):
            effective = alt.strip()

    rate_types = (effective, base_rate_type)
    row = _latest(_pair(tcurr, effective, fcurr, tcurr_ccy), day)
    if row is not None:
        value = _pair_factor(tcurf, rate_types, fcurr, tcurr_ccy, day, float(row["UKURS"]))
        return ResolvedRate(effective, value, row["EFFECTIVE_DATE"], "DIRECT_PAIR")

    if inversion_allowed.get(effective, False):
        row = _latest(_pair(tcurr, effective, tcurr_ccy, fcurr), day)
        if row is not None:
            # The row prices the reverse pair; convert it as such, then invert.
            value = 1.0 / _pair_factor(tcurf, rate_types, tcurr_ccy, fcurr, day, float(row["UKURS"]))
            return ResolvedRate(effective, value, row["EFFECTIVE_DATE"], "INVERTED_PAIR")

    return ResolvedRate(effective, None, None, "MISSING")


def monthly_rates(
    tcurf: pd.DataFrame,
    tcurr: pd.DataFrame,
    inversion_allowed: Dict[str, bool],
    base_rate_type: str,
    currencies: Iterable[str],
    local_ccy: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """One rate per currency and month: the rate in force on most days of the month.

    Ties go to the later rate. Months where no day has a rate get LOCAL_PER_UNIT = NaN and
    METHOD = MISSING, so callers can report them.

    Args:
        tcurf, tcurr, inversion_allowed, base_rate_type: see :func:`resolve_rate`.
        currencies: document currencies to resolve.
        local_ccy: local (company) currency.
        start, end: first and last day to resolve (inclusive).

    Returns:
        DataFrame with CCY, LOCAL_CCY, MONTH ('YYYY-MM'), BASE_RATE_TYPE, EFFECTIVE_RATE_TYPE,
        LOCAL_PER_UNIT, VALID_FROM, METHOD, N_DAYS.
    """
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")
    out = []
    for ccy in currencies:
        daily = pd.DataFrame(
            [dict(DAY=d, **resolve_rate(tcurf, tcurr, inversion_allowed, base_rate_type, ccy, local_ccy, d).__dict__)
             for d in days]
        )
        daily["MONTH"] = daily["DAY"].dt.strftime("%Y-%m")
        for month, grp in daily.groupby("MONTH"):
            counts = (
                grp.groupby(["effective_rate_type", "value", "valid_from", "method"], dropna=False)
                .size()
                .reset_index(name="N_DAYS")
            )
            has_rate = counts[counts["value"].notna()]
            pick = has_rate if not has_rate.empty else counts
            top = pick.sort_values(["N_DAYS", "valid_from"], ascending=[False, False]).iloc[0]
            out.append(
                dict(
                    CCY=ccy,
                    LOCAL_CCY=local_ccy,
                    MONTH=month,
                    BASE_RATE_TYPE=base_rate_type,
                    EFFECTIVE_RATE_TYPE=top["effective_rate_type"],
                    LOCAL_PER_UNIT=top["value"],
                    VALID_FROM=top["valid_from"],
                    METHOD=top["method"],
                    N_DAYS=int(top["N_DAYS"]),
                )
            )
    return pd.DataFrame(out)


def document_rate_to_local(kursf: float) -> float:
    """Local-currency units per document-currency unit from ``BKPF.KURSF``.

    ``KURSF < 0`` is an indirect quotation (1 local = |KURSF| document units), so the result is
    1 / |KURSF|; a positive value is already local per document unit.
    """
    if kursf == 0:
        raise ValueError("BKPF.KURSF is zero")
    return 1.0 / abs(kursf) if kursf < 0 else kursf


def monthly_document_rates(doc_rate_counts: pd.DataFrame) -> pd.DataFrame:
    """Most frequent document rate per currency and month.

    Args:
        doc_rate_counts: CCY, LOCAL_CCY, MONTH ('YYYY-MM'), KURSF (float), N_DOCS
            (one row per distinct KURSF value in the month).

    Returns:
        DataFrame with CCY, LOCAL_CCY, MONTH, LOCAL_PER_UNIT, N_DOCS (of the chosen rate),
        N_DOCS_MONTH and SHARE_DOCS (how dominant the chosen rate is).
    """
    if doc_rate_counts.empty:
        return pd.DataFrame(columns=["CCY", "LOCAL_CCY", "MONTH", "LOCAL_PER_UNIT", "N_DOCS", "N_DOCS_MONTH", "SHARE_DOCS"])
    frame = doc_rate_counts[doc_rate_counts["KURSF"] != 0].copy()
    totals = frame.groupby(["CCY", "MONTH"])["N_DOCS"].sum().rename("N_DOCS_MONTH")
    mode = frame.sort_values("N_DOCS", ascending=False).drop_duplicates(["CCY", "MONTH"])
    mode = mode.merge(totals.reset_index(), on=["CCY", "MONTH"])
    mode["LOCAL_PER_UNIT"] = mode["KURSF"].astype(float).map(document_rate_to_local)
    mode["SHARE_DOCS"] = mode["N_DOCS"] / mode["N_DOCS_MONTH"]
    cols = ["CCY", "LOCAL_CCY", "MONTH", "LOCAL_PER_UNIT", "N_DOCS", "N_DOCS_MONTH", "SHARE_DOCS"]
    return mode[cols].sort_values(["CCY", "MONTH"]).reset_index(drop=True)

"""Invoice cohorts of the past and the features of model F, without the answer it has to predict.

A cohort is payer x currency x issue month. Payers below a monthly threshold share one line (``SMALL_CUSTOMER_LINE``). Two
histories are built:
* whole month: all the invoices of each month;
* tail (``min_issue_day = d``): for each month, the invoices a cut-off on day d would not have seen yet.
  They teach the payment curve of the rest of the cut-off month.

Every figure is read as SAP showed it on a date: an invoice counts from its entry, a reversal from its
entry, a payment from the day it was known. A past cohort is described as it looked 1 to 6 months before
it was issued (LEAD_MONTHS), like the cohorts the model has to predict: its own issue day, payment term
and paid share are not among its features.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cohort_rules import assign_cohort_month, original_invoices, pool_small_payers, reversal_dates_of
from .config import ForecastConfig
from .labels import SMALL_CUSTOMER_LINE
from .layer_a import bank_cash_events
from .payment_terms import prepare_payment_terms, term_bucket, term_days_and_lag

KEY: List[str] = ["COHORT_M", "LINE", "WAERS"]
AMOUNTS: List[str] = ["N_INV", "AMOUNT_DC", "AMOUNT_EUR", "DAY_W_SUM"]
CASH_COLUMNS: List[str] = [*KEY, "LAG", "KNOWN_DATE", "CASH_DC", "CASH_LC"]
MIN_CCY_EUR = 100_000.0        # EUR of 6 months a currency needs to have its own rate
MIN_CCY_TERM_EUR = 250_000.0   # EUR of 6 months a currency x term bucket needs to have its own rate
MODEL_F_FEATURES: List[str] = [
    "CUSTOMER_ID",
    "WAERS",
    "LEAD_MONTHS",
    "ZTERM_MAIN",
    "TERM_DAYS",
    "DUE_LAG_NOMINAL",
    "ISSUE_MONTH",
    "TARGET_MONTH",
    "ISSUE_QUARTER_END",
    "TARGET_QUARTER_END",
    "LOG_AMOUNT_EUR",
    "EST_ISSUE_DAY",
    "EST_LOG_N_INV",
    "PAYER_RATE_PREV3",
    "CCY_RATE_PREV6",
    "CCY_TERM_RATE_PREV6",
]
TARGET = "RATE"


@dataclass
class CohortHistory:
    """Monthly aggregates of invoices and bank cash that keep their observation dates.

    Attributes:
        lag_days: days after month end in which an entry still counts for that month.
        min_payer_eur: monthly EUR a payer needs to have its own line.
        line_cohorts: gross cohorts [COHORT_M, LINE, WAERS, N_INV, AMOUNT_DC, AMOUNT_EUR, DAY_W_SUM].
        zterm_monthly: EUR per payment term [COHORT_M, LINE, WAERS, ZTERM, AMOUNT_EUR].
        cash_by_known: bank cash per cohort, months after issue (LAG) and KNOWN_DATE.
        reversed_by_known: reversed invoices per cohort and entry date of the reversal.
        late_by_entry: invoices entered after their month closed, per entry date (tail history only).
        customer_terms: payer -> payment term of the customer master.
        terms: prepared payment terms.
        all_months: cohort months in order.
    """

    lag_days: int
    min_payer_eur: float
    line_cohorts: pd.DataFrame
    zterm_monthly: pd.DataFrame
    cash_by_known: pd.DataFrame
    reversed_by_known: pd.DataFrame
    late_by_entry: pd.DataFrame
    customer_terms: Dict[str, str]
    terms: pd.DataFrame
    all_months: List[pd.Period]
    _rates: Dict[Tuple[pd.Period, int, pd.Timestamp], Tuple] = field(default_factory=dict, repr=False)

    def net_of_reversals(self, cohorts: pd.DataFrame, seen: pd.Timestamp) -> pd.DataFrame:
        """Cohort amounts as SAP showed them on the day ``seen``.

        Args:
            cohorts: rows with COHORT_M, LINE, WAERS and any of the amount columns.
            seen: observation date.

        Returns:
            Copy without the invoices reversed by ``seen`` and without those entered after it.
        """
        ts = pd.Timestamp(seen)
        parts = [
            self.reversed_by_known[self.reversed_by_known["REV_KNOWN"] <= ts],
            self.late_by_entry[self.late_by_entry["ENTRY"] > ts],
        ]
        parts = [p for p in parts if not p.empty]
        if not parts or cohorts.empty:
            return cohorts.copy()
        cols = [c for c in AMOUNTS if c in cohorts.columns]
        less = pd.concat(parts, ignore_index=True).groupby(KEY, as_index=False)[cols].sum()
        out = cohorts.merge(less.rename(columns={c: f"_LESS_{c}" for c in cols}), on=KEY, how="left")
        for c in cols:
            out[c] = (out[c] - out[f"_LESS_{c}"].fillna(0.0)).clip(lower=0.0)
        return out.drop(columns=[f"_LESS_{c}" for c in cols]).set_index(cohorts.index)

    def known_cash(self, months: List[pd.Period], seen: pd.Timestamp) -> pd.DataFrame:
        """Bank cash of the cohorts of ``months`` known by ``seen``.

        Args:
            months: cohort months.
            seen: observation date.

        Returns:
            Rows of ``cash_by_known``.
        """
        c = self.cash_by_known
        return c[c["COHORT_M"].isin(months) & c["KNOWN_DATE"].notna() & (c["KNOWN_DATE"] <= pd.Timestamp(seen))]

    def _estimates(self, asof: pd.Period, seen: pd.Timestamp) -> Dict[str, Dict[Any, Any]]:
        """Usual issue day, number of invoices and payment term per payer and per currency.

        Args:
            asof: last cohort month used.
            seen: observation date.

        Returns:
            Dictionaries keyed by (line, currency) or currency.
        """
        est: Dict[str, Dict[Any, Any]] = {k: {} for k in ("payer_day", "ccy_day", "payer_ninv", "ccy_ninv", "payer_zt", "ccy_zt")}
        inv = self.net_of_reversals(self.line_cohorts[self.line_cohorts["COHORT_M"] <= asof], seen)
        inv6 = inv[inv["COHORT_M"] >= asof - 5]
        if not inv6.empty:
            for name, by in (("payer", ["LINE", "WAERS"]), ("ccy", "WAERS")):
                g = inv6.groupby(by)[["DAY_W_SUM", "AMOUNT_EUR"]].sum()
                est[f"{name}_day"] = (g["DAY_W_SUM"] / g["AMOUNT_EUR"].where(g["AMOUNT_EUR"] > 0)).to_dict()
                est[f"{name}_ninv"] = inv6.groupby(by)["N_INV"].mean().to_dict()
        zt = self.zterm_monthly
        zt12 = zt[(zt["COHORT_M"] <= asof) & (zt["COHORT_M"] >= asof - 11)]
        if not zt12.empty:
            for name, by in (("payer_zt", ["LINE", "WAERS"]), ("ccy_zt", ["WAERS"])):
                main = (
                    zt12.groupby([*by, "ZTERM"], as_index=False)["AMOUNT_EUR"].sum()
                    .sort_values([*by, "AMOUNT_EUR", "ZTERM"], ascending=[True] * len(by) + [False, True])
                    .drop_duplicates(by, keep="first")
                )
                keys = zip(main["LINE"], main["WAERS"]) if len(by) == 2 else main["WAERS"]
                est[name] = dict(zip(keys, main["ZTERM"]))
        return est

    def term_of(self, line: str, currency: str, est: Dict[str, Dict[Any, Any]], default: str) -> str:
        """Payment term of a line: its invoices, the customer master, its currency, or ``default``."""
        own = est["payer_zt"].get((line, currency)) or (self.customer_terms.get(line) if line != SMALL_CUSTOMER_LINE else None)
        return own or est["ccy_zt"].get(currency, default)

    def _realized(self, months: List[pd.Period], lag_j: int, seen: pd.Timestamp) -> pd.DataFrame:
        """Cohorts of ``months`` with the cash received ``lag_j`` months after issue, known by ``seen``."""
        base = self.line_cohorts[self.line_cohorts["COHORT_M"].isin(months)][[*KEY, "AMOUNT_DC", "AMOUNT_EUR"]]
        out = self.net_of_reversals(base, seen)
        cash = self.known_cash(months, seen)
        cash = cash[cash["LAG"] == lag_j]
        if cash.empty:
            return out.assign(CASH_DC=0.0, CASH_LC=0.0)
        out = out.merge(cash.groupby(KEY, as_index=False)[["CASH_DC", "CASH_LC"]].sum(), on=KEY, how="left")
        out[["CASH_DC", "CASH_LC"]] = out[["CASH_DC", "CASH_LC"]].astype(float).fillna(0.0)
        return out

    def rates_at(self, asof: pd.Period, lag_j: int, max_known: pd.Timestamp) -> Tuple[Dict, Dict, Dict, float, Dict]:
        """Past paid shares ``lag_j`` months after issue, as known at the end of month ``asof``.

        Args:
            asof: month whose end is the observation date.
            lag_j: months after issue.
            max_known: observation date that is never exceeded.

        Returns:
            (per payer and currency over 3 months, per currency over 6, per currency and term bucket
            over 6, over everything, estimates of ``_estimates``). Cohorts enter only when month
            ``m + lag_j`` ended before ``asof``.
        """
        key = (asof, int(lag_j), pd.Timestamp(max_known))
        if key in self._rates:
            return self._rates[key]
        seen = min(asof.end_time.normalize() + pd.Timedelta(days=self.lag_days), pd.Timestamp(max_known))
        mature = [m for m in self.all_months if m <= asof - 1 - lag_j]
        est = self._estimates(asof, seen)

        r3 = self._realized(mature[-3:], lag_j, seen)
        g3 = r3.groupby(["LINE", "WAERS"])[["CASH_DC", "AMOUNT_DC"]].sum()
        payer_prev3 = (g3["CASH_DC"] / g3["AMOUNT_DC"].where(g3["AMOUNT_DC"] > 0)).clip(0.0, 1.0).to_dict()

        r6 = self._realized(mature[-6:], lag_j, seen).reset_index(drop=True)
        if r6.empty:
            result = (payer_prev3, {}, {}, np.nan, est)
        else:
            # Every currency in EUR; cash of cohorts that are fully reversed counts too, as booked.
            all_cash = self.known_cash(mature[-6:], seen)
            cash_eur = float(all_cash.loc[all_cash["LAG"] == lag_j, "CASH_LC"].sum())
            total_eur = float(r6["AMOUNT_EUR"].sum())
            overall = float(np.clip(cash_eur / total_eur, 0.0, 1.0)) if total_eur > 0 else 0.0
            terms = [self.term_of(ln, wr, est, "") for ln, wr in zip(r6["LINE"], r6["WAERS"])]
            days = [est["payer_day"].get((ln, wr), est["ccy_day"].get(wr, 15.0)) for ln, wr in zip(r6["LINE"], r6["WAERS"])]
            term_days, _ = term_days_and_lag(r6["COHORT_M"], pd.Series(days), pd.Series(terms), self.terms)
            r6["TERM_BUCKET"] = term_bucket(term_days)
            result = (
                payer_prev3,
                _pooled_rate(r6, ["WAERS"], MIN_CCY_EUR),
                _pooled_rate(r6, ["WAERS", "TERM_BUCKET"], MIN_CCY_TERM_EUR),
                overall,
                est,
            )
        self._rates[key] = result
        return result


def _pooled_rate(rows: pd.DataFrame, by: List[str], min_eur: float) -> Dict[Any, float]:
    """Paid share per group, for the groups with at least ``min_eur`` invoiced."""
    g = rows.groupby(by[0] if len(by) == 1 else by)[["CASH_DC", "AMOUNT_DC", "AMOUNT_EUR"]].sum()
    rate = (g["CASH_DC"] / g["AMOUNT_DC"].where(g["AMOUNT_DC"] > 0)).clip(0.0, 1.0)
    return rate.where(g["AMOUNT_EUR"] >= min_eur).dropna().to_dict()


def _sums(frame: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    """Number of invoices and amounts per group."""
    return frame.groupby(by, as_index=False).agg(
        N_INV=("ROOT_INVOICE_KEY", "size"), AMOUNT_DC=("WRBTR", "sum"), AMOUNT_EUR=("DMBTR", "sum"), DAY_W_SUM=("DAY_W", "sum")
    )


def build_cohort_history(
    roots: pd.DataFrame,
    events: pd.DataFrame,
    *,
    customer_terms: Optional[pd.DataFrame] = None,
    payment_terms: Optional[pd.DataFrame] = None,
    min_payer_eur: float = 100_000.0,
    max_lag: int = 5,
    min_issue_day: Optional[int] = None,
    lag_days: int = 0,
) -> CohortHistory:
    """Aggregate invoices and bank payments into a ``CohortHistory``.

    Args:
        roots: ``ARCF_DP_INVOICE`` rows.
        events: payment events.
        customer_terms: customer master terms [KUNNR, ZTERM].
        payment_terms: ``ARCF_DP_PAYMENT_TERMS`` rows with SAP names.
        min_payer_eur: monthly EUR a payer needs to have its own line.
        max_lag: last month after issue that is kept.
        min_issue_day: None = whole months; a day d = only the invoices a cut-off on day d would not
            have seen (posted or entered after it). The threshold still looks at the whole month.
        lag_days: days after month end in which an entry still counts for that month.

    Returns:
        The history.
    """
    w = original_invoices(roots)[["ROOT_INVOICE_KEY", "KUNNR", "WAERS", "WRBTR", "DMBTR", "BUDAT", "CPUDT", "ZTERM"]].copy()
    for col in ("BUDAT", "CPUDT"):
        w[col] = pd.to_datetime(w[col])
    for col in ("WRBTR", "DMBTR"):
        w[col] = pd.to_numeric(w[col], errors="coerce").fillna(0.0)
    w["KUNNR"] = w["KUNNR"].astype(str).str.strip()
    w["WAERS"] = w["WAERS"].astype(str).str.strip().str.upper()
    w["ZTERM"] = w["ZTERM"].fillna("").astype(str).str.strip()
    w["DAY_W"] = w["BUDAT"].dt.day.astype(float) * w["DMBTR"]
    w["REV_KNOWN"] = reversal_dates_of(w["ROOT_INVOICE_KEY"], events)
    posting_month = w["BUDAT"].dt.to_period("M")
    is_tail = min_issue_day is not None
    w["COHORT_M"] = posting_month if is_tail else assign_cohort_month(w["BUDAT"], w["CPUDT"], lag_days)
    month_end = w["COHORT_M"].dt.end_time.dt.normalize() + pd.Timedelta(days=int(lag_days))
    w["LATE_ENTRY"] = w["CPUDT"] > month_end
    # The threshold uses the payer's whole month; in a tail history only what was entered by month end,
    # so that a line is known when its month closes.
    pool_base = w[~w["LATE_ENTRY"]] if is_tail else w
    payer_month_eur = pool_base.groupby(["COHORT_M", "KUNNR"])["DMBTR"].sum().rename("PAYER_MONTH_EUR").reset_index()
    if is_tail:
        days_in_month = w["BUDAT"].dt.days_in_month
        cut = posting_month.dt.start_time + pd.to_timedelta(np.minimum(int(min_issue_day), days_in_month) - 1, unit="D")
        w = w[(w["BUDAT"] > cut) | (w["CPUDT"] > cut)].copy()

    raw = _sums(w, ["COHORT_M", "KUNNR", "WAERS"])
    month_total = raw.merge(payer_month_eur, on=["COHORT_M", "KUNNR"], how="left")["PAYER_MONTH_EUR"].fillna(0.0).to_numpy()
    raw["LINE"] = np.where((raw["KUNNR"] == SMALL_CUSTOMER_LINE) | (month_total < float(min_payer_eur)), SMALL_CUSTOMER_LINE, raw["KUNNR"])
    lines = raw.groupby(KEY, as_index=False)[AMOUNTS].sum()
    w = w.merge(raw[["COHORT_M", "KUNNR", "WAERS", "LINE"]], on=["COHORT_M", "KUNNR", "WAERS"], how="left")

    with_term = w[(w["ZTERM"] != "") & ~w["LATE_ENTRY"]]
    return CohortHistory(
        lag_days=int(lag_days),
        min_payer_eur=float(min_payer_eur),
        line_cohorts=lines,
        zterm_monthly=with_term.groupby([*KEY, "ZTERM"], as_index=False)["DMBTR"].sum().rename(columns={"DMBTR": "AMOUNT_EUR"}),
        cash_by_known=_cash_by_known(w, events, max_lag),
        reversed_by_known=_sums(w[w["REV_KNOWN"].notna()], [*KEY, "REV_KNOWN"]),
        late_by_entry=_sums(w[w["LATE_ENTRY"]].assign(ENTRY=lambda d: d["CPUDT"]), [*KEY, "ENTRY"]),
        customer_terms=_customer_terms(customer_terms),
        terms=prepare_payment_terms(payment_terms),
        all_months=sorted(lines["COHORT_M"].unique().tolist()),
    )


def _cash_by_known(invoices: pd.DataFrame, events: pd.DataFrame, max_lag: int) -> pd.DataFrame:
    """Bank cash per cohort, months after issue and day it was known.

    Args:
        invoices: invoices with COHORT_M, LINE, WAERS.
        events: payment events.
        max_lag: last month after issue that is kept.

    Returns:
        DataFrame ``CASH_COLUMNS``.
    """
    cash = bank_cash_events(events) if events is not None and not events.empty else pd.DataFrame()
    if cash.empty or invoices.empty:
        return pd.DataFrame(columns=CASH_COLUMNS)
    cash = cash[["ROOT_INVOICE_KEY", "EVENT_DATE", "KNOWN_DATE", "PAID_AMOUNT_DC", "PAID_AMOUNT_LC"]]
    cash = cash.merge(invoices[["ROOT_INVOICE_KEY", *KEY]], on="ROOT_INVOICE_KEY", how="inner")
    cash["KNOWN_DATE"] = pd.to_datetime(cash["KNOWN_DATE"])
    paid_month = pd.to_datetime(cash["EVENT_DATE"]).dt.to_period("M")
    cash["LAG"] = paid_month.astype("int64") - cash["COHORT_M"].astype("int64")
    cash = cash[cash["LAG"].between(0, int(max_lag))]
    return cash.groupby([*KEY, "LAG", "KNOWN_DATE"], as_index=False, dropna=False).agg(
        CASH_DC=("PAID_AMOUNT_DC", "sum"), CASH_LC=("PAID_AMOUNT_LC", "sum")
    )


def _customer_terms(master: Optional[pd.DataFrame]) -> Dict[str, str]:
    """Payer -> payment term of the customer master (empty terms are left out)."""
    if master is None or master.empty:
        return {}
    m = master.rename(columns=lambda c: str(c).upper())
    terms = m["ZTERM"].fillna("").astype(str).str.strip()
    payers = m["KUNNR"].astype(str).str.strip()
    return dict(zip(payers[terms != ""], terms[terms != ""]))


def _lead_months(month: pd.Period, line: str, currency: str, max_lead: int) -> int:
    """Months between 1 and ``max_lead`` from which a past cohort is described, fixed per cohort."""
    if max_lead <= 1:
        return 1
    return 1 + zlib.crc32(f"{month}|{line}|{currency}".encode("utf-8")) % max_lead


def attach_features(
    rows: pd.DataFrame, history: CohortHistory, asof: pd.Period, lag_j: int, max_known: pd.Timestamp
) -> pd.DataFrame:
    """Features of cohorts as they looked at the end of month ``asof``.

    Args:
        rows: cohorts with COHORT_M, LINE, WAERS, AMOUNT_EUR.
        history: cohort history.
        asof: observation month, before the issue month of the cohorts.
        lag_j: months after issue the model predicts.
        max_known: observation date that is never exceeded.

    Returns:
        ``rows`` with ``MODEL_F_FEATURES``.
    """
    out = rows.copy().reset_index(drop=True)
    if out.empty:
        for c in MODEL_F_FEATURES:
            out[c] = pd.Series(dtype="object" if c in ("CUSTOMER_ID", "WAERS", "ZTERM_MAIN") else "float64")
        return out
    payer3, ccy6, term6, overall, est = history.rates_at(asof, lag_j, max_known)
    pairs = list(zip(out["LINE"].astype(str), out["WAERS"].astype(str)))
    issue, target = out["COHORT_M"], out["COHORT_M"] + int(lag_j)
    out["CUSTOMER_ID"] = np.where(out["LINE"] == SMALL_CUSTOMER_LINE, SMALL_CUSTOMER_LINE, "cust-" + out["LINE"].astype(str))
    out["LEAD_MONTHS"] = (issue.astype("int64") - int(asof.ordinal)).astype(int)
    out["ZTERM_MAIN"] = [history.term_of(ln, wr, est, "UNK") for ln, wr in pairs]
    out["EST_ISSUE_DAY"] = np.asarray([est["payer_day"].get(p, est["ccy_day"].get(p[1], 15.0)) for p in pairs], dtype=float)
    n_inv = np.asarray([est["payer_ninv"].get(p, est["ccy_ninv"].get(p[1], 1.0)) for p in pairs], dtype=float)
    out["EST_LOG_N_INV"] = np.log10(np.clip(n_inv, 1.0, None))
    term_days, due_lag = term_days_and_lag(issue, out["EST_ISSUE_DAY"], out["ZTERM_MAIN"], history.terms)
    out["TERM_DAYS"], out["DUE_LAG_NOMINAL"] = term_days.to_numpy(dtype=float), due_lag.to_numpy(dtype=float)
    out["ISSUE_MONTH"], out["TARGET_MONTH"] = issue.dt.month.astype(int), target.dt.month.astype(int)
    for name in ("ISSUE", "TARGET"):
        out[f"{name}_QUARTER_END"] = out[f"{name}_MONTH"].isin([3, 6, 9, 12]).astype(int)
    out["LOG_AMOUNT_EUR"] = np.log10(np.clip(out["AMOUNT_EUR"].to_numpy(dtype=float), 1.0, None))
    out["PAYER_RATE_PREV3"] = np.asarray([payer3.get(p, np.nan) for p in pairs], dtype=float)
    ccy_rate = [ccy6.get(p[1], overall) for p in pairs]
    out["CCY_RATE_PREV6"] = np.asarray(ccy_rate, dtype=float)
    buckets = term_bucket(out["TERM_DAYS"])
    out["CCY_TERM_RATE_PREV6"] = np.asarray(
        [term6.get((p[1], b), r) for p, b, r in zip(pairs, buckets, ccy_rate)], dtype=float
    )
    return out


def context_labels(
    history: CohortHistory, months: List[pd.Period], lag_j: int, seen: pd.Timestamp, last_paid_month: pd.Period
) -> pd.DataFrame:
    """Paid share ``lag_j`` months after issue of past cohorts, known by ``seen``.

    Args:
        history: cohort history.
        months: cohort months.
        lag_j: months after issue.
        seen: observation date.
        last_paid_month: payments of later months are ignored.

    Returns:
        DataFrame [COHORT_M, LINE, WAERS, AMOUNT_DC, AMOUNT_EUR, CASH_DC, RATE]. Shares are between 0 and
        1; a cohort whose payments add up to more than its amount is scaled down.
    """
    base = history.line_cohorts[history.line_cohorts["COHORT_M"].isin(months)][[*KEY, "AMOUNT_DC", "AMOUNT_EUR"]]
    base = history.net_of_reversals(base, seen)
    base = base[base["AMOUNT_DC"] > 0].reset_index(drop=True)
    if base.empty:
        return base.assign(CASH_DC=pd.Series(dtype=float), **{TARGET: pd.Series(dtype=float)})
    cash = history.known_cash(months, seen)
    paid_month = cash["COHORT_M"].astype("int64") + cash["LAG"].astype("int64")
    cash = cash[paid_month <= int(last_paid_month.ordinal)]
    if cash.empty:
        return base.assign(CASH_DC=0.0, **{TARGET: 0.0})
    by_lag = cash.groupby([*KEY, "LAG"], as_index=False)["CASH_DC"].sum()
    total = by_lag.groupby(KEY, as_index=False)["CASH_DC"].sum().rename(columns={"CASH_DC": "TOTAL_CASH_DC"})
    out = base.merge(by_lag[by_lag["LAG"] == lag_j][[*KEY, "CASH_DC"]], on=KEY, how="left").merge(total, on=KEY, how="left")
    out["CASH_DC"] = out["CASH_DC"].fillna(0.0)
    share = (out["CASH_DC"] / out["AMOUNT_DC"]).clip(0.0, 1.0)
    total_share = (out["TOTAL_CASH_DC"].fillna(0.0) / out["AMOUNT_DC"]).to_numpy()
    scale = np.where(total_share > 1.0, 1.0 / np.where(total_share > 1.0, total_share, 1.0), 1.0)
    out[TARGET] = (share * scale).clip(0.0, 1.0)
    return out.drop(columns=["TOTAL_CASH_DC"]).reset_index(drop=True)


def build_cohort_features(
    history: CohortHistory, query_cohorts: pd.DataFrame, t0: pd.Timestamp, lag_j: int, config: ForecastConfig
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Context and query tables of SAP-RPT-1 for one month after issue.

    Args:
        history: cohort history.
        query_cohorts: cohorts to predict [COHORT_M, LINE, WAERS, AMOUNT_DC, AMOUNT_EUR], already pooled.
        t0: last day of the month before the cut-off month.
        lag_j: months after issue.
        config: forecasting configuration.

    Returns:
        (context with RATE, query). Context cohorts carry between 1 and ``6 - lag_j`` lead months.
    """
    ts, t0_p = pd.Timestamp(t0), pd.Period(t0, "M")
    seen = ts + pd.Timedelta(days=history.lag_days)
    months = [m for m in history.all_months if m <= t0_p - 1 - lag_j][-int(config.model_f_ctx_months) :]
    labels = context_labels(history, months, lag_j, min(seen, ts), t0_p)
    max_lead = max(1, int(config.model_f_max_lag) + 1 - int(lag_j))
    leads = [_lead_months(m, ln, wr, max_lead) for m, ln, wr in zip(labels["COHORT_M"], labels["LINE"], labels["WAERS"])]
    asof = [m - k for m, k in zip(labels["COHORT_M"], leads)]
    parts = [
        attach_features(group.drop(columns="_ASOF"), history, month, lag_j, ts)
        for month, group in labels.assign(_ASOF=asof).groupby("_ASOF", sort=True)
    ]
    context = pd.concat(parts, ignore_index=True) if parts else attach_features(labels, history, t0_p, lag_j, ts)
    return context, attach_features(query_cohorts, history, t0_p, lag_j, ts)

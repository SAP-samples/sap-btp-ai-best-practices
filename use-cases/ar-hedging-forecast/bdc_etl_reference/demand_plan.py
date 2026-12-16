"""SAP BW demand plan (Dynamic List Display ``.txt`` or ``.csv``) -> ``ARCF_DP_DEMAND_PLAN``.

Supports:
1. Raw SAP BW "Dynamic List Display" ``.txt`` exports (pipe ``|`` or tab-delimited, 2-line wrapped).
2. Converted SAP BW ``.csv`` exports carrying the ``ROFO / AOP Version`` header.
3. Canonical flat ``.csv`` files with ``SNAPSHOT_DATE``, ``PLAN_VERSION``, ``SALES_ORG``,
   ``PLAN_MONTH`` (or ``TARGET_MONTH``), ``PLAN_LC`` (or ``PLAN_VALUE_LC``), and ``CURRENCY``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from .config import EtlConfig

LIST_COLUMN_MAP: dict[str, str] = {
    "ROFO / AOP Version": "PLAN_VERSION",
    "Calendar Day": "TARGET_DAY",
    "Company code": "COMPANY_CODE",
    "Sales Organization": "SALES_ORG",
    "Plant": "PLANT",
    "Customer Planning Gr": "PLANNING_GROUP",
    "Material": "MATERIAL",
    "Distribution Channel": "DIST_CHANNEL",
    "Division": "DIVISION",
    "InfoProviders": "SOURCE_PROVIDER",
    "Quantity": "PLAN_QTY",
    "Period Value LC": "PLAN_VALUE_LC",
    "Local Curr": "CURRENCY",
    "Timestamp": "LOAD_TS",
}

_HEADER_MARKER = "ROFO / AOP Version"
_PREFIXED_KEYS = ("COMPANY_CODE", "SALES_ORG", "PLANT", "PLANNING_GROUP", "MATERIAL", "DIST_CHANNEL", "DIVISION")
DP_PLAN_COLUMNS = [
    "PLAN_ID", "COMPANY_CODE", "SNAPSHOT_DATE", "PLAN_VERSION",
    "SALES_ORG", "PLAN_MONTH", "PLAN_LC", "CURRENCY",
]


def _dedupe(names: Iterable[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}.{seen[n]}")
        else:
            seen[n] = 0
            out.append(n)
    return out


def parse_sap_list_text(text: str) -> tuple[pd.DataFrame, str]:
    """Parse an SAP BW Dynamic List Display text export (pipe or tab layout, 2-line wrapped)."""
    lines = text.replace("\r\n", "\n").split("\n")
    try:
        hi = next(i for i, line in enumerate(lines) if _HEADER_MARKER in line)
    except StopIteration as exc:
        raise ValueError(f"no header line with '{_HEADER_MARKER}' found") from exc

    rows: list[list[str]] = []
    if lines[hi].startswith("|"):
        layout = "pipe"
        names = [h.strip() for h in (lines[hi] + lines[hi + 1]).split("|")]
        keep = [i for i, n in enumerate(names) if n]
        i = hi + 2
        while i < len(lines):
            line = lines[i]
            if line.startswith("|") and not line.startswith("|-") and i + 1 < len(lines):
                parts = (line + lines[i + 1]).split("|")
                rows.append([parts[k].strip() if k < len(parts) else "" for k in keep])
                i += 2
            else:
                i += 1
    else:
        layout = "tab"
        h1, h2 = lines[hi].split("\t"), lines[hi + 1].split("\t")
        names = [h.strip() for h in h1] + [h.strip() for h in h2]
        n1 = len(h1)
        keep = [i for i, n in enumerate(names) if n]
        i = hi + 2
        while i < len(lines):
            line = lines[i]
            if line.startswith("\t") and line.strip() and i + 1 < len(lines):
                first = line.split("\t")
                second = lines[i + 1].split("\t")
                if len(first) != n1:
                    raise ValueError(f"line {i}: first part has {len(first)} cells, header has {n1}")
                parts = first + second + [""] * max(0, len(h2) - len(second))
                rows.append([parts[k].strip() if k < len(parts) else "" for k in keep])
                i += 2
            else:
                i += 1
    cols = _dedupe(names[k] for k in keep)
    return pd.DataFrame(rows, columns=cols), layout


def parse_sap_amount(values: pd.Series) -> pd.Series:
    """Parse SAP numbers (supports both ``1,234.00-`` trailing minus and ``-1234.00``)."""
    s = values.astype(str).str.replace(",", "", regex=False).str.strip()
    trailing_minus = s.str.endswith("-")
    s = s.str.rstrip("-")
    num = pd.to_numeric(s.replace({"": None, "nan": None, "None": None}), errors="coerce")
    return num.where(~trailing_minus, -num)


def _strip_prefix(values: pd.Series, prefix: str) -> pd.Series:
    s = values.fillna("").astype(str).str.strip()
    if not prefix:
        return s
    return s.str.replace(f"^{re.escape(prefix)}", "", regex=True)


def _parse_target_day(values: pd.Series) -> pd.Series:
    s = values.fillna("").astype(str).str.strip()
    out = pd.to_datetime(s, format="%d.%m.%Y", errors="coerce")
    rest = out.isna() & (s != "")
    if rest.any():
        out.loc[rest] = pd.to_datetime(s[rest], format="%Y-%m-%d", errors="coerce")
    return out


def normalize_bw_plan(raw: pd.DataFrame, source_file: str, config: EtlConfig) -> pd.DataFrame:
    """Normalize a raw SAP BW plan table to generic snapshot-month-sales_org rows."""
    missing = [c for c in LIST_COLUMN_MAP if c not in raw.columns]
    if missing:
        raise ValueError(f"{source_file}: missing plan columns {missing}")
    df = raw[list(LIST_COLUMN_MAP)].rename(columns=LIST_COLUMN_MAP).copy()

    df["SOURCE_PROVIDER"] = df["SOURCE_PROVIDER"].fillna("").astype(str).str.strip()
    if config.demand_plan_providers:
        df = df[df["SOURCE_PROVIDER"].isin(config.demand_plan_providers)].copy()
    if df.empty:
        return pd.DataFrame(columns=["SNAPSHOT_DATE", "PLAN_VERSION", "COMPANY_CODE", "SALES_ORG", "PLAN_MONTH", "PLAN_LC", "CURRENCY", "SOURCE_FILE"])

    df["PLAN_VERSION"] = df["PLAN_VERSION"].fillna("").astype(str).str.strip()
    for col in _PREFIXED_KEYS:
        df[col] = _strip_prefix(df[col], config.demand_plan_key_prefix)
    df["COMPANY_CODE"] = df["COMPANY_CODE"].str.upper()
    df["SALES_ORG"] = df["SALES_ORG"].str.upper()
    df["CURRENCY"] = df["CURRENCY"].fillna("").astype(str).str.strip().str.upper()
    df["PLAN_LC"] = parse_sap_amount(df["PLAN_VALUE_LC"]).fillna(0.0)
    df["PLAN_MONTH"] = _parse_target_day(df["TARGET_DAY"]).dt.strftime("%Y-%m")

    load_ts = pd.to_datetime(df["LOAD_TS"].astype(str).str.strip(), format="%Y%m%d%H%M%S", errors="coerce")
    snap_ts = load_ts.groupby(df["PLAN_VERSION"]).transform("min")
    df["SNAPSHOT_DATE"] = snap_ts.dt.strftime("%Y-%m-%d")
    df["SOURCE_FILE"] = source_file
    if df["PLAN_MONTH"].isna().any() or df["SNAPSHOT_DATE"].isna().any():
        raise ValueError(f"{source_file}: unparseable Calendar Day or Timestamp values")
    return df[["SNAPSHOT_DATE", "PLAN_VERSION", "COMPANY_CODE", "SALES_ORG", "PLAN_MONTH", "PLAN_LC", "CURRENCY", "SOURCE_FILE"]].reset_index(drop=True)


def _normalize_canonical_plan_csv(raw: pd.DataFrame, source_file: str, config: EtlConfig) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [c.strip().upper() for c in df.columns]
    month_col = "PLAN_MONTH" if "PLAN_MONTH" in df.columns else "TARGET_MONTH"
    val_col = "PLAN_LC" if "PLAN_LC" in df.columns else ("PLAN_VALUE_LC" if "PLAN_VALUE_LC" in df.columns else "PLAN_EUR")
    co_series = (
        _strip_prefix(df["COMPANY_CODE"], config.demand_plan_key_prefix).str.upper()
        if "COMPANY_CODE" in df.columns
        else pd.Series(config.company_code.strip().upper(), index=df.index)
    )
    out = pd.DataFrame(
        {
            "SNAPSHOT_DATE": pd.to_datetime(df["SNAPSHOT_DATE"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "PLAN_VERSION": df.get("PLAN_VERSION", pd.Series("900", index=df.index)).fillna("900").astype(str).str.strip(),
            "COMPANY_CODE": co_series,
            "SALES_ORG": _strip_prefix(df["SALES_ORG"], config.demand_plan_key_prefix).str.upper(),
            "PLAN_MONTH": df[month_col].astype(str).str.strip().str[:7],
            "PLAN_LC": parse_sap_amount(df[val_col]).fillna(0.0),
            "CURRENCY": df.get("CURRENCY", pd.Series(config.local_ccy, index=df.index)).fillna(config.local_ccy).astype(str).str.strip().str.upper(),
            "SOURCE_FILE": source_file,
        }
    )
    return out.dropna(subset=["SNAPSHOT_DATE", "PLAN_MONTH"]).reset_index(drop=True)


def _is_canonical_plan_header(header_line: str) -> bool:
    cols = {c.strip().strip('"').upper() for c in header_line.split(",")}
    return "SNAPSHOT_DATE" in cols and "SALES_ORG" in cols and bool(cols & {"PLAN_MONTH", "TARGET_MONTH"})


def find_plan_files(folder: Path) -> list[Path]:
    """Discover SAP BW plan exports (``.csv`` or ``.txt``) or canonical plan CSVs under ``folder``."""
    root = Path(folder)
    if not root.exists():
        return []
    if root.is_file():
        return [root]

    # Prefer CSV files if present, otherwise fall back to raw SAP list .txt files.
    csv_hits: list[Path] = []
    txt_hits: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf == ".csv":
            try:
                with p.open("r", encoding="utf-8", errors="replace") as fh:
                    header = fh.readline()
            except OSError:
                continue
            if _HEADER_MARKER in header or _is_canonical_plan_header(header):
                csv_hits.append(p)
        elif suf == ".txt":
            try:
                with p.open("r", encoding="latin-1", errors="replace") as fh:
                    sample = fh.read(4096)
            except OSError:
                continue
            if _HEADER_MARKER in sample:
                txt_hits.append(p)
    return csv_hits if csv_hits else txt_hits


def read_plan_file(path: Path, config: EtlConfig) -> pd.DataFrame:
    """Read one plan export (SAP BW ``.txt``/``.csv`` or canonical ``.csv``)."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        raw, _ = parse_sap_list_text(path.read_text(encoding="latin-1"))
        return normalize_bw_plan(raw, path.name, config)

    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if _HEADER_MARKER in raw.columns:
        return normalize_bw_plan(raw, path.name, config)
    return _normalize_canonical_plan_csv(raw, path.name, config)


def build_demand_plan_data_product(
    forecast_dir: Optional[Path],
    config: EtlConfig,
) -> pd.DataFrame:
    """Load all demand plan snapshots under ``forecast_dir`` and aggregate to ``ARCF_DP_DEMAND_PLAN``."""
    if forecast_dir is None or not Path(forecast_dir).exists():
        return pd.DataFrame(columns=DP_PLAN_COLUMNS)

    files = find_plan_files(Path(forecast_dir))
    if not files:
        return pd.DataFrame(columns=DP_PLAN_COLUMNS)

    iterator: Iterable[Path] = files
    if config.progress and len(files) > 1:
        from tqdm import tqdm

        iterator = tqdm(files, desc="Demand plan files", unit="file")

    parts = [read_plan_file(p, config) for p in iterator]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=DP_PLAN_COLUMNS)

    df = pd.concat(parts, ignore_index=True)
    co = config.company_code.strip().upper()
    if "COMPANY_CODE" in df.columns:
        has_co = df["COMPANY_CODE"].astype(str).str.strip().str.upper() == co
        if has_co.any():
            df = df[has_co].copy()
        else:
            df["COMPANY_CODE"] = co

    if config.demand_plan_version:
        df = df[df["PLAN_VERSION"] == str(config.demand_plan_version).strip()].copy()
    if df.empty:
        return pd.DataFrame(columns=DP_PLAN_COLUMNS)

    # Deduplicate snapshots appearing in multiple files: keep first file alphabetically.
    first_file = df.groupby(["SNAPSHOT_DATE", "PLAN_VERSION"])["SOURCE_FILE"].transform("min")
    df = df[df["SOURCE_FILE"] == first_file].copy()

    agg = df.groupby(
        ["COMPANY_CODE", "SNAPSHOT_DATE", "PLAN_VERSION", "SALES_ORG", "PLAN_MONTH", "CURRENCY"],
        as_index=False,
    )["PLAN_LC"].sum()
    agg["PLAN_LC"] = agg["PLAN_LC"].round(2)
    agg = agg.sort_values(["SNAPSHOT_DATE", "PLAN_VERSION", "SALES_ORG", "PLAN_MONTH"]).reset_index(drop=True)
    agg["PLAN_ID"] = [
        f"{co}|{r.SNAPSHOT_DATE}|{r.PLAN_VERSION}|{r.SALES_ORG}|{r.PLAN_MONTH}|{r.CURRENCY}"
        for r in agg.itertuples(index=False)
    ]
    return agg[DP_PLAN_COLUMNS]


def plan_load_messages(plan: pd.DataFrame, config: EtlConfig) -> list[str]:
    """Plain messages about a loaded sales plan, so that a wrong load is seen before it is used.

    Args:
        plan: ``build_demand_plan_data_product`` output.
        config: ETL configuration.

    Returns:
        A warning when no provider filter is set (the same plan may come from several providers and
        would be added up twice) and the total of each snapshot and version.
    """
    messages: list[str] = []
    if plan.empty:
        return messages
    if not config.demand_plan_providers:
        messages.append("WARNING: no --plan-providers filter: plans of every provider are added up.")
    totals = plan.groupby(["SNAPSHOT_DATE", "PLAN_VERSION", "CURRENCY"])["PLAN_LC"].sum()
    messages += [f"Plan {day} version {ver}: {total:,.0f} {ccy}" for (day, ver, ccy), total in totals.items()]
    return messages

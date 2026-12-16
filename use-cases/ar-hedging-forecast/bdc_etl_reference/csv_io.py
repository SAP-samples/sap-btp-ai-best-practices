"""SAP CSV reading: DuckDB when it is installed, pandas otherwise, with the same filters."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional, Set, Tuple

import pandas as pd

from .row_filters import Where, pandas_mask, where_columns, where_sql

try:
    import duckdb as _duckdb
except ImportError:
    _duckdb = None

DUCKDB_CSV_OPTS = "all_varchar=true, header=true, quote='\"', escape='\\'"


def log_step(message: str) -> None:
    """Print a timestamped status line immediately (unbuffered)."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {message}", flush=True)


def duckdb_available() -> bool:
    """Return True when DuckDB is available for fast parallel CSV reading."""
    return _duckdb is not None


def norm_id(series: pd.Series, width: int) -> pd.Series:
    """Zero-pad non-empty SAP numeric document/partner identifiers to ``width``."""
    raw = series.fillna("").astype(str).str.strip()
    return raw.where(raw == "", raw.str.zfill(width))


def parse_sap_date(series: pd.Series) -> pd.Series:
    """Parse SAP ``YYYYMMDD`` or ISO ``YYYY-MM-DD`` dates into ``datetime64[ns]``."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    cleaned = series.fillna("").astype(str).str.strip()
    cleaned = cleaned.where(~cleaned.isin(["", "00000000", "NaT", "None", "nan"]), None)
    dt = pd.to_datetime(cleaned, format="%Y%m%d", errors="coerce")
    rem = cleaned.notna() & dt.isna()
    if rem.any():
        dt.loc[rem] = pd.to_datetime(cleaned.loc[rem], errors="coerce")
    return dt


def empty_to_none(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize empty/whitespace-only strings to ``None`` (matching DuckDB ``all_varchar``)."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or pd.api.types.is_string_dtype(out[col]):
            s = out[col].astype(object)
            mask = s.isna() | (s.astype(str).str.strip() == "")
            out[col] = s.where(~mask, None)
    return out


def find_table_file(base_dir: Path, table_name: str) -> Optional[Path]:
    """Locate a raw SAP table CSV (``.csv.gz`` or ``.csv``) under ``base_dir``."""
    base = Path(base_dir)
    upper = table_name.upper()
    lower = table_name.lower()
    candidates = (
        base / upper / f"{upper}.csv.gz",
        base / upper / f"{upper}.csv",
        base / lower / f"{lower}.csv.gz",
        base / lower / f"{lower}.csv",
        base / f"{upper}.csv.gz",
        base / f"{upper}.csv",
        base / f"{lower}.csv.gz",
        base / f"{lower}.csv",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def read_sap_csv(
    path: Path,
    usecols: Optional[Set[str]] = None,
    chunksize: Optional[int] = None,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    """Read a Spark-exported SAP CSV with backslash-escaped quotes as strings.

    Column names are uppercased on return (or on each yielded chunk).
    """
    wanted = {c.upper() for c in usecols} if usecols else None
    kw = dict(
        dtype=str,
        escapechar="\\",
        keep_default_na=False,
        low_memory=False,
        usecols=(lambda c: c.strip().upper() in wanted) if wanted else None,
    )
    if chunksize is not None:
        def _iter() -> Iterator[pd.DataFrame]:
            for ch in pd.read_csv(path, chunksize=chunksize, **kw):
                ch.columns = [c.strip().upper() for c in ch.columns]
                yield ch

        return _iter()

    df = pd.read_csv(path, **kw)
    df.columns = [c.strip().upper() for c in df.columns]
    return df


def _read_with_duckdb(
    path: Path,
    *,
    usecols: Optional[Set[str]] = None,
    company_code: Optional[str] = None,
    where: Where = (),
    in_filter: Optional[Tuple[str, Set[str], int]] = None,
    as_none: bool = True,
) -> pd.DataFrame:
    """Fast parallel DuckDB CSV reader with column projection and predicate pushdown."""
    assert _duckdb is not None
    con = _duckdb.connect()
    try:
        posix = path.as_posix().replace("'", "''")
        src = f"read_csv('{posix}', {DUCKDB_CSV_OPTS})"
        raw_cols = [d[0] for d in con.execute(f"SELECT * FROM {src} LIMIT 0").description]
        col_map = {c.strip().upper(): c for c in raw_cols}

        if usecols:
            selected = [(u, col_map[u]) for u in sorted(c.upper() for c in usecols) if u in col_map]
        else:
            selected = [(c.strip().upper(), c) for c in raw_cols]

        if not selected:
            return pd.DataFrame(columns=sorted(usecols) if usecols else [])

        if as_none:
            proj = ", ".join(f'NULLIF(trim(t."{orig}"), \'\') AS "{up}"' for up, orig in selected)
        else:
            proj = ", ".join(f'COALESCE(t."{orig}", \'\') AS "{up}"' for up, orig in selected)

        clauses: list[str] = []
        join_sql = ""
        if company_code and "BUKRS" in col_map:
            co = company_code.strip().upper().replace("'", "''")
            clauses.append(f'upper(trim(t."{col_map["BUKRS"]}")) = \'{co}\'')

        if where:
            clauses.append(where_sql(where, {up: f't."{orig}"' for up, orig in col_map.items()}))

        if in_filter is not None:
            col_upper, values, zfill_width = in_filter
            if not values:
                return pd.DataFrame(columns=[up for up, _ in selected])
            if col_upper.upper() in col_map:
                orig_col = col_map[col_upper.upper()]
                key_df = pd.DataFrame({"_K": list(values)})
                con.register("_filter_keys", key_df)
                if zfill_width > 0:
                    lhs = f'lpad(trim(t."{orig_col}"), {int(zfill_width)}, \'0\')'
                else:
                    lhs = f'trim(t."{orig_col}")'
                join_sql = f" INNER JOIN _filter_keys _fk ON {lhs} = _fk._K"

        where_part = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT {proj} FROM {src} AS t{join_sql}{where_part}"
        df = con.execute(sql).df()
        df.columns = [c.strip().upper() for c in df.columns]
        if as_none:
            # Convert pandas NA/NaN in object/string columns uniformly to None
            for col in df.columns:
                if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                    s = df[col].astype(object)
                    df[col] = s.where(s.notna(), None)
        else:
            for col in df.columns:
                df[col] = df[col].fillna("").astype(str)
        return df
    finally:
        con.close()


def read_sap_table_filtered(
    base_dir: Path,
    table_name: str,
    *,
    usecols: Optional[Set[str]] = None,
    company_code: Optional[str] = None,
    where: Where = (),
    in_filter: Optional[Tuple[str, Set[str], int]] = None,
    chunksize: int = 500_000,
    as_none: bool = True,
) -> pd.DataFrame:
    """Read a raw SAP CSV with DuckDB, or with pandas in blocks and the same filters.

    When DuckDB cannot read a file the reason is logged and pandas reads it.

    Args:
        base_dir: folder containing ``<TABLE>/<TABLE>.csv`` or ``<TABLE>.csv``.
        table_name: SAP table name (e.g. ``BSAD``).
        usecols: optional set of uppercase column names to project.
        company_code: optional ``BUKRS`` filter.
        where: optional row filter (see ``row_filters.py``).
        in_filter: optional ``(col_upper, set_of_values, zfill_width)`` semi-join filter.
        chunksize: pandas block size.
        as_none: True converts empty strings to ``None``; False keeps ``""``.

    Returns:
        Rows as text.
    """
    path = find_table_file(base_dir, table_name)
    if path is None:
        return pd.DataFrame(columns=sorted(usecols) if usecols else [])

    if _duckdb is not None:
        try:
            return _read_with_duckdb(path, usecols=usecols, company_code=company_code, where=where, in_filter=in_filter, as_none=as_none)
        except _duckdb.Error as exc:
            log_step(f"  DuckDB could not read {path.name}, pandas reads it: {str(exc).splitlines()[0]}")

    co = company_code.strip().upper() if company_code else None
    # The columns of the filters are read too, even when they are not returned.
    filter_cols = where_columns(where) | ({"BUKRS"} if co else set()) | ({in_filter[0].upper()} if in_filter else set())
    read_cols = set(usecols) | filter_cols if usecols else None
    parts: list[pd.DataFrame] = []
    for ch in read_sap_csv(path, usecols=read_cols, chunksize=chunksize):
        if co and "BUKRS" in ch.columns:
            ch = ch[ch["BUKRS"].str.strip().str.upper() == co]
        if where and not ch.empty:
            ch = ch[pandas_mask(where, ch)]
        if in_filter is not None and not ch.empty:
            fcol, fvals, zwidth = in_filter
            if fcol.upper() in ch.columns:
                vals = norm_id(ch[fcol.upper()], zwidth) if zwidth > 0 else ch[fcol.upper()].str.strip()
                ch = ch[vals.isin(fvals)]
        if not ch.empty:
            parts.append(ch[[c for c in ch.columns if usecols is None or c in {u.upper() for u in usecols}]])
    if not parts:
        return pd.DataFrame(columns=sorted(usecols) if usecols else [])
    df = pd.concat(parts, ignore_index=True)
    return empty_to_none(df) if as_none else df

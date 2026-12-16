"""Full SD point-in-time ETL: sales-org enrichment, invoice-order links, and CDPOS open-order snapshots.

Produces:
* Enriched ``SALES_ORG``, ``SOLD_TO``, ``DIST_CHANNEL``, ``DIVISION`` on ``ARCF_DP_INVOICE``
  (via ``BKPF.AWKEY -> VBRK``).
* ``ARCF_DP_INVOICE_ORDER_LINK`` (via ``BKPF.AWKEY -> VBRP(AUBEL, AUPOS)``, weighted by
  ``VBRP.NETWR + VBRP.MWSBP``).
* ``ARCF_DP_OPEN_ORDER_SNAPSHOT`` reconstructed strictly as-of each cut-off date ``t0`` in
  ``ARCF_DP_CYCLE_CALENDAR``, using ``CDHDR``/``CDPOS`` rollback (``VBAK``, ``VBAP``, ``VBKD``,
  ``VBEP``), exact Layer-A billing subtraction (``VBFA(C -> M/N)``), and delivered-not-invoiced
  detection (``VBFA(C -> J) -> LIKP.WADAT_IST``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import time
from typing import Optional

import numpy as np
import pandas as pd

from .config import EtlConfig
from .csv_io import find_table_file, log_step, norm_id, parse_sap_date, read_sap_csv, read_sap_table_filtered
from .row_filters import any_of, one_of

NO_SALES_ORG = "NONE"


def _layer_a_mask(
    budat: pd.Series,
    cpudt: pd.Series,
    t0: date | pd.Timestamp,
    lag_days: int = 5,
    fallback_date: Optional[pd.Series] = None,
) -> pd.Series:
    ts = pd.Timestamp(t0)
    seen = ts + pd.Timedelta(days=int(lag_days))
    b = pd.to_datetime(budat)
    in_a = (b <= ts) & (pd.to_datetime(cpudt) <= seen)
    if fallback_date is not None:
        in_a = in_a | (b.isna() & (pd.to_datetime(fallback_date) <= ts))
    return in_a


def _split_root_key(keys: pd.Series) -> pd.DataFrame:
    parts = keys.astype(str).str.split("-", expand=True)
    if parts.shape[1] < 3:
        return pd.DataFrame(columns=["ROOT_INVOICE_KEY", "GJAHR", "BELNR"])
    return pd.DataFrame(
        {
            "ROOT_INVOICE_KEY": keys.astype(str).to_numpy(),
            "GJAHR": parts[1].astype(str).str.strip().to_numpy(),
            "BELNR": norm_id(parts[2], 10).to_numpy(),
        }
    )


def map_invoices_to_sales_orgs(
    roots: pd.DataFrame,
    bkpf: pd.DataFrame,
    vbrk: pd.DataFrame,
) -> pd.DataFrame:
    """Attach billing document and sales area (``SALES_ORG``, ``DIST_CHANNEL``, ``DIVISION``, ``SOLD_TO``)."""
    out_cols = ["ROOT_INVOICE_KEY", "BILLING_DOC", "SALES_ORG", "DIST_CHANNEL", "DIVISION", "SOLD_TO"]
    if roots.empty or bkpf.empty or vbrk.empty:
        return pd.DataFrame(columns=out_cols)

    keys = _split_root_key(roots["ROOT_INVOICE_KEY"]).drop_duplicates("ROOT_INVOICE_KEY")
    if keys.empty:
        return pd.DataFrame(columns=out_cols)

    bk = bkpf[["BELNR", "GJAHR", "AWKEY"]].copy()
    bk["BELNR"] = norm_id(bk["BELNR"], 10)
    bk["GJAHR"] = bk["GJAHR"].astype(str).str.strip()
    bk["BILLING_DOC"] = bk["AWKEY"].fillna("").astype(str).str.strip().str[:10]
    m = keys.merge(
        bk.drop_duplicates(["BELNR", "GJAHR"])[["BELNR", "GJAHR", "BILLING_DOC"]],
        on=["BELNR", "GJAHR"],
        how="left",
    )

    vb = vbrk.copy()
    vb.columns = [c.upper() for c in vb.columns]
    for col in ("VBELN", "VKORG", "VTWEG", "SPART", "KUNAG"):
        if col not in vb.columns:
            vb[col] = ""
    vb = vb.rename(
        columns={
            "VBELN": "BILLING_DOC",
            "VKORG": "SALES_ORG",
            "VTWEG": "DIST_CHANNEL",
            "SPART": "DIVISION",
            "KUNAG": "SOLD_TO",
        }
    )[["BILLING_DOC", "SALES_ORG", "DIST_CHANNEL", "DIVISION", "SOLD_TO"]].copy()
    vb["BILLING_DOC"] = norm_id(vb["BILLING_DOC"], 10)
    for col in ("SALES_ORG", "DIST_CHANNEL", "DIVISION"):
        vb[col] = vb[col].fillna("").astype(str).str.strip().str.upper()
    vb["SOLD_TO"] = norm_id(vb["SOLD_TO"], 10)

    m["BILLING_DOC"] = m["BILLING_DOC"].fillna("").astype(str).str.strip()
    m["BILLING_DOC"] = norm_id(m["BILLING_DOC"], 10)
    m = m.merge(vb.drop_duplicates("BILLING_DOC"), on="BILLING_DOC", how="left")
    m["SALES_ORG"] = m["SALES_ORG"].fillna("").replace("", NO_SALES_ORG)
    for col in ("DIST_CHANNEL", "DIVISION", "SOLD_TO"):
        m[col] = m[col].fillna("")
    return m[out_cols].reset_index(drop=True)


def enrich_invoices_with_sales_orgs(
    extract_dir: Path,
    dp_invoice: pd.DataFrame,
    bkpf_headers: Optional[pd.DataFrame] = None,
    company_code: Optional[str] = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Enrich ``dp_invoice`` with ``SALES_ORG``, ``SOLD_TO``, ``DIST_CHANNEL``, ``DIVISION`` from ``BKPF + VBRK``."""
    if dp_invoice.empty:
        return dp_invoice

    vbrk_path = find_table_file(extract_dir, "VBRK")
    if vbrk_path is None:
        return dp_invoice

    t0 = time.monotonic()
    if bkpf_headers is not None and not bkpf_headers.empty and "AWKEY" in bkpf_headers.columns:
        bkpf = bkpf_headers[["BELNR", "GJAHR", "AWKEY"]].copy()
    else:
        bkpf = read_sap_table_filtered(
            extract_dir,
            "BKPF",
            usecols={"BUKRS", "BELNR", "GJAHR", "AWKEY"},
            company_code=company_code,
            as_none=False,
        )
        if bkpf.empty:
            return dp_invoice

    vbrk = read_sap_table_filtered(
        extract_dir,
        "VBRK",
        usecols={"VBELN", "VKORG", "VTWEG", "SPART", "KUNAG"},
        as_none=False,
    )
    orgs = map_invoices_to_sales_orgs(dp_invoice, bkpf, vbrk)
    if progress:
        log_step(f"  enriched invoices with VBRK sales orgs: {len(orgs):,} roots ({time.monotonic() - t0:.1f}s)")
    if orgs.empty:
        return dp_invoice

    out = dp_invoice.drop(columns=["SALES_ORG", "SOLD_TO", "DIST_CHANNEL", "DIVISION"], errors="ignore").merge(
        orgs[["ROOT_INVOICE_KEY", "SALES_ORG", "SOLD_TO", "DIST_CHANNEL", "DIVISION"]],
        on="ROOT_INVOICE_KEY",
        how="left",
    )
    out["SALES_ORG"] = out["SALES_ORG"].fillna("").replace("", NO_SALES_ORG)
    for col in ("SOLD_TO", "DIST_CHANNEL", "DIVISION"):
        out[col] = out[col].fillna("")
    return out


@dataclass
class OrderHistory:
    """Normalized SAP SD + FI billing history for leak-free open-order reconstruction."""

    items: pd.DataFrame
    vbep: pd.DataFrame
    vbfa_billing: pd.DataFrame
    vbfa_delivery: pd.DataFrame
    cdpos: pd.DataFrame
    invoice_order_links: pd.DataFrame
    fx_invoices: pd.DataFrame


def prepare_cdpos(cdpos: Optional[pd.DataFrame], cdhdr: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Normalize and sort ``CDPOS`` (+ optional ``CDHDR``) with parsed ``VBELN/POSNR/ETENR`` keys."""
    cols = [
        "VBELN", "POSNR", "ETENR", "TABNAME", "TABKEY", "FNAME", "CHNGIND",
        "VALUE_OLD", "VALUE_NEW", "UDATE_DT", "UTIME", "CHANGENR",
    ]
    if cdpos is None or cdpos.empty:
        return pd.DataFrame(columns=cols)

    p = cdpos.copy()
    p.columns = [c.upper() for c in p.columns]
    if cdhdr is not None and not cdhdr.empty and "UDATE_DT" not in p.columns and "UDATE" not in p.columns:
        h = cdhdr.copy()
        h.columns = [c.upper() for c in h.columns]
        h["OBJ_S"] = norm_id(h["OBJECTID"], 10)
        h["CHANGENR"] = h["CHANGENR"].astype(str).str.strip()
        if "UTIME" not in h.columns:
            h["UTIME"] = "000000"
        p["OBJ_S"] = norm_id(p["OBJECTID"], 10)
        p["CHANGENR"] = p["CHANGENR"].astype(str).str.strip()
        p = p.merge(
            h[["OBJ_S", "CHANGENR", "UDATE", "UTIME"]].drop_duplicates(["OBJ_S", "CHANGENR"]),
            on=["OBJ_S", "CHANGENR"],
            how="inner",
        )
    if p.empty:
        return pd.DataFrame(columns=cols)

    if "UDATE_DT" not in p.columns:
        p["UDATE_DT"] = parse_sap_date(p["UDATE"])
    else:
        p["UDATE_DT"] = pd.to_datetime(p["UDATE_DT"])
    for col, default in (("UTIME", "000000"), ("CHANGENR", "0"), ("VALUE_OLD", ""), ("VALUE_NEW", ""), ("CHNGIND", "U")):
        if col not in p.columns:
            p[col] = default

    p["TABNAME"] = p["TABNAME"].astype(str).str.strip().str.upper()
    p["FNAME"] = p["FNAME"].astype(str).str.strip().str.upper()
    p["CHNGIND"] = p["CHNGIND"].astype(str).str.strip().str.upper()
    p["TABKEY"] = p["TABKEY"].fillna("").astype(str).str.strip()
    p["VALUE_OLD"] = p["VALUE_OLD"].fillna("").astype(str).str.strip()
    p["VALUE_NEW"] = p["VALUE_NEW"].fillna("").astype(str).str.strip()

    if "VBELN" not in p.columns:
        tk = p["TABKEY"]
        obj_fallback = norm_id(p["OBJECTID"], 10) if "OBJECTID" in p.columns else pd.Series("", index=p.index)
        p["VBELN"] = np.where(tk.str.len() >= 13, tk.str[3:13], obj_fallback)
    else:
        p["VBELN"] = norm_id(p["VBELN"], 10)

    if "POSNR" not in p.columns:
        tk = p["TABKEY"]
        p["POSNR"] = np.where(
            p["TABNAME"].isin(["VBAP", "VBKD", "VBEP"]) & (tk.str.len() >= 19),
            tk.str[13:19],
            "",
        )
    else:
        p["POSNR"] = norm_id(p["POSNR"], 6)

    if "ETENR" not in p.columns:
        tk = p["TABKEY"]
        p["ETENR"] = np.where((p["TABNAME"] == "VBEP") & (tk.str.len() >= 23), tk.str[19:23], "")
    else:
        p["ETENR"] = norm_id(p["ETENR"], 4)

    p = p.dropna(subset=["UDATE_DT"]).sort_values(["UDATE_DT", "UTIME", "CHANGENR"], kind="mergesort").reset_index(drop=True)
    return p[cols]


def allocate_invoice_order_links(
    roots: pd.DataFrame,
    bkpf_rv: pd.DataFrame,
    vbrp_path_or_df: Path | pd.DataFrame | None,
    eligible_orders: set[str],
    company_code: str,
) -> pd.DataFrame:
    """Compute proportional ``ARCF_DP_INVOICE_ORDER_LINK`` via ``BKPF.AWKEY -> VBRP(AUBEL, AUPOS)``."""
    cols = ["LINK_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "ORDER_ID", "ITEM_NO", "ALLOC_SHARE"]
    if roots is None or roots.empty or bkpf_rv is None or bkpf_rv.empty or vbrp_path_or_df is None:
        return pd.DataFrame(columns=cols)

    w = roots.copy()
    if "ITEM_ROLE" in w.columns:
        w = w[w["ITEM_ROLE"].astype(str).str.upper() == "ROOT"].copy()
    if w.empty:
        return pd.DataFrame(columns=cols)

    keys = _split_root_key(w["ROOT_INVOICE_KEY"]).drop_duplicates("ROOT_INVOICE_KEY")
    bk = bkpf_rv[["BELNR_S", "GJAHR", "AWKEY_10"]].drop_duplicates(["BELNR_S", "GJAHR"])
    w_key = keys.merge(bk, left_on=["BELNR", "GJAHR"], right_on=["BELNR_S", "GJAHR"], how="left")
    w_key["AWKEY_10"] = w_key["AWKEY_10"].fillna("").astype(str).str.strip()
    w_key["AWKEY_10"] = norm_id(w_key["AWKEY_10"], 10)
    matched_vbelns = set(w_key.loc[w_key["AWKEY_10"] != "", "AWKEY_10"].unique())
    if not matched_vbelns:
        return pd.DataFrame(columns=cols)

    v_parts: list[pd.DataFrame] = []
    if isinstance(vbrp_path_or_df, Path):
        if vbrp_path_or_df.exists():
            sub = read_sap_table_filtered(
                vbrp_path_or_df.parent.parent if vbrp_path_or_df.parent.name.upper() == "VBRP" else vbrp_path_or_df.parent,
                "VBRP",
                usecols={"VBELN", "AUBEL", "AUPOS", "NETWR", "MWSBP"},
                in_filter=("VBELN", matched_vbelns, 10),
                as_none=False,
            )
            if not sub.empty:
                sub["BILL_VBELN"] = norm_id(sub["VBELN"], 10)
                sub["VBELN"] = norm_id(sub["AUBEL"], 10)
                sub["POSNR"] = norm_id(sub["AUPOS"], 6)
                sub["GROSS"] = (
                    pd.to_numeric(sub["NETWR"], errors="coerce").fillna(0.0)
                    + pd.to_numeric(sub.get("MWSBP", 0.0), errors="coerce").fillna(0.0)
                )
                v_parts.append(sub[["BILL_VBELN", "VBELN", "POSNR", "GROSS"]])
    elif not vbrp_path_or_df.empty:
        sub = vbrp_path_or_df.copy()
        sub.columns = [c.upper() for c in sub.columns]
        sub["BILL_VBELN"] = norm_id(sub["VBELN"], 10)
        sub = sub[sub["BILL_VBELN"].isin(matched_vbelns)].copy()
        if not sub.empty:
            sub["VBELN"] = norm_id(sub["AUBEL"], 10)
            sub["POSNR"] = norm_id(sub["AUPOS"], 6)
            sub["GROSS"] = (
                pd.to_numeric(sub["NETWR"], errors="coerce").fillna(0.0)
                + pd.to_numeric(sub.get("MWSBP", 0.0), errors="coerce").fillna(0.0)
            )
            v_parts.append(sub[["BILL_VBELN", "VBELN", "POSNR", "GROSS"]])

    if not v_parts:
        return pd.DataFrame(columns=cols)

    vbrp = pd.concat(v_parts, ignore_index=True)
    is_elig = vbrp["VBELN"].isin(eligible_orders)
    vbrp["VBELN"] = np.where(is_elig, vbrp["VBELN"], "")
    vbrp["POSNR"] = np.where(is_elig, vbrp["POSNR"], "")
    vbrp_agg = vbrp.groupby(["BILL_VBELN", "VBELN", "POSNR"], as_index=False)["GROSS"].sum()
    tot_g = vbrp_agg.groupby("BILL_VBELN")["GROSS"].transform("sum")
    cnt_g = vbrp_agg.groupby("BILL_VBELN")["GROSS"].transform("size")
    vbrp_agg["ALLOC_SHARE"] = np.where(tot_g.abs() > 1e-9, vbrp_agg["GROSS"] / tot_g, 1.0 / cnt_g)
    vbrp_agg = vbrp_agg[vbrp_agg["VBELN"] != ""].copy()
    if vbrp_agg.empty:
        return pd.DataFrame(columns=cols)

    merged = w_key[["ROOT_INVOICE_KEY", "AWKEY_10"]].merge(
        vbrp_agg[["BILL_VBELN", "VBELN", "POSNR", "ALLOC_SHARE"]],
        left_on="AWKEY_10",
        right_on="BILL_VBELN",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=cols)

    co = company_code.strip().upper()
    merged = merged.groupby(["ROOT_INVOICE_KEY", "VBELN", "POSNR"], as_index=False)["ALLOC_SHARE"].sum()
    merged["COMPANY_CODE"] = co
    merged["ORDER_ID"] = merged["VBELN"]
    merged["ITEM_NO"] = merged["POSNR"]
    merged["LINK_ID"] = [f"{co}-LN-{i:08d}" for i in range(len(merged))]
    return merged[cols].reset_index(drop=True)


def build_order_history_from_frames(
    vbak: pd.DataFrame,
    vbap: pd.DataFrame,
    vbpa: Optional[pd.DataFrame],
    vbkd: Optional[pd.DataFrame],
    vbep: Optional[pd.DataFrame],
    vbfa: Optional[pd.DataFrame],
    likp: Optional[pd.DataFrame],
    bkpf: Optional[pd.DataFrame],
    roots: pd.DataFrame,
    vbrp: Path | pd.DataFrame | None,
    *,
    company_code: str,
    cdpos: Optional[pd.DataFrame] = None,
    cdhdr: Optional[pd.DataFrame] = None,
    kna1: Optional[pd.DataFrame] = None,
    order_types: tuple[str, ...],
) -> OrderHistory:
    """Assemble normalized ``OrderHistory`` from raw SAP SD frames."""
    ak = vbak.copy()
    ak.columns = [c.upper() for c in ak.columns]
    if ak.empty:
        return OrderHistory(
            items=pd.DataFrame(),
            vbep=pd.DataFrame(),
            vbfa_billing=pd.DataFrame(),
            vbfa_delivery=pd.DataFrame(),
            cdpos=pd.DataFrame(),
            invoice_order_links=pd.DataFrame(
                columns=["LINK_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "ORDER_ID", "ITEM_NO", "ALLOC_SHARE"]
            ),
            fx_invoices=pd.DataFrame(columns=["BUDAT", "CPUDT", "WAERS", "WRBTR", "DMBTR"]),
        )

    ak["VBTYP"] = ak["VBTYP"].astype(str).str.strip().str.upper()
    ak["AUART"] = ak["AUART"].astype(str).str.strip().str.upper()
    ot_upper = {t.strip().upper() for t in order_types}
    ak = ak[(ak["VBTYP"] == "C") & (ak["AUART"].isin(ot_upper))].copy()
    ak["VBELN"] = norm_id(ak["VBELN"], 10)
    ak["ERDAT_DT"] = parse_sap_date(ak["ERDAT"])
    ak["VDATU_DT"] = parse_sap_date(ak["VDATU"]) if "VDATU" in ak.columns else pd.NaT
    ak["WAERK"] = ak["WAERK"].astype(str).str.strip().str.upper()
    ak["VKORG"] = ak["VKORG"].astype(str).str.strip().str.upper() if "VKORG" in ak.columns else ""
    ak["LIFSK"] = ak["LIFSK"].fillna("").astype(str).str.strip() if "LIFSK" in ak.columns else ""
    ak["FAKSK"] = ak["FAKSK"].fillna("").astype(str).str.strip() if "FAKSK" in ak.columns else ""
    ak["SOLD_TO"] = norm_id(ak["KUNNR"], 10) if "KUNNR" in ak.columns else ""

    # Header Payer (VBPA PARVW = 'RG', POSNR = '000000')
    if vbpa is not None and not vbpa.empty:
        pa = vbpa.copy()
        pa.columns = [c.upper() for c in pa.columns]
        pa["VBELN"] = norm_id(pa["VBELN"], 10)
        pa["PARVW"] = pa["PARVW"].astype(str).str.strip().str.upper()
        if "POSNR" in pa.columns:
            pa["POSNR"] = norm_id(pa["POSNR"], 6)
            pa = pa[(pa["PARVW"] == "RG") & (pa["POSNR"].isin(["000000", ""]))]
        else:
            pa = pa[pa["PARVW"] == "RG"]
        pa = pa.drop_duplicates("VBELN")[["VBELN", "KUNNR"]].rename(columns={"KUNNR": "PAYER"})
        pa["PAYER"] = norm_id(pa["PAYER"], 10)
        ak = ak.merge(pa, on="VBELN", how="left")
        ak["PAYER"] = ak["PAYER"].fillna(ak["SOLD_TO"])
    else:
        ak["PAYER"] = ak["SOLD_TO"]

    # Exclude intercompany payers (KNA1.VBUND non-empty)
    if kna1 is not None and not kna1.empty:
        k1 = kna1.copy()
        k1.columns = [c.upper() for c in k1.columns]
        if "VBUND" in k1.columns:
            k1["KUNNR_S"] = norm_id(k1["KUNNR"], 10)
            ic_payers = set(k1.loc[k1["VBUND"].fillna("").astype(str).str.strip() != "", "KUNNR_S"])
            if ic_payers:
                ak = ak[~ak["PAYER"].isin(ic_payers)].copy()

    # Header ZTERM (VBKD POSNR = '000000')
    if vbkd is not None and not vbkd.empty:
        kd = vbkd.copy()
        kd.columns = [c.upper() for c in kd.columns]
        kd["VBELN"] = norm_id(kd["VBELN"], 10)
        if "POSNR" in kd.columns:
            kd["POSNR"] = norm_id(kd["POSNR"], 6)
            kd = kd[kd["POSNR"].isin(["000000", ""])]
        kd = kd.drop_duplicates("VBELN")[["VBELN", "ZTERM"]]
        kd["ZTERM"] = kd["ZTERM"].fillna("").astype(str).str.strip()
        ak = ak.merge(kd, on="VBELN", how="left")
        ak["ZTERM"] = ak["ZTERM"].fillna("")
    else:
        ak["ZTERM"] = ""

    elig_orders = set(ak["VBELN"].unique())

    ap = vbap.copy()
    ap.columns = [c.upper() for c in ap.columns]
    ap["VBELN"] = norm_id(ap["VBELN"], 10)
    ap = ap[ap["VBELN"].isin(elig_orders)].copy()
    ap["POSNR"] = norm_id(ap["POSNR"], 6)
    ap["KWMENG"] = pd.to_numeric(ap["KWMENG"], errors="coerce").fillna(0.0)
    ap["NETWR"] = pd.to_numeric(ap["NETWR"], errors="coerce").fillna(0.0)
    ap["MWSBP"] = pd.to_numeric(ap["MWSBP"], errors="coerce").fillna(0.0) if "MWSBP" in ap.columns else 0.0
    ap["GROSS_DC"] = ap["NETWR"] + ap["MWSBP"]
    ap["ABGRU"] = ap["ABGRU"].fillna("").astype(str).str.strip() if "ABGRU" in ap.columns else ""
    ap["FAKSP"] = ap["FAKSP"].fillna("").astype(str).str.strip() if "FAKSP" in ap.columns else ""
    ap["ITEM_ERDAT_DT"] = parse_sap_date(ap["ERDAT"]) if "ERDAT" in ap.columns else pd.NaT

    items = ap[
        ["VBELN", "POSNR", "KWMENG", "NETWR", "MWSBP", "GROSS_DC", "ABGRU", "FAKSP", "ITEM_ERDAT_DT"]
    ].merge(
        ak[["VBELN", "ERDAT_DT", "VDATU_DT", "PAYER", "WAERK", "AUART", "VKORG", "LIFSK", "FAKSK", "ZTERM"]],
        on="VBELN",
        how="inner",
    )
    items["ITEM_CREATED_DT"] = items["ITEM_ERDAT_DT"].fillna(items["ERDAT_DT"])
    items = items[(items["KWMENG"] > 0.0) & (items["GROSS_DC"] > 0.0)].drop(columns=["ITEM_ERDAT_DT"]).reset_index(drop=True)

    # VBEP schedule lines
    if vbep is not None and not vbep.empty:
        ep = vbep.copy()
        ep.columns = [c.upper() for c in ep.columns]
        ep["VBELN"] = norm_id(ep["VBELN"], 10)
        ep = ep[ep["VBELN"].isin(elig_orders)].copy()
        ep["POSNR"] = norm_id(ep["POSNR"], 6)
        ep["ETENR"] = norm_id(ep["ETENR"], 4)
        ep["EDATU_DT"] = parse_sap_date(ep["EDATU"])
        ep["WMENG"] = pd.to_numeric(ep["WMENG"], errors="coerce").fillna(0.0) if "WMENG" in ep.columns else 0.0
        ep["BMENG"] = pd.to_numeric(ep["BMENG"], errors="coerce").fillna(0.0) if "BMENG" in ep.columns else 0.0
        ep["LIFSP"] = ep["LIFSP"].fillna("").astype(str).str.strip() if "LIFSP" in ep.columns else ""
        ep = ep[["VBELN", "POSNR", "ETENR", "EDATU_DT", "WMENG", "BMENG", "LIFSP"]].reset_index(drop=True)
    else:
        ep = pd.DataFrame(columns=["VBELN", "POSNR", "ETENR", "EDATU_DT", "WMENG", "BMENG", "LIFSP"])

    # BKPF RV date map
    if bkpf is not None and not bkpf.empty:
        bk = bkpf.copy()
        bk.columns = [c.upper() for c in bk.columns]
        if "BLART" in bk.columns:
            bk = bk[bk["BLART"].astype(str).str.strip().str.upper() == "RV"].copy()
        bk["AWKEY_10"] = norm_id(bk["AWKEY"].fillna("").astype(str).str.strip().str[:10], 10)
        bk["BUDAT_DT"] = parse_sap_date(bk["BUDAT"])
        bk["CPUDT_DT"] = parse_sap_date(bk["CPUDT"])
        if "BELNR" in bk.columns and "GJAHR" in bk.columns:
            bk["BELNR_S"] = norm_id(bk["BELNR"], 10)
            bk["GJAHR"] = bk["GJAHR"].astype(str).str.strip()
        bk_awkey = bk.groupby("AWKEY_10", as_index=False).agg(
            BUDAT_DT=("BUDAT_DT", "min"),
            CPUDT_DT=("CPUDT_DT", "min"),
        )
    else:
        bk = pd.DataFrame(columns=["BELNR_S", "GJAHR", "AWKEY_10", "BUDAT_DT", "CPUDT_DT"])
        bk_awkey = pd.DataFrame(columns=["AWKEY_10", "BUDAT_DT", "CPUDT_DT"])

    # VBFA billing (M/N) and deliveries (J -> LIKP.WADAT_IST)
    if vbfa is not None and not vbfa.empty:
        vf = vbfa.copy()
        vf.columns = [c.upper() for c in vf.columns]
        vf["VBTYP_V"] = vf["VBTYP_V"].astype(str).str.strip().str.upper()
        vf["VBTYP_N"] = vf["VBTYP_N"].astype(str).str.strip().str.upper()
        vf = vf[(vf["VBTYP_V"] == "C") & (vf["VBTYP_N"].isin(["M", "N", "J"]))].copy()
        vf["DOC_S"] = norm_id(vf["VBELN"], 10)
        vf["VBELN"] = norm_id(vf["VBELV"], 10)
        vf = vf[vf["VBELN"].isin(elig_orders)].copy()
        vf["POSNR"] = norm_id(vf["POSNV"], 6)
        vf["RFMNG"] = pd.to_numeric(vf["RFMNG"], errors="coerce").fillna(0.0)
        vf["VF_ERDAT"] = parse_sap_date(vf["ERDAT"]) if "ERDAT" in vf.columns else pd.NaT

        vf_mn = vf[vf["VBTYP_N"].isin(["M", "N"])].merge(
            bk_awkey, left_on="DOC_S", right_on="AWKEY_10", how="left"
        )
        vf_mn["SIGN"] = np.where(vf_mn["VBTYP_N"] == "N", -1.0, 1.0)
        vf_mn["NET_QTY"] = vf_mn["RFMNG"] * vf_mn["SIGN"]
        vbfa_billing = vf_mn[
            ["VBELN", "POSNR", "DOC_S", "VBTYP_N", "NET_QTY", "BUDAT_DT", "CPUDT_DT", "VF_ERDAT"]
        ].reset_index(drop=True)

        vf_j = vf[vf["VBTYP_N"] == "J"][["VBELN", "POSNR", "DOC_S", "RFMNG", "VF_ERDAT"]].copy()
        if likp is not None and not likp.empty:
            lk = likp.copy()
            lk.columns = [c.upper() for c in lk.columns]
            lk["DOC_S"] = norm_id(lk["VBELN"], 10)
            lk["GI_DT"] = parse_sap_date(lk["WADAT_IST"])
            vf_j = vf_j.merge(lk[["DOC_S", "GI_DT"]].drop_duplicates("DOC_S"), on="DOC_S", how="left")
        else:
            vf_j["GI_DT"] = pd.NaT
        vbfa_delivery = vf_j[["VBELN", "POSNR", "DOC_S", "RFMNG", "GI_DT"]].reset_index(drop=True)
    else:
        vbfa_billing = pd.DataFrame(
            columns=["VBELN", "POSNR", "DOC_S", "VBTYP_N", "NET_QTY", "BUDAT_DT", "CPUDT_DT", "VF_ERDAT"]
        )
        vbfa_delivery = pd.DataFrame(columns=["VBELN", "POSNR", "DOC_S", "RFMNG", "GI_DT"])

    cd_norm = prepare_cdpos(cdpos, cdhdr)
    if not cd_norm.empty:
        cd_norm = cd_norm[cd_norm["VBELN"].isin(elig_orders)].reset_index(drop=True)

    inv_links = allocate_invoice_order_links(roots, bk, vbrp, elig_orders, company_code)

    if roots is not None and not roots.empty:
        rw = roots.copy()
        if "ITEM_ROLE" in rw.columns:
            rw = rw[rw["ITEM_ROLE"].astype(str).str.upper() == "ROOT"]
        budat_col = "BUDAT" if "BUDAT" in rw.columns else "POSTING_DATE"
        cpudt_col = "CPUDT" if "CPUDT" in rw.columns else "ENTRY_DATE"
        waers_col = "WAERS" if "WAERS" in rw.columns else "CURRENCY"
        wrbtr_col = "WRBTR" if "WRBTR" in rw.columns else "AMOUNT_DC"
        dmbtr_col = "DMBTR" if "DMBTR" in rw.columns else "AMOUNT_LC"
        fx_invoices = pd.DataFrame(
            {
                "BUDAT": pd.to_datetime(rw[budat_col], errors="coerce"),
                "CPUDT": pd.to_datetime(rw[cpudt_col], errors="coerce"),
                "WAERS": rw[waers_col].astype(str).str.strip().str.upper(),
                "WRBTR": pd.to_numeric(rw[wrbtr_col], errors="coerce").fillna(0.0),
                "DMBTR": pd.to_numeric(rw[dmbtr_col], errors="coerce").fillna(0.0),
            }
        )
    else:
        fx_invoices = pd.DataFrame(columns=["BUDAT", "CPUDT", "WAERS", "WRBTR", "DMBTR"])

    return OrderHistory(
        items=items,
        vbep=ep,
        vbfa_billing=vbfa_billing,
        vbfa_delivery=vbfa_delivery,
        cdpos=cd_norm,
        invoice_order_links=inv_links,
        fx_invoices=fx_invoices,
    )


def load_sd_tables(
    extract_dir: Path,
    roots: pd.DataFrame,
    config: EtlConfig,
    bkpf_headers: Optional[pd.DataFrame] = None,
) -> Optional[OrderHistory]:
    """Load raw SD CSV extracts from ``extract_dir`` into an ``OrderHistory`` (returns None if VBAK/VBAP missing)."""
    vbak_path = find_table_file(extract_dir, "VBAK")
    vbap_path = find_table_file(extract_dir, "VBAP")
    if vbak_path is None or vbap_path is None:
        return None

    t_sd = time.monotonic()
    ot_upper = sorted({t.strip().upper() for t in config.order_types})
    vbak = read_sap_table_filtered(
        extract_dir,
        "VBAK",
        usecols={"VBELN", "ERDAT", "VBTYP", "AUART", "VKORG", "KUNNR", "WAERK", "VDATU", "LIFSK", "FAKSK"},
        where=(one_of("VBTYP", "C"), one_of("AUART", *ot_upper)),
        as_none=False,
    )
    vbak = vbak[(vbak["VBTYP"].str.strip().str.upper() == "C") & (vbak["AUART"].str.strip().str.upper().isin(ot_upper))].copy()
    elig_orders = set(norm_id(vbak["VBELN"], 10).unique())
    if config.progress:
        log_step(f"  loaded VBAK eligible orders: {len(elig_orders):,} ({time.monotonic() - t_sd:.1f}s)")

    vbpa = read_sap_table_filtered(
        extract_dir,
        "VBPA",
        usecols={"VBELN", "POSNR", "PARVW", "KUNNR"},
        where=(one_of("PARVW", "RG"),),
        in_filter=("VBELN", elig_orders, 10),
        as_none=False,
    )
    if vbpa.empty:
        vbpa = None

    vbkd = read_sap_table_filtered(
        extract_dir,
        "VBKD",
        usecols={"VBELN", "POSNR", "ZTERM"},
        in_filter=("VBELN", elig_orders, 10),
        as_none=False,
    )
    if not vbkd.empty and "POSNR" in vbkd.columns:
        vbkd = vbkd[norm_id(vbkd["POSNR"], 6).isin(["000000", ""])].copy()
    else:
        vbkd = None

    kna1 = read_sap_table_filtered(extract_dir, "KNA1", usecols={"KUNNR", "VBUND"}, as_none=False)
    if kna1.empty:
        kna1 = None

    vbap = read_sap_table_filtered(
        extract_dir,
        "VBAP",
        usecols={"VBELN", "POSNR", "ABGRU", "KWMENG", "NETWR", "MWSBP", "FAKSP", "ERDAT"},
        in_filter=("VBELN", elig_orders, 10),
        as_none=False,
    )

    vbep = read_sap_table_filtered(
        extract_dir,
        "VBEP",
        usecols={"VBELN", "POSNR", "ETENR", "EDATU", "WMENG", "BMENG", "LIFSP"},
        in_filter=("VBELN", elig_orders, 10),
        as_none=False,
    )
    if vbep.empty:
        vbep = None

    likp = read_sap_table_filtered(extract_dir, "LIKP", usecols={"VBELN", "WADAT_IST"}, as_none=False)
    if likp.empty:
        likp = None

    if bkpf_headers is not None and not bkpf_headers.empty and {"BELNR", "GJAHR", "BLART", "AWKEY", "BUDAT", "CPUDT"} <= set(bkpf_headers.columns):
        bkpf = bkpf_headers[bkpf_headers["BLART"].fillna("").astype(str).str.strip().str.upper() == "RV"].copy()
    else:
        bkpf = read_sap_table_filtered(
            extract_dir,
            "BKPF",
            usecols={"BUKRS", "BELNR", "GJAHR", "BLART", "AWKEY", "BUDAT", "CPUDT"},
            company_code=config.company_code,
            where=(one_of("BLART", "RV"),),
            as_none=False,
        )

    t0 = time.monotonic()
    vbfa = read_sap_table_filtered(
        extract_dir,
        "VBFA",
        usecols={"VBELV", "POSNV", "VBELN", "VBTYP_V", "VBTYP_N", "RFMNG", "ERDAT"},
        where=(one_of("VBTYP_V", "C"), one_of("VBTYP_N", "M", "N", "J")),
        in_filter=("VBELV", elig_orders, 10),
        as_none=False,
    )
    if vbfa.empty:
        vbfa = None
    if config.progress:
        log_step(f"  loaded VBAP={len(vbap):,}, VBEP={0 if vbep is None else len(vbep):,}, VBFA={0 if vbfa is None else len(vbfa):,} ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    cdhdr = read_sap_table_filtered(
        extract_dir,
        "CDHDR",
        usecols={"OBJECTID", "CHANGENR", "UDATE", "UTIME"},
        in_filter=("OBJECTID", elig_orders, 10),
        as_none=False,
    )
    cdpos = read_sap_table_filtered(
        extract_dir,
        "CDPOS",
        usecols={"OBJECTID", "CHANGENR", "TABNAME", "TABKEY", "FNAME", "CHNGIND", "VALUE_OLD", "VALUE_NEW"},
        where=(
            one_of("TABNAME", "VBAK", "VBAP", "VBEP", "VBKD"),
            any_of(
                one_of("CHNGIND", "I", "D"),
                one_of("FNAME", "ABGRU", "FAKSP", "FAKSK", "LIFSK", "VDATU", "EDATU", "BMENG", "WMENG", "LIFSP", "ZTERM", "KWMENG", "NETWR", "KEY"),
            ),
        ),
        in_filter=("OBJECTID", elig_orders, 10),
        as_none=False,
    )
    if cdhdr.empty or cdpos.empty:
        cdhdr = None
        cdpos = None
    if config.progress:
        log_step(f"  loaded CDHDR={0 if cdhdr is None else len(cdhdr):,}, CDPOS={0 if cdpos is None else len(cdpos):,} ({time.monotonic() - t0:.1f}s)")

    t0 = time.monotonic()
    vbrp_path = find_table_file(extract_dir, "VBRP")
    hist = build_order_history_from_frames(
        vbak=vbak,
        vbap=vbap,
        vbpa=vbpa,
        vbkd=vbkd,
        vbep=vbep,
        vbfa=vbfa,
        likp=likp,
        bkpf=bkpf,
        roots=roots,
        vbrp=vbrp_path,
        company_code=config.company_code,
        cdpos=cdpos,
        cdhdr=cdhdr,
        kna1=kna1,
        order_types=config.order_types,
    )
    if config.progress:
        log_step(f"  assembled SD OrderHistory + VBRP links ({len(hist.invoice_order_links):,} links) ({time.monotonic() - t0:.1f}s)")
    return hist


def _ex_ante_fx_to_local(
    fx_invoices: pd.DataFrame,
    t0: date | pd.Timestamp,
    local_ccy: str = "EUR",
    lag_days: int = 5,
    lookback_days: int = 90,
) -> dict[str, float]:
    ts = pd.Timestamp(t0)
    seen = ts + pd.Timedelta(days=int(lag_days))
    rates: dict[str, float] = {local_ccy.upper(): 1.0}
    if fx_invoices.empty:
        return rates
    known = fx_invoices[(fx_invoices["BUDAT"] <= ts) & (fx_invoices["CPUDT"] <= seen)]
    if known.empty:
        return rates
    recent = known[known["BUDAT"] >= ts - pd.Timedelta(days=int(lookback_days))]
    for src in (known, recent):
        if src.empty:
            continue
        g = src.groupby("WAERS")[["DMBTR", "WRBTR"]].sum()
        for ccy, row in g.iterrows():
            if row["WRBTR"] > 0:
                rates[str(ccy)] = float(row["DMBTR"] / row["WRBTR"])
    rates[local_ccy.upper()] = 1.0
    return rates


def _first_old_value_map(after: pd.DataFrame, tab: str, fname: str, key_cols: list[str]) -> dict:
    f = after[(after["TABNAME"] == tab) & (after["FNAME"] == fname) & (after["CHNGIND"] == "U")]
    if f.empty:
        return {}
    f = f.drop_duplicates(key_cols, keep="first")
    if len(key_cols) == 1:
        return dict(zip(f[key_cols[0]], f["VALUE_OLD"]))
    return dict(zip(zip(*(f[c] for c in key_cols)), f["VALUE_OLD"]))


def _rollback_items(sub: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    if after.empty:
        return sub
    ins_ap = after[(after["TABNAME"] == "VBAP") & (after["CHNGIND"] == "I")]
    if not ins_ap.empty:
        ins_keys = set(zip(ins_ap["VBELN"], ins_ap["POSNR"]))
        sub = sub.loc[[k not in ins_keys for k in zip(sub["VBELN"], sub["POSNR"])]].copy()
        if sub.empty:
            return sub

    item_keys = list(zip(sub["VBELN"], sub["POSNR"]))
    for fname in ("ABGRU", "FAKSP"):
        fmap = _first_old_value_map(after, "VBAP", fname, ["VBELN", "POSNR"])
        if fmap:
            sub[fname] = [fmap.get(k, cur) for k, cur in zip(item_keys, sub[fname])]

    for fname in ("KWMENG", "NETWR"):
        fmap = _first_old_value_map(after, "VBAP", fname, ["VBELN", "POSNR"])
        if fmap:
            sub[fname] = [
                float(fmap[k]) if (k in fmap and fmap[k] != "") else cur
                for k, cur in zip(item_keys, sub[fname])
            ]
    sub["GROSS_DC"] = sub["NETWR"] + sub["MWSBP"]

    for fname in ("FAKSK", "LIFSK"):
        hdr_map = _first_old_value_map(after, "VBAK", fname, ["VBELN"])
        if hdr_map:
            sub[fname] = [hdr_map.get(v, cur) for v, cur in zip(sub["VBELN"], sub[fname])]

    vd_map = _first_old_value_map(after, "VBAK", "VDATU", ["VBELN"])
    if vd_map:
        vd_parsed = {v: parse_sap_date(pd.Series([val])).iloc[0] for v, val in vd_map.items()}
        sub["VDATU_DT"] = [vd_parsed.get(v, cur) for v, cur in zip(sub["VBELN"], sub["VDATU_DT"])]

    zt_map = _first_old_value_map(after, "VBKD", "ZTERM", ["VBELN", "POSNR"])
    if zt_map:
        sub["ZTERM"] = [zt_map.get((v, "000000"), cur) for v, cur in zip(sub["VBELN"], sub["ZTERM"])]
    return sub


def _subtract_layer_a_billing(sub: pd.DataFrame, vbfa_billing: pd.DataFrame, ts: pd.Timestamp, lag_days: int) -> pd.DataFrame:
    if not vbfa_billing.empty:
        in_a = _layer_a_mask(
            vbfa_billing["BUDAT_DT"],
            vbfa_billing["CPUDT_DT"],
            ts,
            lag_days=lag_days,
            fallback_date=vbfa_billing["VF_ERDAT"],
        )
        inv_a = vbfa_billing.loc[in_a].groupby(["VBELN", "POSNR"])["NET_QTY"].sum()
        sub = sub.merge(inv_a.rename("INV_QTY_A"), on=["VBELN", "POSNR"], how="left")
        sub["INV_QTY_A"] = sub["INV_QTY_A"].fillna(0.0).clip(lower=0.0)
    else:
        sub["INV_QTY_A"] = 0.0

    sub["REM_QTY"] = (sub["KWMENG"] - sub["INV_QTY_A"]).clip(lower=0.0)
    sub["REM_FRAC"] = (sub["REM_QTY"] / sub["KWMENG"]).clip(0.0, 1.0)
    sub["OPEN_DC"] = sub["GROSS_DC"] * sub["REM_FRAC"]
    return sub[sub["OPEN_DC"] > 0.01].copy()


def _attach_schedule_lines(sub: pd.DataFrame, vbep: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    open_orders = set(sub["VBELN"].unique())
    open_item_keys = set(zip(sub["VBELN"], sub["POSNR"]))
    ep = vbep[vbep["VBELN"].isin(open_orders)].copy() if not vbep.empty else pd.DataFrame()
    if not ep.empty:
        ep = ep[[k in open_item_keys for k in zip(ep["VBELN"], ep["POSNR"])]].copy()

    if not after.empty and not ep.empty:
        after_ep = after[(after["TABNAME"] == "VBEP") & (after["VBELN"].isin(open_orders))]
        if not after_ep.empty:
            ins_ep = after_ep[after_ep["CHNGIND"] == "I"]
            if not ins_ep.empty:
                ins_keys = set(zip(ins_ep["VBELN"], ins_ep["POSNR"], ins_ep["ETENR"]))
                ep = ep[[k not in ins_keys for k in zip(ep["VBELN"], ep["POSNR"], ep["ETENR"])]].copy()

            upd_ep = after_ep[after_ep["CHNGIND"] == "U"]
            if not upd_ep.empty and not ep.empty:
                ep_keys = list(zip(ep["VBELN"], ep["POSNR"], ep["ETENR"]))
                for fname, col, kind in [
                    ("EDATU", "EDATU_DT", "date"),
                    ("BMENG", "BMENG", "float"),
                    ("WMENG", "WMENG", "float"),
                    ("LIFSP", "LIFSP", "str"),
                ]:
                    f = upd_ep[upd_ep["FNAME"] == fname].drop_duplicates(["VBELN", "POSNR", "ETENR"], keep="first")
                    if f.empty:
                        continue
                    fmap = dict(zip(zip(f["VBELN"], f["POSNR"], f["ETENR"]), f["VALUE_OLD"]))
                    if kind == "date":
                        dmap = {k: parse_sap_date(pd.Series([v])).iloc[0] for k, v in fmap.items()}
                        ep[col] = [dmap.get(k, cur) for k, cur in zip(ep_keys, ep[col])]
                    elif kind == "float":
                        ep[col] = [
                            float(fmap[k]) if (k in fmap and fmap[k] != "") else cur
                            for k, cur in zip(ep_keys, ep[col])
                        ]
                    else:
                        ep[col] = [fmap.get(k, cur) for k, cur in zip(ep_keys, ep[col])]

    if not ep.empty:
        ep["IS_LIFSP"] = ep["LIFSP"].astype(str).str.strip() != ""
        ep_any = ep.groupby(["VBELN", "POSNR"], as_index=False).agg(
            EDATU_ANY=("EDATU_DT", "min"),
            BMENG_T0=("BMENG", "sum"),
            HAS_LIFSP_T0=("IS_LIFSP", "max"),
        )
        ep_conf = (
            ep[ep["BMENG"] > 0.0]
            .groupby(["VBELN", "POSNR"], as_index=False)["EDATU_DT"]
            .min()
            .rename(columns={"EDATU_DT": "EDATU_CONF"})
        )
        ep_agg = ep_any.merge(ep_conf, on=["VBELN", "POSNR"], how="left")
        ep_agg["EDATU_T0"] = ep_agg["EDATU_CONF"].fillna(ep_agg["EDATU_ANY"])
        sub = sub.merge(
            ep_agg[["VBELN", "POSNR", "EDATU_T0", "BMENG_T0", "HAS_LIFSP_T0"]],
            on=["VBELN", "POSNR"],
            how="left",
        )
    else:
        sub["EDATU_T0"] = pd.NaT
        sub["BMENG_T0"] = 0.0
        sub["HAS_LIFSP_T0"] = False

    sub["EDATU_T0"] = pd.to_datetime(sub["EDATU_T0"]).fillna(sub["VDATU_DT"])
    sub["BMENG_T0"] = sub["BMENG_T0"].fillna(0.0).clip(lower=0.0)
    sub["HAS_LIFSP_T0"] = sub["HAS_LIFSP_T0"].fillna(False).astype(bool)
    return sub


def _attach_delivered_and_blocks(sub: pd.DataFrame, vbfa_delivery: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    if not vbfa_delivery.empty:
        del_t0 = vbfa_delivery[vbfa_delivery["GI_DT"] <= ts].groupby(["VBELN", "POSNR"])["RFMNG"].sum()
        sub = sub.merge(del_t0.rename("DEL_QTY_T0"), on=["VBELN", "POSNR"], how="left")
        sub["DEL_QTY_T0"] = sub["DEL_QTY_T0"].fillna(0.0).clip(lower=0.0)
    else:
        sub["DEL_QTY_T0"] = 0.0

    sub["IS_DELIVERED"] = sub["DEL_QTY_T0"] > (sub["INV_QTY_A"] + 1e-6)
    sub["HAS_BILL_BLOCK"] = (sub["FAKSK"] != "") | (sub["FAKSP"] != "")
    sub["HAS_DELIV_BLOCK"] = (sub["LIFSK"] != "") | sub["HAS_LIFSP_T0"]
    sub["IS_BLOCKED"] = sub["HAS_BILL_BLOCK"] | (sub["HAS_DELIV_BLOCK"] & (~sub["IS_DELIVERED"]))
    return sub


def _order_status(sub: pd.DataFrame, ts: pd.Timestamp, fbl5n_mode: bool) -> np.ndarray:
    t0_p = pd.Period(ts, "M")
    ed_dt = pd.to_datetime(sub["EDATU_T0"])
    ed_m = ed_dt.dt.to_period("M")
    rules: list[tuple[pd.Series, str]] = [
        (sub["IS_BLOCKED"], "BLOCKED"),
        (sub["IS_DELIVERED"], "DELIVERED_NOT_INVOICED"),
    ]
    if fbl5n_mode:
        rules += [(ed_dt.isna() | (ed_dt <= ts), "NO_DATE_OR_PAST"), (ed_m == t0_p, "EDATU_REM_S")]
    else:
        rules += [(ed_m.isna() | (ed_m <= t0_p), "NO_DATE_OR_PAST")]
    rules += [(ed_m == t0_p + 1, "EDATU_H1"), (ed_m == t0_p + 2, "EDATU_H2")]
    conds = [np.asarray(c, dtype=bool) for c, _ in rules]
    return np.select(conds, [lbl for _, lbl in rules], default="EDATU_LATER")


def reconstruct_open_orders(
    hist: OrderHistory,
    t0: date | pd.Timestamp,
    *,
    local_ccy: str = "EUR",
    lag_days: int = 5,
    use_cdpos: bool = True,
    fbl5n_mode: bool = False,
) -> pd.DataFrame:
    """Reconstruct exact point-in-time open sales order items at cut-off ``t0``."""
    if hist.items.empty:
        return pd.DataFrame()
    ts = pd.Timestamp(t0)
    eff_lag = 0 if fbl5n_mode else int(lag_days)

    sub = hist.items[hist.items["ITEM_CREATED_DT"] <= ts].copy()
    if sub.empty:
        return pd.DataFrame()

    after = hist.cdpos[hist.cdpos["UDATE_DT"] > ts] if (use_cdpos and not hist.cdpos.empty) else pd.DataFrame(columns=hist.cdpos.columns)
    sub = _rollback_items(sub, after)
    if sub.empty:
        return pd.DataFrame()

    sub = sub[(sub["ABGRU"] == "") & (sub["KWMENG"] > 0.0) & (sub["GROSS_DC"] > 0.0)].copy()
    if sub.empty:
        return pd.DataFrame()

    sub = _subtract_layer_a_billing(sub, hist.vbfa_billing, ts, eff_lag)
    if sub.empty:
        return pd.DataFrame()

    fx = _ex_ante_fx_to_local(hist.fx_invoices, ts, local_ccy=local_ccy, lag_days=eff_lag)
    sub["OPEN_LC"] = sub["OPEN_DC"] * sub["WAERK"].map(fx).fillna(1.0).astype(float)
    sub = _attach_schedule_lines(sub, hist.vbep, after)
    sub = _attach_delivered_and_blocks(sub, hist.vbfa_delivery, ts)
    sub["STATUS"] = _order_status(sub, ts, fbl5n_mode)
    sub["IS_CONFIRMED"] = sub["BMENG_T0"] > 0.0
    # Part of the quantity still to invoice that is delivered, and part of the ordered quantity that is confirmed.
    sub["DELIVERED_SHARE"] = ((sub["DEL_QTY_T0"] - sub["INV_QTY_A"]) / sub["REM_QTY"].clip(lower=1e-9)).clip(0.0, 1.0)
    sub["CONFIRMED_SHARE"] = (sub["BMENG_T0"] / sub["KWMENG"].clip(lower=1e-9)).clip(0.0, 1.0)
    return sub.reset_index(drop=True)


def build_sd_data_products(
    extract_dir: Path,
    roots: pd.DataFrame,
    calendar: pd.DataFrame,
    config: EtlConfig,
    bkpf_headers: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``ARCF_DP_OPEN_ORDER_SNAPSHOT`` (across all calendar cut-offs) and ``ARCF_DP_INVOICE_ORDER_LINK``."""
    snap_cols = [
        "SNAPSHOT_ID", "COMPANY_CODE", "SNAPSHOT_DATE", "ORDER_ID", "ITEM_NO", "PAYER_ID",
        "CURRENCY", "SALES_ORG", "ORDER_TYPE", "PAYMENT_TERMS", "STATUS", "OPEN_DC", "OPEN_LC",
        "ORDER_DATE", "REQ_DELIVERY_DATE", "IS_DELIVERED", "IS_CONFIRMED", "DELIVERED_SHARE", "CONFIRMED_SHARE",
    ]
    link_cols = ["LINK_ID", "COMPANY_CODE", "ROOT_INVOICE_KEY", "ORDER_ID", "ITEM_NO", "ALLOC_SHARE"]

    hist = load_sd_tables(extract_dir, roots, config, bkpf_headers=bkpf_headers)
    if hist is None:
        return pd.DataFrame(columns=snap_cols), pd.DataFrame(columns=link_cols)

    co = config.company_code.strip().upper()
    snap_parts: list[pd.DataFrame] = []
    if not calendar.empty:
        cal_rows = calendar.drop_duplicates("CUTOFF_DATE").sort_values("CUTOFF_DATE")
        t_snap = time.monotonic()
        for row in cal_rows.itertuples(index=False):
            cut_str = str(row.CUTOFF_DATE)[:10]
            mode = str(getattr(row, "CUTOFF_MODE", config.cutoff_mode) or config.cutoff_mode).strip().lower()
            open_df = reconstruct_open_orders(
                hist,
                pd.Timestamp(cut_str),
                local_ccy=config.local_ccy,
                lag_days=config.as_of_lag_days,
                use_cdpos=True,
                fbl5n_mode=(mode == "cut"),
            )
            if open_df.empty:
                continue
            ord_dt = pd.to_datetime(open_df["ITEM_CREATED_DT"], errors="coerce")
            req_dt = pd.to_datetime(open_df["EDATU_T0"], errors="coerce")
            snap_parts.append(
                pd.DataFrame(
                    {
                        "SNAPSHOT_ID": [f"{co}|{cut_str}|{o}|{p}" for o, p in zip(open_df["VBELN"], open_df["POSNR"])],
                        "COMPANY_CODE": co,
                        "SNAPSHOT_DATE": cut_str,
                        "ORDER_ID": open_df["VBELN"].astype(str),
                        "ITEM_NO": open_df["POSNR"].astype(str),
                        "PAYER_ID": open_df["PAYER"].astype(str),
                        "CURRENCY": open_df["WAERK"].astype(str),
                        "SALES_ORG": open_df["VKORG"].fillna("").astype(str),
                        "ORDER_TYPE": open_df["AUART"].fillna("").astype(str),
                        "PAYMENT_TERMS": open_df["ZTERM"].fillna("").astype(str),
                        "STATUS": open_df["STATUS"].astype(str),
                        "OPEN_DC": pd.to_numeric(open_df["OPEN_DC"], errors="coerce").fillna(0.0).round(2),
                        "OPEN_LC": pd.to_numeric(open_df["OPEN_LC"], errors="coerce").fillna(0.0).round(2),
                        "ORDER_DATE": ord_dt.dt.strftime("%Y-%m-%d").where(ord_dt.notna(), None),
                        "REQ_DELIVERY_DATE": req_dt.dt.strftime("%Y-%m-%d").where(req_dt.notna(), None),
                        "IS_DELIVERED": open_df["IS_DELIVERED"].astype(bool),
                        "IS_CONFIRMED": open_df["IS_CONFIRMED"].astype(bool),
                        "DELIVERED_SHARE": open_df["DELIVERED_SHARE"].astype(float),
                        "CONFIRMED_SHARE": open_df["CONFIRMED_SHARE"].astype(float),
                    }
                )
            )
        if config.progress:
            n_tot = sum(len(p) for p in snap_parts)
            log_step(f"  reconstructed {len(cal_rows)} open-order snapshots: {n_tot:,} item rows ({time.monotonic() - t_snap:.1f}s)")

    dp_snapshots = pd.concat(snap_parts, ignore_index=True) if snap_parts else pd.DataFrame(columns=snap_cols)
    dp_links = hist.invoice_order_links if not hist.invoice_order_links.empty else pd.DataFrame(columns=link_cols)
    return dp_snapshots, dp_links

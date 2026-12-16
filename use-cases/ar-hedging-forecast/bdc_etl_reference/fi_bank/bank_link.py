"""Link cleared AR invoice items to bank statement lines (DIRECT, INDIRECT, and multi-hop CHAIN)."""

from __future__ import annotations

import pandas as pd

from .invoices import RawFrames

DOC = ["BUKRS", "BELNR", "GJAHR"]
CLEARING = ["BUKRS", "AUGBL", "AUGGJ"]
BANK_COLUMNS = ["KUKEY", "ESNUM", "HBKID", "HKTID", "VALUT", "AZDAT", "KWBTR", "KWAER"]

CHAIN_PENDING = "PENDING"
CHAIN_UNLINKED = "UNLINKED_END"
_LINKED = "LINKED"

END_COLUMNS = ["STATUS", "END_AUGBL", "END_AUGGJ", "END_AUGDT", "END_KNOWN_DATE"]
PAY_COLUMNS = ["PAY_AUGBL", "PAY_AUGGJ", "PAY_AUGDT"]
NO_POSTING_VALUES: tuple[str, ...] = ("", "-")


def has_customer_posting(nbbln: pd.Series) -> pd.Series:
    """True when ``FEBEP.NBBLN`` holds a real customer posting document number."""
    text = nbbln.fillna("").astype(str).str.strip()
    return ~text.isin(NO_POSTING_VALUES) & ~text.str.fullmatch(r"0+")


def missing_header_known_date(clearing_date: pd.Series | pd.Timestamp, headers: pd.DataFrame):
    """Conservative ``KNOWN_DATE`` fallback when a clearing document is absent from ``BKPF``."""
    last = pd.to_datetime(headers["CPUDT"]).max() if len(headers) else pd.NaT
    floor = last + pd.Timedelta(days=1) if pd.notna(last) else pd.NaT
    if isinstance(clearing_date, pd.Series):
        d = pd.to_datetime(clearing_date)
        return d.where(d >= floor, floor) if pd.notna(floor) else d
    d = pd.Timestamp(clearing_date) if pd.notna(clearing_date) else pd.NaT
    if pd.isna(floor):
        return d
    return floor if pd.isna(d) or d < floor else d


def _bank_lines(raw: RawFrames) -> pd.DataFrame:
    if raw.bank_lines.empty:
        return pd.DataFrame(columns=["BUKRS", "NBBLN", "GJAHR"] + BANK_COLUMNS)
    bank = raw.bank_lines[has_customer_posting(raw.bank_lines["NBBLN"])]
    return bank[["BUKRS", "NBBLN", "GJAHR"] + BANK_COLUMNS]


def _direct_and_indirect(
    cleared: pd.DataFrame,
    items: pd.DataFrame,
    bank: pd.DataFrame,
    unique_on: tuple[str, ...] = ("ITEM_KEY", "KUKEY", "ESNUM"),
) -> pd.DataFrame:
    """Resolve ``DIRECT`` and ``INDIRECT`` bank statement links for cleared items."""
    direct = cleared.merge(
        bank,
        left_on=["BUKRS", "AUGBL", "AUGGJ"],
        right_on=["BUKRS", "NBBLN", "GJAHR"],
        suffixes=("", "_BANK"),
    )
    direct["LINK_PATH"] = "DIRECT"

    pay = items[items["ITEM_STATUS"] == "CLEARED"][["BUKRS", "BELNR", "GJAHR", "AUGBL", "AUGGJ"]]
    pay_bank = pay.merge(bank, left_on=["BUKRS", "BELNR", "GJAHR"], right_on=["BUKRS", "NBBLN", "GJAHR"])
    pay_bank = pay_bank[pay_bank["BELNR"] != pay_bank["AUGBL"]]
    indirect = cleared.merge(pay_bank.drop(columns=["BELNR", "GJAHR", "NBBLN"]), on=CLEARING)
    indirect["LINK_PATH"] = "INDIRECT"

    links = pd.concat([direct, indirect], ignore_index=True)
    return links.drop_duplicates(list(unique_on))


def item_bank_line(links: pd.DataFrame) -> pd.DataFrame:
    """Pick the single bank statement line whose ``VALUT`` is closest to the paying clearing date."""
    lk = links.copy()
    lk["VALUT"] = pd.to_datetime(lk["VALUT"])
    ref = pd.Series(pd.NaT, index=lk.index, dtype="datetime64[ns]")
    for col in ("AUGDT", "PAY_AUGDT"):
        if col in lk:
            ref = pd.to_datetime(lk[col]).where(pd.to_datetime(lk[col]).notna(), ref)
    lk["_DIST"] = (lk["VALUT"] - ref).abs().dt.days.fillna(0)
    sort_cols = ["ITEM_KEY", "_DIST", "VALUT"] + [c for c in ("KUKEY", "ESNUM") if c in lk]
    asc = [True, True, False] + [True] * (len(sort_cols) - 3)
    best = lk.sort_values(sort_cols, ascending=asc, kind="mergesort").drop_duplicates("ITEM_KEY")
    return best.drop(columns=["_DIST"]).set_index("ITEM_KEY")


def _created_debits(items: pd.DataFrame) -> pd.DataFrame:
    d = items[(items["SHKZG"] == "S") & (items["AUGBL"].isna() | (items["AUGBL"] != items["BELNR"]))]
    d = d.assign(ROOT_INVOICE_KEY=d["ROOT_INVOICE_KEY"] if "ROOT_INVOICE_KEY" in d else d["ITEM_KEY"])
    return d[
        [
            "ITEM_KEY", "BUKRS", "BELNR", "GJAHR", "KUNNR", "ITEM_STATUS",
            "AUGBL", "AUGGJ", "AUGDT", "DMBTR", "ROOT_INVOICE_KEY",
        ]
    ]


def _walk_chains(
    items: pd.DataFrame,
    start: pd.DataFrame,
    bank: pd.DataFrame,
    headers: pd.DataFrame,
    max_hops: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Follow reposting chains up to ``max_hops`` steps to reach a bank line or terminal state."""
    empty_links = pd.DataFrame(columns=["START_KEY", "CHAIN_HOPS", "CHAIN_KNOWN_DATE"] + PAY_COLUMNS + BANK_COLUMNS)
    empty_ends = pd.DataFrame(columns=["START_KEY"] + END_COLUMNS)
    if max_hops <= 0 or start.empty:
        return empty_links, empty_ends

    created = _created_debits(items)
    clr_cpudt = headers[DOC + ["CPUDT"]].drop_duplicates(DOC).rename(
        columns={"BELNR": "AUGBL", "GJAHR": "AUGGJ", "CPUDT": "CLR_CPUDT"}
    )
    frontier = start[["ITEM_KEY", "ROOT_INVOICE_KEY", "BUKRS", "AUGBL", "AUGGJ", "AUGDT"]].rename(
        columns={"ITEM_KEY": "START_KEY", "ROOT_INVOICE_KEY": "START_ROOT"}
    )
    frontier = frontier.merge(clr_cpudt, on=CLEARING, how="left")
    frontier["CHAIN_KNOWN_DATE"] = frontier["CLR_CPUDT"].fillna(missing_header_known_date(frontier["AUGDT"], headers))
    frontier["SEEN"] = [{(b, a, g)} for b, a, g in zip(frontier["BUKRS"], frontier["AUGBL"], frontier["AUGGJ"])]
    keep_cols = ["START_KEY", "START_ROOT", "BUKRS", "AUGBL", "AUGGJ", "AUGDT", "CHAIN_KNOWN_DATE", "SEEN"]
    frontier = frontier[keep_cols]

    branches, found_links = [], []
    for hop in range(1, max_hops + 1):
        nxt = frontier.merge(
            created.add_prefix("N_"),
            left_on=CLEARING,
            right_on=["N_BUKRS", "N_BELNR", "N_GJAHR"],
        )
        nxt = nxt[nxt["N_ROOT_INVOICE_KEY"] != nxt["START_ROOT"]]
        if hop > 1:
            stop = frontier[
                ~frontier.set_index(["START_KEY"] + CLEARING).index.isin(
                    nxt.set_index(["START_KEY"] + CLEARING).index
                )
            ]
            branches.append(
                stop.assign(
                    STATE=CHAIN_UNLINKED,
                    WEIGHT=stop["WEIGHT"],
                    END_AUGBL=stop["AUGBL"],
                    END_AUGGJ=stop["AUGGJ"],
                    END_AUGDT=stop["AUGDT"],
                    END_KNOWN_DATE=stop["CHAIN_KNOWN_DATE"],
                )
            )
        if nxt.empty:
            frontier = frontier.iloc[0:0]
            break
        nxt["WEIGHT"] = nxt["N_DMBTR"]
        is_open = nxt["N_ITEM_STATUS"] != "CLEARED"
        op = nxt[is_open]
        branches.append(
            op.assign(
                STATE=CHAIN_PENDING,
                END_AUGBL=None,
                END_AUGGJ=None,
                END_AUGDT=pd.NaT,
                END_KNOWN_DATE=pd.NaT,
            )
        )
        cl = nxt[~is_open].rename(columns={"N_ITEM_KEY": "ITEM_KEY"})
        cl = cl.assign(AUGBL=cl["N_AUGBL"], AUGGJ=cl["N_AUGGJ"], AUGDT=cl["N_AUGDT"])
        cl = cl.merge(clr_cpudt.rename(columns={"CLR_CPUDT": "NEXT_CPUDT"}), on=CLEARING, how="left")
        cl["NEXT_CPUDT"] = cl["NEXT_CPUDT"].fillna(missing_header_known_date(cl["AUGDT"], headers))
        cl["CHAIN_KNOWN_DATE"] = cl[["CHAIN_KNOWN_DATE", "NEXT_CPUDT"]].max(axis=1)
        lk = _direct_and_indirect(
            cl[["ITEM_KEY", "START_KEY", "BUKRS", "AUGBL", "AUGGJ", "AUGDT", "CHAIN_KNOWN_DATE"]],
            items,
            bank,
            unique_on=("START_KEY", "ITEM_KEY", "KUKEY", "ESNUM"),
        )
        if not lk.empty:
            lk["CHAIN_HOPS"] = hop
            lk = lk.assign(PAY_AUGBL=lk["AUGBL"], PAY_AUGGJ=lk["AUGGJ"], PAY_AUGDT=lk["AUGDT"])
            found_links.append(lk[["START_KEY", "CHAIN_HOPS", "CHAIN_KNOWN_DATE"] + PAY_COLUMNS + BANK_COLUMNS])
        is_linked = cl.set_index(["START_KEY", "ITEM_KEY"]).index.isin(lk.set_index(["START_KEY", "ITEM_KEY"]).index)
        branches.append(
            cl[is_linked].assign(
                STATE=_LINKED,
                END_AUGBL=None,
                END_AUGGJ=None,
                END_AUGDT=pd.NaT,
                END_KNOWN_DATE=pd.NaT,
            )
        )
        rest = cl[~is_linked]
        loop = [(b, a, g) in sn for b, a, g, sn in zip(rest["BUKRS"], rest["AUGBL"], rest["AUGGJ"], rest["SEEN"])]
        rest = rest[pd.Series([not x for x in loop], index=rest.index, dtype=bool)]
        rest = rest.assign(
            SEEN=[sn | {(b, a, g)} for b, a, g, sn in zip(rest["BUKRS"], rest["AUGBL"], rest["AUGGJ"], rest["SEEN"])]
        )
        frontier = rest[keep_cols + ["WEIGHT"]].drop_duplicates(["START_KEY"] + CLEARING)

    if len(frontier):
        branches.append(
            frontier.assign(
                STATE=CHAIN_UNLINKED,
                END_AUGBL=frontier["AUGBL"],
                END_AUGGJ=frontier["AUGGJ"],
                END_AUGDT=frontier["AUGDT"],
                END_KNOWN_DATE=frontier["CHAIN_KNOWN_DATE"],
            )
        )
    if not branches:
        return empty_links, empty_ends
    non_empty = [b[["START_KEY", "STATE", "WEIGHT"] + END_COLUMNS[1:]] for b in branches if len(b)]
    if not non_empty:
        return empty_links, empty_ends
    br = pd.concat(non_empty, ignore_index=True)

    order = {_LINKED: 0, CHAIN_PENDING: 1, CHAIN_UNLINKED: 2}
    w = br.groupby(["START_KEY", "STATE"])["WEIGHT"].sum().reset_index()
    w["ORDER"] = w["STATE"].map(order)
    state = (
        w.sort_values(["START_KEY", "WEIGHT", "ORDER"], ascending=[True, False, True])
        .drop_duplicates("START_KEY")
        .set_index("START_KEY")["STATE"]
    )

    links = pd.concat(found_links, ignore_index=True) if found_links else empty_links
    links = links[links["START_KEY"].map(state) == _LINKED]
    ends = br[br["START_KEY"].map(state).isin([CHAIN_PENDING, CHAIN_UNLINKED])].copy()
    ends = ends[ends["STATE"] == ends["START_KEY"].map(state)]
    ends = ends.sort_values(["START_KEY", "END_AUGDT"]).drop_duplicates("START_KEY", keep="last")
    ends = ends.rename(columns={"STATE": "STATUS"})[["START_KEY"] + END_COLUMNS]
    return links, ends.reset_index(drop=True)


def _start_items(invoices: pd.DataFrame, items: pd.DataFrame, bank: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleared = invoices[invoices["ITEM_STATUS"] == "CLEARED"][
        ["ITEM_KEY", "ROOT_INVOICE_KEY", "BUKRS", "KUNNR", "AUGBL", "AUGGJ", "AUGDT"]
    ]
    return cleared, _direct_and_indirect(cleared, items, bank)


def build_bank_links(
    items: pd.DataFrame,
    invoices: pd.DataFrame,
    raw: RawFrames,
    max_chain_hops: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build bank links AND chain end-status in one pass (avoids walking chains twice)."""
    cols = (
        [
            "ITEM_KEY", "ROOT_INVOICE_KEY", "LINK_PATH", "KUKEY", "ESNUM", "HBKID", "HKTID",
            "VALUT", "AZDAT", "KWBTR", "KWAER", "AUGBL", "AUGGJ", "AUGDT", "LINK_KNOWN_DATE",
            "INVOICES_IN_GROUP", "BANK_LINES_FOR_ITEM", "CHAIN_HOPS",
        ]
        + PAY_COLUMNS
    )
    if invoices.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=END_COLUMNS).set_index(pd.Index([], name="START_KEY"))

    bank = _bank_lines(raw)
    cleared, links = _start_items(invoices, items, bank)
    links["CHAIN_HOPS"] = 0
    links = links.assign(PAY_AUGBL=links["AUGBL"], PAY_AUGGJ=links["AUGGJ"], PAY_AUGDT=links["AUGDT"])
    hdr = raw.headers[DOC + ["CPUDT"]].drop_duplicates(DOC).rename(
        columns={"BELNR": "AUGBL", "GJAHR": "AUGGJ", "CPUDT": "LINK_KNOWN_DATE"}
    )
    links = links.merge(hdr, on=CLEARING, how="left")

    start = cleared[~cleared["ITEM_KEY"].isin(set(links["ITEM_KEY"]))]
    c_links, ends = _walk_chains(items, start, bank, raw.headers, max_chain_hops)
    if not c_links.empty:
        c = cleared.merge(
            c_links.rename(columns={"START_KEY": "ITEM_KEY", "CHAIN_KNOWN_DATE": "LINK_KNOWN_DATE"}),
            on="ITEM_KEY",
        )
        c["LINK_PATH"] = "CHAIN"
        c = c.drop_duplicates(["ITEM_KEY", "KUKEY", "ESNUM"])
        links = pd.concat([links, c], ignore_index=True)

    roots_per_group = invoices[invoices["ITEM_ROLE"] == "ROOT"].groupby(["AUGBL", "AUGGJ"]).size()
    links["INVOICES_IN_GROUP"] = [roots_per_group.get((a, g), 0) for a, g in zip(links["AUGBL"], links["AUGGJ"])]
    links["BANK_LINES_FOR_ITEM"] = links.groupby("ITEM_KEY")["KUKEY"].transform("size") if not links.empty else 0
    links["LINK_KNOWN_DATE"] = pd.to_datetime(links["LINK_KNOWN_DATE"])
    links["CHAIN_HOPS"] = links["CHAIN_HOPS"].astype(int) if not links.empty else 0
    return links[cols].reset_index(drop=True), ends.set_index("START_KEY")

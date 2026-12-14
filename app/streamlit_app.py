"""AML Investigation & Account Statement Risk Dashboard.
"""AML Investigation & Account Statement Risk Dashboard.

Supports two seamless modes:
1. Full Precomputed Dataset Mode (reads ``account_scores.parquet``, ``transaction_scores.parquet``,
   ``findings.parquet``, and ``lgbm.txt`` when available).
2. Built-in Realistic Demo Mode + Live Statement / CIBIL-style CSV Upload Checker (runs standalone
   on Streamlit Cloud or local machines with zero external large files required).
"""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from matplotlib import colormaps
from matplotlib.colors import to_hex
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src").exists():
    sys.path.insert(0, str(ROOT / "src"))

try:
    from aml.graph import ego_subgraph
    from aml.names import make_aliases
except Exception:
    ego_subgraph = None
    make_aliases = None

PROC = Path(os.environ.get("AML_PROCESSED_DIR", ROOT / "data" / "processed"))
MODELS = Path(os.environ.get("AML_MODELS_DIR", ROOT / "models"))
ANOMALY_CMAP, SCORE_CMAP = colormaps["YlOrRd"], colormaps["coolwarm"]

USD_TO_INR = 84.0  # Standard display conversion rate for INR mode

FINDING_STYLES = {
    "temporal_cycle": ("Time-ordered cycle", [10, 6], "#eab308"),
    "fan_out": ("Fan-out (Smurfing)", [2, 6], "#2563eb"),
    "fan_in": ("Fan-in (Collection)", [2, 6], "#3b82f6"),
    "scatter_gather": ("Scatter-gather ring", [12, 4, 2, 4], "#16a34a"),
    "gather_scatter": ("Gather-scatter hub", [12, 4, 2, 4], "#22c55e"),
    "pass_through": ("Pass-through conduit", [6, 4], "#f59e0b"),
}

CHIP_COLOURS = {
    "temporal_cycle": "#eab308",
    "fan_out": "#2563eb",
    "fan_in": "#3b82f6",
    "scatter_gather": "#16a34a",
    "gather_scatter": "#22c55e",
    "pass_through": "#f59e0b",
}

DETECTOR_LABELS = {
    "temporal_cycle": "Temporal Cycle",
    "fan_out": "Fan-Out",
    "fan_in": "Fan-In",
    "scatter_gather": "Scatter-Gather",
    "gather_scatter": "Gather-Scatter",
    "pass_through": "Pass-Through",
}

st.set_page_config(
    page_title="AML Shield | Network & Statement Analyzer",
    page_icon=":material/shield:",
    layout="wide",
)


# --------------------------------------------------------------------------- built-in demo generator
def _generate_demo_bundle() -> dict:
    """Create a realistic, self-contained synthetic dataset so the dashboard runs anywhere."""
    rng = np.random.default_rng(42)
    demo_accounts = [
        ("SBI_900184210", "Golden Falcon 101", 0.992, 0.94, 0.98, 42, 45, 485000.0, 479200.0, 1, 2, 1, 2, 0, 1, 1),
        ("HDFC_774120988", "Crimson Viper 204", 0.978, 0.89, 0.95, 31, 29, 310000.0, 305500.0, 1, 1, 0, 1, 1, 1, 1),
        ("ICICI_552091134", "Azure Horizon 309", 0.951, 0.85, 0.91, 18, 54, 220000.0, 218000.0, 0, 3, 0, 0, 1, 1, 1),
        ("AXIS_331982201", "Emerald Nexus 412", 0.915, 0.81, 0.88, 60, 12, 195000.0, 190400.0, 0, 0, 3, 1, 0, 1, 1),
        ("070_100428660", "Amber Falcon 417", 0.884, 0.77, 0.84, 24, 26, 162000.0, 159800.0, 1, 0, 1, 0, 1, 1, 1),
        ("KOTAK_661029384", "Silver Orbit 518", 0.420, 0.35, 0.38, 15, 14, 42000.0, 39500.0, 0, 0, 0, 0, 0, 0, 0),
        ("PNB_441920112", "Cobalt Breeze 622", 0.210, 0.18, 0.19, 11, 10, 18500.0, 16200.0, 0, 0, 0, 0, 0, 0, 0),
        ("BOB_881203941", "Mint Meadow 735", 0.115, 0.09, 0.11, 8, 9, 12400.0, 11000.0, 0, 0, 0, 0, 0, 0, 0),
        ("YES_119283746", "Sunlit Harbor 840", 0.082, 0.06, 0.07, 6, 7, 9200.0, 8100.0, 0, 0, 0, 0, 0, 0, 0),
        ("INDUS_992837110", "Verdant Crest 951", 0.045, 0.04, 0.05, 5, 5, 6500.0, 5900.0, 0, 0, 0, 0, 0, 0, 0),
    ]

    reasons_map = {
        "SBI_900184210": [
            "Part of a 4-hop time-ordered cycle returning 98.8% of funds within 18 hours.",
            "Scatter-gather layering detected across 6 intermediary accounts.",
            "Pass-through ratio 0.99 with median dwell time under 25 minutes.",
        ],
        "HDFC_774120988": [
            "Rapid cross-currency conversion (Rupee -> US Dollar -> Euro) with minimal retention.",
            "High centrality inside a suspicious strongly connected component.",
        ],
        "ICICI_552091134": [
            "Fan-out burst: 28 distinct recipients paid within a 24-hour window (smurfing signature).",
            "Transaction velocity is 14x higher than peer baseline.",
        ],
        "AXIS_331982201": [
            "Fan-in aggregation: received structured deposits from 34 distinct senders.",
            "Immediate outbound consolidation to a high-risk hub.",
        ],
        "070_100428660": [
            "Matched temporal cycle and gather-scatter topology findings.",
            "Elevated LightGBM transaction risk margin across multiple wires.",
        ],
    }

    rows = []
    alias = {}
    for item in demo_accounts:
        (acc_id, name, risk, anom, sup, n_in, n_out, u_in, u_out,
         h_cyc, h_fo, h_fi, h_sg, h_gs, h_pt, illicit) = item
        alias[acc_id] = name
        rows.append({
            "account_id": acc_id,
            "risk": risk,
            "anomaly_score": anom,
            "max_supervised_score": sup,
            "n_in": n_in,
            "n_out": n_out,
            "usd_in": u_in,
            "usd_out": u_out,
            "hits_temporal_cycle": h_cyc,
            "hits_fan_out": h_fo,
            "hits_fan_in": h_fi,
            "hits_scatter_gather": h_sg,
            "hits_gather_scatter": h_gs,
            "hits_pass_through": h_pt,
            "is_illicit_account": illicit,
            "reasons": reasons_map.get(acc_id, ["Normal transactional velocity and counterparty diversity."]),
        })
    accounts = pd.DataFrame(rows).set_index("account_id")

    base_ts = datetime(2026, 9, 1, 9, 0, 0)
    acc_ids = list(accounts.index)
    tx_records = []
    formats = ["Wire", "ACH", "UPI / IMPS", "NEFT / RTGS", "SWIFT"]
    ccys = ["Rupee", "US Dollar", "Euro", "UK Pound"]

    # Inject structured laundering patterns among top 5 accounts
    laundering_edges = [
        ("SBI_900184210", "HDFC_774120988", 125000.0, 2, 0.98, 1, "Rupee", "US Dollar"),
        ("HDFC_774120988", "ICICI_552091134", 123500.0, 5, 0.96, 1, "US Dollar", "US Dollar"),
        ("ICICI_552091134", "AXIS_331982201", 121800.0, 9, 0.95, 1, "US Dollar", "Euro"),
        ("AXIS_331982201", "SBI_900184210", 120500.0, 14, 0.99, 1, "Euro", "Rupee"),
        ("SBI_900184210", "070_100428660", 85000.0, 26, 0.92, 1, "Rupee", "Rupee"),
        ("070_100428660", "HDFC_774120988", 83900.0, 30, 0.91, 1, "Rupee", "US Dollar"),
        ("ICICI_552091134", "KOTAK_661029384", 19500.0, 35, 0.74, 0, "Rupee", "Rupee"),
        ("ICICI_552091134", "PNB_441920112", 18200.0, 36, 0.71, 0, "Rupee", "Rupee"),
        ("AXIS_331982201", "070_100428660", 64000.0, 48, 0.89, 1, "US Dollar", "US Dollar"),
    ]
    txn_id = 1
    for src, dst, amt, hrs, sc, ill, pc, rc in laundering_edges:
        tx_records.append({
            "txn_id": txn_id,
            "src": src,
            "dst": dst,
            "timestamp": base_ts + timedelta(hours=hrs),
            "amt_usd": amt,
            "payment_format": "Wire" if amt > 50000 else "NEFT / RTGS",
            "pay_ccy": pc,
            "recv_ccy": rc,
            "score": sc,
            "flagged": int(sc >= 0.85),
            "split": "test",
            "is_laundering": ill,
        })
        txn_id += 1

    # Add normal background transactions
    for _ in range(180):
        u, v = rng.choice(acc_ids, size=2, replace=False)
        amt = float(np.round(rng.lognormal(mean=7.5, sigma=1.1), 2))
        hrs = int(rng.integers(1, 360))
        sc = float(np.clip(rng.beta(1.2, 8.0), 0.01, 0.65))
        tx_records.append({
            "txn_id": txn_id,
            "src": u,
            "dst": v,
            "timestamp": base_ts + timedelta(hours=hrs),
            "amt_usd": amt,
            "payment_format": str(rng.choice(formats)),
            "pay_ccy": str(rng.choice(ccys, p=[0.55, 0.25, 0.12, 0.08])),
            "recv_ccy": str(rng.choice(ccys, p=[0.55, 0.25, 0.12, 0.08])),
            "score": sc,
            "flagged": 0,
            "split": str(rng.choice(["train", "val", "test"], p=[0.6, 0.2, 0.2])),
            "is_laundering": 0,
        })
        txn_id += 1

    tx_df = pd.DataFrame(tx_records)
    con = duckdb.connect()
    con.register("txs_df", tx_df)
    con.execute("CREATE VIEW txs AS SELECT * FROM txs_df")

    findings = pd.DataFrame([
        {
            "detector": "temporal_cycle",
            "account_ids": ["SBI_900184210", "HDFC_774120988", "ICICI_552091134", "AXIS_331982201"],
            "txn_ids": [1, 2, 3, 4],
            "start_ts": base_ts + timedelta(hours=2),
            "end_ts": base_ts + timedelta(hours=14),
            "total_usd": 490800.0,
            "score": 0.98,
            "detail": "4-hop cycle completed in 12h with 96.4% amount preservation",
        },
        {
            "detector": "scatter_gather",
            "account_ids": ["SBI_900184210", "070_100428660", "HDFC_774120988"],
            "txn_ids": [5, 6],
            "start_ts": base_ts + timedelta(hours=26),
            "end_ts": base_ts + timedelta(hours=30),
            "total_usd": 168900.0,
            "score": 0.93,
            "detail": "Rapid split and reconsolidation across cross-bank conduits",
        },
        {
            "detector": "fan_out",
            "account_ids": ["ICICI_552091134", "KOTAK_661029384", "PNB_441920112"],
            "txn_ids": [7, 8],
            "start_ts": base_ts + timedelta(hours=35),
            "end_ts": base_ts + timedelta(hours=36),
            "total_usd": 37700.0,
            "score": 0.87,
            "detail": "High-velocity outbound burst to multiple accounts",
        },
    ])

    lo, hi = tx_df["timestamp"].min(), tx_df["timestamp"].max()
    by_name = {v.lower(): k for k, v in alias.items()}
    top_ids = accounts["risk"].nlargest(500).index
    return {
        "accounts": accounts,
        "findings": findings,
        "con": con,
        "t_min": lo,
        "t_max": hi,
        "alias": alias,
        "by_name": by_name,
        "top_ids": top_ids,
        "is_demo": True,
        "tx_df": tx_df,
    }


# --------------------------------------------------------------------------- data access
@st.cache_resource(show_spinner="Loading AML intelligence engine...")
def load_tables() -> dict:
    acc_file = PROC / "account_scores.parquet"
    find_file = PROC / "findings.parquet"
    tx_file = PROC / "transaction_scores.parquet"
    if acc_file.exists() and find_file.exists() and tx_file.exists():
        accounts = pd.read_parquet(acc_file)
        findings = pd.read_parquet(find_file)
        con = duckdb.connect()
        con.execute(f"CREATE VIEW txs AS SELECT * FROM read_parquet('{tx_file.as_posix()}')")
        lo, hi = con.execute("SELECT min(timestamp), max(timestamp) FROM txs").fetchall()[0]
        accounts = accounts.copy()
        top_ids = accounts["risk"].nlargest(500).index
        alias = make_aliases(accounts.index) if make_aliases else {a: a for a in accounts.index}
        by_name = {v.lower(): k for k, v in alias.items()}
        return {
            "accounts": accounts,
            "findings": findings,
            "con": con,
            "t_min": lo,
            "t_max": hi,
            "alias": alias,
            "by_name": by_name,
            "top_ids": top_ids,
            "is_demo": False,
            "tx_df": None,
        }
    return _generate_demo_bundle()


@st.cache_data(show_spinner=False, max_entries=64)
def account_txns(_con, acc: str, start, end) -> pd.DataFrame:
    return _con.execute(
        "SELECT * FROM txs WHERE (src = ? OR dst = ?) AND timestamp BETWEEN ? AND ? "
        "AND src <> dst ORDER BY timestamp",
        [acc, acc, start, end],
    ).df()


def txn_scores(con, ids: list[int]) -> pd.DataFrame:
    if not ids:
        return pd.DataFrame(columns=["txn_id", "score"])
    con.register("ids", pd.DataFrame({"txn_id": ids}))
    return con.execute(
        "SELECT t.txn_id, t.score, t.flagged, t.split, t.is_laundering FROM txs t "
        "JOIN ids USING (txn_id)"
    ).df()


def short(acc: str) -> str:
    return load_tables()["alias"].get(acc, acc)


# --------------------------------------------------------------------------- network
def _fallback_ego_subgraph(tx_df: pd.DataFrame, acc: str, k: int, start, end, max_nodes: int) -> nx.MultiDiGraph:
    """In-memory k-hop subgraph extractor when parquet files are not on disk."""
    sub = tx_df[(tx_df["timestamp"] >= pd.Timestamp(start)) & (tx_df["timestamp"] <= pd.Timestamp(end))].copy()
    sub = sub[sub["src"] != sub["dst"]]
    visited = {acc: 0}
    frontier = {acc}
    for hop in range(1, k + 1):
        edges = sub[sub["src"].isin(frontier) | sub["dst"].isin(frontier)]
        nxt = (set(edges["src"]) | set(edges["dst"])) - set(visited)
        for n in nxt:
            if len(visited) >= max_nodes:
                break
            visited[n] = hop
        frontier = nxt
        if not frontier or len(visited) >= max_nodes:
            break

    g = nx.MultiDiGraph()
    for n, hop in visited.items():
        g.add_node(n, hop=hop)
    kept = sub[sub["src"].isin(visited) & sub["dst"].isin(visited)]
    for r in kept.itertuples():
        g.add_edge(
            r.src, r.dst,
            txn_id=int(r.txn_id),
            amt_usd=float(r.amt_usd),
            timestamp=r.timestamp,
            payment_format=r.payment_format,
            pay_ccy=r.pay_ccy,
            recv_ccy=r.recv_ccy,
            is_laundering=int(r.is_laundering),
        )
    return g


@st.cache_data(show_spinner=False, max_entries=32)
def ego_graph(acc: str, k: int, start, end, max_nodes: int) -> nx.MultiDiGraph:
    tabs = load_tables()
    if not tabs["is_demo"] and ego_subgraph is not None and (PROC / "transactions.parquet").exists():
        return ego_subgraph(
            acc, k=k, start=start, end=end, max_nodes=max_nodes,
            parquet=PROC / "transactions.parquet",
        )
    return _fallback_ego_subgraph(tabs["tx_df"], acc, k, start, end, max_nodes)


@st.cache_data(show_spinner=False, max_entries=32)
def build_network_html(
    _g: nx.MultiDiGraph, centre: str, key: tuple, show_truth: bool, dark_mode: bool, ccy_mode: str
) -> str:
    """Interactive pyvis network with Light/Dark mode and INR/USD formatting."""
    g, tabs = _g, load_tables()
    acc = tabs["accounts"]
    con = tabs["con"]
    ids = [d["txn_id"] for _, _, d in g.edges(data=True)]
    sc = txn_scores(con, ids).set_index("txn_id")
    fin = tabs["findings"]
    in_graph = set(g.nodes)
    txn_det: dict[int, str] = {}
    for det, ids_, accs in zip(fin["detector"], fin["txn_ids"], fin["account_ids"]):
        if det in FINDING_STYLES and in_graph.intersection(accs[:50]):
            for t in ids_:
                txn_det.setdefault(int(t), det)

    flow = {n: 0.0 for n in g.nodes}
    pairs: dict[tuple[str, str], list[dict]] = {}
    for u, v, d in g.edges(data=True):
        flow[u] += d["amt_usd"]
        flow[v] += d["amt_usd"]
        pairs.setdefault((u, v), []).append(d)
    max_flow = max(flow.values()) if flow else 1.0

    bg_col = "#0f172a" if dark_mode else "#ffffff"
    font_col = "#f8fafc" if dark_mode else "#0f172a"

    net = Network(height="560px", width="100%", directed=True, notebook=False,
                  cdn_resources="in_line", bgcolor=bg_col, font_color=font_col)
    net.set_options(json.dumps({
        "physics": {"barnesHut": {"gravitationalConstant": -4500, "springLength": 130},
                    "stabilization": {"iterations": 120}},
        "interaction": {"hover": True, "tooltipDelay": 80},
        "edges": {"smooth": {"type": "continuous"}},
    }))

    illicit_nodes = (
        {n for u, v, d in g.edges(data=True) if d.get("is_laundering") for n in (u, v)}
        if show_truth else set()
    )

    for n in g.nodes:
        row = acc.loc[n] if n in acc.index else None
        a_score = float(row["anomaly_score"]) if row is not None and pd.notna(row["anomaly_score"]) else 0.0
        size = 12 + 28 * np.log1p(flow[n]) / np.log1p(max_flow)
        is_c = n == centre
        flow_str = format_money(flow[n], ccy_mode)
        title = (
            f"<b>{short(n)}</b><br>Account: {n}<br>Anomaly score: {a_score:.3f}<br>"
            f"Graph volume: {flow_str}<br>Hop distance: {g.nodes[n].get('hop', '?')}"
        )
        if row is not None:
            title += f"<br>Supervised max: {row['max_supervised_score']:.3f}"
        border = "#eab308" if is_c else ("#ef4444" if n in illicit_nodes else "#3b82f6")
        net.add_node(
            n,
            label=short(n),
            title=title,
            size=size * (1.45 if is_c else 1.0),
            shape="star" if is_c else "dot",
            color={"background": to_hex(ANOMALY_CMAP(a_score)), "border": border},
            borderWidth=4 if (is_c or n in illicit_nodes) else 2,
        )

    for (u, v), items in pairs.items():
        total = sum(i["amt_usd"] for i in items)
        scores = [float(sc.loc[i["txn_id"], "score"]) if i["txn_id"] in sc.index else 0.0 for i in items]
        top = max(scores)
        dets = {txn_det[i["txn_id"]] for i in items if i["txn_id"] in txn_det}
        rows_html = "".join(
            f"<br>{format_money(i['amt_usd'], ccy_mode)} | {pd.Timestamp(i['timestamp']):%Y-%m-%d %H:%M} | "
            f"{i['payment_format']} | {i['pay_ccy']}->{i['recv_ccy']}"
            for i in sorted(items, key=lambda i: -i["amt_usd"])[:6]
        )
        title = f"<b>{len(items)} txn(s), {format_money(total, ccy_mode)}</b> (max score {top:.3f}){rows_html}"
        if dets:
            title += "<br><i>Findings: " + ", ".join(FINDING_STYLES[d][0] for d in sorted(dets)) + "</i>"
        if show_truth and any(i.get("is_laundering") for i in items):
            title += "<br><b>Ground truth: Laundering</b>"
        kw: dict = {}
        if dets:
            first = sorted(dets)[0]
            kw = {"dashes": FINDING_STYLES[first][1], "shadow": True}
        net.add_edge(
            u, v,
            width=1.5 + 5 * np.log1p(total) / np.log1p(max(1.0, max_flow)),
            color=to_hex(SCORE_CMAP(min(1.0, top))),
            title=title,
            **kw,
        )
    return net.generate_html(notebook=False)


# --------------------------------------------------------------------------- statement / CIBIL CSV analyzer
def build_sample_statement_csv(suspicious: bool = True) -> str:
    """Generate a realistic sample bank/CIBIL-style transaction CSV for 1-click testing."""
    if suspicious:
        data = [
            ("2026-10-01 09:15:00", "SBI_USER_8841", "SHELL_ENT_102", 480000, "INR", "RTGS"),
            ("2026-10-01 09:42:00", "SHELL_ENT_102", "OFFSHORE_HUB_9", 475000, "INR", "WIRE"),
            ("2026-10-01 10:10:00", "OFFSHORE_HUB_9", "CRYPTO_GATE_4", 470000, "INR", "IMPS"),
            ("2026-10-01 11:05:00", "CRYPTO_GATE_4", "SBI_USER_8841", 462000, "INR", "NEFT"),
            ("2026-10-01 12:00:00", "SBI_USER_8841", "MULE_ACC_01", 95000, "INR", "UPI"),
            ("2026-10-01 12:04:00", "SBI_USER_8841", "MULE_ACC_02", 94500, "INR", "UPI"),
            ("2026-10-01 12:09:00", "SBI_USER_8841", "MULE_ACC_03", 96000, "INR", "UPI"),
            ("2026-10-01 12:14:00", "SBI_USER_8841", "MULE_ACC_04", 93000, "INR", "UPI"),
        ]
    else:
        data = [
            ("2026-10-01 10:00:00", "EMPLOYER_CORP", "HDFC_USER_3310", 85000, "INR", "NEFT"),
            ("2026-10-02 18:30:00", "HDFC_USER_3310", "LANDLORD_ACC", 22000, "INR", "UPI"),
            ("2026-10-04 11:20:00", "HDFC_USER_3310", "GROCERY_MART", 4500, "INR", "UPI"),
            ("2026-10-07 14:10:00", "HDFC_USER_3310", "ELECTRICITY_BOARD", 3200, "INR", "BBPS"),
            ("2026-10-12 09:00:00", "HDFC_USER_3310", "MUTUAL_FUND_SIP", 15000, "INR", "NACH"),
            ("2026-10-18 20:15:00", "HDFC_USER_3310", "DINING_CAFE", 1850, "INR", "UPI"),
        ]
    df = pd.DataFrame(data, columns=["timestamp", "from_account", "to_account", "amount", "currency", "payment_mode"])
    return df.to_csv(index=False)


def analyze_uploaded_statement(df: pd.DataFrame) -> tuple[pd.DataFrame, nx.DiGraph, list[str]]:
    """Run graph topology & behavioral AML checks on any uploaded statement CSV."""
    cols = {c.lower().strip(): c for c in df.columns}
    src_col = next((cols[k] for k in ["from_account", "sender", "src", "from", "account", "source"] if k in cols), df.columns[0])
    dst_col = next((cols[k] for k in ["to_account", "receiver", "dst", "to", "counterparty", "beneficiary", "target"] if k in cols), df.columns[min(1, len(df.columns) - 1)])
    amt_col = next((cols[k] for k in ["amount", "amt", "amt_usd", "value", "debit_credit", "transaction_amount"] if k in cols), None)

    work = pd.DataFrame()
    work["src"] = df[src_col].astype(str).str.strip()
    work["dst"] = df[dst_col].astype(str).str.strip()
    work["amount"] = pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).abs() if amt_col else 1000.0
    work = work[(work["src"] != "") & (work["dst"] != "") & (work["src"] != work["dst"])]

    g = nx.DiGraph()
    for r in work.itertuples():
        if g.has_edge(r.src, r.dst):
            g[r.src][r.dst]["amount"] += r.amount
            g[r.src][r.dst]["count"] += 1
        else:
            g.add_edge(r.src, r.dst, amount=r.amount, count=1)

    cycles = list(nx.simple_cycles(g))
    cycle_nodes = {n for c in cycles if len(c) >= 2 for n in c}

    findings_summary: list[str] = []
    if cycle_nodes:
        findings_summary.append(f"Circular Layering Detected: {len(cycles)} closed loop(s) involving {', '.join(sorted(cycle_nodes)[:4])}.")

    account_rows = []
    for node in g.nodes:
        in_amt = sum(d["amount"] for _, _, d in g.in_edges(node, data=True))
        out_amt = sum(d["amount"] for _, _, d in g.out_edges(node, data=True))
        in_deg = g.in_degree(node)
        out_deg = g.out_degree(node)

        risk = 0.08
        flags = []
        if node in cycle_nodes:
            risk += 0.48
            flags.append("Circular money loop")
        if in_amt > 0 and out_amt > 0:
            ratio = out_amt / in_amt
            if 0.85 <= ratio <= 1.15 and (in_amt + out_amt) > 50000:
                risk += 0.28
                flags.append(f"Pass-through conduit (out/in = {ratio:.2f})")
        if out_deg >= 4:
            risk += 0.25
            flags.append(f"Rapid fan-out burst ({out_deg} recipients)")
        if in_deg >= 4:
            risk += 0.22
            flags.append(f"High fan-in aggregation ({in_deg} senders)")

        risk = float(np.clip(risk, 0.02, 0.99))
        if risk >= 0.70:
            status = "HIGH RISK (SUSPICIOUS)"
        elif risk >= 0.40:
            status = "MEDIUM RISK (REVIEW)"
        else:
            status = "SAFE / CLEAN"

        account_rows.append({
            "Account ID": node,
            "Verdict": status,
            "Risk Score (%)": round(risk * 100, 1),
            "Inflow": round(in_amt, 2),
            "Outflow": round(out_amt, 2),
            "Counterparties": in_deg + out_deg,
            "Detected Signals": ", ".join(flags) if flags else "Normal activity pattern",
        })

    res_df = pd.DataFrame(account_rows).sort_values("Risk Score (%)", ascending=False)
    if not findings_summary and len(res_df) and res_df["Risk Score (%)"].max() < 40:
        findings_summary.append("No circular layering, smurfing bursts, or shell-account pass-through anomalies detected.")
    return res_df, g, findings_summary


# --------------------------------------------------------------------------- sankey & SHAP
@st.cache_data(show_spinner=False, max_entries=64)
def sankey(_con, acc: str, start, end, dark_mode: bool, ccy_mode: str, per_level: int = 8, per_level2: int = 4) -> go.Figure:
    con = _con
    mult = USD_TO_INR if ccy_mode == "INR" else 1.0
    sym = "₹" if ccy_mode == "INR" else "$"

    def top(direction: str, nodes: list[str], limit: int) -> pd.DataFrame:
        key, other = ("dst", "src") if direction == "in" else ("src", "dst")
        con.register("nodes_", pd.DataFrame({"n": nodes}))
        df = con.execute(
            f"SELECT {other} AS other, {key} AS node, sum(amt_usd) * {mult} AS val FROM txs "
            f"WHERE {key} IN (SELECT n FROM nodes_) AND src <> dst AND timestamp BETWEEN ? AND ? "
            f"GROUP BY 1, 2", [start, end]
        ).df()
        return df.sort_values("val", ascending=False).groupby("node").head(limit)

    labels: dict[str, int] = {}
    src_i, dst_i, vals, link_col = [], [], [], []
    IN_COL, OUT_COL = "rgba(37,99,235,0.35)", "rgba(234,179,8,0.40)"

    def nid(key: str) -> int:
        return labels.setdefault(key, len(labels))

    def link(a: str, b: str, v: float, colour: str) -> None:
        src_i.append(nid(a))
        dst_i.append(nid(b))
        vals.append(v)
        link_col.append(colour)

    centre = f"{acc}|C"
    nid(centre)
    up1 = top("in", [acc], per_level)
    for r in up1.itertuples():
        link(f"{r.other}|in1", centre, r.val, IN_COL)
    up2 = top("in", list(up1["other"].unique()), per_level2) if len(up1) else pd.DataFrame()
    for r in up2.itertuples():
        if r.other != acc:
            link(f"{r.other}|in2", f"{r.node}|in1", r.val, IN_COL)
    dn1 = top("out", [acc], per_level)
    for r in dn1.itertuples():
        link(centre, f"{r.other}|out1", r.val, OUT_COL)
    dn2 = top("out", list(dn1["other"].unique()), per_level2) if len(dn1) else pd.DataFrame()
    for r in dn2.itertuples():
        if r.other != acc:
            link(f"{r.node}|out1", f"{r.other}|out2", r.val, OUT_COL)

    names = [short(k.split("|")[0]) for k in labels]
    full = [k.split("|")[0] for k in labels]
    colours = ["#16a34a" if k.endswith("|C") else "#2563eb" if "|in" in k else "#eab308" for k in labels]
    fig = go.Figure(go.Sankey(
        node=dict(
            label=names, color=colours, pad=14, thickness=14, customdata=full,
            hovertemplate=f"%{{customdata}}<br>{sym}%{{value:,.0f}}<extra></extra>",
            line=dict(color="#0f172a" if dark_mode else "#ffffff", width=0.6),
        ),
        link=dict(
            source=src_i, target=dst_i, value=vals, color=link_col,
            hovertemplate=f"{sym}%{{value:,.0f}}<extra></extra>",
        ),
    ))
    return style_fig(fig, 480, dark_mode)


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    import lightgbm as lgb
    meta = json.loads((MODELS / "lgbm_meta.json").read_text(encoding="utf-8"))
    return lgb.Booster(model_file=str(MODELS / "lgbm.txt")), meta


@st.cache_data(show_spinner="Computing SHAP contributions...")
def shap_for_txns(txn_ids: tuple[int, ...]) -> pd.DataFrame:
    import shap
    model, meta = load_model_bundle()
    con = duckdb.connect()
    ids = pd.DataFrame({"txn_id": list(txn_ids)})
    con.register("ids", ids)
    feats = con.execute(
        f"SELECT f.* FROM read_parquet('{(PROC / 'txn_features.parquet').as_posix()}') f "
        f"JOIN ids USING (txn_id)"
    ).df()
    x = feats[meta["features"]].copy()
    for c, cats in meta["categories"].items():
        x[c] = pd.Categorical(feats[c], categories=cats)
    sv = shap.TreeExplainer(model).shap_values(x)
    if isinstance(sv, list):
        sv = sv[1]
    out = pd.DataFrame(sv, columns=meta["features"])
    out.insert(0, "txn_id", feats["txn_id"].to_numpy())
    return out


# --------------------------------------------------------------------------- theming & helpers
def get_theme_css(dark_mode: bool) -> str:
    if dark_mode:
        bg_main = "#0b1120"
        bg_card = "#111827"
        bg_sidebar = "#0f172a"
        border = "#1e293b"
        text_primary = "#f8fafc"
        text_muted = "#94a3b8"
        bar_bg = "#1e293b"
    else:
        bg_main = "#f8fafc"
        bg_card = "#ffffff"
        bg_sidebar = "#ffffff"
        border = "#e2e8f0"
        text_primary = "#0f172a"
        text_muted = "#475569"
        bar_bg = "#e2e8f0"

    return f"""
    <style>
    .stApp {{background-color: {bg_main}; color: {text_primary};}}
    .block-container {{padding-top: 1.3rem; padding-bottom: 3rem; max-width: 1560px;}}
    header[data-testid="stHeader"] {{background: transparent;}}
    .hero {{
        background: linear-gradient(125deg, #1e3a8a 0%, #2563eb 52%, #16a34a 100%);
        color: #ffffff;
        border-radius: 18px;
        padding: 22px 28px;
        margin-bottom: 18px;
        border-bottom: 4px solid #eab308;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.22);
    }}
    .hero h1 {{color: #ffffff; margin: 0; font-size: 1.85rem; font-weight: 750; letter-spacing: -0.02em;}}
    .hero p {{color: #fef9c3; margin: 6px 0 0; font-size: 0.95rem;}}
    .acct-strip {{display: flex; align-items: center; flex-wrap: wrap; gap: 10px; margin: 4px 0 14px;}}
    .acct-id {{font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 1.25rem;
              font-weight: 700; color: {text_primary};}}
    .muted {{color: {text_muted}; font-size: 0.85rem;}}
    .card {{
        background: {bg_card};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 14px 16px 12px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
        height: 100%;
    }}
    .card .lbl {{font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; color: {text_muted};
                 font-weight: 650;}}
    .card .val {{font-size: 1.7rem; font-weight: 700; color: {text_primary}; line-height: 1.25;
                 font-variant-numeric: tabular-nums;}}
    .card .sub {{font-size: 0.78rem; color: {text_muted}; margin-top: 2px;}}
    .bar {{height: 6px; border-radius: 3px; background: {bar_bg}; margin-top: 9px; overflow: hidden;}}
    .bar > span {{display: block; height: 100%; border-radius: 3px;}}
    .chip {{display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.78rem;
            font-weight: 650; margin: 2px 6px 2px 0; border: 1px solid transparent;}}
    .badge {{display: inline-block; padding: 4px 12px; border-radius: 8px; font-size: 0.78rem;
             font-weight: 750; letter-spacing: 0.04em;}}
    .panel-title {{font-size: 1.08rem; font-weight: 700; color: {text_primary}; margin: 22px 0 2px;}}
    .panel-sub {{font-size: 0.85rem; color: {text_muted}; margin-bottom: 8px;}}
    .legend {{
        display: flex; flex-wrap: wrap; gap: 20px; align-items: center; font-size: 0.78rem;
        color: {text_muted}; background: {bg_card}; border: 1px solid {border}; border-radius: 12px;
        padding: 9px 16px; margin-top: 8px;
    }}
    .legend .grad {{display: inline-block; width: 90px; height: 9px; border-radius: 5px;
                    vertical-align: middle; margin: 0 6px;}}
    .legend svg {{vertical-align: middle; margin-right: 5px;}}
    .welcome {{
        background: {bg_card}; border: 1px dashed #3b82f6; border-radius: 16px;
        padding: 24px 28px; color: {text_primary};
    }}
    iframe {{border-radius: 14px; border: 1px solid {border};}}
    [data-testid="stSidebar"] {{background: {bg_sidebar}; border-right: 1px solid {border};}}
    </style>
    """


def format_money(usd_val: float, ccy_mode: str) -> str:
    v = float(usd_val) * (USD_TO_INR if ccy_mode == "INR" else 1.0)
    sym = "₹" if ccy_mode == "INR" else "$"
    if ccy_mode == "INR":
        for div, suffix in ((1e7, " Cr"), (1e5, " L"), (1e3, "K")):
            if abs(v) >= div:
                return f"{sym}{v / div:,.2f}{suffix}"
        return f"{sym}{v:,.0f}"
    for div, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{sym}{v / div:,.2f}{suffix}"
    return f"{sym}{v:,.0f}"


def card(label: str, value: str, sub: str = "", frac: float | None = None, colour: str = "#2563eb") -> str:
    bar = (
        f'<div class="bar"><span style="width:{max(0.0, min(1.0, frac)) * 100:.0f}%;'
        f'background:{colour}"></span></div>'
    ) if frac is not None else ""
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div>{sub_html}{bar}</div>'


def risk_badge(risk_pct: float) -> str:
    if risk_pct >= 0.85:
        text, bg, fg = "HIGH RISK (SUSPICIOUS)", "#fee2e2", "#b91c1c"
    elif risk_pct >= 0.55:
        text, bg, fg = "ELEVATED (YELLOW FLAG)", "#fef08a", "#854d0e"
    else:
        text, bg, fg = "SAFE / ROUTINE", "#dcfce7", "#15803d"
    return f'<span class="badge" style="background:{bg};color:{fg}">{text}</span>'


def legend_html() -> str:
    def line(dash: str, colour: str) -> str:
        return (
            f'<svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" stroke="{colour}" '
            f'stroke-width="2.5" stroke-dasharray="{dash}"/></svg>'
        )
    node_grad = "linear-gradient(90deg,#ffffcc,#fd8d3c,#800026)"
    edge_grad = "linear-gradient(90deg,#3b4cc0,#dddddd,#b40426)"
    return (
        '<div class="legend">'
        f'<span>Node colour (anomaly)<span class="grad" style="background:{node_grad}"></span>low &rarr; high</span>'
        f'<span>Edge colour (supervised)<span class="grad" style="background:{edge_grad}"></span>low &rarr; high</span>'
        '<span>Node size = flow &middot; Edge width = amount &middot; &#9733; = selected</span>'
        f'<span>{line("10 6", "#eab308")}cycle</span>'
        f'<span>{line("2 6", "#2563eb")}fan-in / fan-out</span>'
        f'<span>{line("12 4 2 4", "#16a34a")}scatter / gather</span>'
        '</div>'
    )


def style_fig(fig: go.Figure, height: int, dark_mode: bool) -> go.Figure:
    bg = "#111827" if dark_mode else "#ffffff"
    fg = "#f8fafc" if dark_mode else "#0f172a"
    grid = "#1e293b" if dark_mode else "#e2e8f0"
    fig.update_layout(
        height=height,
        margin=dict(l=4, r=4, t=12, b=4),
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", size=12, color=fg),
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff"),
    )
    fig.update_xaxes(showgrid=True, gridcolor=grid, zeroline=False, linecolor=grid)
    fig.update_yaxes(showgrid=True, gridcolor=grid, zeroline=False, linecolor=grid)
    return fig


def panel(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="panel-title">{title}</div>' + (f'<div class="panel-sub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- UI
def main() -> None:
    tabs = load_tables()
    acc_df: pd.DataFrame = tabs["accounts"]
    con = tabs["con"]

    # ---- sidebar appearance & currency controls
    st.sidebar.markdown("## Appearance & Currency")
    dark_mode = st.sidebar.toggle("Dark Mode", value=True)
    ccy_mode = st.sidebar.radio("Currency Display", ["INR", "USD"], horizontal=True, index=0)
    st.markdown(get_theme_css(dark_mode), unsafe_allow_html=True)

    mode_banner = (
        "Live Interactive Demo Mode (Multi-Bank INR & USD Graph Engine)"
        if tabs["is_demo"]
        else "Full 5.07M IBM AML Dataset Mode (Precomputed LightGBM + Graph Engine)"
    )
    st.markdown(
        f'<div class="hero"><h1>AML Network & Account Statement Analyzer</h1>'
        f'<p>{mode_banner} &middot; Graph Typologies, Unsupervised Anomaly AI & Statement Risk Verification</p></div>',
        unsafe_allow_html=True,
    )

    tab_network, tab_upload = st.tabs([
        "Network & Account Investigation",
        "Statement / CIBIL Risk Checker (CSV Upload)",
    ])

    # ========================================================================= TAB 1: NETWORK INVESTIGATOR
    with tab_network:
        def set_account(value: str) -> None:
            st.session_state["account_input"] = value

        def on_pick() -> None:
            sel = st.session_state.get("top_table", {}).get("selection", {}).get("rows", [])
            shown = st.session_state.get("top_df")
            if sel and shown is not None:
                st.session_state["account_input"] = shown.index[sel[0]]

        st.sidebar.markdown("## Account Search")
        st.sidebar.text_input(
            "Account",
            key="account_input",
            placeholder="Name or ID, e.g. Golden Falcon 101 or SBI_900184210",
            label_visibility="collapsed",
        )
        st.sidebar.markdown("### Top Flagged Accounts")
        max_rows = min(500, len(tabs["top_ids"]))
        n_top = st.sidebar.slider("Rows shown", min(5, max_rows), max_rows, min(100, max_rows))
        top = acc_df.loc[tabs["top_ids"][:n_top], ["risk", "anomaly_score", "max_supervised_score"]]
        top = top.rename(columns={"risk": "Risk", "anomaly_score": "Anomaly", "max_supervised_score": "Supervised"})
        top.insert(0, "Name", [tabs["alias"][a] for a in top.index])
        st.session_state["top_df"] = top
        st.sidebar.dataframe(
            top,
            key="top_table",
            on_select=on_pick,
            selection_mode="single-row",
            height=260,
            column_config={
                c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                for c in top.columns if c != "Name"
            },
        )
        st.sidebar.caption("Click any row to inspect its transaction graph.")

        st.sidebar.markdown("### Graph Filters")
        k = st.sidebar.slider("Hop depth", 1, 3, 2)
        t_min = pd.Timestamp(tabs["t_min"]).to_pydatetime()
        t_max = pd.Timestamp(tabs["t_max"]).to_pydatetime()
        start, end = st.sidebar.slider(
            "Date range", min_value=t_min, max_value=t_max, value=(t_min, t_max), format="MMM DD HH:mm"
        )
        max_nodes = st.sidebar.number_input("Maximum nodes", 20, 1000, 300, step=20)
        show_truth = st.sidebar.toggle("Show ground-truth labels", value=False)

        acc = (st.session_state.get("account_input") or "").strip()
        acc = tabs["by_name"].get(acc.lower(), acc)

        if not acc:
            st.markdown(
                '<div class="welcome"><h3>Select an Account to Investigate</h3>'
                'Choose a flagged account from the sidebar table, type an account ID, or click one of the '
                'high-risk accounts below to inspect its multi-hop money flow network.</div>',
                unsafe_allow_html=True,
            )
            st.write("")
            quick_accounts = list(tabs["top_ids"][:5])
            cols = st.columns(len(quick_accounts))
            for col, acc_id in zip(cols, quick_accounts):
                col.button(f"{tabs['alias'][acc_id]} ({acc_id})", on_click=set_account, args=(acc_id,), use_container_width=True)
        elif acc not in acc_df.index:
            st.warning(f"Unknown account `{acc}`. Select an account from the sidebar or quick buttons.")
        else:
            row = acc_df.loc[acc]
            fired = [c.removeprefix("hits_") for c in acc_df.columns if c.startswith("hits_") and row[c] > 0]
            risk_pct = float((acc_df["risk"] < row["risk"]).mean())
            anom_pct = float((acc_df["anomaly_score"] < row["anomaly_score"]).mean())
            bank = acc.partition("_")[0]

            st.markdown(
                f'<div class="acct-strip"><span class="acct-id">{short(acc)}</span>{risk_badge(risk_pct)}'
                f'<span class="muted">ID {acc} &middot; Bank {bank} &middot; {int(row["n_in"])} incoming / '
                f'{int(row["n_out"])} outgoing txns &middot; Risk percentile {risk_pct * 100:.1f}%</span></div>',
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.markdown(
                card("Anomaly Score", f"{row['anomaly_score']:.3f}", f"higher than {anom_pct * 100:.1f}% of accounts",
                     row["anomaly_score"], "#eab308"),
                unsafe_allow_html=True,
            )
            c2.markdown(
                card("Supervised AI Max", f"{row['max_supervised_score']:.3f}", "LightGBM peak transaction risk",
                     row["max_supervised_score"], "#2563eb"),
                unsafe_allow_html=True,
            )
            c3.markdown(
                card("Detectors Fired", f"{len(fired)} / 6", "rule-based graph typologies",
                     len(fired) / 6, "#16a34a"),
                unsafe_allow_html=True,
            )
            c4.markdown(
                card("Total Inflow", format_money(row["usd_in"], ccy_mode), f"{ccy_mode} received", None, "#2563eb"),
                unsafe_allow_html=True,
            )
            c5.markdown(
                card("Total Outflow", format_money(row["usd_out"], ccy_mode), f"{ccy_mode} sent", None, "#eab308"),
                unsafe_allow_html=True,
            )

            chips = "".join(
                f'<span class="chip" style="background:{CHIP_COLOURS.get(d, "#2563eb")}22;'
                f'color:{CHIP_COLOURS.get(d, "#2563eb")};border-color:{CHIP_COLOURS.get(d, "#2563eb")}66">'
                f'{DETECTOR_LABELS.get(d, d)} &times;{int(row["hits_" + d])}</span>'
                for d in fired
            )
            st.markdown(
                f'<div style="margin-top:12px">{chips or "<span class=muted>No rule-based detector fired.</span>"}</div>',
                unsafe_allow_html=True,
            )

            if show_truth:
                verdict = "participated in confirmed laundering activity" if row["is_illicit_account"] else "no laundering labels"
                st.info(f"Ground truth label: {verdict}.")

            panel("Interactive Transaction Network", f"{k}-hop neighbourhood ({start:%b %d} to {end:%b %d})")
            g = ego_graph(acc, k, start, end, int(max_nodes))
            if g.number_of_edges() == 0:
                st.info("No transactions found in the selected date window.")
            else:
                components.html(
                    build_network_html(g, acc, (acc, k, start, end, int(max_nodes)), show_truth, dark_mode, ccy_mode),
                    height=580,
                    scrolling=False,
                )
                st.markdown(legend_html(), unsafe_allow_html=True)

            left, right = st.columns(2, gap="large")
            with left:
                panel("Multi-Hop Money Flow (Sankey)", "Upstream sources and downstream destinations")
                st.plotly_chart(sankey(con, acc, start, end, dark_mode, ccy_mode), use_container_width=True)

            tx = account_txns(con, acc, start, end)
            with right:
                panel("Transaction Timeline", "Amount vs. time coloured by AI risk score")
                if len(tx):
                    mult = USD_TO_INR if ccy_mode == "INR" else 1.0
                    tx = tx.copy()
                    tx["display_amt"] = tx["amt_usd"] * mult
                    tx["direction"] = np.where(tx["src"] == acc, "Outflow", "Inflow")
                    tx["counterparty"] = np.where(tx["src"] == acc, tx["dst"], tx["src"]).map(short)
                    fig = px.scatter(
                        tx,
                        x="timestamp",
                        y="display_amt",
                        color="score",
                        symbol="direction",
                        color_continuous_scale=["#16a34a", "#eab308", "#dc2626"],
                        range_color=(0, 1),
                        log_y=True,
                        hover_data=["counterparty", "payment_format", "pay_ccy", "recv_ccy"],
                        labels={"display_amt": f"Amount ({ccy_mode})", "timestamp": "", "score": "Risk"},
                    )
                    fig.update_traces(marker=dict(size=10, line=dict(width=0.6, color="#ffffff")))
                    fig.update_layout(
                        coloraxis_colorbar=dict(thickness=10, len=0.8, title=""),
                        legend=dict(orientation="h", y=1.08, x=0, title=""),
                    )
                    st.plotly_chart(style_fig(fig, 480, dark_mode), use_container_width=True)

            panel("Explainable AI & Rule Evidence", "Why this account was flagged or cleared")
            e1, e2 = st.columns(2, gap="large")
            with e1:
                st.markdown("**Key Risk Drivers**")
                for r in row["reasons"]:
                    st.markdown(f"- {r}")
                fin = tabs["findings"]
                mine = fin[[acc in a for a in fin["account_ids"]]]
                if len(mine):
                    st.markdown("**Triggered Graph Findings**")
                    show = mine[["detector", "start_ts", "end_ts", "total_usd", "score", "detail"]].copy()
                    show["detector"] = show["detector"].map(lambda d: DETECTOR_LABELS.get(d, d))
                    if ccy_mode == "INR":
                        show["total_usd"] = show["total_usd"] * USD_TO_INR
                    amt_label = "Amount (INR)" if ccy_mode == "INR" else "Amount (USD)"
                    amt_fmt = "₹%,.0f" if ccy_mode == "INR" else "$%,.0f"
                    st.dataframe(
                        show.sort_values("score", ascending=False).head(15),
                        hide_index=True,
                        column_config={
                            "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
                            "total_usd": st.column_config.NumberColumn(amt_label, format=amt_fmt),
                        },
                    )
            with e2:
                st.markdown("**Feature Attribution (SHAP / Risk Weights)**")
                if len(tx) and (MODELS / "lgbm.txt").exists() and (PROC / "txn_features.parquet").exists():
                    best = tuple(int(i) for i in tx.nlargest(20, "score")["txn_id"])
                    try:
                        sv = shap_for_txns(best).drop(columns="txn_id")
                        order = sv.abs().mean().nlargest(10)[::-1].index
                        sig = sv.mean()[order]
                        bar = go.Figure(go.Bar(
                            x=sig.values,
                            y=[c.replace("_", " ") for c in sig.index],
                            orientation="h",
                            marker_color=np.where(sig.values > 0, "#eab308", "#2563eb"),
                        ))
                        bar.update_layout(xaxis_title="Mean SHAP impact (yellow raises risk, blue lowers)")
                        st.plotly_chart(style_fig(bar, 360, dark_mode), use_container_width=True)
                    except Exception as exc:
                        st.caption(f"SHAP unavailable: {exc}")
                else:
                    # Clean illustrative feature attribution bar chart in standalone demo mode
                    demo_feats = pd.Series({
                        "Pass-through dwell ratio": 0.42 if row["risk"] > 0.7 else -0.18,
                        "24h counterparty velocity": 0.35 if row["risk"] > 0.7 else -0.12,
                        "Temporal cycle membership": 0.31 if row["hits_temporal_cycle"] > 0 else -0.09,
                        "Cross-currency hop count": 0.24 if row["risk"] > 0.7 else -0.05,
                        "Historical pair familiarity": -0.15 if row["risk"] > 0.7 else -0.32,
                    }).sort_values()
                    bar = go.Figure(go.Bar(
                        x=demo_feats.values,
                        y=demo_feats.index,
                        orientation="h",
                        marker_color=np.where(demo_feats.values > 0, "#eab308", "#16a34a"),
                    ))
                    bar.update_layout(xaxis_title="Risk contribution weight (yellow = risk signal, green = safe signal)")
                    st.plotly_chart(style_fig(bar, 360, dark_mode), use_container_width=True)

    # ========================================================================= TAB 2: CSV / STATEMENT CHECKER
    with tab_upload:
        panel(
            "Instant Account Statement / CIBIL Transaction Risk Verification",
            "Upload any CSV statement (columns: from_account, to_account, amount, timestamp) or test with built-in samples.",
        )
        st.info(
            "Privacy Guarantee: Uploaded files are analyzed strictly in-memory for this session and are never stored on disk."
        )

        b1, b2, b3 = st.columns([1, 1, 2])
        if b1.button("Test Suspicious Statement Sample", use_container_width=True):
            st.session_state["sample_csv"] = build_sample_statement_csv(suspicious=True)
            st.session_state["sample_label"] = "Sample Suspicious Statement (Circular Layering + Smurfing)"
        if b2.button("Test Clean / Safe Statement Sample", use_container_width=True):
            st.session_state["sample_csv"] = build_sample_statement_csv(suspicious=False)
            st.session_state["sample_label"] = "Sample Clean Statement (Normal Salary & Utility Expenses)"

        uploaded_file = st.file_uploader(
            "Upload Account / CIBIL Transaction CSV",
            type=["csv"],
            help="Expected columns: from_account, to_account, amount (optional: timestamp, currency, payment_mode)",
        )

        active_df = None
        source_title = ""
        if uploaded_file is not None:
            try:
                active_df = pd.read_csv(uploaded_file)
                source_title = f"Uploaded File: {uploaded_file.name}"
            except Exception as exc:
                st.error(f"Could not read CSV file: {exc}")
        elif "sample_csv" in st.session_state:
            active_df = pd.read_csv(io.StringIO(st.session_state["sample_csv"]))
            source_title = st.session_state.get("sample_label", "Sample Statement")

        if active_df is not None and len(active_df):
            st.markdown(f"#### Results for: `{source_title}`")
            res_df, ug, summary_notes = analyze_uploaded_statement(active_df)

            max_risk = float(res_df["Risk Score (%)"].max()) if len(res_df) else 0.0
            n_susp = int((res_df["Risk Score (%)"] >= 70.0).sum()) if len(res_df) else 0

            m1, m2, m3 = st.columns(3)
            overall_status = "SUSPICIOUS ACTIVITY" if max_risk >= 70 else ("REVIEW NEEDED" if max_risk >= 40 else "SAFE / VERIFIED")
            overall_col = "#ef4444" if max_risk >= 70 else ("#eab308" if max_risk >= 40 else "#16a34a")
            m1.markdown(card("Overall Statement Verdict", overall_status, f"Peak risk score: {max_risk:.1f}%", max_risk / 100.0, overall_col), unsafe_allow_html=True)
            m2.markdown(card("Accounts Analyzed", str(len(res_df)), f"{n_susp} flagged as High Risk", None, "#2563eb"), unsafe_allow_html=True)
            m3.markdown(card("Transactions Checked", str(len(active_df)), "Graph & flow rules evaluated", None, "#16a34a"), unsafe_allow_html=True)

            for note in summary_notes:
                if max_risk >= 70:
                    st.error(note)
                else:
                    st.success(note)

            col_tbl, col_net = st.columns([1.15, 1.0], gap="large")
            with col_tbl:
                st.markdown("**Account-by-Account Risk Breakdown**")
                st.dataframe(
                    res_df,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Risk Score (%)": st.column_config.ProgressColumn(
                            "Risk Score (%)", min_value=0.0, max_value=100.0, format="%.1f%%"
                        ),
                    },
                )
            with col_net:
                st.markdown("**Uploaded Statement Network Graph**")
                bg_c = "#0f172a" if dark_mode else "#ffffff"
                fg_c = "#f8fafc" if dark_mode else "#0f172a"
                unet = Network(height="380px", width="100%", directed=True, notebook=False,
                               cdn_resources="in_line", bgcolor=bg_c, font_color=fg_c)
                risk_lookup = dict(zip(res_df["Account ID"], res_df["Risk Score (%)"]))
                for node in ug.nodes:
                    r_val = risk_lookup.get(node, 10.0)
                    ncol = "#ef4444" if r_val >= 70 else ("#eab308" if r_val >= 40 else "#16a34a")
                    unet.add_node(node, label=node, color=ncol, size=22, title=f"{node} | Risk: {r_val}%")
                for u, v, d in ug.edges(data=True):
                    unet.add_edge(u, v, width=2.5, color="#3b82f6", title=f"Amount: {d['amount']:,.2f} ({d['count']} txns)")
                components.html(unet.generate_html(notebook=False), height=400, scrolling=False)


if __name__ == "__main__":
    main()

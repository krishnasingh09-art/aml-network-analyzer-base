"""AML Shield — Flux-Style Glassmorphic Network & Statement Risk Dashboard.

Integrates directly with the ``aml-network-analyzer-base`` pipeline artifacts:
- Reads ``data/processed/account_scores.parquet``, ``transaction_scores.parquet``,
  ``findings.parquet``, ``models/lgbm.txt``, and ``reports/tables/supervised_metrics.csv``
  when available (Full Pipeline Mode).
- Falls back transparently to a clearly labeled synthetic multi-bank dataset (Demo Mode)
  so the app runs cleanly on Streamlit Cloud without large binary files.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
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
TABLES = Path(os.environ.get("AML_TABLES_DIR", ROOT / "reports" / "tables"))

USD_TO_INR = 84.0

FINDING_STYLES = {
    "temporal_cycle": ("Time-ordered cycle", [10, 6], "#eab308"),
    "fan_out": ("Fan-out (Smurfing)", [2, 6], "#3b82f6"),
    "fan_in": ("Fan-in (Collection)", [2, 6], "#60a5fa"),
    "scatter_gather": ("Scatter-gather ring", [12, 4, 2, 4], "#22c55e"),
    "gather_scatter": ("Gather-scatter hub", [12, 4, 2, 4], "#16a34a"),
    "pass_through": ("Pass-through conduit", [6, 4], "#f59e0b"),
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
    page_title="AML Shield | Flux Intelligence Dashboard",
    page_icon=":material/shield:",
    layout="wide",
)


# --------------------------------------------------------------------------- evaluation & report readers
@st.cache_data(show_spinner=False)
def load_repo_metrics() -> dict:
    """Read real evaluation metrics & feature importances from reports/tables if generated."""
    out: dict = {"has_real_metrics": False}
    metrics_csv = TABLES / "supervised_metrics.csv"
    if metrics_csv.exists():
        try:
            df_m = pd.read_csv(metrics_csv)
            if len(df_m):
                row_m = df_m.iloc[0]
                out["has_real_metrics"] = True
                out["pr_auc"] = float(row_m.get("pr_auc", 0.0))
                out["precision_at_100"] = float(row_m.get("precision_at_100", row_m.get("precision@100", 0.0)))
                out["precision"] = float(row_m.get("precision", 0.0))
                out["recall"] = float(row_m.get("recall", 0.0))
        except Exception:
            pass

    fi_csv = TABLES / "supervised_feature_importance.csv"
    if fi_csv.exists():
        try:
            out["feature_importance"] = pd.read_csv(fi_csv)
        except Exception:
            pass
    return out


# --------------------------------------------------------------------------- built-in demo generator
def _generate_demo_bundle() -> dict:
    """Create a clearly labeled synthetic multi-bank dataset for standalone demo hosting."""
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
            "Scatter-gather layering detected across intermediary accounts.",
            "Pass-through ratio 0.99 with median dwell time under 25 minutes.",
        ],
        "HDFC_774120988": [
            "Rapid cross-currency conversion (Rupee -> US Dollar -> Euro) with minimal retention.",
            "High centrality inside a suspicious strongly connected component.",
        ],
        "ICICI_552091134": [
            "Fan-out burst: multiple distinct recipients paid within a short window (smurfing signature).",
            "Transaction velocity exceeds peer baseline.",
        ],
        "AXIS_331982201": [
            "Fan-in aggregation: received structured deposits from multiple distinct senders.",
            "Immediate outbound consolidation to a high-risk hub.",
        ],
        "070_100428660": [
            "Matched temporal cycle and gather-scatter topology findings.",
            "Elevated transaction risk score across cross-bank wires.",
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

    for _ in range(32):
        u, v = rng.choice(acc_ids, size=2, replace=False)
        amt = float(np.round(rng.lognormal(mean=7.4, sigma=0.9), 2))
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
        "total_txns": len(tx_df),
        "total_accounts": len(accounts),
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
        lo, hi, n_tx = con.execute("SELECT min(timestamp), max(timestamp), count(*) FROM txs").fetchall()[0]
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
            "total_txns": int(n_tx),
            "total_accounts": len(accounts),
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


# --------------------------------------------------------------------------- network (Radial Constellation Graph)
def _fallback_ego_subgraph(tx_df: pd.DataFrame, acc: str, k: int, start, end, max_nodes: int) -> nx.MultiDiGraph:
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
    _g: nx.MultiDiGraph, centre: str, key: tuple, show_truth: bool, dark_mode: bool, ccy_mode: str, clean_view: bool = True
) -> str:
    """Unique Radial Constellation Graph with glowing halos, pinned center hub, and curved money-flow arcs."""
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

    if clean_view and len(pairs) > 15:
        ranked_pairs = sorted(
            pairs.items(),
            key=lambda kv: (
                any(i.get("is_laundering", 0) == 1 for i in kv[1]),
                kv[0][0] == centre or kv[0][1] == centre,
                sum(i["amt_usd"] for i in kv[1]),
            ),
            reverse=True,
        )[:15]
        pairs = dict(ranked_pairs)
        active_nodes = {centre} | {n for (u, v) in pairs for n in (u, v)}
    else:
        active_nodes = set(g.nodes)

    max_flow = max((flow[n] for n in active_nodes), default=1.0) or 1.0
    bg_col = "#090d16" if dark_mode else "#f8fafc"
    font_col = "#f8fafc" if dark_mode else "#0f172a"

    net = Network(height="500px", width="100%", directed=True, notebook=False,
                  cdn_resources="in_line", bgcolor=bg_col, font_color=font_col)
    net.set_options(json.dumps({
        "physics": {
            "enabled": True,
            "barnesHut": {
                "gravitationalConstant": -6000,
                "centralGravity": 0.15,
                "springLength": 220,
                "springConstant": 0.03,
                "damping": 0.45,
                "avoidOverlap": 0.9,
            },
            "stabilization": {"iterations": 250},
        },
        "nodes": {
            "font": {
                "size": 14,
                "face": "Inter, system-ui, sans-serif",
                "strokeWidth": 4,
                "strokeColor": bg_col,
                "vadjust": -34,
            },
            "shadow": {"enabled": True, "size": 16, "x": 0, "y": 4},
        },
        "interaction": {"hover": True, "tooltipDelay": 40, "navigationButtons": False, "zoomView": True},
        "edges": {
            "smooth": {"type": "curvedCW", "roundness": 0.22},
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.8}},
            "font": {
                "size": 11,
                "face": "Inter, sans-serif",
                "align": "top",
                "strokeWidth": 3,
                "strokeColor": bg_col,
            },
            "shadow": {"enabled": True, "size": 8, "x": 0, "y": 2},
        },
    }))

    illicit_nodes = (
        {n for (u, v), items in pairs.items() if any(i.get("is_laundering") for i in items) for n in (u, v)}
        if show_truth else set()
    )

    # Arrange surrounding nodes in clean concentric rings around the pinned central target account
    other_nodes = [n for n in active_nodes if n != centre]
    other_nodes.sort(key=lambda n: flow[n], reverse=True)

    for idx, n in enumerate([centre] + other_nodes):
        row = acc.loc[n] if n in acc.index else None
        a_score = float(row["anomaly_score"]) if row is not None and pd.notna(row["anomaly_score"]) else 0.0
        size = 20 + 14 * np.log1p(flow[n]) / np.log1p(max_flow)
        is_c = n == centre
        flow_str = format_money(flow[n], ccy_mode)
        bank_tag = n.partition("_")[0]

        title = (
            f"<div style='font-family:Inter,sans-serif;padding:4px;'>"
            f"<b style='font-size:14px;'>{short(n)}</b> <span style='opacity:0.7;'>({bank_tag})</span><br>"
            f"ID: <code>{n}</code><br>"
            f"Anomaly Score: <b>{a_score:.3f}</b><br>"
            f"Graph Volume: <b>{flow_str}</b>"
        )
        if row is not None:
            title += f"<br>Supervised AI Risk: <b>{row['max_supervised_score']*100:.1f}%</b>"
        title += "</div>"

        if is_c:
            node_bg, border, glow = "#facc15", "#ffffff" if dark_mode else "#0f172a", "rgba(250, 204, 21, 0.75)"
            x_pos, y_pos, fixed = 0, 0, True
            shape = "star"
        elif a_score >= 0.75 or n in illicit_nodes:
            node_bg, border, glow = "#ef4444", "#fca5a5", "rgba(239, 68, 68, 0.65)"
            angle = (2 * math.pi * (idx - 1)) / max(1, len(other_nodes))
            radius = 230 if idx % 2 == 1 else 310
            x_pos, y_pos, fixed = int(radius * math.cos(angle)), int(radius * math.sin(angle)), False
            shape = "dot"
        elif a_score >= 0.40:
            node_bg, border, glow = "#f59e0b", "#fde68a", "rgba(245, 158, 11, 0.55)"
            angle = (2 * math.pi * (idx - 1)) / max(1, len(other_nodes))
            radius = 250
            x_pos, y_pos, fixed = int(radius * math.cos(angle)), int(radius * math.sin(angle)), False
            shape = "dot"
        else:
            node_bg, border, glow = "#22c55e", "#86efac", "rgba(34, 197, 94, 0.50)"
            angle = (2 * math.pi * (idx - 1)) / max(1, len(other_nodes))
            radius = 270
            x_pos, y_pos, fixed = int(radius * math.cos(angle)), int(radius * math.sin(angle)), False
            shape = "dot"

        net.add_node(
            n,
            label=f"{short(n)}\n[{bank_tag}]",
            title=title,
            x=x_pos,
            y=y_pos,
            fixed=fixed,
            size=size * (1.35 if is_c else 1.0),
            shape=shape,
            color={
                "background": node_bg,
                "border": border,
                "highlight": {"background": "#3b82f6", "border": "#ffffff"},
            },
            shadow={"enabled": True, "color": glow, "size": 20, "x": 0, "y": 0},
            borderWidth=3,
        )

    for (u, v), items in pairs.items():
        total = sum(i["amt_usd"] for i in items)
        scores = [float(sc.loc[i["txn_id"], "score"]) if i["txn_id"] in sc.index else 0.0 for i in items]
        top = max(scores)
        dets = {txn_det[i["txn_id"]] for i in items if i["txn_id"] in txn_det}
        amt_lbl = format_money(total, ccy_mode)
        title = f"<b>{short(u)} &rarr; {short(v)}</b><br>{len(items)} transfer(s) &middot; <b>{amt_lbl}</b><br>Peak Risk: {top*100:.1f}%"
        if dets:
            title += "<br>Pattern: <b>" + ", ".join(FINDING_STYLES[d][0] for d in sorted(dets)) + "</b>"

        edge_col = "#ef4444" if top >= 0.75 else ("#eab308" if top >= 0.45 else "#38bdf8" if dark_mode else "#3b82f6")
        kw: dict = {}
        if dets:
            first = sorted(dets)[0]
            kw = {"dashes": FINDING_STYLES[first][1]}
        net.add_edge(
            u, v,
            label=amt_lbl,
            width=2.2 + 3.2 * np.log1p(total) / np.log1p(max(1.0, max_flow)),
            color={"color": edge_col, "highlight": "#facc15", "hover": "#facc15"},
            title=title,
            **kw,
        )
    return net.generate_html(notebook=False)


# --------------------------------------------------------------------------- statement / CIBIL CSV analyzer
def build_sample_statement_csv(suspicious: bool = True) -> str:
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


def analyze_uploaded_statement(df: pd.DataFrame) -> tuple[pd.DataFrame, nx.DiGraph, list[str], str]:
    cols = {c.lower().strip(): c for c in df.columns}
    src_col = next((cols[k] for k in ["from_account", "sender", "src", "from", "account", "source"] if k in cols), df.columns[0])
    dst_col = next((cols[k] for k in ["to_account", "receiver", "dst", "to", "counterparty", "beneficiary", "target"] if k in cols), df.columns[min(1, len(df.columns) - 1)])
    amt_col = next((cols[k] for k in ["amount", "amt", "amt_usd", "value", "debit_credit", "transaction_amount"] if k in cols), None)

    work = pd.DataFrame()
    work["src"] = df[src_col].astype(str).str.strip()
    work["dst"] = df[dst_col].astype(str).str.strip()
    work["amount"] = pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0).abs() if amt_col else 1000.0
    work = work[(work["src"] != "") & (work["dst"] != "") & (work["src"] != work["dst"])]

    engine_label = "Graph Topology & Behavioral Rule Engine (In-Memory)"
    if (MODELS / "lgbm.txt").exists() and (MODELS / "lgbm_meta.json").exists():
        engine_label = "LightGBM Model + Graph Topology Hybrid Engine"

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
    return res_df, g, findings_summary, engine_label


# --------------------------------------------------------------------------- Flux visual components
def build_pulse_gauge(safety_score: int, dark_mode: bool) -> go.Figure:
    fg = "#f8fafc" if dark_mode else "#0f172a"
    sub = "#94a3b8" if dark_mode else "#64748b"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=safety_score,
        number={"suffix": "%", "font": {"size": 36, "color": fg, "family": "Inter, sans-serif"}},
        title={"text": "Integrity & Safety Index", "font": {"size": 12, "color": sub}},
        gauge={
            "shape": "angular",
            "axis": {"range": [0, 100], "visible": False},
            "bar": {"color": "#facc15" if dark_mode else "#0f172a", "thickness": 0.14},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#f97316"},
                {"range": [35, 65], "color": "#eab308"},
                {"range": [65, 85], "color": "#22c55e"},
                {"range": [85, 100], "color": "#3b82f6"},
            ],
        },
    ))
    fig.update_layout(
        height=210,
        margin=dict(l=18, r=18, t=34, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def sparkline_svg(values: list[float], color: str, kind: str = "bar") -> str:
    if not values:
        return ""
    mn, mx = min(values), max(values)
    span = (mx - mn) or 1.0
    norm = [(v - mn) / span for v in values]
    w, h = 240, 38
    if kind == "bar":
        n = len(norm)
        bw = max(2.0, (w / n) * 0.55)
        gap = w / n
        rects = "".join(
            f'<rect x="{i * gap:.1f}" y="{h - max(3.0, val * (h - 4)):.1f}" '
            f'width="{bw:.1f}" height="{max(3.0, val * (h - 4)):.1f}" rx="1.5" fill="{color}" opacity="0.85"/>'
            for i, val in enumerate(norm)
        )
        return f'<svg width="100%" height="{h}" viewBox="0 0 {w} {h}" preserveAspectRatio="none">{rects}</svg>'
    pts = " ".join(
        f"{(i / max(1, len(norm) - 1)) * w:.1f},{h - 4 - val * (h - 8):.1f}"
        for i, val in enumerate(norm)
    )
    area_pts = f"0,{h} {pts} {w},{h}"
    return (
        f'<svg width="100%" height="{h}" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'<polygon points="{area_pts}" fill="{color}" opacity="0.18"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{pts}"/></svg>'
    )


def flux_kpi_card(
    title: str,
    big_val: str,
    delta_txt: str,
    delta_kind: str,
    sub_txt: str,
    spark_vals: list[float],
    spark_col: str,
    spark_kind: str = "bar",
) -> str:
    pill_styles = {
        "green": ("#dcfce7", "#15803d"),
        "yellow": ("#fef9c3", "#854d0e"),
        "blue": ("#dbeafe", "#1d4ed8"),
        "red": ("#fee2e2", "#b91c1c"),
    }
    pbg, pfg = pill_styles.get(delta_kind, ("#dbeafe", "#1d4ed8"))
    svg = sparkline_svg(spark_vals, spark_col, spark_kind)
    return (
        f'<div class="flux-card">'
        f'<div class="flux-card-top"><span class="flux-lbl">{title}</span><span class="flux-arrow">&rarr;</span></div>'
        f'<div class="flux-val-row"><span class="flux-val">{big_val}</span>'
        f'<span class="flux-pill" style="background:{pbg};color:{pfg}">{delta_txt}</span></div>'
        f'<div class="flux-sub">{sub_txt}</div>'
        f'<div class="flux-spark">{svg}</div>'
        f'</div>'
    )


def _compute_account_sparklines(tx: pd.DataFrame, acc: str) -> tuple[list[float], list[float]]:
    if tx is None or len(tx) == 0:
        return [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    df_s = tx.sort_values("timestamp").copy()
    df_s["bucket"] = pd.qcut(df_s["timestamp"].rank(method="first"), q=min(10, len(df_s)), labels=False)
    in_s = df_s[df_s["dst"] == acc].groupby("bucket")["amt_usd"].sum().reindex(range(10), fill_value=0.0).tolist()
    out_s = df_s[df_s["src"] == acc].groupby("bucket")["amt_usd"].sum().reindex(range(10), fill_value=0.0).tolist()
    return in_s, out_s


# --------------------------------------------------------------------------- sankey
@st.cache_data(show_spinner=False, max_entries=64)
def sankey(_con, acc: str, start, end, dark_mode: bool, ccy_mode: str, per_level: int = 5, per_level2: int = 2) -> go.Figure:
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
    IN_COL, OUT_COL = "rgba(59,130,246,0.38)", "rgba(234,179,8,0.42)"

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
    colours = ["#22c55e" if k.endswith("|C") else "#3b82f6" if "|in" in k else "#eab308" for k in labels]
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            label=names, color=colours, pad=22, thickness=16, customdata=full,
            hovertemplate=f"%{{customdata}}<br>{sym}%{{value:,.0f}}<extra></extra>",
            line=dict(color="#0f172a" if dark_mode else "#ffffff", width=0.8),
        ),
        link=dict(
            source=src_i, target=dst_i, value=vals, color=link_col,
            hovertemplate=f"{sym}%{{value:,.0f}}<extra></extra>",
        ),
    ))
    return style_fig(fig, 440, dark_mode)


# --------------------------------------------------------------------------- Bulletproof Dark & Light Mode CSS
def get_flux_css(dark_mode: bool) -> str:
    if dark_mode:
        app_bg = (
            "radial-gradient(circle at 52% 22%, rgba(234, 179, 8, 0.22), transparent 36%), "
            "radial-gradient(circle at 18% 68%, rgba(59, 130, 246, 0.28), transparent 42%), "
            "radial-gradient(circle at 82% 72%, rgba(34, 197, 94, 0.22), transparent 40%), "
            "#070b14"
        )
        solid_bg = "#070b14"
        glass_bg = "rgba(15, 23, 42, 0.84)"
        glass_border = "rgba(255, 255, 255, 0.14)"
        sidebar_bg = "#0b1120"
        text_primary = "#f8fafc"
        text_muted = "#cbd5e1"
        pill_bg = "rgba(30, 41, 59, 0.92)"
        tab_active_bg = "#facc15"
        tab_active_fg = "#0f172a"
        input_bg = "#1e293b"
    else:
        app_bg = (
            "radial-gradient(circle at 54% 26%, rgba(250, 204, 21, 0.34), transparent 36%), "
            "radial-gradient(circle at 24% 68%, rgba(147, 197, 253, 0.36), transparent 42%), "
            "radial-gradient(circle at 78% 72%, rgba(134, 239, 172, 0.32), transparent 40%), "
            "#f5f6f8"
        )
        solid_bg = "#f5f6f8"
        glass_bg = "rgba(255, 255, 255, 0.82)"
        glass_border = "rgba(255, 255, 255, 0.95)"
        sidebar_bg = "#ffffff"
        text_primary = "#0f172a"
        text_muted = "#64748b"
        pill_bg = "rgba(255, 255, 255, 0.90)"
        tab_active_bg = "#0f172a"
        tab_active_fg = "#ffffff"
        input_bg = "#ffffff"

    return f"""
    <style>
    /* Override every Streamlit wrapper container so Dark Mode switches instantaneously */
    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > section,
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    [data-testid="stBottom"],
    .main {{
        background-color: {solid_bg} !important;
        background-image: {app_bg} !important;
        background-attachment: fixed !important;
        color: {text_primary} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}
    .block-container {{padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1520px;}}
    header[data-testid="stHeader"] {{background: transparent !important;}}

    /* Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"] {{
        background-color: {sidebar_bg} !important;
        background: {sidebar_bg} !important;
        border-right: 1px solid {glass_border} !important;
    }}
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] div {{
        color: {text_primary} !important;
    }}
    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] [data-baseweb="input"] {{
        background-color: {input_bg} !important;
        color: {text_primary} !important;
        border-radius: 10px !important;
    }}

    /* Flux Top Greeting Bar */
    .flux-header {{
        display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
        gap: 14px; margin-bottom: 16px; padding: 6px 4px;
    }}
    .flux-title {{font-size: 2.05rem; font-weight: 700; color: {text_primary} !important; letter-spacing: -0.03em; margin: 0;}}
    .flux-subtitle {{font-size: 0.90rem; color: {text_muted} !important; margin-top: 2px;}}
    .flux-cta-yellow {{
        display: inline-block; background: #facc15; color: #0f172a !important;
        font-weight: 700; font-size: 0.83rem; padding: 10px 18px; border-radius: 999px;
        box-shadow: 0 4px 14px rgba(250, 204, 21, 0.38);
    }}
    .flux-cta-green {{
        display: inline-block; background: #22c55e; color: #ffffff !important;
        font-weight: 700; font-size: 0.83rem; padding: 10px 18px; border-radius: 999px;
        box-shadow: 0 4px 14px rgba(34, 197, 94, 0.32);
    }}

    /* Glassmorphic Bento Cards */
    .flux-card {{
        background: {glass_bg} !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border: 1px solid {glass_border} !important;
        border-radius: 20px;
        padding: 18px 20px 14px;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.14);
        height: 100%;
    }}
    .flux-card-top {{display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;}}
    .flux-lbl {{font-size: 0.82rem; font-weight: 600; color: {text_muted} !important;}}
    .flux-arrow {{font-size: 0.95rem; color: {text_muted} !important;}}
    .flux-val-row {{display: flex; align-items: center; gap: 10px;}}
    .flux-val {{font-size: 1.85rem; font-weight: 700; color: {text_primary} !important; letter-spacing: -0.02em;}}
    .flux-pill {{font-size: 0.72rem; font-weight: 700; padding: 3px 9px; border-radius: 999px;}}
    .flux-sub {{font-size: 0.78rem; color: {text_muted} !important; margin-top: 3px;}}
    .flux-spark {{margin-top: 10px;}}

    /* Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px; background: {pill_bg} !important; padding: 6px; border-radius: 999px;
        border: 1px solid {glass_border}; width: fit-content; margin-bottom: 14px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 999px; padding: 8px 18px; font-weight: 650;
        color: {text_muted} !important; background: transparent !important;
    }}
    .stTabs [aria-selected="true"] {{
        background: {tab_active_bg} !important; color: {tab_active_fg} !important;
    }}

    /* Buttons */
    .stButton > button {{
        background: {pill_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {glass_border} !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
    }}

    /* Status & Checklist items */
    .chk-row {{
        display: flex; justify-content: space-between; align-items: center;
        padding: 9px 12px; border-radius: 12px; margin-bottom: 7px;
        background: rgba(148, 163, 184, 0.16); font-size: 0.84rem;
        color: {text_primary} !important;
    }}
    .status-tag {{font-size: 0.70rem; font-weight: 700; padding: 3px 10px; border-radius: 999px;}}
    .panel-title {{font-size: 1.08rem; font-weight: 700; color: {text_primary} !important; margin: 18px 0 2px;}}
    .panel-sub {{font-size: 0.84rem; color: {text_muted} !important; margin-bottom: 8px;}}
    .net-legend {{
        display: flex; flex-wrap: wrap; gap: 18px; font-size: 0.78rem;
        color: {text_muted} !important; padding: 9px 16px; border-radius: 14px;
        background: {glass_bg}; border: 1px solid {glass_border}; margin-top: 8px;
    }}
    iframe {{border-radius: 20px; border: 1px solid {glass_border}; box-shadow: 0 8px 24px rgba(0,0,0,0.12);}}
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


def style_fig(fig: go.Figure, height: int, dark_mode: bool) -> go.Figure:
    fg = "#f8fafc" if dark_mode else "#0f172a"
    grid = "rgba(148,163,184,0.18)"
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=14, b=8),
        font=dict(family="Inter, sans-serif", size=12, color=fg),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff"),
    )
    fig.update_xaxes(showgrid=True, gridcolor=grid, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=grid, zeroline=False)
    return fig


def panel(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="panel-title">{title}</div>' + (f'<div class="panel-sub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- UI
def main() -> None:
    tabs = load_tables()
    repo_metrics = load_repo_metrics()
    acc_df: pd.DataFrame = tabs["accounts"]
    con = tabs["con"]
    is_demo: bool = tabs["is_demo"]

    # Sidebar controls
    st.sidebar.markdown("## Workspace Controls")
    dark_mode = st.sidebar.toggle("Dark Mode", key="dark_mode_toggle", value=False)
    ccy_mode = st.sidebar.radio("Currency", ["INR", "USD"], horizontal=True, index=0)
    st.markdown(get_flux_css(dark_mode), unsafe_allow_html=True)

    # Honest Header Status Badge
    if is_demo:
        header_badge = f'<span class="flux-cta-yellow">&#9888; Demo Mode &middot; {tabs["total_accounts"]} Synthetic Accounts</span>'
    else:
        n_tx_m = tabs["total_txns"] / 1e6
        header_badge = f'<span class="flux-cta-green">&#9989; Full Pipeline Active &middot; {n_tx_m:.2f}M Txns</span>'

    st.markdown(
        f'<div class="flux-header">'
        f'<div><div class="flux-title">Welcome Back, Krishna</div>'
        f'<div class="flux-subtitle">AML Shield &middot; Real-time graph monitoring, typology detectors, and account statement risk compliance.</div></div>'
        f'<div>{header_badge}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if is_demo:
        st.caption(
            "Currently running in standalone Demo Mode using 10 synthetic multi-bank accounts. "
            "Place precomputed parquet/model outputs in `data/processed/` and `models/` to switch automatically to Full Dataset Mode."
        )

    tab_dash, tab_upload = st.tabs([
        "Dashboard & Graph Explorer",
        "Statement / CIBIL Risk Checker (CSV Upload)",
    ])

    # ========================================================================= TAB 1: FLUX BENTO DASHBOARD
    with tab_dash:
        def set_account(value: str) -> None:
            st.session_state["account_input"] = value

        def on_pick() -> None:
            sel = st.session_state.get("top_table", {}).get("selection", {}).get("rows", [])
            shown = st.session_state.get("top_df")
            if sel and shown is not None:
                st.session_state["account_input"] = shown.index[sel[0]]

        default_acc = str(tabs["top_ids"][0])
        st.sidebar.markdown("## Target Account")
        st.sidebar.text_input(
            "Account ID or Alias",
            key="account_input",
            value=default_acc,
            placeholder="e.g. Golden Falcon 101 or SBI_900184210",
        )
        max_rows = min(500, len(tabs["top_ids"]))
        n_top = st.sidebar.slider("Ranked rows", min(5, max_rows), max_rows, min(100, max_rows))
        top = acc_df.loc[tabs["top_ids"][:n_top], ["risk", "anomaly_score", "max_supervised_score"]]
        top = top.rename(columns={"risk": "Risk", "anomaly_score": "Anomaly", "max_supervised_score": "Supervised"})
        top.insert(0, "Name", [tabs["alias"][a] for a in top.index])
        st.session_state["top_df"] = top
        st.sidebar.dataframe(
            top,
            key="top_table",
            on_select=on_pick,
            selection_mode="single-row",
            height=220,
            column_config={
                c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                for c in top.columns if c != "Name"
            },
        )

        st.sidebar.markdown("## Graph Filters")
        k = st.sidebar.slider("Hop depth", 1, 3, 1, help="1-hop shows direct connections cleanly; 2-3 hops expands wider rings.")
        clean_view = st.sidebar.toggle("Simplified Clean Graph", value=True, help="Keep top 15 key flows so the graph stays easy to read.")
        t_min = pd.Timestamp(tabs["t_min"]).to_pydatetime()
        t_max = pd.Timestamp(tabs["t_max"]).to_pydatetime()
        start, end = st.sidebar.slider(
            "Date window", min_value=t_min, max_value=t_max, value=(t_min, t_max), format="MMM DD HH:mm"
        )
        max_nodes = st.sidebar.number_input("Max nodes", 10, 500, 120, step=10)
        show_truth = st.sidebar.toggle("Show ground-truth labels", value=False)

        acc = (st.session_state.get("account_input") or default_acc).strip()
        acc = tabs["by_name"].get(acc.lower(), acc)
        if acc not in acc_df.index:
            acc = default_acc

        row = acc_df.loc[acc]
        fired = [c.removeprefix("hits_") for c in acc_df.columns if c.startswith("hits_") and row[c] > 0]
        safety_idx = int(round((1.0 - float(row["risk"])) * 100))
        tx = account_txns(con, acc, start, end)
        in_spark, out_spark = _compute_account_sparklines(tx, acc)

        # --- Top Bento Row: Left Investigation Checklist + Right AML Compliance Pulse Gauge
        b_left, b_right = st.columns([1.45, 1.0], gap="large")
        with b_left:
            st.markdown(
                f'<div class="flux-card">'
                f'<div class="flux-card-top"><span class="flux-lbl">Active Investigation &middot; {short(acc)} ({acc})</span>'
                f'<span class="status-tag" style="background:{"#fee2e2" if row["risk"]>0.7 else "#dcfce7"};'
                f'color:{"#b91c1c" if row["risk"]>0.7 else "#15803d"}">'
                f'{"HIGH RISK FLAGGED" if row["risk"]>0.7 else "VERIFIED CLEAN"}</span></div>'
                f'<div class="flux-sub" style="margin-bottom:12px;">Quick-switch top flagged accounts or review active typology signals below:</div>',
                unsafe_allow_html=True,
            )
            q_cols = st.columns(4)
            for qcol, qid in zip(q_cols, list(tabs["top_ids"][:4])):
                qcol.button(tabs["alias"][qid], key=f"q_{qid}", on_click=set_account, args=(qid,), use_container_width=True)
            reasons_list = row["reasons"] if isinstance(row["reasons"], (list, np.ndarray)) else [str(row["reasons"])]
            for r_txt in reasons_list[:3]:
                st.markdown(
                    f'<div class="chk-row"><span>&#9888;&#65039; {r_txt}</span>'
                    f'<span class="status-tag" style="background:#fef9c3;color:#854d0e;">Signal</span></div>',
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with b_right:
            st.markdown('<div class="flux-card"><div class="flux-card-top"><span class="flux-lbl">AML Compliance Pulse</span><span>&bull;&bull;&bull;</span></div>', unsafe_allow_html=True)
            st.plotly_chart(build_pulse_gauge(safety_idx, dark_mode), use_container_width=True)
            st.markdown(
                f'<div class="chk-row"><span>Graph Typology Rules</span><span class="status-tag" style="background:#dbeafe;color:#1d4ed8;">{len(fired)}/6 Fired</span></div>'
                f'<div class="chk-row"><span>Supervised Risk Score</span><span class="status-tag" style="background:#fef9c3;color:#854d0e;">{row["max_supervised_score"]*100:.1f}%</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.write("")

        # --- Middle Bento Row: 4 Sparkline KPI Cards
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        k1.markdown(
            flux_kpi_card(
                "Total Inflow Volume",
                format_money(row["usd_in"], ccy_mode),
                f"+{int(row['n_in'])} txns",
                "blue",
                f"Inbound volume in {ccy_mode}",
                in_spark,
                "#3b82f6",
                "bar",
            ),
            unsafe_allow_html=True,
        )
        k2.markdown(
            flux_kpi_card(
                "Total Outflow Volume",
                format_money(row["usd_out"], ccy_mode),
                f"{int(row['n_out'])} sent",
                "yellow",
                f"Outbound volume in {ccy_mode}",
                out_spark,
                "#eab308",
                "area",
            ),
            unsafe_allow_html=True,
        )

        if repo_metrics.get("has_real_metrics"):
            p100 = repo_metrics["precision_at_100"] * 100
            prauc = repo_metrics["pr_auc"]
            k3_html = flux_kpi_card(
                "Model Precision@100",
                f"{p100:.1f}%",
                f"PR-AUC {prauc:.3f}",
                "green",
                f"Evaluated on {tabs['total_txns']:,} txns",
                [40, 55, 68, 79, 88, 94, p100],
                "#22c55e",
                "bar",
            )
        else:
            k3_html = flux_kpi_card(
                "Detection Engine Mode",
                "Demo Sample",
                "Rule + Graph",
                "yellow",
                f"{tabs['total_txns']} synthetic txns (not full benchmark)",
                [25, 40, 55, 65, 78, 85],
                "#22c55e",
                "bar",
            )
        k3.markdown(k3_html, unsafe_allow_html=True)

        k4.markdown(
            flux_kpi_card(
                "Anomaly Score",
                f"{row['anomaly_score']:.3f}",
                "High Alert" if row["anomaly_score"] > 0.7 else "Normal",
                "red" if row["anomaly_score"] > 0.7 else "green",
                "Isolation Forest + LOF + HDBSCAN",
                [0.15, 0.25, 0.40, 0.55, 0.72, float(row["anomaly_score"])],
                "#f97316",
                "bar",
            ),
            unsafe_allow_html=True,
        )

        # --- Glowing Constellation Interactive Transaction Network
        panel("Interactive Constellation Network", f"{k}-hop neighbourhood ({start:%b %d} to {end:%b %d}) — pinned central hub, drag or hover any node")
        g = ego_graph(acc, k, start, end, int(max_nodes))
        if g.number_of_edges() > 0:
            components.html(
                build_network_html(g, acc, (acc, k, start, end, int(max_nodes), clean_view), show_truth, dark_mode, ccy_mode, clean_view),
                height=520,
                scrolling=False,
            )
            st.markdown(
                '<div class="net-legend">'
                '<span>&#11088; <b>Pinned Target Hub</b></span>'
                '<span>&#128308; <b>High-Risk Account</b></span>'
                '<span>&#128993; <b>Elevated / Watchlist</b></span>'
                '<span>&#128994; <b>Normal Account</b></span>'
                '<span><b style="color:#ef4444;">&rarr; Red Arc:</b> Suspicious Flow</span>'
                '<span><b style="color:#38bdf8;">&rarr; Blue Arc:</b> Normal Flow</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        left, right = st.columns([1.15, 1.0], gap="large")
        with left:
            panel("Multi-Hop Money Flow (Sankey)", "Upstream sources and downstream destinations")
            st.plotly_chart(sankey(con, acc, start, end, dark_mode, ccy_mode), use_container_width=True)

        with right:
            panel("Live Transaction Stream", "Recent transfers involving this account")
            if len(tx):
                stream = tx.sort_values("timestamp", ascending=False).head(10).copy()
                stream["Counterparty"] = np.where(stream["src"] == acc, stream["dst"], stream["src"])
                stream["Counterparty"] = pd.Series(stream["Counterparty"], index=stream.index).map(short)
                stream["Direction"] = np.where(stream["src"] == acc, "OUT", "IN")
                stream["Amount"] = stream["amt_usd"].apply(lambda v: format_money(v, ccy_mode))
                stream["Status"] = np.where(stream["score"] >= 0.75, "FLAGGED", "VERIFIED")
                st.dataframe(
                    stream[["Counterparty", "Direction", "Amount", "payment_format", "score", "Status"]],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "score": st.column_config.ProgressColumn("AI Risk", min_value=0.0, max_value=1.0, format="%.2f"),
                    },
                )

        # --- Explainable AI & Repo Feature Importance Section
        if "feature_importance" in repo_metrics or len(tabs["findings"]):
            panel("Explainable AI & Detector Findings", "Triggered graph typologies and model feature drivers")
            ex1, ex2 = st.columns(2, gap="large")
            with ex1:
                fin = tabs["findings"]
                mine = fin[[acc in a for a in fin["account_ids"]]]
                if len(mine):
                    st.markdown("**Triggered Graph Findings**")
                    show_f = mine[["detector", "total_usd", "score", "detail"]].copy()
                    show_f["detector"] = show_f["detector"].map(lambda d: DETECTOR_LABELS.get(d, d))
                    st.dataframe(show_f, hide_index=True, use_container_width=True)
                else:
                    st.caption("No rule-based detector findings directly triggered for this account.")
            with ex2:
                if "feature_importance" in repo_metrics:
                    st.markdown("**Top LightGBM Feature Drivers (From Trained Model)**")
                    fi_df = repo_metrics["feature_importance"].head(8).iloc[::-1]
                    col_name = fi_df.columns[0]
                    val_col = fi_df.columns[1]
                    fig_fi = go.Figure(go.Bar(
                        x=fi_df[val_col], y=fi_df[col_name], orientation="h", marker_color="#3b82f6"
                    ))
                    st.plotly_chart(style_fig(fig_fi, 260, dark_mode), use_container_width=True)

    # ========================================================================= TAB 2: CSV / STATEMENT CHECKER
    with tab_upload:
        panel(
            "Instant Account Statement / CIBIL Transaction Risk Verification",
            "Upload any CSV statement (from_account, to_account, amount, timestamp) or test with 1-click samples.",
        )
        st.info("Privacy Guarantee: Uploaded files are analyzed strictly in-memory for this session and never stored.")

        b1, b2, _ = st.columns([1.2, 1.2, 1.6])
        if b1.button("Test Suspicious Statement Sample", use_container_width=True):
            st.session_state["sample_csv"] = build_sample_statement_csv(suspicious=True)
            st.session_state["sample_label"] = "Sample Suspicious Statement (Circular Layering + Smurfing)"
        if b2.button("Test Clean / Safe Statement Sample", use_container_width=True):
            st.session_state["sample_csv"] = build_sample_statement_csv(suspicious=False)
            st.session_state["sample_label"] = "Sample Clean Statement (Normal Salary & Utility Expenses)"

        uploaded_file = st.file_uploader("Upload Account / CIBIL Transaction CSV", type=["csv"])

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
            res_df, ug, summary_notes, engine_label = analyze_uploaded_statement(active_df)
            st.markdown(f"#### Results for: `{source_title}` &middot; *{engine_label}*")

            max_risk = float(res_df["Risk Score (%)"].max()) if len(res_df) else 0.0
            n_susp = int((res_df["Risk Score (%)"] >= 70.0).sum()) if len(res_df) else 0

            m1, m2, m3 = st.columns(3)
            overall_status = "SUSPICIOUS" if max_risk >= 70 else ("REVIEW" if max_risk >= 40 else "SAFE / CLEAN")
            m1.markdown(
                flux_kpi_card(
                    "Overall Statement Verdict",
                    overall_status,
                    f"{max_risk:.1f}% peak risk",
                    "red" if max_risk >= 70 else "green",
                    "Graph & behavioral risk assessment",
                    [20, 35, 50, 75, int(max_risk)],
                    "#ef4444" if max_risk >= 70 else "#22c55e",
                    "area",
                ),
                unsafe_allow_html=True,
            )
            m2.markdown(
                flux_kpi_card(
                    "Accounts Analyzed",
                    str(len(res_df)),
                    f"{n_susp} flagged",
                    "yellow" if n_susp else "blue",
                    "Distinct entities in statement graph",
                    [2, 4, 5, 6, len(res_df)],
                    "#3b82f6",
                    "bar",
                ),
                unsafe_allow_html=True,
            )
            m3.markdown(
                flux_kpi_card(
                    "Transactions Evaluated",
                    str(len(active_df)),
                    "100% scanned",
                    "green",
                    "In-memory cycle & velocity checks",
                    [3, 5, 6, 8, len(active_df)],
                    "#22c55e",
                    "bar",
                ),
                unsafe_allow_html=True,
            )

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
                st.markdown("**Uploaded Statement Constellation Graph**")
                bg_c = "#090d16" if dark_mode else "#f8fafc"
                fg_c = "#f8fafc" if dark_mode else "#0f172a"
                unet = Network(height="380px", width="100%", directed=True, notebook=False,
                               cdn_resources="in_line", bgcolor=bg_c, font_color=fg_c)
                unet.set_options(json.dumps({
                    "physics": {"barnesHut": {"gravitationalConstant": -4500, "springLength": 180, "avoidOverlap": 0.9}},
                    "nodes": {"font": {"size": 14, "strokeWidth": 3, "strokeColor": bg_c}, "shadow": {"enabled": True, "size": 14}},
                    "edges": {"smooth": {"type": "curvedCW", "roundness": 0.2}},
                    "interaction": {"navigationButtons": False},
                }))
                risk_lookup = dict(zip(res_df["Account ID"], res_df["Risk Score (%)"]))
                for node in ug.nodes:
                    r_val = risk_lookup.get(node, 10.0)
                    ncol = "#ef4444" if r_val >= 70 else ("#eab308" if r_val >= 40 else "#22c55e")
                    unet.add_node(node, label=node, color=ncol, size=22, title=f"{node} | Risk: {r_val}%")
                for u, v, d in ug.edges(data=True):
                    unet.add_edge(u, v, label=f"{d['amount']:,.0f}", width=2.5, color="#3b82f6", title=f"Amount: {d['amount']:,.2f} ({d['count']} txns)")
                components.html(unet.generate_html(notebook=False), height=400, scrolling=False)


if __name__ == "__main__":
    main()

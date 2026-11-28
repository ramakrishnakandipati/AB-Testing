"""'End-to-end flow' tab: the whole experiment lifecycle, one stage at a time, each with >= 2 worked examples and stage metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.bandits.contextual_bandits import ARMS
from src.bayesian.beta_binomial import posterior_density_grid
from src.evaluation import e2e_flow as E

BLUE, GREY, GREEN, RED, AMBER = "#0b6bcb", "#8a94a6", "#1a9850", "#d73027", "#f1a340"
OVERVIEW = "Flow overview"
NAMES = [OVERVIEW] + E.STAGES


@st.cache_data(show_spinner="Running the end-to-end flow...")
def _flow(_R, key: float):
    from data.synthetic_generator import load_background_tests, load_sessions
    return E.build(_R, load_sessions(), load_background_tests(), _models())


@st.cache_resource(show_spinner=False)
def _models():
    return E.load_models()


def _metric_row(metrics: dict) -> None:
    cols = st.columns(len(metrics))
    for c, (k, v) in zip(cols, metrics.items()):
        c.metric(k, v)


def _verdict(e: dict) -> None:
    (st.success if e["ok"] else st.warning)(("PASS: " if e["ok"] else "FLAG: ") + e["verdict"])


def _examples(exs: list[dict]) -> None:
    cols = st.columns(len(exs))
    for c, e in zip(cols, exs):
        with c:
            st.markdown(f"**{e['title']}**")
            st.caption(e["story"])
            st.dataframe(pd.DataFrame({"Metric": list(e["metrics"]), "Value": [str(v) for v in e["metrics"].values()]}), hide_index=True,
                         use_container_width=True)
            _verdict(e)


def _flow_graph(res: dict) -> str:
    fill = {True: "#d9f0d3", False: "#fde0dd"}
    nodes = "\n".join(f'n{i} [label="{E.STAGES[i]}", fillcolor="{fill[res["stage_health"][i]]}"];' for i in range(9))
    edges = " -> ".join(f"n{i}" for i in range(9))
    return f'digraph {{ rankdir=LR; node [shape=box, style="rounded,filled", fontsize=11, color="#8a94a6"]; {nodes} {edges}; }}'


def _stage_charts(i: int, R: dict, res: dict) -> None:
    st_ = res["stages"][i]
    if i == 3:
        fig = go.Figure()
        for e, col in zip(st_["examples"], (BLUE, GREY)):
            t = e["traj"]
            fig.add_scatter(x=t["n"], y=np.maximum(t["always_valid_p"], 1e-12), name=e["kind"], line_color=col)
        fig.add_hline(y=0.05, line_dash="dash", annotation_text="alpha = 0.05")
        fig.update_layout(title="Always-valid p-value while the experiment runs", xaxis_title="sessions per arm", yaxis_title="p (log)", yaxis_type="log", height=330, margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
    elif i == 4:
        t = pd.DataFrame(st_["table"])
        fig = go.Figure()
        fig.add_bar(x=t["method"], y=t["empirical_fdr"] * 100, name="False-discovery rate (%)", marker_color=RED)
        fig.add_bar(x=t["method"], y=t["power"] * 100, name="Power (%)", marker_color=GREEN)
        fig.update_layout(barmode="group", height=320, margin=dict(t=30, b=30), yaxis_title="%")
        st.plotly_chart(fig, use_container_width=True)
    elif i == 5:
        b = R["bayesian"]["risk_transparency"]
        fig = go.Figure()
        for tag, a, bb, col in [("A control", b["posterior_control"]["alpha"], b["posterior_control"]["beta"], GREY), ("A treatment", b["posterior_treatment"]["alpha"], b["posterior_treatment"]["beta"], BLUE)]:
            x, y = posterior_density_grid(int(a - 1), int(a + bb - 2))
            fig.add_scatter(x=x, y=y, name=tag, fill="tozeroy", line_color=col)
        sc = E.SCN_EARLY
        for tag, k, n, col in [("B control (early)", sc["cc"], sc["nc"], AMBER), ("B treatment (early)", sc["tc"], sc["nt"], GREEN)]:
            x, y = posterior_density_grid(k, n)
            fig.add_scatter(x=x, y=y, name=tag, line=dict(color=col, dash="dot"))
        fig.update_layout(title="Posterior conversion rate: plenty of data (solid) vs an early look (dotted)", xaxis_title="conversion rate", height=330, margin=dict(t=50, b=30))
        st.plotly_chart(fig, use_container_width=True)
    elif i == 6:
        ad = R["interaction"]["additivity"]
        names = ["Neither", "Risk only", "Scarcity only", "Both"]
        vals = [ad["cvr"][k] * 100 for k in ("neither", "risk_only", "scarcity_only", "both")]
        fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[GREY, BLUE, AMBER, GREEN], text=[f"{v:.2f}%" for v in vals], textposition="outside"))
        fig.update_layout(yaxis_title="conversion rate (%)", height=300, margin=dict(t=20, b=30))
        st.plotly_chart(fig, use_container_width=True)
    elif i == 7:
        fig = go.Figure()
        for e, col in zip(st_["examples"], (BLUE, AMBER)):
            fig.add_bar(x=ARMS, y=[v * 100 for v in e["arm_true"]], name=e["title"], marker_color=col)
        fig.update_layout(barmode="group", yaxis_title="true conversion rate of each arm (%)", height=320, margin=dict(t=20, b=30))
        st.plotly_chart(fig, use_container_width=True)


def _scorecard(res: dict) -> None:
    s8 = res["stages"][8]
    gate = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    rows = [{"Experiment": r["experiment"], "Primary metric": r["metric"], "Relative lift": f"{r['lift'] * 100:+.1f}%", "p-value": f"{r['p']:.1e}",
             "P(T>C)": f"{r['p_beats']:.3f}", "SRM": gate(r["gates"]["SRM"]), "Significant": gate(r["gates"]["Significant"]),
             "Bayesian": gate(r["gates"]["P(T>C) >= 0.95"]), "Cancellation": f"{gate(r['gates']['Cancel guardrail'])} ({r['cancel_delta'] * 100:+.1f} pp)",
             "Net revenue": f"{gate(r['gates']['Revenue guardrail'])} ({r['net_delta']:+.2f} USD)", "Decision": r["decision"]} for r in s8["rows"]]
    df = pd.DataFrame(rows)
    paint = lambda v: ("background-color:#d9f0d3" if str(v).startswith(("PASS", "SHIP")) else "background-color:#fde0dd" if str(v).startswith(("FAIL", "HOLD")) else "")  # noqa: E731
    st.dataframe(df.style.map(paint), hide_index=True, use_container_width=True)
    st.markdown("**Platform-level metrics**")
    items = list(s8["platform"].items())
    for chunk in (items[:4], items[4:]):
        cols = st.columns(len(chunk))
        for c, (k, v) in zip(cols, chunk):
            c.metric(k, v)
    near = [r for r in s8["rows"] if r["cancel_delta"] > 0.04]
    if near:
        st.caption("Watch item: " + ", ".join(f"{r['experiment']} cancellations are up {r['cancel_delta'] * 100:.1f} pp against the 6 pp limit" for r in near) + ". A passing gate with little headroom deserves a closer look.")


def render(R: dict) -> None:
    st.subheader("End-to-end flow: from raw sessions to a ship decision")
    st.caption("Every stage is shown with its own metrics and at least two worked examples: real simulated experiments plus stress scenarios that trigger each failure mode.")
    res = _flow(R, float(R["runtime_seconds"]))
    stage = st.radio("Stage", NAMES, horizontal=True, label_visibility="collapsed", key="e2e_stage")
    if stage == OVERVIEW:
        st.graphviz_chart(_flow_graph(res), use_container_width=True)
        st.caption("Green = the stage's gate passes on the real simulated experiments. Red would mean the pipeline is blocking a ship.")
        rows = []
        for i in range(8):
            s = res["stages"][i]
            k, v = next(iter(s["metrics"].items()))
            rows.append({"Stage": E.STAGES[i], "Examples": len(s["examples"]), "Gate": "PASS" if res["stage_health"][i] else "FAIL", "Headline metric": f"{k}: {v}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.markdown("**Overall result**")
        _scorecard(res)
        return
    i = E.STAGES.index(stage)
    if i == 8:
        st.markdown("### Stage 8: every gate, every experiment, one decision")
        _scorecard(res)
        return
    s = res["stages"][i]
    st.markdown(f"### Stage {stage}")
    _metric_row(s["metrics"])
    _stage_charts(i, R, res)
    _examples(s["examples"])
    if s.get("note"):
        st.caption(s["note"])
    if i == 0:
        st.markdown("**Generator calibration (targets vs realised)**")
        st.dataframe(s["calibration"].drop(columns=["abs_rel_err_pp"]).round(4), hide_index=True, use_container_width=True)

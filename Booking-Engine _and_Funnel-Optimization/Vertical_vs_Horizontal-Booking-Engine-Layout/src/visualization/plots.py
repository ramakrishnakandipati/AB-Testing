"""Plotly figures (Streamlit) + matplotlib PNG export (README / output/plots)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

C_CTRL, C_TREAT, C_NEUT, C_ACC = "#8a94a6", "#2563eb", "#475569", "#f59e0b"
STAGES = [("step1_date_selected", "Date selected"), ("step2_room_selected", "Room viewed"),
          ("step3_checkout_started", "Checkout started"), ("converted", "Booking confirmed")]
LAYOUT = dict(template="plotly_white", font=dict(size=13), margin=dict(l=50, r=20, t=55, b=45))


def _arm(d: dict, a: int):
    return d.get(a, d.get(str(a)))


# ------------------------------------------------------------------ plotly figures
def fig_funnel(funnel: dict) -> go.Figure:
    labels = ["Session start"] + [s[1] for s in STAGES]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Share of sessions reaching each step (log scale)",
                                                         "Step-to-step continuation rate"))
    for a, nm, col in ((0, "Horizontal Bar", C_CTRL), (1, "Vertical Step-by-Step", C_TREAT)):
        r = [1.0] + [_arm(funnel, a)[k] for k, _ in STAGES]
        fig.add_bar(x=labels, y=r, name=nm, marker_color=col, legendgroup=nm, row=1, col=1,
                    text=[f"{v:.2%}" if v < 0.1 else f"{v:.1%}" for v in r], textposition="outside")
        cond = [r[i + 1] / r[i] if r[i] > 0 else 0 for i in range(len(r) - 1)]
        fig.add_bar(x=labels[1:], y=cond, name=nm, marker_color=col, legendgroup=nm, showlegend=False, row=1, col=2,
                    text=[f"{v:.1%}" for v in cond], textposition="outside")
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(barmode="group", height=430, legend=dict(orientation="h", y=-0.15), **LAYOUT)
    return fig


def fig_posteriors(curves: dict | pd.DataFrame, summ: dict | None = None) -> go.Figure:
    c = pd.DataFrame(curves)
    fig = go.Figure()
    fig.add_scatter(x=c["x"] * 100, y=c["control"], name="Horizontal Bar", fill="tozeroy", line=dict(color=C_CTRL))
    fig.add_scatter(x=c["x"] * 100, y=c["treatment"], name="Vertical Step-by-Step", fill="tozeroy", line=dict(color=C_TREAT))
    t = "Posterior of conversion rate (Beta-Binomial)"
    if summ:
        t += f" — P(Vertical > Horizontal) = {summ['prob_treatment_better']:.1%}"
    fig.update_layout(title=t, xaxis_title="Conversion rate (%)", yaxis_title="Posterior density", height=400, **LAYOUT)
    return fig


def fig_msprt(traj: pd.DataFrame, alpha: float = 0.05) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("p-values while peeking", "Always-valid CI on CVR difference"))
    fig.add_scatter(x=traj["n"], y=traj["p_fixed_horizon"], name="Naive fixed-horizon p (peeking)", line=dict(color=C_ACC), row=1, col=1)
    fig.add_scatter(x=traj["n"], y=traj["p_always_valid"], name="mSPRT always-valid p", line=dict(color=C_TREAT, width=3), row=1, col=1)
    fig.add_hline(y=alpha, line_dash="dash", line_color="#dc2626", row=1, col=1, annotation_text="α=0.05")
    fig.update_yaxes(type="log", row=1, col=1)
    fig.add_scatter(x=traj["n"], y=traj["ci_high"] * 100, line=dict(width=0), showlegend=False, row=1, col=2)
    fig.add_scatter(x=traj["n"], y=traj["ci_low"] * 100, fill="tonexty", fillcolor="rgba(37,99,235,.18)", line=dict(width=0),
                    name="95% always-valid CI", row=1, col=2)
    fig.add_scatter(x=traj["n"], y=traj["diff"] * 100, line=dict(color=C_TREAT), name="Observed difference", row=1, col=2)
    fig.add_hline(y=0, line_color="#111", row=1, col=2)
    fig.update_xaxes(title_text="Sessions observed", row=1, col=1)
    fig.update_xaxes(title_text="Sessions observed", row=1, col=2)
    fig.update_yaxes(title_text="Δ CVR (pp)", row=1, col=2)
    fig.update_layout(height=430, legend=dict(orientation="h", y=-0.22), **LAYOUT)
    return fig


def fig_cuped(freq: dict) -> go.Figure:
    c = freq["cuped_conversion"]
    fig = go.Figure()
    for lbl, e, col in (("Raw (Welch)", c["raw"], C_CTRL), ("CUPED-adjusted", c["adjusted"], C_TREAT)):
        fig.add_scatter(x=[e["ate"] * 100], y=[lbl], mode="markers", marker=dict(size=13, color=col),
                        error_x=dict(type="data", symmetric=False, array=[(e["ci_high"] - e["ate"]) * 100],
                                     arrayminus=[(e["ate"] - e["ci_low"]) * 100], color=col, thickness=3), name=lbl)
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(title=f"Δ CVR 95% CI — variance reduction {c['variance_reduction']:.1%}",
                      xaxis_title="Δ conversion rate (pp)", height=300, showlegend=False, **LAYOUT)
    return fig


def fig_qini(qdf: pd.DataFrame, models: list[str]) -> go.Figure:
    fig = go.Figure()
    for i, m in enumerate(models):
        d = qdf[qdf["model"] == m]
        fig.add_scatter(x=d["x"] * 100, y=d["q"] * 1e3, name=m, mode="lines", line=dict(width=3 if i == 0 else 1.5))
    d = qdf[qdf["model"] == models[0]]
    fig.add_scatter(x=[0, 100], y=[0, d["q"].iloc[-1] * 1e3], name="Random targeting", line=dict(dash="dash", color="#111"))
    fig.update_layout(title="Qini curves (cross-fitted, all sessions)", xaxis_title="% sessions routed to Vertical (highest CATE first)",
                      yaxis_title="Incremental bookings per 1,000 sessions", height=430, **LAYOUT)
    return fig


def fig_model_bars(comp: pd.DataFrame, metric: str = "pehe") -> go.Figure:
    d = comp.dropna(subset=[metric]).sort_values(metric, ascending=(metric == "pehe"))
    fig = go.Figure(go.Bar(x=d[metric], y=d["model"], orientation="h", marker_color=C_TREAT))
    fig.update_layout(title={"pehe": "PEHE (lower is better)", "qini": "Qini coefficient (higher is better)",
                             "corr_true_cate": "Correlation with true CATE"}.get(metric, metric),
                      height=max(350, 24 * len(d) + 120), yaxis=dict(autorange="reversed"), **LAYOUT)
    return fig


def fig_cate_segments(df: pd.DataFrame, tau_hat, by: str = "device_type") -> go.Figure:
    d = df.assign(pred=tau_hat).groupby(by).agg(true=("true_cate", "mean"), pred=("pred", "mean")).reset_index()
    fig = go.Figure()
    fig.add_bar(x=d[by], y=d["true"] * 1e3, name="True CATE", marker_color=C_NEUT)
    fig.add_bar(x=d[by], y=d["pred"] * 1e3, name="Estimated CATE", marker_color=C_TREAT)
    fig.update_layout(barmode="group", title=f"CATE by {by} (Δ bookings per 1,000 sessions)", height=380, **LAYOUT)
    return fig


def fig_bayes_segments(cells: pd.DataFrame) -> go.Figure:
    p = cells.pivot(index="device_type", columns="traveler_segment", values="prob_vertical_better")
    fig = go.Figure(go.Heatmap(z=p.values, x=p.columns, y=p.index, colorscale="Blues", zmin=0.5, zmax=1,
                               text=np.round(p.values, 2), texttemplate="%{text}"))
    fig.update_layout(title="Hierarchical Bayes: P(Vertical > Horizontal) by Device × Traveler", height=360, **LAYOUT)
    return fig


def fig_policy(policy: dict) -> go.Figure:
    names = ["all_horizontal", "all_vertical", "personalized"]
    lab = ["100% Horizontal", "100% Vertical", "Personalised routing"]
    fig = go.Figure()
    fig.add_bar(x=lab, y=[policy[n]["incremental_revenue_per_1k_sessions_DR"] for n in names], name="Doubly-robust OPE", marker_color=C_TREAT)
    fig.add_bar(x=lab, y=[policy[n]["incremental_revenue_per_1k_sessions_true"] for n in names], name="Ground truth (DGP)", marker_color=C_NEUT)
    fig.update_layout(barmode="group", title="Incremental revenue per 1,000 sessions vs 100% Horizontal (USD)", height=380, **LAYOUT)
    return fig


def fig_flow(stages: list[tuple[str, str]], glob: dict) -> go.Figure:
    """Horizontal pipeline diagram: one box per stage with its headline experiment-wide metrics."""
    n = len(stages)
    fig = go.Figure()
    w = 1.0 / n
    for i, (title, sub) in enumerate(stages):
        x0, x1 = i * w + 0.006, (i + 1) * w - 0.006
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0.05, y1=0.95, line=dict(color=C_TREAT, width=2),
                      fillcolor="rgba(37,99,235,0.07)", layer="below")
        items = list(glob[i + 1].items())[:3]
        txt = f"<b>{title}</b><br><span style='font-size:10px;color:#64748b'>{sub}</span><br><br>" + \
              "<br>".join(f"<span style='font-size:10px;color:#64748b'>{k}</span><br><b>{v}</b>" for k, v in items)
        fig.add_annotation(x=(x0 + x1) / 2, y=0.5, text=txt, showarrow=False, align="center", font=dict(size=12))
        if i < n - 1:
            fig.add_annotation(x=x1 + 0.006, y=0.5, ax=x1 - 0.012, ay=0.5, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=C_NEUT, text="")
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_layout(height=340, margin=dict(l=5, r=5, t=5, b=5), template="plotly_white")
    return fig


def fig_family_cate(by_family: dict, true_cell: float, consensus: float, title: str = "") -> go.Figure:
    names = list(by_family) + ["Consensus", "Ground truth"]
    vals = [v * 100 for v in by_family.values()] + [consensus * 100, true_cell * 100]
    cols = [C_TREAT] * len(by_family) + ["#16a34a", C_NEUT]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=cols, text=[f"{v:+.3f}" for v in vals], textposition="outside"))
    fig.update_layout(title=title, yaxis_title="Uplift (pp)", height=300, margin=dict(l=40, r=10, t=30, b=30), template="plotly_white")
    return fig


# ------------------------------------------------------------------ matplotlib PNG export
def save_all_plots(df, summary, traj, curves, cells, comp, qdf, oof_df, out_dir: Path, best: str, fam: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = 160

    # funnel
    fn = summary["funnel"]
    labels = ["Session"] + [s[1] for s in STAGES]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    w = 0.38
    for i, (a, nm, col) in enumerate(((0, "Horizontal Bar", C_CTRL), (1, "Vertical Step-by-Step", C_TREAT))):
        r = [1.0] + [_arm(fn, a)[k] for k, _ in STAGES]
        ax[0].bar(np.arange(5) + (i - .5) * w, r, w, label=nm, color=col)
        ax[1].bar(np.arange(4) + (i - .5) * w, [r[j + 1] / r[j] for j in range(4)], w, label=nm, color=col)
    ax[0].set_yscale("log"); ax[0].set_xticks(range(5)); ax[0].set_xticklabels(labels, rotation=20); ax[0].set_title("Sessions reaching each step (log)")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(labels[1:], rotation=20); ax[1].set_title("Step-to-step continuation"); ax[0].legend()
    fig.tight_layout(); fig.savefig(out_dir / "funnel_dropoff.png", dpi=dpi); plt.close(fig)

    # posteriors
    c = pd.DataFrame(curves)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(c["x"] * 100, c["control"], alpha=.5, color=C_CTRL, label="Horizontal")
    ax.fill_between(c["x"] * 100, c["treatment"], alpha=.5, color=C_TREAT, label="Vertical")
    ax.set_xlabel("Conversion rate (%)"); ax.set_title(f"Beta-Binomial posteriors — P(V>H) = {summary['bayesian']['beta_binomial']['prob_treatment_better']:.1%}"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "bayesian_posteriors.png", dpi=dpi); plt.close(fig)

    # mSPRT
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].plot(traj["n"], traj["p_fixed_horizon"], color=C_ACC, label="naive peeking p")
    ax[0].plot(traj["n"], traj["p_always_valid"], color=C_TREAT, lw=2.5, label="mSPRT always-valid p")
    ax[0].axhline(.05, ls="--", color="r"); ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_xlabel("sessions")
    ax[1].fill_between(traj["n"], traj["ci_low"] * 100, traj["ci_high"] * 100, alpha=.2, color=C_TREAT)
    ax[1].plot(traj["n"], traj["diff"] * 100, color=C_TREAT); ax[1].axhline(0, color="k"); ax[1].set_ylabel("Δ CVR (pp)"); ax[1].set_xlabel("sessions")
    fig.tight_layout(); fig.savefig(out_dir / "msprt_sequential.png", dpi=dpi); plt.close(fig)

    # CUPED
    cu = summary["frequentist"]["cuped_conversion"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (lbl, e, col) in enumerate((("Raw", cu["raw"], C_CTRL), ("CUPED", cu["adjusted"], C_TREAT))):
        ax.errorbar(e["ate"] * 100, i, xerr=[[(e["ate"] - e["ci_low"]) * 100], [(e["ci_high"] - e["ate"]) * 100]], fmt="o", color=col, capsize=5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Raw", "CUPED"]); ax.axvline(0, ls="--", color="k"); ax.set_xlabel("Δ CVR (pp)")
    ax.set_title(f"CUPED variance reduction {cu['variance_reduction']:.1%}")
    fig.tight_layout(); fig.savefig(out_dir / "cuped_ci.png", dpi=dpi); plt.close(fig)

    # Qini
    top = [best, "Consensus (mean)", "CausalForestDML", "DragonNet", "TARNet"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in dict.fromkeys(top):
        d = qdf[qdf["model"] == m]
        ax.plot(d["x"] * 100, d["q"] * 1e3, label=m)
    d = qdf[qdf["model"] == best]
    ax.plot([0, 100], [0, d["q"].iloc[-1] * 1e3], "k--", label="random")
    ax.set_xlabel("% sessions targeted"); ax.set_ylabel("incremental bookings / 1k sessions"); ax.legend(); ax.set_title("Qini curves")
    fig.tight_layout(); fig.savefig(out_dir / "qini_curves.png", dpi=dpi); plt.close(fig)

    # model benchmark
    d = comp.dropna(subset=["pehe"]).sort_values("pehe")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.5))
    ax.barh(d["model"], d["pehe"], color=C_TREAT); ax.invert_yaxis(); ax.set_title("PEHE (lower is better)")
    fig.tight_layout(); fig.savefig(out_dir / "model_pehe.png", dpi=dpi); plt.close(fig)

    # CATE by segment (consensus)
    tau = oof_df["Consensus (mean)"].values
    g = df.assign(pred=tau).groupby("traveler_segment").agg(true=("true_cate", "mean"), pred=("pred", "mean"))
    fig, ax = plt.subplots(figsize=(7, 4))
    g.mul(1e3).plot.bar(ax=ax, color=[C_NEUT, C_TREAT]); ax.set_ylabel("Δ bookings / 1k sessions"); ax.set_title("CATE by traveler segment (consensus)")
    fig.tight_layout(); fig.savefig(out_dir / "cate_by_segment.png", dpi=dpi); plt.close(fig)

    # SHAP of a surrogate on the consensus CATE
    try:
        import shap
        import xgboost as xgb
        from src.data.generator import encode_features
        Xf = encode_features(df)
        sur = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=.05, verbosity=0).fit(Xf, tau)
        sv = shap.TreeExplainer(sur).shap_values(Xf.sample(5000, random_state=0))
        plt.figure(); shap.summary_plot(sv, Xf.sample(5000, random_state=0), show=False, max_display=12)
        plt.tight_layout(); plt.savefig(out_dir / "shap_cate.png", dpi=dpi, bbox_inches="tight"); plt.close()
    except Exception:
        pass

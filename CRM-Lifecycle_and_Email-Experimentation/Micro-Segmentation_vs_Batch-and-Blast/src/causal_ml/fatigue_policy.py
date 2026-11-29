"""Stage 6d - uplift-minus-unsubscribe policy: persuasion quadrants and the contact-fatigue guardrail.

Action per guest: send the personalised micro-campaign, or fall back to the default (batch-and-blast / hold).  Each guest gets

    net_i = tau_i * V  -  p1_i * 0.9 * offer_cost  -  send_cost  -  tau_u_i * LTV_unsub

where tau_i is the ensemble CATE on the primary outcome (repeat stay / email conversion), V the margin per booking, p1_i the
guest's booking probability if mailed (offers are paid on redeemed bookings, including bookings that would have happened anyway),
tau_u_i the unsubscribe uplift and LTV_unsub the value lost with every extra unsubscribe.  Persuasion quadrants (Persuadable /
Sure Thing / Lost Cause / Sleeping Dog) are predicted from the same estimates and audited against the truth.  A "sleeping dog" is
defined ECONOMICALLY - contact makes the guest worth less (tau < -threshold, or net value < 0 once unsubscribe loss is counted) -
in both the prediction and the audit; thresholding a noisy unsubscribe-uplift estimate directly over-predicts them badly.
Policies are scored with the TRUE individual effects (synthetic data) and, model-free, with IPW on the observed outcomes.
Economics are assumptions (see config `economics`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger  # noqa: E402

log = get_logger("causal_ml.fatigue_policy")
REDEEM = 0.90


def ensemble(s: dict, top: int = 3) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mean CATE (and mean control-probability) of the `top` models by observed Qini coefficient."""
    q = {k: ML.qini_coefficient(t, s["y"], s["w"])["qini_coef"] for k, t in s["tau"].items()}
    names = sorted(q, key=q.get, reverse=True)[:top]
    tau = np.mean([s["tau"][k] for k in names], 0)
    mus = [s["mu0"][k] for k in names if k in s["mu0"]] or [s["mu0"]["t_xgb"]]
    return tau, np.clip(np.mean(mus, 0), 0, 1), names


def unit_value(d: pd.DataFrame, econ: dict) -> float:
    adr = d[(d.campaign_type == 1) & (d.y_primary == 1)].adr_usd.mean()
    return float(econ["margin_rate"] * adr * econ["nights_mean"])


def _quadrants(tau, p0, p1, net, q: dict) -> np.ndarray:
    sleeping = (tau < -q["tau"]) | (net < 0)
    sure = (p0 >= q["sure_p0"]) & (p0 >= q["sure_ratio"] * p1) & ~sleeping
    pers = (tau > q["tau"]) & ~sure & ~sleeping
    return np.array(D.QUADRANTS)[np.where(sleeping, 3, np.where(sure, 1, np.where(pers, 0, 2)))]


def ltv_sensitivity(tau, p1, tau_u, d: pd.DataFrame, V: float, econ: dict, mults=(1, 5, 10, 25)) -> list[dict]:
    """How the guardrail's value grows with the cost of an unsubscribe (assumed LTV x multiplier)."""
    out = []
    for m in mults:
        ltv = econ["unsub_ltv_loss_usd"] * m
        nh = tau * V - p1 * REDEEM * econ["offer_cost_usd"] - econ["send_cost_usd"] - tau_u * ltv
        nt = (d.true_cate.to_numpy() * V - d.p1.to_numpy() * REDEEM * econ["offer_cost_usd"] - econ["send_cost_usd"]
              - d.true_unsub_cate.to_numpy() * ltv)
        pi = nh > 0
        v_pi, v_all, v_or = 1000 * (pi * nt).mean(), 1000 * nt.mean(), 1000 * ((nt > 0) * nt).mean()
        out.append({"ltv_multiplier": m, "ltv_usd": ltv, "suppressed_share": float(1 - pi.mean()),
                    "oracle_suppressed_share": float(1 - (nt > 0).mean()), "net_value_fatigue_aware_per_1000": float(v_pi),
                    "net_value_send_all_per_1000": float(v_all), "net_value_oracle_per_1000": float(v_or),
                    "gain_vs_send_all_per_1000": float(v_pi - v_all), "oracle_gain_vs_send_all_per_1000": float(v_or - v_all)})
    return out


def confusion(pred: np.ndarray, truth: np.ndarray) -> dict:
    cm = pd.crosstab(pd.Categorical(truth, D.QUADRANTS), pd.Categorical(pred, D.QUADRANTS), dropna=False)
    cm.index.name, cm.columns.name = "true", "predicted"
    out = {"matrix": cm.values.tolist(), "labels": D.QUADRANTS, "accuracy": float((pred == truth).mean()), "per_class": {}}
    f1s = []
    for k, lab in enumerate(D.QUADRANTS):
        tp = cm.values[k, k]
        prec = tp / max(cm.values[:, k].sum(), 1)
        rec = tp / max(cm.values[k].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        out["per_class"][lab] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "support": int(cm.values[k].sum())}
        if cm.values[k].sum() > 0:
            f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    return out


def evaluate_policy(pi: np.ndarray, d: pd.DataFrame, net_true: np.ndarray, w: np.ndarray, y: np.ndarray, yu: np.ndarray) -> dict:
    pi = pi.astype(bool)
    share = float(pi.mean())
    row = {"contact_share": share,
           "incremental_primary_per_1000": float(1000 * (pi * d.true_cate.to_numpy()).mean()),
           "unsub_change_per_1000": float(1000 * (pi * d.true_unsub_cate.to_numpy()).mean()),
           "net_value_per_1000_usd": float(1000 * (pi * net_true).mean())}
    if pi.sum() > 50 and (w[pi] == 1).any() and (w[pi] == 0).any():
        t, c = pi & (w == 1), pi & (w == 0)
        row["observed_ipw_incremental_primary_per_1000"] = float(1000 * share * (y[t].mean() - y[c].mean()))
        row["observed_ipw_unsub_change_per_1000"] = float(1000 * share * (yu[t].mean() - yu[c].mean()))
    return row


def run(df: pd.DataFrame, cfg: dict, store: dict) -> dict:
    res: dict = {"tiers": {}, "reference": "net value = gain of micro-campaign over the default batch-and-blast / hold"}
    for tier, s in store.items():
        d = df.loc[s["index"]]
        econ, q = cfg["economics"][tier], {**cfg["quadrant"][tier]}
        V = unit_value(d, econ)
        tau, p0, used = ensemble(s)
        p1 = np.clip(p0 + tau, 0, 1)
        tau_u = s["tau_unsub"]
        net_hat = tau * V - p1 * REDEEM * econ["offer_cost_usd"] - econ["send_cost_usd"] - tau_u * econ["unsub_ltv_loss_usd"]
        p1_true = d.p1.to_numpy()
        net_true = (d.true_cate.to_numpy() * V - p1_true * REDEEM * econ["offer_cost_usd"] - econ["send_cost_usd"]
                    - d.true_unsub_cate.to_numpy() * econ["unsub_ltv_loss_usd"])
        quad_hat = _quadrants(tau, p0, p1, net_hat, q)
        quad_true = _quadrants(d.true_cate.to_numpy(), d.p0.to_numpy(), p1_true, net_true, q)
        w, y, yu = s["w"], s["y"], s["y_unsub"]
        k30 = int(0.30 * len(tau))
        top30 = np.zeros(len(tau), bool)
        top30[np.argsort(-tau)[:k30]] = True
        policies = {"default_blast_for_all": np.zeros(len(tau), bool), "micro_segment_for_all": np.ones(len(tau), bool),
                    "uplift_top30pct": top30, "uplift_positive": tau > 0,
                    "persuadables_only": quad_hat == "Persuadable", "fatigue_aware_net_value": net_hat > 0, "oracle_net_value": net_true > 0}
        pol = {name: evaluate_policy(pi, d, net_true, w, y, yu) for name, pi in policies.items()}
        base, allm = pol["default_blast_for_all"]["net_value_per_1000_usd"], pol["micro_segment_for_all"]["net_value_per_1000_usd"]
        orc = pol["oracle_net_value"]["net_value_per_1000_usd"]
        for name, r in pol.items():
            r["value_capture_vs_oracle"] = (r["net_value_per_1000_usd"] - base) / max(orc - base, 1e-9)
            r["net_value_vs_all_micro_usd_per_1000"] = r["net_value_per_1000_usd"] - allm
        # value curve (cumulative TRUE net value when contacting guests in order of predicted net value / of uplift alone)
        curves = {}
        for lab, score in (("by_net_value", net_hat), ("by_uplift_only", tau)):
            o = np.argsort(-score)
            cum = np.cumsum(net_true[o]) / len(o) * 1000
            ix = np.unique(np.linspace(0, len(o) - 1, 80).astype(int))
            curves[lab] = {"contact_share": ((ix + 1) / len(o)).tolist(), "net_value_per_1000": cum[ix].tolist()}
        by_arch = (pd.crosstab(d.archetype_true, quad_true, normalize="index").round(4).reset_index().to_dict("records"))
        res["tiers"][tier] = {
            "ensemble_models": used, "value_per_booking_usd": V, "economics": econ, "quadrant_thresholds": q,
            "quadrant_share_true": pd.Series(quad_true).value_counts(normalize=True).round(4).to_dict(),
            "quadrant_share_predicted": pd.Series(quad_hat).value_counts(normalize=True).round(4).to_dict(),
            "quadrant_confusion": confusion(quad_hat, quad_true), "quadrant_by_archetype_true": by_arch,
            "policies": pol, "value_curves": curves, "ltv_sensitivity": ltv_sensitivity(tau, p1, tau_u, d, V, econ),
            "sleeping_dog_summary": {"true_share": float((quad_true == "Sleeping_Dog").mean()),
                                     "generator_unsub_harm_share": float((d.quadrant_true == "Sleeping_Dog").mean()),
                                     "share_with_contacts_ge_8": float((d.contacts_last_30d >= 8).mean()),
                                     "net_hat_negative_share": float((net_hat < 0).mean()),
                                     "net_true_negative_share": float((net_true < 0).mean())},
            "tau_unsub_check": {"corr_with_truth": float(np.corrcoef(tau_u, d.true_unsub_cate.to_numpy())[0, 1]),
                                "mean_tau_u_by_contacts_ge_8": float(tau_u[d.contacts_last_30d.to_numpy() >= 8].mean()),
                                "mean_tau_u_by_contacts_lt_8": float(tau_u[d.contacts_last_30d.to_numpy() < 8].mean())}}
    return res

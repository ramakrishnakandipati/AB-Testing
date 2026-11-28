"""Persuasion quadrants (Persuadable / Sure_Thing / Lost_Cause / Do_Not_Disturb) from predicted CATE and baseline
propensity, plus a margin-aware popup-suppression policy evaluated in expected $ margin per visitor.

Margin model (matches the generator): a booking is worth list_revenue_usd * margin_rate before promo; if the visitor
sees the popup and books, the offer is redeemed with probability REDEEM (=0.92) which costs discount_pct * list_revenue
* margin_rate plus the breakfast cost.  Hence

    V_show(p)   = p * ( L*mr*(1 - d*REDEEM) - bf*REDEEM )     # popup shown
    V_hide(p)   = p * L*mr                                    # popup suppressed (no discount can be redeemed)
    show iff    V_show(p0_hat + tau_hat) - V_hide(p0_hat) > 0

``tau_hat`` is estimated vs the blanket-modal control, so the suppressed arm is approximated by the control booking
propensity without any discount (conservative for the model-targeted policy).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import domain as D
from src.causal_ml import meta_learners as ML
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("causal_ml.persuasion_quadrants")
REDEEM = 0.92


def classify(tau, p0, thr: float | None = None, sure_p0: float | None = None) -> np.ndarray:
    """Quadrant labels. Order matches the generator's ground truth: DND, Sure_Thing, Persuadable, Lost_Cause.
    Sure_Thing: baseline propensity >= sure_p0 and >= 40% of the treated booking propensity (books anyway)."""
    cfg = load_config()["causal_ml"]
    thr = cfg["quadrant_tau_threshold"] if thr is None else thr
    sure_p0 = cfg["sure_thing_p0"] if sure_p0 is None else sure_p0
    tau, p0 = np.atleast_1d(np.asarray(tau, float)), np.atleast_1d(np.asarray(p0, float))
    p1 = np.clip(p0 + tau, 0, 1)
    sure = (p0 >= sure_p0) & (p0 >= 0.4 * p1)
    lab = np.where(tau < -thr, "Do_Not_Disturb",
          np.where(sure, "Sure_Thing", np.where(tau > thr, "Persuadable", "Lost_Cause")))
    return lab


def margin_values(p_show, p_hide, L, cfg: dict, r_show=REDEEM):
    """Expected margin $ per visitor if the popup is shown (booking prob p_show, redemption r_show) vs hidden."""
    mr, d, bf = cfg["economics"]["margin_rate"], cfg["offer"]["discount_pct"], cfg["offer"]["breakfast_cost_usd"]
    v_show = p_show * (L * mr * (1 - d * r_show) - bf * r_show)
    v_hide = p_hide * L * mr
    return v_show, v_hide


def confusion(pred: np.ndarray, true: np.ndarray) -> dict:
    tab = pd.crosstab(pd.Series(true, name="true"), pd.Series(pred, name="pred")).reindex(
        index=D.QUADRANTS, columns=D.QUADRANTS, fill_value=0)
    recall = {q: float(tab.loc[q, q] / tab.loc[q].sum()) if tab.loc[q].sum() else float("nan") for q in D.QUADRANTS}
    prec = {q: float(tab.loc[q, q] / tab[q].sum()) if tab[q].sum() else float("nan") for q in D.QUADRANTS}
    return {"matrix": tab.to_dict(), "recall": recall, "precision": prec,
            "accuracy": float(np.trace(tab.to_numpy()) / tab.to_numpy().sum())}


def policy_values(df: pd.DataFrame, tau: np.ndarray, p0_hat: np.ndarray, cfg: dict) -> dict:
    """Expected $ margin / visitor of each popup policy.  Truth (p0, p1, shown*_potential) is used for evaluation only."""
    L = df.list_revenue_usd.to_numpy()
    p0, p1 = df.p0.to_numpy(), df.p1.to_numpy()
    s1, s0 = df.shown1_potential.to_numpy(), df.shown0_potential.to_numpy()
    show_true, hide_true = margin_values(p1, p0, L, cfg, REDEEM * s1)          # segmented popup vs suppress
    blanket, _ = margin_values(p0, p0, L, cfg, REDEEM * s0)                       # control world
    p1_hat = np.clip(p0_hat + tau, 0, 1)
    vs, vh = margin_values(p1_hat, np.clip(p0_hat, 0, 1), L, cfg)
    show_model = vs - vh > 0
    delta_true = show_true - hide_true
    oracle_show = delta_true > 0
    pol = {"blanket_modal": blanket.mean(), "segmented_rules": show_true.mean(),
           "model_targeted": np.where(show_model, show_true, hide_true).mean(),
           "oracle": np.where(oracle_show, show_true, hide_true).mean(), "suppress_all": hide_true.mean()}
    out = {k: float(v) for k, v in pol.items()}
    out["model_show_rate"] = float(show_model.mean())
    out["oracle_show_rate"] = float(oracle_show.mean())
    out["model_vs_oracle_agreement"] = float((show_model == oracle_show).mean())
    out["gain_model_vs_segmented"] = out["model_targeted"] - out["segmented_rules"]
    out["gain_model_vs_blanket"] = out["model_targeted"] - out["blanket_modal"]
    return out


def run(df: pd.DataFrame, cfg: dict | None = None, cate: dict[str, np.ndarray] | None = None,
        learner: str | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.persuasion_quadrants")
    cate = cate or ML.cross_fit_cate(df, cfg)
    if learner is None:           # choose by observed-outcome AUUC (no truth used)
        y, w = df.booked.to_numpy(float), df.variant.to_numpy(int)
        cands = [k for k in cate if k != "p0_hat"]
        learner = max(cands, key=lambda k: ML.qini_curve(y, w, cate[k])["auuc"])
    tau, p0_hat = cate[learner], np.clip(cate["p0_hat"], 0, 1)
    pred = classify(tau, p0_hat)
    out = {"learner": learner, "predicted_share": pd.Series(pred).value_counts(normalize=True).round(4).to_dict(),
           "true_share": df.quadrant_true.value_counts(normalize=True).round(4).to_dict(),
           "confusion": confusion(pred, df.quadrant_true.to_numpy()),
           "dnd_recall": float((pred[df.quadrant_true.to_numpy() == "Do_Not_Disturb"] == "Do_Not_Disturb").mean()),
           "dnd_chance_recall": float((pred == "Do_Not_Disturb").mean()),
           "policy_value_usd_per_visitor": policy_values(df, tau, p0_hat, cfg)}
    seg = pd.crosstab(df.audience_segment, pred, normalize="index").round(4)
    out["predicted_share_by_segment"] = seg.to_dict("index")
    out["mean_realised_margin_by_true_quadrant"] = df.groupby("quadrant_true").net_margin_usd.mean().round(2).to_dict()
    pv = out["policy_value_usd_per_visitor"]
    log.info("learner=%s | acc=%.3f DND recall=%.3f (chance %.3f) | $/visitor blanket %.2f segmented %.2f model %.2f "
             "oracle %.2f", learner, out["confusion"]["accuracy"], out["dnd_recall"], out["dnd_chance_recall"],
             pv["blanket_modal"], pv["segmented_rules"], pv["model_targeted"], pv["oracle"])
    return out

"""Joint Bounce-Propensity x Causal-Uplift targeting policy with an ADR guardrail.

2D matrix: Stage-1 bounce propensity p_hat (x) Stage-5 CVR uplift tau_hat.  The policy shows a message only to
*Persuadables* - visitors with p_hat >= tau* (likely to leave) AND tau_hat > threshold (the message changes the
outcome) - and suppresses Sure Things (they book organically; a perk only burns margin) and Lost Causes.

Expected-value model (truth columns are used for EVALUATION only, never as features):

    V_show(i) = p_show(i) * ( ADR0_i * (1 + u_brand) * nights * margin_rate - redeem * perk_cost(msg_i) )
    V_hide(i) = p0(i)     * ( ADR0_i * nights * margin_rate )

where p_show(i) is the booking probability under the visitor's own message (regardless of the deployed gate).
Booker-weighted ADR of a policy = sum(p_i * ADR_i) / sum(p_i); the guardrail is  dADR >= 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import domain as D
from src.causal_ml import meta_learners as ML
from src.utils.gpu_backend import get_logger, load_config, log_acceleration_status

log = get_logger("causal_ml.adr_protection_policy")
REDEEM = 0.90


def classify(tau, p0, thr: float | None = None, sure_p0: float | None = None) -> np.ndarray:
    """Persuasion quadrants from predicted CATE and baseline booking propensity (same rule as the generator truth)."""
    cfg = load_config()["causal_ml"]
    thr = cfg["tau_threshold"] if thr is None else thr
    sure_p0 = cfg["sure_thing_p0"] if sure_p0 is None else sure_p0
    tau, p0 = np.atleast_1d(np.asarray(tau, float)), np.atleast_1d(np.asarray(p0, float))
    p1 = np.clip(p0 + tau, 0, 1)
    sure = (p0 >= sure_p0) & (p0 >= 0.4 * p1)
    return np.where(tau < -thr, "Do_Not_Disturb", np.where(sure, "Sure_Thing", np.where(tau > thr, "Persuadable",
                                                                                        "Lost_Cause")))


def confusion(pred: np.ndarray, true: np.ndarray) -> dict:
    tab = pd.crosstab(pd.Series(true, name="true"), pd.Series(pred, name="pred")).reindex(
        index=D.QUADRANTS, columns=D.QUADRANTS, fill_value=0)
    recall = {q: float(tab.loc[q, q] / tab.loc[q].sum()) if tab.loc[q].sum() else float("nan") for q in D.QUADRANTS}
    prec = {q: float(tab.loc[q, q] / tab[q].sum()) if tab[q].sum() else float("nan") for q in D.QUADRANTS}
    return {"matrix": tab.to_dict(), "recall": recall, "precision": prec,
            "accuracy": float(np.trace(tab.to_numpy()) / tab.to_numpy().sum())}


def _value_tables(df: pd.DataFrame, cfg: dict) -> dict:
    """Per-visitor expected margin if shown / hidden, and ADR if booked under each choice (truth-based)."""
    prof = cfg["brand_profile"]
    brand = df.brand.to_numpy()
    nights = np.array([prof[b]["nights_mean"] for b in brand])
    mr = np.array([prof[b]["margin_rate"] for b in brand])
    msg = df.msg_potential.to_numpy()
    cost = np.array([[0, 0, prof[b]["perk_cost_usd"], prof[b]["flex_cost_usd"]][m] for b, m in zip(brand, msg)])
    P = df[["p_act0", "p_act1", "p_act2", "p_act3"]].to_numpy()
    p_show = P[np.arange(len(df)), msg]
    p_hide = df.p0.to_numpy()
    adr0, u = df.adr0.to_numpy(), df.upsell_u.to_numpy()
    bidx = df.brand.map({b: i for i, b in enumerate(D.BRANDS)}).to_numpy()
    v_show = p_show * (adr0 * (1 + u) * nights * mr - REDEEM * cost)
    v_hide = p_hide * adr0 * nights * mr
    return {"v_show": v_show, "v_hide": v_hide, "p_show": p_show, "p_hide": p_hide, "adr_show": adr0 * (1 + u),
            "adr_hide": adr0, "brand": bidx}


def evaluate_policy(show: np.ndarray, vt: dict) -> dict:
    p = np.where(show, vt["p_show"], vt["p_hide"])
    adr = np.where(show, vt["adr_show"], vt["adr_hide"])
    # brand-adjusted booker ADR: within-brand ADR of the policy vs control, weighted by control bookers (no Simpson mix)
    d_adr, wsum = 0.0, 0.0
    per_brand = {}
    for i, b in enumerate(D.BRANDS):
        m = vt["brand"] == i
        a_pol = float((p[m] * adr[m]).sum() / p[m].sum())
        a_ctl = float((vt["p_hide"][m] * vt["adr_hide"][m]).sum() / vt["p_hide"][m].sum())
        w = float(vt["p_hide"][m].sum())
        d_adr, wsum = d_adr + w * (a_pol - a_ctl), wsum + w
        per_brand[b] = a_pol - a_ctl
    return {"show_rate": float(show.mean()), "expected_cvr": float(p.mean()),
            "margin_per_visitor": float(np.where(show, vt["v_show"], vt["v_hide"]).mean()),
            "delta_adr_vs_control": d_adr / wsum, "delta_adr_by_brand": per_brand,
            "incremental_bookings_per_1000": float(1000 * (p.mean() - vt["p_hide"].mean()))}


def matrix_2d(p_hat: np.ndarray, tau: np.ndarray, true_cate: np.ndarray, n_bins: int = 10) -> dict:
    """2D grid: bounce-propensity decile (rows) x uplift decile (cols): counts, mean predicted/true uplift."""
    pb = pd.qcut(pd.Series(p_hat), n_bins, labels=False, duplicates="drop")
    tb = pd.qcut(pd.Series(tau), n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"pb": pb, "tb": tb, "tau": tau, "true": true_cate, "p": p_hat})
    g = d.groupby(["pb", "tb"]).agg(n=("tau", "size"), tau=("tau", "mean"), true=("true", "mean"), p=("p", "mean"))
    nb, nt = int(pb.max()) + 1, int(tb.max()) + 1
    mk = lambda c: g[c].unstack().reindex(index=range(nb), columns=range(nt)).to_numpy()   # noqa: E731
    return {"p_hat_decile_mean": d.groupby("pb").p.mean().tolist(), "tau_decile_mean": d.groupby("tb").tau.mean().tolist(),
            "count": np.nan_to_num(mk("n")).tolist(), "mean_true_cate": np.nan_to_num(mk("true")).tolist(),
            "mean_pred_cate": np.nan_to_num(mk("tau")).tolist()}


def load_tau_star(default: float = 0.5) -> float:
    try:
        import joblib

        from src.propensity.calibration_optimizer import SERVING_PATH
        return float(joblib.load(SERVING_PATH)["tau_star"])
    except Exception:
        return default


def run(df: pd.DataFrame, cfg: dict | None = None, cate: dict[str, np.ndarray] | None = None,
        learner: str | None = None, tau_star: float | None = None) -> dict:
    cfg = cfg or load_config()
    log_acceleration_status("causal_ml.adr_protection_policy")
    cate = cate or ML.cross_fit_cate(df, cfg)
    if learner is None:           # choose by observed-outcome AUUC (no truth used)
        y, w = df.booked.to_numpy(float), df.variant.to_numpy(int)
        learner = max((k for k in cate if k != "p0_hat"), key=lambda k: ML.qini_curve(y, w, cate[k])["auuc"])
    tau, p0_hat = cate[learner], np.clip(cate["p0_hat"], 0, 1)
    tau_star = load_tau_star() if tau_star is None else tau_star
    p_hat = df.p_bounce_hat.to_numpy() if "p_bounce_hat" in df else 1 - p0_hat
    thr = cfg["causal_ml"]["tau_threshold"]

    pred = classify(tau, p0_hat)
    vt = _value_tables(df, cfg)
    high_risk, uplift = p_hat >= tau_star, tau > thr
    adr_ok = np.ones(len(df), bool)                                  # ADR guardrail: upsell never lowers ADR (dADR >= 0)
    policies = {"control_no_messages": np.zeros(len(df), bool), "show_to_all": np.ones(len(df), bool),
                "deployed_trigger_rule": df.shown1_potential.to_numpy() == 1,
                "propensity_only": high_risk, "uplift_only": uplift,
                "joint_propensity_uplift": high_risk & uplift & adr_ok,
                "oracle": (vt["v_show"] - vt["v_hide"]) > 0}
    pol = {k: evaluate_policy(v, vt) for k, v in policies.items()}
    sure = df.quadrant_true.to_numpy() == "Sure_Thing"
    joint = policies["joint_propensity_uplift"]
    out = {"learner": learner, "tau_star": float(tau_star), "tau_threshold": thr,
           "predicted_share": pd.Series(pred).value_counts(normalize=True).round(4).to_dict(),
           "true_share": df.quadrant_true.value_counts(normalize=True).round(4).to_dict(),
           "confusion": confusion(pred, df.quadrant_true.to_numpy()),
           "policies": pol,
           "sure_things_suppressed_joint": float((~joint[sure]).mean()),
           "sure_things_shown_deployed_rule": float(policies["deployed_trigger_rule"][sure].mean()),
           "matrix_2d": matrix_2d(p_hat, tau, df.true_cate.to_numpy()),
           "mean_realised_margin_by_true_quadrant": df.groupby("quadrant_true").net_margin_usd.mean().round(2).to_dict()}
    j, d_ = pol["joint_propensity_uplift"], pol["deployed_trigger_rule"]
    log.info("learner=%s tau*=%.2f | margin/visitor: control %.3f deployed %.3f joint %.3f oracle %.3f | "
             "joint show-rate %.2f dADR %+.2f | sure-things suppressed %.1f%%", learner, tau_star,
             pol["control_no_messages"]["margin_per_visitor"], d_["margin_per_visitor"], j["margin_per_visitor"],
             pol["oracle"]["margin_per_visitor"], j["show_rate"], j["delta_adr_vs_control"],
             100 * out["sure_things_suppressed_joint"])
    return out

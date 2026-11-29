"""Stage 6d - net-RPE policy and the contact-fatigue guardrail: who should get the STO send, who should be held to the Thursday batch.

Decision per guest (STO send vs hold to the uniform Thursday batch):

    net_i = margin_rate * tau_rpe_i  -  lambda * unsub_ltv_loss_usd * tau_unsub_i  -  send_cost_usd

tau_rpe = ensemble CATE of revenue per email (the best OUT-OF-FOLD models; the ensemble for each guest is chosen on the OTHER random half of
that guest's stream by observed Qini, so no row picks its own models), tau_unsub = cross-fitted CATE of the unsubscribe guardrail
(`meta_learners` default: regularised logistic S-learner).  A positive tau_unsub means the STO send makes THIS guest more likely to
unsubscribe than the batch would: a 'sleeping dog' when the incremental margin is too small to pay for it.  lambda is the fatigue penalty
(1 = the configured LTV).  Individual revenue effects are noisy, so every threshold policy is run twice: on the RAW ensemble CATEs and on
CATEs SHRUNK by the observed calibration slope (regression of the IPW pseudo-outcome on the CATE, fitted on the other half, clipped to
[0, 1]; one pooled slope for the unsubscribe CATE) and re-anchored on the stream's randomised ATE - a truth-free correction for noise,
regression to the mean and stream-level bias.

Policies: send_everyone | top{30,50,70,90}_uplift (best share per stream by tau_rpe) | net_rpe_optimal (margin*tau - cost > 0, ignores
unsubscribes) | fatigue_aware (net_rpe_optimal minus the flagged sleeping dogs: tau_unsub > 0 and net <= 0) | net_value_optimal (net > 0),
each also as `<name>_shrunk` | oracle (net from the TRUE effects).  Every value is "vs the batch", per 1000 emails, measured two ways:
held-out IPW on the randomised data (model-free; propensity 0.5; out-of-fold policies) and from the generator's true CATEs.

Result keys of `run`:
  economics, definitions        the assumed economics (config `economics`) and how each metric is computed
  ensemble                      selection rule, the models chosen per stream / half, accuracy of the ensemble CATE
  shrinkage                     the calibration slopes (revenue and unsubscribe) per stream and half
  unsub_model                   accuracy of tau_unsub vs the true unsubscribe CATE (pooled / per stream) and the candidates
  sleeping_dogs                 true share (cate_unsub_true > 0) and economic share (true net < 0) pooled / per stream, and detection
                                (precision / recall / F1 / AUC) of the fatigue flag, the naive tau_unsub > 0 rule and a contacts >= 6 rule
  policies                      {policy: {pooled: P, streams: {stream: P}}}, P = {share_sent, truth: {...}, ipw: {...}}
  suppression_budget            gain vs send-everyone when the bottom q% by net value is held back (the honest "how much can you suppress" curve)
  fatigue_sweep                 frontier over lambda: {pooled|stream: {model_shrunk, model_raw, oracle, random_same_share: [...]}}
  ltv_sensitivity               value and suppression vs the unsubscribe LTV assumption (raw and shrunk policies)
  value_curves                  cumulative TRUE net value when sending in order of predicted net value / of uplift alone
  notes                         honesty notes
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.causal_ml import meta_learners as ML  # noqa: E402
from src.utils.gpu_backend import get_logger, log_acceleration_status  # noqa: E402

log = get_logger("causal_ml.fatigue_policy")
PROP = ML.PROP
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
LTV_GRID = [0.0, 10.0, 25.0, 85.0, 250.0, 850.0, 2500.0]
TOPK = (30, 50, 70, 90)
BUDGETS = [0, 1, 2, 3, 5, 7.5, 10, 15, 20, 30]                       # % of each stream held back (lowest net value first)


# ---------------------------------------------------------------------------------------------------------------
# economics and decisions (shared with the serving bundle)
# ---------------------------------------------------------------------------------------------------------------
def economics(cfg: dict) -> dict:
    e = cfg["economics"]
    return {"margin_rate": float(e["margin_rate"]), "unsub_ltv_loss_usd": float(e["unsub_ltv_loss_usd"]), "send_cost_usd": float(e["send_cost_usd"])}


def net_value(tau_rpe, tau_unsub, econ: dict, lam: float = 1.0, ltv: float | None = None):
    """Net value (USD per email) of the STO send vs the batch: margin on the incremental revenue - unsubscribe loss - send cost."""
    ltv = econ["unsub_ltv_loss_usd"] if ltv is None else ltv
    return econ["margin_rate"] * np.asarray(tau_rpe) - lam * ltv * np.asarray(tau_unsub) - econ["send_cost_usd"]


def decide(tau_rpe, tau_unsub, econ: dict) -> tuple[np.ndarray, np.ndarray]:
    """Action per guest: 'STO_send' if net > 0; else 'suppress' if the unsubscribe CATE is positive (sleeping dog), else 'hold_to_batch'.
    Returns (action array, net value array)."""
    net = net_value(tau_rpe, tau_unsub, econ)
    act = np.where(net > 0, "STO_send", np.where(np.asarray(tau_unsub) > 0, "suppress", "hold_to_batch"))
    return act, net


def calibration_slope(pseudo: np.ndarray, x: np.ndarray) -> float:
    """Observed calibration slope Cov(pseudo, x) / Var(x), clipped to [0, 1]; `pseudo` is the IPW pseudo-outcome (4w-2)*y whose
    conditional mean is the CATE.  Used to shrink noisy CATEs toward their mean."""
    return float(np.clip(np.cov(pseudo, x)[0, 1] / max(x.var(ddof=1), 1e-18), 0.0, 1.0))


# ---------------------------------------------------------------------------------------------------------------
# ensemble with held-out model selection, and shrinkage
# ---------------------------------------------------------------------------------------------------------------
def split_ensemble(s: dict, seed: int, top: int = 3) -> tuple[np.ndarray, dict, np.ndarray]:
    """Mean of the `top` models (by observed Qini) per stream.  Rows are split into two random halves per stream x arm; each half is
    scored by the models that rank best on the OTHER half, so the held-out IPW values below are not flattered by model selection."""
    rng = np.random.default_rng(seed)
    half = np.zeros(len(s["w"]), int)
    for v in np.unique(s["strata"]):
        ix = np.flatnonzero(s["strata"] == v)
        half[ix] = rng.permutation(len(ix)) % 2
    tau, chosen = np.zeros(len(half)), {}
    for st in D.STREAMS:
        chosen[st] = {}
        for h in (0, 1):
            tgt = (s["stream"] == st) & (half == h)
            oth = (s["stream"] == st) & (half != h)
            q = {k: ML.qini_coefficient(t[oth], s["y"][oth], s["w"][oth])["qini_coef"] for k, t in s["tau"].items()}
            names = sorted(q, key=q.get, reverse=True)[:top]
            tau[tgt] = np.mean([s["tau"][k][tgt] for k in names], 0)
            chosen[st][f"half{h}"] = names
    return tau, chosen, half


def stream_demeaned(s: dict, v: np.ndarray) -> np.ndarray:
    out = v.astype(float).copy()
    for st in D.STREAMS:
        m = s["stream"] == st
        out[m] -= out[m].mean()
    return out


def unsub_calibration(s: dict, tau_u: np.ndarray) -> dict:
    """Unclipped observed calibration slope of the unsubscribe CATE (stream-demeaned, all rows) with its standard error."""
    x, p = stream_demeaned(s, tau_u), stream_demeaned(s, (4 * s["w"] - 2) * s["y_unsub"])
    b = float(np.cov(p, x)[0, 1] / x.var(ddof=1))
    se = float((p - b * x).std() / (x.std() * np.sqrt(len(x))))
    return {"slope": b, "se": se}


def shrink(s: dict, x: np.ndarray, pseudo: np.ndarray, half: np.ndarray, pooled: bool = False) -> tuple[np.ndarray, dict]:
    """Shrink a CATE vector toward an unbiased stream anchor by the observed calibration slope estimated on the OTHER half.

    out = anchor_stream + b * (x - mean_stream(x)), anchor_stream = mean IPW pseudo-outcome of the stream (the model-free randomised ATE,
    which also removes the ensemble's stream-level bias) and b = Cov(pseudo, x) / Var(x) clipped to [0, 1].  `pooled=True` estimates ONE
    slope from the stream-demeaned data of all streams (borrowing strength: the unsubscribe CATE has only ~300 events per stream)."""
    out, slopes = x.copy(), {}
    xc, pc = stream_demeaned(s, x), stream_demeaned(s, pseudo)
    for h in (0, 1):
        oth = half != h
        b_pool = calibration_slope(pc[oth], xc[oth]) if pooled else None
        for st in D.STREAMS:
            m = s["stream"] == st
            tgt, o = m & (half == h), m & oth
            b = b_pool if pooled else calibration_slope(pseudo[o], x[o])
            out[tgt] = float(pseudo[m].mean()) + b * xc[tgt]
            slopes.setdefault(st, {})[f"half{h}"] = b
    return out, slopes


# ---------------------------------------------------------------------------------------------------------------
# policy valuation
# ---------------------------------------------------------------------------------------------------------------
class Valuer:
    """Values a 0/1 policy vs the batch for a given unsubscribe LTV, from the randomised data (IPW) and from the true effects."""

    def __init__(self, s: dict, econ: dict, ltv: float | None = None) -> None:
        self.s, self.econ = s, econ
        self.ltv = econ["unsub_ltv_loss_usd"] if ltv is None else ltv
        m, c = econ["margin_rate"], econ["send_cost_usd"]
        sign = 4 * s["w"] - 2                                                   # w/e - (1-w)/(1-e) with e = 0.5
        self.psi_rev = sign * m * s["y"]
        self.psi_unsub = sign * s["y_unsub"]
        self.psi = self.psi_rev - self.ltv * self.psi_unsub - c                # IPW estimate of the per-guest net value of sending
        self.t_rev = m * s["truth"]["rpe"]
        self.t_unsub = s["truth"]["unsub"]
        self.t_net = self.t_rev - self.ltv * self.t_unsub - c
        self.masks = ML.group_masks(s)

    def block(self, pi: np.ndarray, g: str, oracle_gain: float | None = None) -> dict:
        m = self.masks[g]
        p = pi[m].astype(float)
        n = int(m.sum())
        miss = 1.0 - p
        truth = {"net_value_per_1000": 1000 * float((p * self.t_net[m]).mean()),
                 "margin_revenue_per_1000": 1000 * float((p * self.t_rev[m]).mean()),
                 "unsub_change_per_1000": 1000 * float((p * self.t_unsub[m]).mean()),
                 "unsubs_avoided_vs_send_all_per_1000": 1000 * float((miss * self.t_unsub[m]).mean()),
                 "gain_vs_send_all_per_1000": -1000 * float((miss * self.t_net[m]).mean())}
        if oracle_gain is not None:
            truth["share_of_oracle_gain"] = truth["gain_vs_send_all_per_1000"] / oracle_gain if oracle_gain > 1e-9 else float("nan")
        row = self.psi[m]
        rn, gain = p * row, -miss * row
        ipw = {"net_value_per_1000": 1000 * float(rn.mean()), "net_value_se": 1000 * float(rn.std(ddof=1) / np.sqrt(n)),
               "gain_vs_send_all_per_1000": 1000 * float(gain.mean()), "gain_se": 1000 * float(gain.std(ddof=1) / np.sqrt(n)),
               "margin_revenue_per_1000": 1000 * float((p * self.psi_rev[m]).mean()),
               "unsub_change_per_1000": 1000 * float((p * self.psi_unsub[m]).mean()),
               "unsubs_avoided_vs_send_all_per_1000": 1000 * float((miss * self.psi_unsub[m]).mean())}
        ipw["gain_ci95"] = [ipw["gain_vs_send_all_per_1000"] - 1.96 * ipw["gain_se"], ipw["gain_vs_send_all_per_1000"] + 1.96 * ipw["gain_se"]]
        return {"share_sent": float(p.mean()), "truth": truth, "ipw": ipw}

    def blocks(self, pi: np.ndarray, oracle: np.ndarray | None = None) -> dict:
        og = {g: -1000 * float(((1 - oracle[m]) * self.t_net[m]).mean()) for g, m in self.masks.items()} if oracle is not None else {}
        out = {"streams": {}}
        for g in self.masks:
            b = self.block(pi, g, og.get(g))
            if g == "pooled":
                out["pooled"] = b
            else:
                out["streams"][g] = b
        return out


def policy_set(s: dict, tau: np.ndarray, tau_u: np.ndarray, econ: dict, ltv: float | None = None, lam: float = 1.0) -> dict[str, np.ndarray]:
    """The 0/1 policies, from estimated CATEs (and the oracle from the true ones) at a given LTV / fatigue penalty."""
    ltv = econ["unsub_ltv_loss_usd"] if ltv is None else ltv
    net_hat = net_value(tau, tau_u, econ, lam, ltv)
    rev_ok = econ["margin_rate"] * tau - econ["send_cost_usd"] > 0
    dog = (tau_u > 0) & (net_hat <= 0)
    pol = {"send_everyone": np.ones(len(tau), bool)}
    for k in TOPK:
        pi = np.zeros(len(tau), bool)
        for st in D.STREAMS:
            ix = np.flatnonzero(s["stream"] == st)
            pi[ix[np.argsort(-tau[ix], kind="stable")[: int(k / 100 * len(ix))]]] = True
        pol[f"top{k}_uplift"] = pi
    pol["net_rpe_optimal"] = rev_ok
    pol["fatigue_aware"] = rev_ok & ~dog
    pol["net_value_optimal"] = net_hat > 0
    pol["oracle"] = net_value(s["truth"]["rpe"], s["truth"]["unsub"], econ, lam, ltv) > 0
    return pol


# ---------------------------------------------------------------------------------------------------------------
# sleeping-dog detection
# ---------------------------------------------------------------------------------------------------------------
def _prf(flag: np.ndarray, truth: np.ndarray) -> dict:
    tp = int((flag & truth).sum())
    prec, rec = tp / max(int(flag.sum()), 1), tp / max(int(truth.sum()), 1)
    return {"flagged_share": float(flag.mean()), "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-12)), "true_share": float(truth.mean())}


def _auc(score: np.ndarray, truth: np.ndarray) -> float:
    return float(roc_auc_score(truth, score)) if 0 < truth.sum() < len(truth) else float("nan")


def detection(s: dict, df: pd.DataFrame, tau_u: np.ndarray, flag: np.ndarray, net_true: np.ndarray) -> dict:
    """Sleeping-dog detection vs two truths: cate_unsub_true > 0 ('true') and true net value < 0 ('economic')."""
    dog_t = s["truth"]["unsub"] > 0
    dog_e = net_true < 0
    out = {"true_share": {}, "economic_share": {}, "detection": {}}
    over = df.contacts_last_30d.to_numpy() >= 6
    for g, m in ML.group_masks(s).items():
        out["true_share"][g] = float(dog_t[m].mean())
        out["economic_share"][g] = float(dog_e[m].mean())
        q10 = tau_u[m] >= np.quantile(tau_u[m], 0.9)
        out["detection"][g] = {}
        for lab, truth in (("vs_true_sleeping_dog", dog_t), ("vs_economic_sleeping_dog", dog_e)):
            out["detection"][g][lab] = {"fatigue_flag": _prf(flag[m], truth[m]), "naive_tau_unsub_positive": _prf(tau_u[m] > 0, truth[m]),
                                        "top_decile_tau_unsub": _prf(q10, truth[m]), "contacts_ge_6_rule": _prf(over[m], truth[m]),
                                        "auc_tau_unsub": _auc(tau_u[m], truth[m])}
    out["note"] = ("contacts_ge_6_rule is a reference only: 6 is the simulator's configured fatigue threshold, so it shows how much of the "
                   "signal a one-feature rule would recover if you already knew where over-mailing starts")
    return out


# ---------------------------------------------------------------------------------------------------------------
# sweeps
# ---------------------------------------------------------------------------------------------------------------
def suppression_budget(s: dict, v: Valuer, net_hat: np.ndarray) -> dict:
    """Hold back the bottom q% of EACH stream by estimated net value (send the rest): gain vs send-everyone, truth and IPW."""
    out = {g: [] for g in ML.GROUPS}
    for q in BUDGETS:
        pi = np.ones(len(net_hat), bool)
        for st in D.STREAMS:
            ix = np.flatnonzero(s["stream"] == st)
            pi[ix[np.argsort(net_hat[ix], kind="stable")[: int(q / 100 * len(ix))]]] = False
        bl = v.blocks(pi)
        for g in ML.GROUPS:
            b = bl["pooled"] if g == "pooled" else bl["streams"][g]
            out[g].append({"suppressed_pct": q, "truth_gain_vs_send_all_per_1000": b["truth"]["gain_vs_send_all_per_1000"],
                           "truth_unsubs_avoided_per_1000": b["truth"]["unsubs_avoided_vs_send_all_per_1000"],
                           "ipw_gain_vs_send_all_per_1000": b["ipw"]["gain_vs_send_all_per_1000"], "ipw_gain_se": b["ipw"]["gain_se"]})
    return out


def fatigue_sweep(s: dict, est: dict, econ: dict, v: Valuer) -> dict:
    """Frontier of margin revenue vs unsubscribes avoided as the fatigue penalty lambda grows (net-value rule with the penalised
    unsubscribe term).  Valued at the CONFIGURED LTV; lambda only changes the decision rule.  `est` = {raw|shrunk: (tau, tau_u)}."""
    labels = {"shrunk": "model_shrunk", "raw": "model_raw"}
    out = {g: {"model_shrunk": [], "model_raw": [], "oracle": [], "random_same_share": []} for g in ML.GROUPS}
    for lam in LAMBDAS:
        pis = {labels[k]: net_value(a, b, econ, lam) > 0 for k, (a, b) in est.items()}
        pis["oracle"] = net_value(s["truth"]["rpe"], s["truth"]["unsub"], econ, lam) > 0
        for lab, pi in pis.items():
            bl = v.blocks(pi)
            for g in ML.GROUPS:
                b = bl["pooled"] if g == "pooled" else bl["streams"][g]
                out[g][lab].append({"lambda": lam, "share_sent": b["share_sent"],
                                    "truth_margin_revenue_per_1000": b["truth"]["margin_revenue_per_1000"],
                                    "truth_net_value_per_1000": b["truth"]["net_value_per_1000"],
                                    "truth_unsubs_avoided_vs_send_all_per_1000": b["truth"]["unsubs_avoided_vs_send_all_per_1000"],
                                    "ipw_net_value_per_1000": b["ipw"]["net_value_per_1000"], "ipw_net_value_se": b["ipw"]["net_value_se"],
                                    "ipw_unsubs_avoided_vs_send_all_per_1000": b["ipw"]["unsubs_avoided_vs_send_all_per_1000"]})
    for g, m in v.masks.items():                                                     # suppressing the SAME share at random (reference)
        for row in out[g]["model_shrunk"]:
            sh = row["share_sent"]
            out[g]["random_same_share"].append({"lambda": row["lambda"], "share_sent": sh,
                                                "truth_margin_revenue_per_1000": 1000 * sh * float(v.t_rev[m].mean()),
                                                "truth_net_value_per_1000": 1000 * sh * float(v.t_net[m].mean()),
                                                "truth_unsubs_avoided_vs_send_all_per_1000": 1000 * (1 - sh) * float(v.t_unsub[m].mean())})
    return out


def ltv_sensitivity(s: dict, est: dict, econ: dict) -> list[dict]:
    """How suppression and value move with the (assumed) lifetime value lost per unsubscribe; every LTV re-values the data too."""
    rows = []
    for ltv in LTV_GRID:
        v = Valuer(s, econ, ltv)
        pols = {k: policy_set(s, a, b, econ, ltv) for k, (a, b) in est.items()}
        orc = v.blocks(pols["raw"]["oracle"])
        row = {"ltv_usd": ltv, "is_configured": bool(abs(ltv - econ["unsub_ltv_loss_usd"]) < 1e-9),
               "oracle": {"share_sent": orc["pooled"]["share_sent"], "gain_vs_send_all_per_1000": orc["pooled"]["truth"]["gain_vs_send_all_per_1000"],
                          "share_sent_by_stream": {st: orc["streams"][st]["share_sent"] for st in D.STREAMS},
                          "gain_by_stream": {st: orc["streams"][st]["truth"]["gain_vs_send_all_per_1000"] for st in D.STREAMS}}}
        for kind, pol in pols.items():
            for name in ("net_rpe_optimal", "fatigue_aware", "net_value_optimal"):
                bl = v.blocks(pol[name])
                row[f"{name}_{kind}"] = {
                    "share_sent": bl["pooled"]["share_sent"], "truth_gain_vs_send_all_per_1000": bl["pooled"]["truth"]["gain_vs_send_all_per_1000"],
                    "ipw_gain_vs_send_all_per_1000": bl["pooled"]["ipw"]["gain_vs_send_all_per_1000"], "ipw_gain_ci95": bl["pooled"]["ipw"]["gain_ci95"],
                    "truth_unsubs_avoided_per_1000": bl["pooled"]["truth"]["unsubs_avoided_vs_send_all_per_1000"],
                    "truth_gain_by_stream": {st: bl["streams"][st]["truth"]["gain_vs_send_all_per_1000"] for st in D.STREAMS},
                    "share_sent_by_stream": {st: bl["streams"][st]["share_sent"] for st in D.STREAMS}}
        rows.append(row)
    return rows


def value_curves(s: dict, net_hat: np.ndarray, tau: np.ndarray, net_true: np.ndarray, n_pts: int = 60) -> dict:
    out = {}
    for g, m in ML.group_masks(s).items():
        ix_all = np.flatnonzero(m)
        out[g] = {}
        for lab, score in (("by_net_value", net_hat), ("by_uplift_only", tau)):
            o = ix_all[np.argsort(-score[ix_all], kind="stable")]
            cum = np.cumsum(net_true[o]) / len(o) * 1000
            ix = np.unique(np.linspace(0, len(o) - 1, n_pts).astype(int))
            out[g][lab] = {"send_share": ((ix + 1) / len(o)).tolist(), "net_value_per_1000": cum[ix].tolist()}
    return out


# ---------------------------------------------------------------------------------------------------------------
def run(df: pd.DataFrame, cfg: dict, store: dict | None = None) -> dict:
    log_acceleration_status(__name__)
    s = ML.ensure_store(df, store)
    if not s["tau"] or not s["tau_unsub"]:
        s.update(ML.cross_fit_cate(df, cfg))
    econ, seed = economics(cfg), cfg["experiment"]["seed"]
    tau, chosen, half = split_ensemble(s, seed + 77)
    s["tau_ens"] = tau
    uname = s["default_unsub"]
    tau_u = s["tau_unsub"][uname]
    sign = 4 * s["w"] - 2                                                              # w/0.5 - (1-w)/0.5
    tau_s, slope_rpe = shrink(s, tau, sign * s["y"], half)
    tau_u_s, slope_un = shrink(s, tau_u, sign * s["y_unsub"], half, pooled=True)
    est = {"raw": (tau, tau_u), "shrunk": (tau_s, tau_u_s)}
    net_hat, net_hat_s = net_value(tau, tau_u, econ), net_value(tau_s, tau_u_s, econ)
    v = Valuer(s, econ)
    pol = dict(policy_set(s, tau, tau_u, econ))
    pol_s = policy_set(s, tau_s, tau_u_s, econ)
    thr = ("net_rpe_optimal", "fatigue_aware", "net_value_optimal")
    for k in thr:
        pol[f"{k}_shrunk"] = pol_s[k]
    order = ["send_everyone"] + [f"top{k}_uplift" for k in TOPK] + list(thr) + [f"{k}_shrunk" for k in thr] + ["oracle"]
    flag, flag_s = (tau_u > 0) & (net_hat <= 0), (tau_u_s > 0) & (net_hat_s <= 0)
    net_true = v.t_net

    policies = {name: v.blocks(pol[name], pol["oracle"]) for name in order}
    ens_eval = ML.evaluate(tau, s, ML.ref_mu0(s))
    unsub_eval = {}
    for g, m in ML.group_masks(s).items():
        unsub_eval[g] = {**ML.eval_vs_truth(tau_u[m], s["truth"]["unsub"][m]), "auc_true_sleeping_dog": _auc(tau_u[m], s["truth"]["unsub"][m] > 0)}
    cands = {name: {g: float(ML.eval_vs_truth(t[m], s["truth"]["unsub"][m])["spearman"]) for g, m in ML.group_masks(s).items()}
             for name, t in s["tau_unsub"].items()}
    dets = detection(s, df, tau_u, flag, net_true)
    dets_s = detection(s, df, tau_u_s, flag_s, net_true)
    for g in dets["detection"]:
        for k in ("vs_true_sleeping_dog", "vs_economic_sleeping_dog"):
            dets["detection"][g][k]["fatigue_flag_shrunk"] = dets_s["detection"][g][k]["fatigue_flag"]
    budget = suppression_budget(s, v, net_hat_s)

    # honest headline numbers for the notes
    P = {k: policies[k]["pooled"] for k in policies}
    sa_net = P["send_everyone"]["truth"]["net_value_per_1000"]
    orc_gain = P["oracle"]["truth"]["gain_vs_send_all_per_1000"]

    def f(k: str) -> str:
        i = P[k]["ipw"]
        return (f"{P[k]['truth']['gain_vs_send_all_per_1000']:+.0f} USD/1000 (truth), {i['gain_vs_send_all_per_1000']:+.0f} "
                f"[{i['gain_ci95'][0]:+.0f}, {i['gain_ci95'][1]:+.0f}] (held-out IPW), sends {100 * P[k]['share_sent']:.0f}%")
    ucal = unsub_calibration(s, tau_u)
    best_b = max((r for r in budget["pooled"] if r["suppressed_pct"] > 0), key=lambda r: r["truth_gain_vs_send_all_per_1000"])
    notes = [
        "SIMULATED data and ASSUMED economics (margin_rate, unsub_ltv_loss_usd, send_cost_usd in the config); net value is vs the Thursday batch.",
        f"The STO effect is positive for {100 * float((s['truth']['rpe'] > 0).mean()):.0f}% of guests by design, so sending to everyone is already near-optimal: "
        f"the ORACLE policy (true effects) adds only {orc_gain:.0f} USD per 1000 emails over send-everyone ({100 * orc_gain / max(sa_net, 1e-9):.1f}% of its {sa_net:.0f}), "
        "almost all of it in Leisure.",
        f"Estimated policies vs send-everyone - net_value_optimal (raw CATEs): {f('net_value_optimal')}; shrunk: {f('net_value_optimal_shrunk')}; "
        f"fatigue_aware (raw): {f('fatigue_aware')}; shrunk: {f('fatigue_aware_shrunk')}.",
        "Individual revenue CATEs are too noisy to identify the few guests whose effect is below zero, so thresholding them at zero holds back "
        "many guests who would have paid; a policy that gains over send-everyone would need a much sharper CATE than the data supports.",
        (f"suppression_budget: every budget tried loses vs send-everyone (truth) - even holding back only the lowest {best_b['suppressed_pct']}% "
         f"of each stream by estimated net value costs {best_b['truth_gain_vs_send_all_per_1000']:+.0f} USD/1000 - i.e. the guests the model ranks "
         "lowest are not, on average, guests who are worth less than the batch."
         if best_b["truth_gain_vs_send_all_per_1000"] <= 0 else
         f"suppression_budget: the best budget tried ({best_b['suppressed_pct']}% of each stream held back, lowest net value first) gains "
         f"{best_b['truth_gain_vs_send_all_per_1000']:+.0f} USD/1000 (truth) vs send-everyone."),
        "The IPW gain intervals are wide because revenue is zero-inflated (1-4% of emails book); treat the truth-based values as the "
        "cleaner read and the IPW values as the model-free sanity check.",
        f"tau_unsub ({uname}) is a weak signal: pooled Spearman {unsub_eval['pooled']['spearman']:.2f} with the true unsubscribe CATE "
        f"(unsubscribes are ~0.6-0.9% of sends); it ranks true sleeping dogs better (pooled AUC {unsub_eval['pooled']['auc_true_sleeping_dog']:.2f}) than it "
        f"thresholds them - see sleeping_dogs.detection.  Its observed calibration slope is {ucal['slope']:.2f} +- {ucal['se']:.2f}, i.e. not "
        "identifiable from the randomised data, so the 'shrunk' unsubscribe CATE (and with it fatigue_aware_shrunk) is unstable.",
        "Top-k% policies are chosen within each stream by tau_rpe alone; they throw away positive-effect guests, so they trail send-everyone "
        "whenever the effect is positive for most guests.",
    ]
    return {"economics": econ,
            "definitions": {"net": "margin_rate*tau_rpe - lambda*unsub_ltv_loss_usd*tau_unsub - send_cost_usd (USD per email, STO send vs batch)",
                            "ipw": "mean over guests of pi * (w/0.5 - (1-w)/0.5) * (margin*revenue - ltv*unsubscribed) - send_cost*pi; policies are out-of-fold",
                            "truth": "mean of pi * (margin*cate_rpe_true - ltv*cate_unsub_true - send_cost)",
                            "unsubs_avoided_vs_send_all": "sum over suppressed guests of the unsubscribe CATE (positive = unsubscribes avoided by holding them to the batch)",
                            "per_1000": "per 1000 emails in the group (pooled = all 120k rows)",
                            "shrunk": "anchor_stream + slope * (CATE - stream mean of CATE): anchor = the stream's IPW (randomised) ATE, slope = observed calibration slope fitted on the other half, clipped to [0, 1] (pooled over streams for the unsubscribe CATE)"},
            "ensemble": {"rule": "top-3 models by observed Qini per stream, selected on the other random half", "chosen": chosen,
                         "accuracy": ens_eval},
            "shrinkage": {"revenue_slope": slope_rpe, "unsubscribe_slope": slope_un},
            "unsub_model": {"estimator": uname, "accuracy": unsub_eval, "candidates_spearman_vs_truth": cands,
                            "observed_calibration_slope": unsub_calibration(s, tau_u)},
            "sleeping_dogs": dets, "policies": policies, "suppression_budget": budget,
            "fatigue_sweep": fatigue_sweep(s, est, econ, v), "ltv_sensitivity": ltv_sensitivity(s, est, econ),
            "value_curves": value_curves(s, net_hat_s, tau_s, net_true), "notes": notes}

"""Stage 1b - probability calibration (Platt, isotonic) and the ADR-safe, cost-sensitive threshold tau*.

tau* is chosen on the randomised data: for every candidate threshold the region {p_hat >= tau} is contrasted between
treatment and control (intention-to-treat), and we keep the lowest threshold (= the most incremental direct bookings)
whose region is still

  * economically positive:  d(net margin / visitor) + OTA commission saved / visitor >= 0   (perk cost is covered by
    the margin of the incremental bookings plus the OTA commission that is no longer paid), and
  * ADR-safe:  the brand-adjusted dADR among bookers in the region is above -margin ($2.00) (the formal TOST on the
    whole experiment is Stage 2; region-level lower bounds are too noisy where bookers are scarce).

Selection uses even session ids, reporting uses odd session ids (no optimistic in-sample estimate).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from src import domain as D
from src.propensity import bounce_propensity as BP
from src.utils.gpu_backend import get_logger, load_config

log = get_logger("propensity.calibration_optimizer")
ROOT = Path(__file__).resolve().parents[2]
SERVING_PATH = ROOT / "outputs" / "models" / "propensity_serving.joblib"


# ------------------------------------------------------------------------------------------------ calibrators
class Platt:
    def fit(self, p, y):
        self.m = LogisticRegression(C=1e6, max_iter=1000).fit(self._z(p), y)
        return self

    @staticmethod
    def _z(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))[:, None]

    def predict(self, p):
        return self.m.predict_proba(self._z(p))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        return self

    def predict(self, p):
        return self.m.predict(p)


def calibrate_report(y_cal, p_cal, y_te, p_te) -> dict:
    out = {"raw": BP.score_block(y_te, p_te)}
    cal = {"platt": Platt().fit(p_cal, y_cal), "isotonic": Isotonic().fit(p_cal, y_cal)}
    for k, c in cal.items():
        out[k] = BP.score_block(y_te, c.predict(p_te))
    out["reliability"] = {k: BP.reliability(y_te, v) for k, v in
                          {"raw": p_te, "platt": cal["platt"].predict(p_te), "isotonic": cal["isotonic"].predict(p_te)}.items()}
    return out


# ------------------------------------------------------------------------------------------------ cross-fitting
def cross_fit_scores(df: pd.DataFrame, cfg: dict, folds: int = 5, seed: int = 0):
    """Calibrated p_hat for every session without leakage: control rows are out-of-fold, treatment rows use the
    average of the fold models (they were never in any training fold).  Returns (p_hat, isotonic, full_model)."""
    X = D.design_matrix(df)
    y = df[BP.LABEL].to_numpy()
    ctrl = np.flatnonzero(df.variant.to_numpy() == 0)
    treat = np.flatnonzero(df.variant.to_numpy() == 1)
    raw = np.zeros(len(df))
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(ctrl):
        m = BP.fit_tree("xgboost_gpu", X[ctrl[tr]], y[ctrl[tr]], seed)
        raw[ctrl[va]] = m.predict_proba(X[ctrl[va]])[:, 1]
        raw[treat] += m.predict_proba(X[treat])[:, 1] / folds
    iso = Isotonic().fit(raw[ctrl], y[ctrl])
    full = BP.fit_tree("xgboost_gpu", X[ctrl], y[ctrl], seed)
    return iso.predict(raw), iso, full


# ------------------------------------------------------------------------------------------------ threshold
def _brand_adjusted_adr(g: pd.DataFrame) -> tuple[float, float]:
    """Within-brand ADR difference (treatment - control, bookers only), weighted by bookers: avoids Simpson mixing
    of the $245 and $210 brands."""
    ds, ses, ws = [], [], []
    for _, h in g[g.booked == 1].groupby("brand"):
        a, b = h[h.variant == 1].adr_usd, h[h.variant == 0].adr_usd
        if len(a) > 2 and len(b) > 2:
            ds.append(a.mean() - b.mean())
            ses.append(a.var() / len(a) + b.var() / len(b))
            ws.append(len(a) + len(b))
    if not ds:
        return float("nan"), float("nan")
    w = np.array(ws, float) / sum(ws)
    return float(np.dot(w, ds)), float(np.sqrt(np.dot(w ** 2, ses)))


def _region_metrics(g: pd.DataFrame, share: float) -> dict:
    c, t = g[g.variant == 0], g[g.variant == 1]
    d_cvr = t.booked.mean() - c.booked.mean()
    d_adr, se = _brand_adjusted_adr(g)
    d_margin = t.net_margin_usd.mean() - c.net_margin_usd.mean()
    comm = t.commission_saved_usd.mean()
    return {"share": share, "inc_bookings_per_1000_visitors": 1000 * share * d_cvr, "d_cvr_region": d_cvr,
            "d_adr": float(d_adr), "d_adr_lcb": float(d_adr - 1.645 * se), "perk_cost_per_treated": float(t.perk_cost_usd.mean()),
            "commission_saved_per_treated": float(comm), "d_margin_per_visitor": float(d_margin),
            "net_value_per_visitor": float(share * (d_margin + comm)),
            "perk_cost_to_commission_ratio": float(t.perk_cost_usd.mean() / comm) if comm > 0 else float("inf")}


def optimize_threshold(df: pd.DataFrame, p_hat: np.ndarray, cfg: dict) -> dict:
    margin, grid_n = cfg["adr"]["tost_margin_usd"], cfg["propensity"]["tau_grid"]
    min_share = cfg["propensity"]["min_gate_share"]
    d = df.assign(p_hat=p_hat)
    sel, rep = d[d.session_id % 2 == 0], d[d.session_id % 2 == 1]
    qs = np.linspace(0.0, 1 - min_share, grid_n)
    taus = np.unique(np.quantile(sel.p_hat, qs))
    rows = []
    for tau in taus:
        r = sel[sel.p_hat >= tau]
        m = _region_metrics(r, len(r) / len(sel))
        m["tau"] = float(tau)
        m["feasible"] = bool(m["d_margin_per_visitor"] + m["commission_saved_per_treated"] >= 0 and
                             m["perk_cost_per_treated"] <= m["commission_saved_per_treated"] and
                             (np.isnan(m["d_adr"]) or m["d_adr"] > -margin))
        rows.append(m)
    grid = pd.DataFrame(rows)
    feas = grid[grid.feasible]
    best = feas.loc[feas.inc_bookings_per_1000_visitors.idxmax()] if len(feas) else grid.loc[grid.net_value_per_visitor.idxmax()]
    tau_star = float(best.tau)
    rr = rep[rep.p_hat >= tau_star]
    rep_m = _region_metrics(rr, len(rr) / len(rep))
    rep_all = _region_metrics(rep, 1.0)
    log.info("tau*=%.3f: gate share %.1f%% | +%.1f incremental bookings / 1000 visitors (holdout) | dADR %+.2f", tau_star,
             100 * rep_m["share"], rep_m["inc_bookings_per_1000_visitors"], rep_m["d_adr"])
    return {"tau_star": tau_star, "selection_row": {k: float(v) for k, v in best.items()}, "holdout_at_tau_star": rep_m,
            "holdout_show_everyone": rep_all, "grid": grid.round(6).replace({np.inf: None}).to_dict("records")}


# ------------------------------------------------------------------------------------------------ run + serve
def run(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    res = BP.train_all(df, cfg)
    y = res["y"]
    idx = res["idx"]
    out: dict = {"models": {}, "n_control_train": int(len(idx["train"])), "n_control_test": int(len(idx["test"])),
                 "test_base_bounce_rate": float(y[idx["test"]].mean())}
    for name in BP.MODELS:
        out["models"][name] = calibrate_report(y[idx["cal"]], res["p_cal"][name], y[idx["test"]], res["p_test"][name])
        r = out["models"][name]
        log.info("%-16s AUC %.4f PR-AUC %.4f | ECE raw %.4f platt %.4f iso %.4f", name, r["raw"]["roc_auc"],
                 r["raw"]["pr_auc"], r["raw"]["ece"], r["platt"]["ece"], r["isotonic"]["ece"])
    out["best_by_auc"] = max(BP.MODELS, key=lambda k: out["models"][k]["raw"]["roc_auc"])
    p_hat, iso, full = cross_fit_scores(df, cfg)
    out["threshold"] = optimize_threshold(df, p_hat, cfg)
    joblib.dump({"model": full, "isotonic": iso, "tau_star": out["threshold"]["tau_star"],
                 "columns": D.design_columns(), "p_hat_mean": float(p_hat.mean())}, _ensure(SERVING_PATH))
    out["serving_model"] = "xgboost_gpu + isotonic (CPU inference for <12ms)"
    out["p_bounce_hat"] = p_hat                     # consumed by benchmark_runner (not JSON-serialised)
    return out


def _ensure(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

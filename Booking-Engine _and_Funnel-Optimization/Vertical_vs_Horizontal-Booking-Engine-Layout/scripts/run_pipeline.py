"""Master pipeline: generate data -> frequentist/Bayesian -> train all CATE models -> evaluate -> save artifacts.

    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --fast     # smoke run (xgboost only, tiny budgets)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.generator import encode_features, feature_columns, generate_sessions, save_sessions, true_ate
from src.models import policy_evaluator as pe
from src.models.bayesian_ab import beta_pdf_curves, run_bayesian
from src.models.causal_forest import CausalForest, ipw_aipw
from src.models.deep_uplift import DeepUplift
from src.models.frequentist_cuped import run_frequentist
from src.models.meta_learners import BACKENDS, LEARNERS, _Model, build_learner
from src.utils.gpu_utils import force_cpu, gpu_info, set_seed
from src.utils.logger import load_config, resolve, setup_logging


def apply_fast(cfg):
    cfg["learners"].update(n_estimators=80, n_folds=2)
    cfg["deep"]["epochs"] = 15
    cfg["bayes"]["svi_steps"] = 300
    cfg["policy"]["n_bootstrap"] = 50
    cfg["split"]["eval_folds"] = 2
    cfg["_fast"] = True


def make_factories(cfg, propensity, seed):
    """name -> (family, factory) for every CATE model."""
    fast = cfg.get("_fast", False)
    backends = ("xgb",) if fast else BACKENDS
    fac = {}
    names = {"xgb": "XGB", "lgbm": "LGBM", "catboost": "CatBoost"}
    for b in backends:
        for k in LEARNERS:
            fac[f"{k}-Learner [{names[b]}]"] = ("Meta-Learner", lambda k=k, b=b: build_learner(k, b, cfg, seed, propensity))
    fac["CausalForestDML"] = ("Causal Forest", lambda: CausalForest(cfg, seed, propensity, 100 if fast else 400))
    d = cfg["deep"]
    for kind in ("tarnet", "dragonnet"):
        fac[kind.replace("net", "Net").replace("tar", "TAR").replace("dragon", "Dragon")] = (
            "Deep Uplift", lambda kind=kind: DeepUplift(kind, d["hidden"], d["epochs"], d["batch_size"], d["lr"],
                                                         d["weight_decay"], d["dragon_alpha"], d["dragon_beta"], seed=seed))
    return fac


def nuisances(Xtr, Ttr, Ctr, Rtr, Xte, seed):
    """Outcome models for DM/DR OPE: conversion (classifier) and revenue (regressor) per arm."""
    hp = dict(n_estimators=150, max_depth=3, learning_rate=0.05)
    out = {}
    for tag, kind, y in (("c", "clf", Ctr), ("r", "reg", Rtr)):
        for a in (0, 1):
            out[f"mu{a}_{tag}"] = _Model("xgb", kind, hp, seed).fit(Xtr[Ttr == a], y[Ttr == a]).predict(Xte)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.fast:
        apply_fast(cfg)
    if args.cpu:
        force_cpu()
    log = setup_logging("pipeline", resolve(cfg["paths"]["logs"]))
    log.info("GPU info: %s", gpu_info())
    seed = cfg["seed"]
    set_seed(seed)
    out_models, out_metrics = resolve(cfg["paths"]["models"]), resolve(cfg["paths"]["metrics"])
    for p in (out_models, out_metrics, resolve(cfg["paths"]["plots"])):
        p.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. data ---------------------------------------------------------------------------
    df = generate_sessions(cfg, n=args.n)
    save_sessions(df, resolve(cfg["paths"]["data"]))
    X = encode_features(df).values.astype(np.float32)
    T, Y = df["layout_variant"].values, df["converted"].values
    C, R = Y, df["booking_value_usd"].values
    tate = true_ate(df)
    ctrl_rate = Y[T == 0].mean()
    log.info("N=%d control CVR=%.4f%% treatment CVR=%.4f%% true ATE=%.5f", len(df), 100 * ctrl_rate, 100 * Y[T == 1].mean(), tate)
    prop = cfg["data"]["treatment_share"]

    # 2. frequentist + bayesian -----------------------------------------------------------
    freq, traj = run_frequentist(df, cfg)
    traj.to_csv(out_metrics / "msprt_trajectory.csv", index=False)
    bayes, bmodel, cells = run_bayesian(df, cfg)
    cells.to_csv(out_metrics / "bayes_segment_posteriors.csv", index=False)
    curves = beta_pdf_curves(bayes["beta_binomial"])
    pd.DataFrame(curves).to_csv(out_metrics / "beta_posteriors.csv", index=False)
    aipw = ipw_aipw(X, T, Y, "xgb", seed, prop)
    log.info("frequentist/bayesian done (%.0fs)", time.time() - t0)

    # 3. cross-fitted CATE for every model --------------------------------------------------
    fac = make_factories(cfg, prop, seed)
    k = cfg["split"].get("eval_folds", 3)
    oof = {n: np.zeros(len(df)) for n in fac}
    nui = {key: np.zeros(len(df)) for key in ("mu0_c", "mu1_c", "mu0_r", "mu1_r")}
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    for fi, (tr, te) in enumerate(skf.split(X, (Y * 2 + T).astype(int))):
        for key, v in nuisances(X[tr], T[tr], C[tr], R[tr], X[te], seed).items():
            nui[key][te] = v
        for name, (_, f) in fac.items():
            ts = time.time()
            oof[name][te] = f().fit(X[tr], T[tr], Y[tr]).predict(X[te])
            log.info("fold %d/%d  %-26s %.1fs", fi + 1, k, name, time.time() - ts)
    oof["Consensus (mean)"] = np.mean([oof[n] for n in fac], axis=0)
    fam = {n: f for n, (f, _) in fac.items()}
    fam["Consensus (mean)"] = "Ensemble"

    # 4. evaluation ---------------------------------------------------------------------------
    rows, qinis, policies = [], {}, {}
    for name, tau in oof.items():
        pol = pe.evaluate_policies(tau, df, nui["mu0_c"], nui["mu1_c"], nui["mu0_r"], nui["mu1_r"], prop)
        row, q = pe.evaluate_cate_model(name, fam[name], tau, df, cfg, pol)
        rows.append(row)
        qinis[name] = q
        policies[name] = pol
    # ATE-only estimators in the same table
    z = freq["z_test"]
    rows += [
        pe.ate_row("Two-sample Z-test", "Frequentist", z["ate"], z["ci_low"], z["ci_high"], ctrl_rate, tate),
        pe.ate_row("CUPED (conversion)", "Frequentist", freq["cuped_conversion"]["adjusted"]["ate"],
                   freq["cuped_conversion"]["adjusted"]["ci_low"], freq["cuped_conversion"]["adjusted"]["ci_high"], ctrl_rate, tate),
        pe.ate_row("Beta-Binomial (post. mean)", "Bayesian", bayes["beta_binomial"]["diff_mean"],
                   *bayes["beta_binomial"]["diff_ci"], ctrl_rate, tate),
        pe.ate_row("IPW ATE", "Causal", aipw["ipw_ate"]["estimate"], aipw["ipw_ate"]["ci_low"], aipw["ipw_ate"]["ci_high"], ctrl_rate, tate),
        pe.ate_row("AIPW ATE", "Causal", aipw["aipw_ate"]["estimate"], aipw["aipw_ate"]["ci_low"], aipw["aipw_ate"]["ci_high"], ctrl_rate, tate),
    ]
    comp = pd.DataFrame(rows)
    comp.to_csv(out_metrics / "model_comparison.csv", index=False)
    # Qini curves for plotting
    qdf = pd.concat([pd.DataFrame(dict(model=n, x=q["curve_x"], q=q["curve_q"])) for n, q in qinis.items()])
    qdf.to_csv(out_metrics / "qini_curves.csv", index=False)
    oof_df = pd.DataFrame(oof)
    oof_df.insert(0, "true_cate", df["true_cate"].values)
    oof_df.to_parquet(out_metrics / "oof_cate.parquet", index=False)

    best = comp.dropna(subset=["pehe"]).sort_values("qini", ascending=False).iloc[0]["model"]
    summary = dict(
        n_sessions=len(df), calibration=df.attrs.get("calibration"), gpu=gpu_info(), seed=seed,
        control_cvr=float(ctrl_rate), treatment_cvr=float(Y[T == 1].mean()), true_ate=tate,
        incremental_bookings=float((Y[T == 1].mean() - ctrl_rate) * (T == 1).sum()),
        incremental_revenue=float(R[T == 1].sum() - R[T == 0].sum() * (T == 1).sum() / (T == 0).sum()),
        frequentist={k_: v for k_, v in freq.items()}, bayesian={k_: v for k_, v in bayes.items() if k_ != "svi_losses"},
        aipw={k_: v for k_, v in aipw.items() if k_ != "dr_scores"},
        funnel=df.groupby("layout_variant")[["step1_date_selected", "step2_room_selected", "step3_checkout_started", "converted"]].mean().to_dict("index"),
        best_model_by_qini=best, policy=policies[best], policy_consensus=policies["Consensus (mean)"],
        model_comparison=comp.replace({np.nan: None}).to_dict("records"), fast=bool(cfg.get("_fast", False)))
    (out_metrics / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log.info("evaluation done; best by Qini: %s", best)

    # 5. final fits on all data + persistence -----------------------------------------------------
    manifest = dict(features=feature_columns(), models={}, propensity=prop)
    for name, (family, f) in fac.items():
        m = f().fit(X, T, Y)
        fn = name.replace(" ", "_").replace("[", "").replace("]", "").replace("-", "_")
        if isinstance(m, DeepUplift):
            m.save(out_models / f"{fn}.pt")
            manifest["models"][name] = dict(file=f"{fn}.pt", family=family, kind="torch")
        else:
            joblib.dump(m, out_models / f"{fn}.joblib")
            manifest["models"][name] = dict(file=f"{fn}.joblib", family=family, kind="joblib")
    # outcome / value models for the decision engine
    hp = dict(n_estimators=150, max_depth=3, learning_rate=0.05)
    conv_rows = Y == 1
    joblib.dump(dict(mu0=_Model("xgb", "clf", hp, seed).fit(X[T == 0], Y[T == 0]),
                     mu1=_Model("xgb", "clf", hp, seed).fit(X[T == 1], Y[T == 1]),
                     value=_Model("xgb", "reg", dict(n_estimators=60, max_depth=2, learning_rate=0.05), seed).fit(X[conv_rows], R[conv_rows])),
                out_models / "outcome_models.joblib")
    manifest["outcome_models"] = "outcome_models.joblib"
    manifest["avg_booking_value"] = float(R[conv_rows].mean())
    (out_models / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # 6. plots ----------------------------------------------------------------------------------------
    try:
        from src.visualization.plots import save_all_plots
        save_all_plots(df, summary, traj, curves, cells, comp, qdf, oof_df, resolve(cfg["paths"]["plots"]), best, fam)
    except Exception as e:  # plots must never fail the pipeline
        log.exception("plotting failed: %s", e)
    log.info("PIPELINE COMPLETE in %.1fs", time.time() - t0)
    print(comp[["model", "ate_est", "rel_lift_pct", "pehe", "qini", "auuc"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

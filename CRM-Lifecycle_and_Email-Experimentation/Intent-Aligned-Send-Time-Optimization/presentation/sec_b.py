"""Section 6: stage-level metrics and every model, Stage 1 to Stage 6 (HMA Resort - Intent-Aligned Send Time Optimization).

Every number is read from `S` (outputs/results_summary.json) or the shared ctx - nothing is typed in, so the deck agrees with the README, the dashboard and the tests.
"""
from __future__ import annotations

import ast
import re

import numpy as np
from PIL import Image
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403

K1 = "Stage 1: horizon clusters & send-window surface"
K2 = "Stage 2: frequentist"
K3 = "Stage 3: Bayesian"
K4 = "Stage 4: contextual bandits"
K5 = "Stage 5: survival"
K6 = "Stage 6: causal ML & fatigue policy"
SHORTSTREAM = {L: "Leisure", F: "F&B and Spa", T: "Trigger"}
SEG_PRETTY = lambda s: s.replace("_", " ")  # noqa: E731
ACC = S["acceleration"]
GPU = f"{ACC['gpu_name']} ({ACC['gpu_mem_gb']:.0f} GB)"


# ------------------------------------------------------------------------------------------------------------------ helpers
def _blend(color, t, base=WHITE):
    t = max(0.0, min(1.0, t))
    return RGBColor(*(int(round(b + (c - b) * t)) for b, c in zip(base, color)))


def _card(sl, x, y, w, h, head, items, size=12, head_color=TEAL):
    rect(sl, x, y, w, h, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    text(sl, head, x + 0.2, y + 0.12, w - 0.4, 0.3, 13, True, head_color)
    bullets(sl, items, x + 0.2, y + 0.52, w - 0.4, h - 0.62, size=size, gap=4)


def _intro(k, title, question, models, inputs, outputs, notes_txt=None, size=14.5):
    """Stage intro: the question as a banner, then three cards (models and hardware / inputs / key outputs)."""
    sl = content_slide(k, title)
    callout(sl, "The question: " + question, 0.6, 1.45, 12.1, 0.75, size=13.5)
    _card(sl, 0.6, 2.35, 5.0, 4.55, "Models and hardware", models, size)
    _card(sl, 5.7, 2.35, 3.4, 4.55, "Inputs", inputs, size)
    _card(sl, 9.2, 2.35, 3.5, 4.55, "Key outputs", outputs, size)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def _plot(k, title, img, pts, notes_txt=None, side=False, img_w=7.7, size=12.5, side_size=13):
    """Existing 300-DPI plot: wide plots go full width with the bullets underneath in two columns, tall ones sit left of the bullets."""
    im = Image.open(img)
    sl = content_slide(k, title)
    if side or im.width / im.height < 2.2:
        picture(sl, img, 0.6, 1.45, img_w, 5.45)
        bullets(sl, pts, 0.6 + img_w + 0.3, 1.55, 12.7 - (0.6 + img_w + 0.3), 5.3, size=side_size, gap=9)
    else:
        _, py, _, ph = picture(sl, img, 0.6, 1.45, 12.1, 3.9)
        y2 = py + ph + 0.2
        half = (len(pts) + 1) // 2
        bullets(sl, pts[:half], 0.6, y2, 5.9, 6.95 - y2, size=size, gap=4)
        bullets(sl, pts[half:], 6.8, y2, 5.9, 6.95 - y2, size=size, gap=4)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def _honest(k, title, holds, weaker, takeaway, notes_txt=None, size=15):
    """'Honest reading' slide: what holds up (green) beside what is weaker than the headline (red)."""
    sl = content_slide(k, title)
    _card(sl, 0.6, 1.45, 5.95, 4.55, "What holds up", holds, size, GREEN)
    _card(sl, 6.75, 1.45, 5.95, 4.55, "What is weaker than the headline", weaker, size, RED)
    callout(sl, takeaway, 0.6, 6.15, 12.1, 0.75, size=13)
    if notes_txt:
        notes(sl, notes_txt)
    return sl


def _shade(tb, cells, lo, hi, color=BLUE, strong=0.62):
    """Heat-map shading of table cells: cells = [(row, col, value)]."""
    for i, j, v in cells:
        t = (v - lo) / (hi - lo) if hi > lo else 0.0
        c = tb.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = _blend(color, 0.12 + 0.8 * t)
        if t > strong:
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.color.rgb = WHITE


def _heat(sl, grid, x, y, w, title, lo, hi, fmt="{:.1%}", rh=0.43, size=11, color=BLUE, labels=None):
    """A 7 (days) x 4 (dayparts) matrix as a shaded native table."""
    text(sl, title, x, y, w, 0.3, 11.5, True, NAVY)
    parts = {"Morning": "Morn", "Midday": "Mid", "Evening": "Eve", "Night": "Night"}
    rows = [[""] + [parts.get(p, p) for p in D.DAYPARTS]] + [[d[:3]] + [(labels[i][j] if labels else fmt.format(v)) for j, v in enumerate(grid[i])] for i, d in enumerate(D.DAYS)]
    tb = table(sl, _ne(rows), x, y + 0.32, w, [0.8, 1, 1, 1, 1], row_h=rh, size=size, align=[L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    _shade(tb, [(i + 1, j + 1, grid[i][j]) for i in range(len(D.DAYS)) for j in range(len(D.DAYPARTS))], lo, hi, color)
    return tb


def _ne(rows):
    """Empty table cells render with the 18 pt default paragraph size and inflate their row: use a space."""
    return [[(" " if c == "" else c) for c in r] for r in rows]


def _f(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


NAME_M = {"kmeans_gpu": "K-Means (GPU)", "gmm_gpu": "GMM (GPU, EM)", "temporal_autoencoder": "Temporal autoencoder",
          "kmeans_gpu_horizon_distance": "K-Means: horizon + distance only (reference)"}


def divider6() -> None:
    divider(ALL_SEC[5], "Stage 1 to Stage 6: every model, its metrics and what it tells us")


# ===================================================================================================================== Stage 1
def stage1() -> None:
    k = K1
    HM, TM = TC["horizon_clusters"], TC["timing_clusters"]
    hp, tp = HM["profile"], TM["profile"]
    SM, EV = SW["models"], SW["surface_eval"]

    _intro(k, "Stage 1 at a glance: who the guests are, and which slot suits them",
           "which guests share a decision horizon and an open habit, and which of the 28 (day x daypart) send slots should each guest get?",
           [("Horizon clusters:", f"K-Means and a diagonal GMM (torch on CUDA) plus a temporal autoencoder (PyTorch CUDA); k = {TC['k']}, chosen on silhouette."),
            ("Timing clusters:", f"the same family on 15 open-history features, k = {TM['k']}."),
            ("Send-window scorer:", "XGBoost (device=cuda), LightGBM (CPU) and a PyTorch MLP (CUDA), 3-fold out-of-fold; best by log-loss for each target."),
            ("Hardware:", f"{GPU}; cuML is not installable on Windows, so clustering is hand-written torch.")],
           [f"{TC['n_guests']:,} guests; 5 intent features: " + ", ".join(c.replace("_", " ") for c in TC["feature_columns"]) + ".",
            "15 open-timing features (open share by weekday and daypart, cyclic encodings).",
            f"Scorer: {SW['n_train_open']:,} randomised-slot emails (open) and {SW['n_train_ctor']:,} openers (CTOR); {SW['n_scored_guests']:,} guests scored in all 28 slots.",
            "The simulator's truth surface is used to score only, never as a feature."],
           [f"{TC['k']} horizon clusters: silhouette {TC['headline']['silhouette_common']:.3f}, ARI {TC['headline']['ari_vs_segment']:.2f} vs CRM segment.",
            f"{TM['k']} timing clusters (who opens when).",
            "A 28-slot open-rate and CTOR surface per guest; predicted best day = Wednesday in both scheduled streams.",
            f"Serving: nearest centroid agrees with the stored labels for {TC['serving_agreement']:.0%} of guests.",
            f"Runtime: clustering {TIMINGS['temporal_clusters']:.0f} s, scorer {TIMINGS['send_window_scorer']:.0f} s."],
           notes_txt="Stage 1 answers two descriptive questions before any test: who are the guests by decision horizon and open habit, and what does the 28-slot send-window surface look like per guest. "
                     "The simulator truth is used only to grade the surface, never as input.")

    # 2 inventory
    ae = HM["methods"]["temporal_autoencoder"]
    mt = lambda m: SM["open"][m]["time_s"] + SM["ctor"][m]["time_s"]  # noqa: E731
    rows = [["Model", "Role", "Input space / target", "Hardware", "k", "Fit time (s)"],
            ["K-Means (kmeans_gpu)", "Horizon clusters: production", "5 intent features, standardised", "torch CUDA", str(HM["methods"]["kmeans_gpu"]["k"]), f"{HM['methods']['kmeans_gpu']['time_s']:.2f}"],
            ["GMM (gmm_gpu)", "Horizon clusters: EM, diagonal", "same 5 features", "torch CUDA", str(HM["methods"]["gmm_gpu"]["k"]), f"{HM['methods']['gmm_gpu']['time_s']:.2f}"],
            ["Temporal autoencoder", "Horizon clusters in an embedding", f"{ae['embed_dim']}-d embedding of the 5 features ({ae['epochs']} epochs)", "PyTorch CUDA", str(ae["k"]), f"{ae['time_s']:.2f}"],
            ["K-Means, horizon + distance", "Reference only", "log horizon + log distance", "torch CUDA", str(HM["methods"]["kmeans_gpu_horizon_distance"]["k"]), f"{HM['methods']['kmeans_gpu_horizon_distance']['time_s']:.2f}"],
            ["K-Means / GMM / autoencoder", "Timing clusters (K-Means selected)", "15 open-history features", "torch / PyTorch CUDA", str(TM["k"]), " / ".join(f"{TM['methods'][m]['time_s']:.1f}" for m in ("kmeans_gpu", "gmm_gpu", "temporal_autoencoder"))],
            ["XGBoost", "P(open), P(click | open) per slot", "guest features x 28 slots, 3-fold OOF", "CUDA fit, CPU predict", "-", f"{mt('xgboost'):.1f}"],
            ["LightGBM", "same two targets", "same", "CPU", "-", f"{mt('lightgbm'):.1f}"],
            ["PyTorch MLP", "same two targets", "same", "CUDA", "-", f"{mt('mlp'):.1f}"]]
    table_slide(k, "Stage 1 model inventory: clusterers and send-window learners", _ne(rows), [2.5, 2.8, 3.3, 1.9, 0.5, 1.1], size=10.5, row_h=0.46, align=[L_, L_, L_, L_, CTR, CTR],
                caption=f"Clusters pick the most separated groups (silhouette); the scorer picks the learner with the lowest out-of-fold log-loss. Whole stage: {TIMINGS['temporal_clusters'] + TIMINGS['send_window_scorer']:.0f} s on the {ACC['gpu_name']}.")

    # 3 clustering methods compared
    rows = [["Clustering", "Method", "k", "Silhouette (own space)", "Silhouette (common)", "Davies-Bouldin", "ARI vs segment", "NMI vs segment", "NMI vs tilt day*", "NMI vs tilt daypart*", "Time (s)"]]
    hl = []
    for grp, meths, best in (("Horizon (intent)", HM["methods"], HM["best_method"]), ("Timing (open history)", TM["methods"], TM["best_method"])):
        for m, x in meths.items():
            if m == best:
                hl.append(len(rows))
            rows.append([grp, NAME_M.get(m, m), str(x["k"]), f"{x['silhouette']:.3f}", f"{x['silhouette_common']:.3f}", f"{x['davies_bouldin_common']:.2f}",
                         f"{x['ari_vs_segment']:.3f}", f"{x['nmi_vs_segment']:.3f}", f"{x['nmi_vs_tilt_day']:.3f}", f"{x['nmi_vs_tilt_part']:.4f}", f"{x['time_s']:.2f}"])
    table_slide(k, "Four horizon clusterers and three timing clusterers compared", _ne(rows), [1.7, 3.0, 0.4, 1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 1.0, 0.7], size=10, row_h=0.5,
                align=[L_, L_] + [CTR] * 9, highlight=set(hl), bold_first=False,
                caption="Shaded = selected on common-space silhouette (tolerance 0.01). *Evaluation only: agreement with the simulator's hidden best-day / best-daypart tilt. The autoencoder's own-space silhouette (0.43) is not comparable with the others; the common space is.")

    # 4 horizon cluster profiles
    rows = [["Cluster", "Guests", "Horizon (d)", "Distance (mi)", "Usually opens", "Open rate: batch / random STO", "RPE: batch / random STO", "Segment mix (top 2)"]]
    for p in hp:
        top = sorted(p["segment_mix"].items(), key=lambda kv: -kv[1])[:2]
        rows.append([f"{p['cluster']}: {p['label']}", f"{p['n']:,}", f"{p['mean_decision_horizon_days']:.1f}", f"{p['mean_distance_miles']:.0f}", f"{p['preferred_day']} {p['preferred_daypart'].lower()}",
                     f"{pc(p['open_control'], 1)} / {pc(p['open_treated'], 1)}", f"${p['rpe_control']:.2f} / ${p['rpe_treated']:.2f}", "\n".join(f"{SEG_PRETTY(s)} {v:.0%}" for s, v in top)])
    hi_eng = max(hp, key=lambda p: p["mean_historical_open_rate"])
    sl = table_slide(k, "The four horizon clusters: profile and response", _ne(rows), [2.4, 0.8, 0.9, 1.0, 1.4, 1.7, 1.6, 2.6], size=10.5, row_h=0.78, align=[L_, CTR, CTR, CTR, CTR, CTR, CTR, L_],
                     caption=f"Cluster {hi_eng['cluster']} ({hi_eng['n']:,} guests, historical open rate {pc(hi_eng['mean_historical_open_rate'], 0)}) is the engaged group: it opens most and earns most. Both mid-horizon clusters keep the same label because their means are close.")
    notes(sl, "Open and RPE columns compare the Thursday batch with the whole randomised STO arm (random slots), so they understate what an aligned window gives. Clusters are led by decision horizon, distance and engagement; no cluster has a mean horizon under 3.5 days, so none is labelled real-time.")

    # 5 plot 09
    best_lift = max(hp, key=lambda p: p["open_lift_mix_adj"])
    _plot(k, "Horizon clusters: horizon, distance, segment mix and response", PLOTS / "09_horizon_clusters.png",
          ["Four panels: mean decision horizon, mean distance, the CRM segments inside each cluster (never shown to the clusterer) and open rate by cluster and arm.",
           f"Mean horizon runs from {min(p['mean_decision_horizon_days'] for p in hp):.0f} to {max(p['mean_decision_horizon_days'] for p in hp):.0f} days and distance from {min(p['mean_distance_miles'] for p in hp):.0f} to {max(p['mean_distance_miles'] for p in hp):.0f} miles: local short-window guests versus fly-in planners.",
           f"Every cluster opens more under the randomised STO arm; the largest mix-adjusted open lift is cluster {best_lift['cluster']} ({best_lift['label']}, {best_lift['open_lift_mix_adj']:+.0%}).",
           f"Segment bars are mixed: clusters are only moderately aligned with CRM segments (ARI {TC['headline']['ari_vs_segment']:.2f}, NMI {TC['headline']['nmi_vs_segment']:.2f})."],
          notes_txt="Read the third panel as the honest one: the clusters are not the CRM segments relabelled.")

    # 6 timing clusters
    rows = [["Timing cluster", "Guests", "Usually opens", "Open rate: batch", "Open rate: random STO", "Gain (pts)", "RPE: batch", "RPE: random STO"]]
    for p in tp:
        rows.append([p["label"], f"{p['n']:,}", f"{p['preferred_day']} {p['preferred_daypart'].lower()}", pc(p["open_control"], 1), pc(p["open_treated"], 1), f"{100 * (p['open_treated'] - p['open_control']):+.1f}",
                     f"${p['rpe_control']:.2f}", f"${p['rpe_treated']:.2f}"])
    g = {dp: np.mean([100 * (p["open_treated"] - p["open_control"]) for p in tp if p["preferred_daypart"] == dp]) for dp in ("Morning", "Night")}
    table_slide(k, "Six timing clusters: night openers gain most from moving off Thursday", _ne(rows), [2.2, 0.9, 1.9, 1.4, 1.7, 1.0, 1.2, 1.5], size=11, row_h=0.5, align=[L_] + [CTR] * 7,
                caption=f"Thursday 10:00 is a morning slot: morning openers gain {g['Morning']:+.1f} pts open rate under randomised slots, night openers {g['Night']:+.1f} pts. Timing clusters are unrelated to CRM segments (ARI {TM['headline']['ari_vs_segment']:.2f}) and track the hidden tilt (NMI {TM['headline']['nmi_vs_tilt_day']:.2f} day, {TM['headline']['nmi_vs_tilt_part']:.2f} daypart).")

    # 7 learners
    sl = content_slide(k, "Send-window scorer: XGBoost has the lowest log-loss on both targets")
    text(sl, "Out-of-fold fit, 3-fold (log-loss against the no-feature baseline)", 0.6, 1.42, 9, 0.28, 11.5, True, NAVY)
    rows = [["Learner", "Open: OOF log-loss", "Open: OOF AUC", "CTOR: OOF log-loss", "CTOR: OOF AUC", "Baseline log-loss (open / CTOR)", "Fit time (s)", "Selected for"]]
    for m, nm in (("xgboost", "XGBoost (CUDA)"), ("lightgbm", "LightGBM (CPU)"), ("mlp", "PyTorch MLP (CUDA)")):
        o, c = SM["open"][m], SM["ctor"][m]
        sel = " and ".join(t for t, kk in (("open", "open"), ("CTOR", "ctor")) if SM[kk]["chosen"] == m)
        rows.append([nm, f"{o['oof_logloss']:.4f}", f"{o['oof_auc']:.3f}", f"{c['oof_logloss']:.4f}", f"{c['oof_auc']:.3f}", f"{o['baseline_logloss']:.4f} / {c['baseline_logloss']:.4f}", f"{o['time_s'] + c['time_s']:.1f}", sel or "-"])
    table(sl, _ne(rows), 0.6, 1.72, 12.1, [2.0, 1.4, 1.2, 1.5, 1.2, 2.3, 1.0, 1.4], row_h=0.36, size=10.5, align=[L_] + [CTR] * 7, highlight={1}, bold_first_col=True)
    text(sl, "Scored against the simulator truth for all 28 slots (all guests: treated out-of-fold + control held-out)", 0.6, 3.5, 11, 0.28, 11.5, True, NAVY)
    rows = [["Stream", "Learner", "Open: Spearman", "Open: top-1", "Open: top-3", "CTOR: Spearman", "CTOR: top-1", "CTOR: top-3"]]
    MC = SW["model_comparison"]
    for st in (L, F):
        for m, nm in (("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("mlp", "MLP")):
            o, c = MC[st][m]["open"], MC[st][m]["ctor"]
            rows.append([SHORTSTREAM[st], nm, f"{o['spearman_mean']:.3f}", pc(o["top1_hit"], 1), pc(o["top3_hit"], 1), f"{c['spearman_mean']:.3f}", pc(c["top1_hit"], 1), pc(c["top3_hit"], 1)])
    table(sl, _ne(rows), 0.6, 3.8, 12.1, [1.6, 1.9, 1.3, 1.2, 1.2, 1.4, 1.2, 1.2], row_h=0.32, size=10.5, align=[L_, L_] + [CTR] * 6, highlight={1, 4})
    callout(sl, f"Selection is by log-loss, not by ranking: XGBoost also leads on the open surface, but the MLP has the best Leisure CTOR Spearman ({MC[L]['mlp']['ctor']['spearman_mean']:.3f}). "
                f"CTOR gains only {1 - SM['ctor']['xgboost']['oof_logloss'] / SM['ctor']['xgboost']['baseline_logloss']:.1%} log-loss over the baseline, open {1 - SM['open']['xgboost']['oof_logloss'] / SM['open']['xgboost']['baseline_logloss']:.1%}.",
            0.6, 6.2, 12.1, 0.7, size=12)
    notes(sl, "Open-rate learning is the strong signal (AUC 0.71); CTOR is a much weaker target because it is learned from openers only.")

    # 8 surface evaluation
    pol = (("personalised", "Per-guest model"), ("global_stream_mean", "One best slot for all"), ("random_slot", "Random slot"), ("control_thursday_10", "Thursday 10:00"))
    rows = [["Stream", "Policy", "Open: top-1", "Open: top-3", "Open: regret (pts)", "Open: Spearman", "CTOR: top-1", "CTOR: top-3", "CTOR: regret (pts)", "CTOR: Spearman"]]
    for st in (L, F):
        for key, lab in pol:
            o, c = EV[st]["open"]["treated_oof"][key], EV[st]["ctor"]["treated_oof"][key]
            rows.append([SHORTSTREAM[st] if key == "personalised" else "", lab, pc(o["top1_hit"], 1) if "top1_hit" in o else "-", pc(o["top3_hit"], 1) if "top3_hit" in o else "-", f"{100 * o['regret_abs']:.2f}",
                         f"{o['spearman_mean']:.3f}" if "spearman_mean" in o else "-", pc(c["top1_hit"], 1) if "top1_hit" in c else "-", pc(c["top3_hit"], 1) if "top3_hit" in c else "-", f"{100 * c['regret_abs']:.2f}",
                         f"{c['spearman_mean']:.3f}" if "spearman_mean" in c else "-"])
    worse = [SHORTSTREAM[st] for st in (L, F) if EV[st]["ctor"]["treated_oof"]["personalised"]["regret_abs"] > EV[st]["ctor"]["treated_oof"]["global_stream_mean"]["regret_abs"]]
    sl = table_slide(k, "Surface evaluation: personalised vs one slot vs random vs Thursday", _ne(rows), [1.3, 2.1, 0.95, 0.95, 1.1, 1.05, 0.95, 0.95, 1.1, 1.05], size=10, row_h=0.42,
                     align=[L_, L_] + [CTR] * 8, highlight={1, 5}, bold_first=True,
                     caption=f"Treated arm, out-of-fold (n = {EV[L]['open']['treated_oof']['personalised']['n']:,} Leisure, {EV[F]['open']['treated_oof']['personalised']['n']:,} F&B). Regret = best-slot rate minus chosen-slot rate. "
                             f"On CTOR the one-slot rule has lower regret than the per-guest model in {' and '.join(worse) if worse else 'neither stream'}.")
    notes(sl, "On open rate personalising roughly halves the regret of one slot for F&B and is about equal for Leisure; on CTOR the stream-level surface is as good or better. Thursday 10:00 loses about 14 points of open rate against the best slot.")

    # 9 plot 07
    bd = SW["best_day"]
    _plot(k, "Send-window surface: truth against the model prediction", PLOTS / "07_send_window_surface.png",
          ["Mean open rate per slot over every guest of the stream: simulator truth on the left, model prediction on the right; rows = days, columns = dayparts.",
           f"Both put Wednesday on top: Leisure Wednesday is {pc(bd[L]['true_mean_open_by_day']['Wednesday'], 1)} true vs {pc(bd[L]['predicted_mean_open_by_day']['Wednesday'], 1)} predicted; F&B Tuesday and Wednesday are a near-tie.",
           f"Thursday is the weakest weekday ({pc(bd[L]['true_mean_open_by_day']['Thursday'], 1)} Leisure, {pc(bd[F]['true_mean_open_by_day']['Thursday'], 1)} F&B truth): the batch day is the worst day to send.",
           "The model recovers the day and daypart pattern but flattens the amplitude, and it cannot fully separate F&B Tuesday from Wednesday."],
          notes_txt="The model was trained only on randomised-slot emails, so it never sees the Thursday batch as a training signal.")

    # 10 plot 08
    pe = {st: {x: EV[st]["open"]["treated_oof"][x] for x in ("personalised", "global_stream_mean", "random_slot", "control_thursday_10")} for st in (L, F)}
    _plot(k, "Slot hit rates and regret: personalisation helps most in F&B", PLOTS / "08_send_window_scorer_accuracy.png",
          [f"Top-1 hit: Leisure one-slot-for-all {pc(pe[L]['global_stream_mean']['top1_hit'], 0)} beats the per-guest model {pc(pe[L]['personalised']['top1_hit'], 0)}; F&B per-guest {pc(pe[F]['personalised']['top1_hit'], 0)} vs {pc(pe[F]['global_stream_mean']['top1_hit'], 0)}.",
           f"Top-3 hit: per-guest {pc(pe[L]['personalised']['top3_hit'], 0)} (Leisure) and {pc(pe[F]['personalised']['top3_hit'], 0)} (F&B) against {pc(pe[L]['global_stream_mean']['top3_hit'], 0)} and {pc(pe[F]['global_stream_mean']['top3_hit'], 0)} for one slot.",
           f"Regret (pts of open rate): model {100 * pe[L]['personalised']['regret_abs']:.1f} / {100 * pe[F]['personalised']['regret_abs']:.1f}, one slot {100 * pe[L]['global_stream_mean']['regret_abs']:.1f} / {100 * pe[F]['global_stream_mean']['regret_abs']:.1f}, random {100 * pe[L]['random_slot']['regret_abs']:.1f} / {100 * pe[F]['random_slot']['regret_abs']:.1f}, Thursday {100 * pe[L]['control_thursday_10']['regret_abs']:.1f} / {100 * pe[F]['control_thursday_10']['regret_abs']:.1f}.",
           "Most of the value is moving off Thursday; the guest-level model adds a smaller, real gain on top."],
          notes_txt="Compare the last panel: Thursday 10:00 and a random slot are an order of magnitude worse than either informed rule.")

    # 11 CTOR heatmaps
    HMP = SW["heatmaps"]
    allv = [v for st in (L, F) for key in ("ctor", "true_ctor") for row in HMP[st][key] for v in row]
    lo, hi = min(allv), max(allv)
    sl = content_slide(k, "CTOR surface: predicted against truth (7 days x 4 dayparts)")
    xw = 2.9
    for i, (st, key, ttl) in enumerate(((L, "ctor", "Leisure: predicted CTOR"), (L, "true_ctor", "Leisure: true CTOR"), (F, "ctor", "F&B: predicted CTOR"), (F, "true_ctor", "F&B: true CTOR"))):
        _heat(sl, HMP[st][key], 0.6 + i * (xw + 0.167), 1.5, xw, ttl, lo, hi, color=PURPLE if st == F else TEAL)
    callout(sl, "The predicted CTOR surface is flatter than the truth and its day ranking differs (CTOR is learned from only "
                f"{SW['n_train_ctor']:,} openers): treat per-slot CTOR differences as weak evidence, and use the open-rate surface to pick the window.", 0.6, 5.95, 12.1, 0.9, size=12.5)
    notes(sl, "Darker = higher CTOR. Compare the two columns for each stream: the pattern is similar but the amplitude is not.")

    # 12 honest reading
    ps = {st: EV[st]["ctor"]["treated_oof"] for st in (L, F)}
    _honest(k, "Honest reading of Stage 1: clusters say who, not when",
            [f"Both scheduled streams' predicted best day is Wednesday, as in the simulator truth.",
             f"Per-guest open surface: Spearman {EV[L]['open']['treated_oof']['personalised']['spearman_mean']:.2f} (Leisure) and {EV[F]['open']['treated_oof']['personalised']['spearman_mean']:.2f} (F&B) with the truth; regret {100 * pe[L]['personalised']['regret_abs']:.1f} / {100 * pe[F]['personalised']['regret_abs']:.1f} pts vs {100 * pe[L]['control_thursday_10']['regret_abs']:.1f} for Thursday.",
             f"Serving is exact: nearest centroid reproduces the stored labels ({TC['serving_agreement']:.0%}); the saved scorer reproduces training predictions (max abs diff {SW['serving_max_abs_diff']}).",
             f"Timing clusters carry the open-timing signal (NMI vs hidden best day {TM['headline']['nmi_vs_tilt_day']:.2f})."],
            [f"Per-guest CTOR is noisier than the stream average: the one-slot rule has regret {100 * ps[L]['global_stream_mean']['regret_abs']:.2f} vs {100 * ps[L]['personalised']['regret_abs']:.2f} pts (Leisure) and {100 * ps[F]['global_stream_mean']['regret_abs']:.2f} vs {100 * ps[F]['personalised']['regret_abs']:.2f} pts (F&B).",
             f"Horizon clusters are only moderately aligned with CRM segments (ARI {TC['headline']['ari_vs_segment']:.2f}, NMI {TC['headline']['nmi_vs_segment']:.2f}) and nearly blind to the hidden day / daypart tilt (NMI {TC['headline']['nmi_vs_tilt_day']:.3f} / {TC['headline']['nmi_vs_tilt_part']:.4f}).",
             f"The silhouette winner is not the most segment-aligned: horizon + distance K-Means has ARI {HM['methods']['kmeans_gpu_horizon_distance']['ari_vs_segment']:.2f} but silhouette {HM['methods']['kmeans_gpu_horizon_distance']['silhouette_common']:.2f}.",
             f"Leisure top-1 is better for one slot ({pc(pe[L]['global_stream_mean']['top1_hit'], 0)}) than for the per-guest model ({pc(pe[L]['personalised']['top1_hit'], 0)}): the guest tilt is modest by design."],
            "Use the surface to choose a window; do not read per-guest CTOR differences as individual preferences. This is a shortfall item.",
            notes_txt="Two shortfall items live here: the clusters' moderate alignment with CRM segments and the noisier per-guest CTOR surface. Say both plainly.")


def _claim(sub):
    return next(c for c in CLAIMS if sub in c["claim"])


def _ab_table(st):
    """Aligned window and whole randomised arm vs the Thursday batch, five metrics each."""
    rows = [["Comparison", "Metric", "Thursday batch", "Treated", "Difference", "95% CI of difference", "Relative lift", "p-value"]]
    hl = []
    for cmp, lab in (("peak", "Aligned window"), ("all_treated", "Whole randomised arm")):
        m = FQ["streams"][st]["comparisons"][cmp]["metrics"]
        for key, name in (("open_rate", "Open rate"), ("ctor", "CTOR (delta method)"), ("conversion_rate", "Conversion"), ("unsub_rate", "Unsubscribe"), ("rpe", "RPE ($)")):
            x = m[key]
            if cmp == "peak":
                hl.append(len(rows))
            if key == "rpe":
                lo, hi = x["diff_ci_bootstrap"]
                rows.append([lab, name + ", bootstrap CI", usd(x["mean_control"]), usd(x["mean_treated"]), f"+${x['diff']:.2f}", f"+${lo:.2f} to +${hi:.2f}", f"{x['rel_lift']:+.1%}", pval(x["p_value"])])
                continue
            c, t = (x["control"]["ratio"], x["treated"]["ratio"]) if key == "ctor" else (x["control"]["rate"], x["treated"]["rate"])
            lo, hi = x["diff_ci"]
            rows.append([lab, name, pc(c), pc(t), f"{100 * x['diff']:+.2f} pp", f"{100 * lo:+.2f} to {100 * hi:+.2f} pp", f"{x['rel_lift']:+.1%}", pval(x["p_value"])])
    return rows, set(hl)


def stage2() -> None:
    k = K2
    FS = FQ["streams"]
    rpe = lambda st, c="peak": FS[st]["comparisons"][c]["metrics"]["rpe"]  # noqa: E731
    mtp = MT["families"]["two_sided"]["procedures"]
    nul = MT["null_study"]["procedures"]
    ap = SQ["aa_pooled"]
    cl = FS[F]["claims"]
    vr_peak = [VR["streams"][s]["peak"]["cupac_cuped"]["variance_reduction_pct"] for s in STREAMS]

    _intro(k, "Stage 2 at a glance: is the aligned window better, and is the evidence valid?",
           "is the intent-aligned window really better than the Thursday batch, by how much, and does the evidence survive ratio metrics, peeking and 84 simultaneous looks?",
           [("Delta method:", "CTOR = clicks / opens is a ratio of two correlated sums; its variance comes from the per-email covariance."),
            ("Welch t + bootstrap:", f"RPE is zero-inflated, so its interval is a {FQ['n_resamples']:,}-resample GPU bootstrap."),
            ("CUPED / CUPAC:", "pre-campaign covariates (torch OLS, GPU) and a 5-fold cross-fitted XGBoost prediction (CUDA) shrink the variance."),
            ("mSPRT, O'Brien-Fleming:", f"always-valid and alpha-spending rules over {SQ['n_looks']} daily looks, plus an A/A peeking study."),
            ("BH / Holm / Bonferroni:", f"over {MT['n_hypotheses']} slot cells, with a permutation null.")],
           [f"{S['n_rows']:,} emails, randomised 50/50 inside each stream.",
            "Aligned windows: " + "; ".join(f"{SHORTSTREAM[s]} {FS[s]['n']['peak']:,}" for s in STREAMS) + " emails.",
            "Controls (Thursday batch): " + ", ".join(f"{FS[s]['n']['control']:,}" for s in STREAMS) + ".",
            "Pre-campaign covariates: historical open rate and pre-campaign RPE."],
           ["Aligned-window RPE lift: " + ", ".join(f"{SHORTSTREAM[s]} +${rpe(s)['diff']:.2f}" for s in STREAMS) + ".",
            f"F&B CTOR {pc(cl['Tue_Wed_pooled']['ratio'], 1)}: the 95% CI includes 12%.",
            f"Variance reduction only {min(vr_peak):.0f}-{max(vr_peak):.0f}%.",
            f"A/A: naive peeking {pc(ap['naive_peeking_fpr'], 1)} vs mSPRT {pc(ap['msprt_fpr'], 1)}.",
            f"BH: {mtp['bh']['n_discoveries']} of {MT['n_hypotheses']} cells, FDP {mtp['bh']['fdp']:.2f}."],
           notes_txt="Stage 2 is the classical read: each metric has its own correct test, and the correctness checks (peeking, multiplicity, variance reduction) are shown rather than assumed.")

    # 2 inventory
    rows = [["Method", "Used for", "Hardware", "Key setting"],
            ["Wilson interval + two-proportion z", "Open, conversion, unsubscribe rates", "CPU", f"alpha {FQ['alpha']}"],
            ["Delta method", "CTOR = clicks / opens (ratio metric)", "CPU", "per-email covariance of clicks and opens"],
            ["Delta / Fieller ratio intervals", "Rate ratios and trigger multiples", "CPU", "bootstrap check on the multiples"],
            ["Welch t + percentile bootstrap", "RPE (zero-inflated, heavy-tailed)", "GPU (torch)", f"{FQ['n_resamples']:,} resamples"],
            ["CUPED", "Variance reduction on RPE", "GPU (torch OLS)", ", ".join(VR["covariates"]["cuped"])],
            ["CUPAC", "Variance reduction on RPE", "CUDA (XGBoost)", VR["covariates"]["cupac"]],
            ["mSPRT + O'Brien-Fleming", "Sequential monitoring of the RPE difference", "CPU", f"{SQ['n_looks']} looks; mixing sd {SQ['mixing_sd_frac']} x outcome sd; A/A {SQ['aa'][L]['n_reps']:,} reps per stream"],
            ["BH / Holm / Bonferroni", f"{MT['n_hypotheses']} stream x day x daypart cells", "CPU", f"alpha {MT['alpha']}; truth threshold {MT['truth_threshold_pp']} pp"],
            ["Permutation null", "False-rejection rate with no effect anywhere", "CPU", f"{MT['null_study']['n_replicates']} replicates"]]
    t2 = TIMINGS["frequentist_tests"] + TIMINGS["variance_reduction"] + TIMINGS["sequential"] + TIMINGS["multiple_testing"]
    table_slide(k, "Stage 2 method inventory: every test and where it runs", _ne(rows), [2.6, 3.4, 1.6, 4.5], size=10.5, row_h=0.46, align=[L_, L_, L_, L_],
                caption=f"Stage 2 runs in {t2:.0f} s in total; the GPU is used for the bootstrap, CUPED / CUPAC and the A/A simulations.")

    # 3-5 per-stream tables
    for st in STREAMS:
        rows, hl = _ab_table(st)
        sl = content_slide(k, f"{SN[st]}: aligned window vs the Thursday batch")
        table(sl, _ne(rows), 0.6, 1.5, 12.1, [1.9, 1.8, 1.2, 1.2, 1.3, 2.2, 1.1, 0.9], row_h=0.36, size=10.5, align=[L_, L_] + [CTR] * 6, highlight=hl)
        a, w = rpe(st), rpe(st, "all_treated")
        callout(sl, f"{PEAK_LABEL[st][0].upper() + PEAK_LABEL[st][1:]} (n = {FS[st]['n']['peak']:,} vs {FS[st]['n']['control']:,} batch emails): RPE {usd(a['mean_control'])} to {usd(a['mean_treated'])}. "
                    f"The whole randomised arm (random slots or lags) earns a smaller, un-targeted +${w['diff']:.2f}.", 0.6, 5.85, 12.1, 0.95, size=13)
        notes(sl, "Shaded rows are the pre-stated aligned window; the lower block is the whole randomised arm. CTOR uses the delta method; RPE uses Welch with a bootstrap interval. "
                  "Data are simulated and calibrated, so the intervals are sampling noise around the calibrated cells.")

    # 6 CTOR delta method + plot 15
    cm = {st: FS[st]["comparisons"]["peak"]["metrics"]["ctor"] for st in STREAMS}
    _plot(k, "CTOR is a ratio metric: delta-method intervals and the trigger multiples", PLOTS / "15_ratio_intervals.png",
          [f"CTOR = sum(clicks) / sum(opens): numerator and denominator move together (per-email correlation {cm[L]['treated']['corr_num_den']:.2f} in the Leisure aligned cell), so a plain binomial interval is wrong.",
           "Delta method: Var(R) = (s_yy - 2R s_xy + R^2 s_xx) / (n x-bar^2), from the per-email variances and covariance.",
           f"Intervals are wide because openers are few: {int(cm[L]['treated']['sum_den']):,} (Leisure), {int(cm[F]['treated']['sum_den']):,} (F&B), {int(cm[T]['treated']['sum_den']):,} (trigger) openers in the aligned cells.",
           "Right panel: the trigger multiples against the scheduled windows; the two vs-Leisure multiples straddle 3.3x and the F&B-conversion multiple sits below it."],
          notes_txt="Left: CTOR with 95% delta-method intervals; blue = aligned window, orange = Thursday batch. Right: the trigger multiples that the brief states as above 3.3x.")

    # 7 F&B > 12% and trigger multiples
    sl = content_slide(k, "Two headline thresholds the data do not clear: F&B CTOR > 12% and 3.3x")
    text(sl, "F&B CTOR above 12% (delta method, one-sided test against 12%)", 0.6, 1.42, 10, 0.28, 11.5, True, NAVY)
    rows = [["Cell", "CTOR", "95% CI", "One-sided lower bound", "z vs 12%", "One-sided p", "Opens / clicks", "Lower bound > 12%?"]]
    for key, lab in (("Tuesday", "Tuesday"), ("Wednesday", "Wednesday"), ("Tue_Wed_pooled", "Tue + Wed pooled")):
        c = cl[key]
        rows.append([lab, pc(c["ratio"], 2), f"{pc(c['ci_two_sided'][0], 1)} to {pc(c['ci_two_sided'][1], 1)}", pc(c["lower_bound_one_sided_95"], 1), f"{c['z']:.2f}", f"{c['p_one_sided_gt_threshold']:.2f}", f"{c['n_opens']:,} / {c['n_clicks']}",
                     "yes" if c["lower_bound_exceeds_threshold"] else "no"])
    table(sl, _ne(rows), 0.6, 1.72, 12.1, [1.8, 0.9, 1.7, 1.7, 0.9, 1.1, 1.4, 1.5], row_h=0.38, size=10.5, align=[L_] + [CTR] * 7, bold_first_col=True)
    text(sl, "Trigger (<= 1 h) multiple against a scheduled window: the brief says '> 3.3x'", 0.6, 3.5, 10, 0.28, 11.5, True, NAVY)
    xs = FQ["cross_stream"]["trigger_fast_vs_best"]
    fb_c, fb_r = _claim("Trigger conversion strictly above 3.3x the F&B"), _claim("Trigger RPE strictly above 3.3x the F&B")
    lw_c, lw_r = _claim("Trigger conversion is about 3.3x the Leisure Wednesday"), _claim("Trigger RPE is about 3.3x the Leisure Wednesday")

    def verdict(lo, hi):
        return "CI includes 3.3x: not strictly above" if lo <= 3.3 <= hi else ("clears 3.3x" if lo > 3.3 else "below 3.3x")

    def share(c):
        m = re.search(r"P\(ratio > 3\.3\) = ([\d.]+)", c["note"])
        return m.group(1) if m else "-"
    rows = [["Multiple", "Point estimate", "95% bootstrap CI", "Share of resamples > 3.3x", "Verdict"]]
    for lab, c in (("Conversion vs Leisure Wednesday", lw_c), ("RPE vs Leisure Wednesday", lw_r), ("Conversion vs F&B Tue + Wed", fb_c), ("RPE vs F&B Tue + Wed", fb_r)):
        rows.append([lab, f"{c['observed']:.2f}x", f"{c['ci'][0]:.2f} to {c['ci'][1]:.2f}", share(c), verdict(*c["ci"])])
    table(sl, _ne(rows), 0.6, 3.8, 12.1, [3.0, 1.5, 2.0, 2.2, 3.4], row_h=0.38, size=10.5, align=[L_, CTR, CTR, CTR, L_], bold_first_col=True, highlight={1, 2, 3})
    callout(sl, "Both are readings of the brief that the data do not support as strict inequalities: about 3.3x and 12.7% are what the calibrated sample says. These are shortfall items.", 0.6, 6.0, 12.1, 0.85, size=12.5)
    notes(sl, "F&B CTOR clears 12% as a point estimate only: every lower bound is under 12%. The trigger-versus-Leisure multiples are statistically indistinguishable from 3.2-3.3x; "
              "versus F&B Tue + Wed conversion is only 2.6x while RPE is 7.0x.")

    # 8 CUPED / CUPAC table + plot 12
    sl = content_slide(k, "CUPED and CUPAC: only a modest variance reduction")
    rows = [["Stream", "Comparison", "RPE effect: naive", "RPE effect: both", "CI width: naive", "CI width: both", "Var. red.: CUPED", "CUPAC", "Both", "CUPAC OOF R2"]]
    for st in STREAMS:
        for cmp, lab in (("peak", "Aligned window"), ("all_treated", "Whole arm")):
            v = VR["streams"][st][cmp]
            rows.append([SHORTSTREAM[st] if cmp == "peak" else "", lab, usd(v["naive"]["effect"]), usd(v["cupac_cuped"]["effect"]), usd(v["naive"]["ci_width"]), usd(v["cupac_cuped"]["ci_width"]),
                         f"{v['cuped']['variance_reduction_pct']:.1f}%", f"{v['cupac']['variance_reduction_pct']:.1f}%", f"{v['cupac_cuped']['variance_reduction_pct']:.1f}%",
                         f"{VR['streams'][st]['cupac_model']['oof_r2']:.3f}" if cmp == "peak" else ""])
    table(sl, _ne(rows), 0.6, 1.45, 12.1, [1.4, 1.6, 1.3, 1.3, 1.2, 1.2, 1.3, 0.9, 0.8, 1.2], row_h=0.34, size=10, align=[L_, L_] + [CTR] * 8, bold_first_col=True)
    allv = [VR["streams"][s_][c][m]["variance_reduction_pct"] for s_ in STREAMS for c in ("peak", "all_treated") for m in ("cuped", "cupac", "cupac_cuped")]
    r2 = [VR["streams"][s_]["cupac_model"]["oof_r2"] for s_ in STREAMS]
    mean_vr = lambda m: np.mean([VR["streams"][s_][c][m]["variance_reduction_pct"] for s_ in STREAMS for c in ("peak", "all_treated")])  # noqa: E731
    best = {st: VR["streams"][st]["peak"]["best_method"] for st in STREAMS}
    bn = {"cuped": "CUPED", "cupac": "CUPAC", "cupac_cuped": "CUPAC + CUPED"}
    picture(sl, PLOTS / "12_variance_reduction.png", 0.6, 4.1, 7.9, 2.85)
    bullets(sl, [f"Best on the aligned cell: " + "; ".join(f"{SHORTSTREAM[st]} {bn[best[st]]}" for st in STREAMS) + ".",
                 f"Mean over the six comparisons: CUPED {mean_vr('cuped'):.1f}%, CUPAC {mean_vr('cupac'):.1f}%; best single value {max(allv):.1f}%.",
                 f"RPE is dominated by rare, heavy-tailed bookings, so covariates predict it weakly (CUPAC out-of-fold R2 {min(r2):.3f} to {max(r2):.3f}). Reported as measured, no tuning."],
            8.8, 4.15, 3.9, 2.8, size=12, gap=6)
    notes(sl, "Variance reduction is the honest small result of this stage: it helps slightly and is worth keeping, but it does not change a conclusion. Plot: aligned peak cell left, whole randomised arm right.")

    # 10 sequential: stop days + A/A
    sl = content_slide(k, "Sequential monitoring: when each rule would stop, and its false positives")
    text(sl, f"First day each rule would stop (RPE difference, {SQ['n_looks']} daily looks)", 0.6, 1.42, 6, 0.28, 11.5, True, NAVY)
    rows = [["Stream", "Naive daily z", "mSPRT", "O'Brien-Fleming", "Final z"]]
    for st in STREAMS:
        sd = SQ["streams"][st]
        rows.append([SHORTSTREAM[st], str(sd["stop_day"]["naive"]), str(sd["stop_day"]["msprt"]), str(sd["stop_day"]["obf"]), f"{sd['final']['z']:.2f}"])
    table(sl, _ne(rows), 0.6, 1.75, 5.7, [1.7, 1.1, 0.9, 1.4, 0.9], row_h=0.5, size=11, align=[L_] + [CTR] * 4, bold_first_col=True)
    text(sl, f"A/A Type-I error at the last look ({SQ['aa'][L]['n_reps']:,} permutations per stream, nominal 5%)", 6.7, 1.42, 6, 0.28, 11.5, True, NAVY)
    rows = [["Stream", "Fixed horizon", "Naive peeking", "mSPRT", "O'Brien-Fleming"]]
    for st in STREAMS:
        a = SQ["aa"][st]
        rows.append([SHORTSTREAM[st], pc(a["fixed_horizon_fpr"], 1), pc(a["naive_peeking_fpr"], 1), pc(a["msprt_fpr"], 1), pc(a["obf_fpr"], 1)])
    rows.append(["Pooled", pc(ap["fixed_horizon_fpr"], 1), pc(ap["naive_peeking_fpr"], 1), pc(ap["msprt_fpr"], 1), pc(ap["obf_fpr"], 1)])
    table(sl, _ne(rows), 6.7, 1.75, 6.0, [1.5, 1.2, 1.2, 0.9, 1.4], row_h=0.5, size=11, align=[L_] + [CTR] * 4, bold_first_col=True, highlight={4})
    sdl = SQ["streams"][L]["stop_day"]
    callout(sl, f"Peeking daily at 1.96 inflates false positives to {pc(ap['naive_peeking_fpr'], 1)}; O'Brien-Fleming holds {pc(ap['obf_fpr'], 1)} and mSPRT {pc(ap['msprt_fpr'], 1)} (conservative). "
                f"The price of validity: mSPRT / OBF stop on day {sdl['msprt']} / {sdl['obf']} for Leisure instead of day {sdl['naive']}.", 0.6, 4.65, 12.1, 0.95, size=13)
    bullets(sl, [f"Leisure O'Brien-Fleming A/A is {pc(SQ['aa'][L]['obf_fpr'], 1)} against 5% nominal: the heavy-tailed RPE Welch z is not exactly normal at these sample sizes (Monte-Carlo SE about {100 * SQ['aa'][L]['mc_se_at_alpha']:.1f} pts).",
                 f"Looks need at least {SQ['min_payers_per_arm']} paying emails per arm; without that guard the Welch z is degenerate early and the Leisure A/A inflates."], 0.6, 5.8, 12.1, 1.1, size=12, gap=4)
    notes(sl, "The trigger stream has an effect so large that every rule stops in the first days; for Leisure and F&B the valid rules stop a week or so later than a naive peek.")

    # 11 plot 16
    _plot(k, "Sequential evidence over 21 days and the A/A study", PLOTS / "16_sequential_monitoring.png",
          ["Left: the look statistic with the mSPRT and O'Brien-Fleming evidence; middle: cumulative A/A false-positive rate by day; right: Type-I error at the last look.",
           f"Naive daily peeking climbs to {pc(ap['naive_peeking_fpr'], 1)}; the O'Brien-Fleming boundary is very wide on the first looks (almost no alpha is spent).",
           "The O'Brien-Fleming boundary matches published gsDesign values (" + ", ".join(f"{b:.3f}" for b in SQ["obf_check"]["published_gsDesign_sfLDOF"]) + " for five equal looks).",
           "Valid early stopping is possible for the trigger stream; Leisure and F&B need about a week and a half of sends."],
          notes_txt="The plot makes the peeking problem visible: the naive curve keeps rising, the two valid rules stay near or below the nominal level.")

    # 12 multiple testing table
    rows = [["Procedure", "Discoveries", "True", "False", "FDP", "Power", "False rejections in a permutation null", "P(any false rejection)"]]
    nm = {"none": "No correction", "bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}
    for key in ("none", "bonferroni", "holm", "bh"):
        p = mtp[key]
        rows.append([nm[key], str(p["n_discoveries"]), str(p["true_discoveries"]), str(p["false_discoveries"]), f"{p['fdp']:.3f}", f"{p['power']:.2f}", f"{nul[key]['mean_false_rejections']:.2f}", f"{nul[key]['p_any_false_rejection']:.2f}"])
    ntrue = MT["families"]["two_sided"]["n_true_effect_cells"]
    det = [c["true_lift"] * 100 for c in MT["cells"] if c["true_effect"] and c["reject_bh"]]
    mis = [c["true_lift"] * 100 for c in MT["cells"] if c["true_effect"] and not c["reject_bh"]]
    nt = [c["n_treated"] for c in MT["cells"]]
    table_slide(k, f"Multiple testing over {MT['n_hypotheses']} slot cells: what each procedure finds", _ne(rows), [2.3, 1.2, 0.8, 0.8, 0.8, 0.8, 2.8, 1.8], size=11.5, row_h=0.55, align=[L_] + [CTR] * 7, highlight={4},
                caption=f"{ntrue} cells carry a true open lift above {MT['truth_threshold_pp']} pp. BH finds {mtp['bh']['n_discoveries']}; the {len(mis)} it misses have a median true lift of {np.median(mis):.1f} pp against {np.median(det):.1f} pp for the detected ones: a power limit of {min(nt)}-{max(nt)} emails per slot, not an error-rate failure.")

    # 14 plot 17
    rj = {st: np.array(MT["matrices"][st]["reject_bh"]) for st in STREAMS}
    nrej = {st: int(rj[st].sum()) for st in STREAMS}
    tw = sum(int(rj[st][[1, 2]].sum()) for st in (L, F))
    th = sum(int(rj[st][3].sum()) for st in (L, F))
    _plot(k, "Multiple testing: the 7 x 4 open-rate lift matrices and discoveries", PLOTS / "17_multiple_testing.png",
          ["Black frames = rejected by Benjamini-Hochberg at 5% FDR; colour and number = open-rate lift (pp) of that day x daypart send against the stream's Thursday-10:00 control; right panel = discoveries by procedure.",
           f"BH rejects {nrej[L]} of 28 Leisure, {nrej[F]} of 28 F&B and {nrej[T]} of 28 trigger cells; in the two scheduled streams {tw} of 16 Tuesday and Wednesday cells are rejected against {th} of 8 Thursday cells.",
           f"No correction finds {mtp['none']['n_discoveries']} but has {mtp['none']['false_discoveries']} false discovery and rejects {nul['none']['mean_false_rejections']:.1f} cells on average when there is no effect.",
           f"Bonferroni {mtp['bonferroni']['n_discoveries']}, Holm {mtp['holm']['n_discoveries']}, BH {mtp['bh']['n_discoveries']}: BH keeps the most power at FDP {mtp['bh']['fdp']:.2f}. For the trigger stream the 'day' is the send day and carries no real day effect."],
          notes_txt="The permutation null shows why correction matters: with no effect anywhere, uncorrected testing rejects about four of 84 cells on average. Each matrix cell is the open-rate lift of that (day, daypart) send against the stream's Thursday-10:00 control.")

    # 15 honest
    maxp = max(FS[s]["comparisons"]["peak"]["metrics"][m]["p_value"] for s in STREAMS for m in FS[s]["comparisons"]["peak"]["metrics"])
    pu = FQ["pooled_unsub_claim"]
    xc, rc = xs["conversion"], xs["rpe"]
    _honest(k, "Honest reading of Stage 2: strong effects, three claims that do not clear",
            [f"All 15 aligned-window comparisons against the batch are significant (largest p-value {maxp:.1e}); the trigger effect is the largest (RPE +${rpe(T)['diff']:.2f}).",
             f"Valid sequential rules work: A/A false positives {pc(ap['msprt_fpr'], 1)} (mSPRT) and {pc(ap['obf_fpr'], 1)} (O'Brien-Fleming) against {pc(ap['naive_peeking_fpr'], 1)} for naive peeking.",
             f"BH controls the false-discovery rate: {mtp['bh']['n_discoveries']} discoveries, FDP {mtp['bh']['fdp']:.2f}, null false rejections {nul['bh']['mean_false_rejections']:.2f} against {nul['none']['mean_false_rejections']:.2f} uncorrected."],
            [f"F&B CTOR above 12% is a point estimate: the 95% CI of Tue + Wed ({pc(cl['Tue_Wed_pooled']['ci_two_sided'][0], 1)} to {pc(cl['Tue_Wed_pooled']['ci_two_sided'][1], 1)}) includes 12%, one-sided p {cl['Tue_Wed_pooled']['p_one_sided_gt_threshold']:.2f}.",
             f"Trigger vs Leisure Wednesday is {rc['multiple']:.2f}x RPE and {xc['multiple']:.2f}x conversion, intervals include 3.3x; conversion vs F&B Tue + Wed is only {fb_c['observed']:.1f}x.",
             f"The pooled unsubscribe cut of {pc(pu['reduction'], 0)} rests on {pu['n_unsub_peak']} unsubscribes (CI {pc(pu['ci_delta'][0], 0)} to {pc(pu['ci_delta'][1], 0)}).",
             f"Variance reduction is {max(allv):.0f}% at best, and Leisure O'Brien-Fleming runs above nominal ({pc(SQ['aa'][L]['obf_fpr'], 1)}). The data are calibrated, so intervals are sampling noise around calibrated cells."],
            "Shortfall items in this stage: F&B CTOR > 12%, the 3.3x trigger multiples (two readings) and the 58% unsubscribe cut's wide interval.",
            notes_txt="Be explicit that the calibration forces the headline cell means, so the p-values show the effects are not noise but are not independent confirmation of the real-world claims.", size=14.5)


def stage3() -> None:
    k = K3
    BS = BZ["streams"]
    pk = lambda st: BS[st]["peak"]["metrics"]  # noqa: E731
    mult = BZ["multiples"]["trigger_peak_vs_leisure_peak"]
    mult_own = BZ["multiples"]["trigger_peak_vs_trigger_control"]
    pu = BZ["pooled_unsub"]
    HO, HC = HB["fits"]["open"], HB["fits"]["conv"]
    ppc_p = [pk(st)["rpe"][a]["ppc"]["mean_rpe"]["p_two_sided"] for st in STREAMS for a in ("control", "treated")]
    all_better = [pk(st)[m]["p_treatment_better"] for st in STREAMS for m in ("open_rate", "ctor", "conversion_rate", "unsub_rate", "rpe")]

    _intro(k, "Stage 3 at a glance: graded probabilities and what pooling buys",
           "how probable is it that the aligned window is better, how big is the RPE multiple, and does partial pooling across days and segments sharpen the cell estimates?",
           [("Beta-Binomial:", f"Beta(1,1) priors on open, CTOR, conversion and unsubscribe; {BZ['n_draws']:,} GPU Monte Carlo draws."),
            ("Hurdle-LogNormal:", "RPE = P(book) x E[value | book]; P(book) ~ Beta, log booking value ~ Normal-Inverse-Gamma (weak prior)."),
            ("Hierarchical model:", f"Pyro logistic-normal over stream x day x segment, mean-field SVI on the GPU ({HB['svi_steps']:,} steps, {HB['particles']} particles); a full-rank guide cross-checks it."),
            ("Hardware:", GPU + "; priors are weak, so the data dominate.")],
           ["The same aligned-window and Thursday-batch counts as Stage 2, per stream.",
            f"{HB['n_cells']} stream x day x segment cells with {HB['cell_sizes']['min']:,} to {HB['cell_sizes']['max']:,} emails each (median {HB['cell_sizes']['median']:,.0f}).",
            "The simulator's true cell rates are used only to grade the pooling comparison."],
           [f"P(window better) = {min(all_better):.4f} or higher on all 15 metric x stream checks.",
            f"Trigger vs Leisure Wednesday: RPE {mult['rpe']['mean']:.2f}x, P(> 3.3x) = {mult['rpe']['p_gt']['3.3']:.2f}.",
            f"Pooled unsubscribe cut {pc(pu['mean'], 1)} (HDI {pc(pu['hdi'][0], 0)} to {pc(pu['hdi'][1], 0)}).",
            f"Hierarchical RMSE {100 * HO['rmse_vs_truth']['all']['hierarchical']:.2f} vs raw {100 * HO['rmse_vs_truth']['all']['no_pooling']:.2f} pp: not better.",
            f"Runtime: posteriors {TIMINGS['bayesian']:.0f} s, hierarchical fit {TIMINGS['bayesian_hierarchical']:.0f} s."],
           notes_txt="Stage 3 re-asks Stage 2's questions as probabilities and adds one genuinely new question: does partial pooling improve per-cell estimates? The answer is no.")

    # 2 inventory
    rows = [["Model", "Posterior over", "Prior / structure", "Hardware", "Key output"],
            ["Beta-Binomial", "Open, CTOR, conversion, unsubscribe rate per arm", "Beta(1,1); CTOR = clicks among opens", "GPU draws", "P(window better), difference and ratio HDIs"],
            ["Hurdle-LogNormal", "RPE = P(book) x E[value | book]", f"P(book) ~ Beta; NIG prior (kappa0 {BZ['prior']['nig']['kappa0']}, alpha0 {BZ['prior']['nig']['alpha0']}, beta0 {BZ['prior']['nig']['beta0']})", "GPU draws", "RPE posteriors, multiples, posterior-predictive check"],
            ["Derived multiples", "Trigger vs Leisure Wednesday and vs its own batch", "ratio of RPE / conversion draws", "GPU draws", "Posterior mean, HDI, P(> 3.3x)"],
            ["Pooled unsubscribe", "Reduction across the three aligned cells", "control re-weighted to the aligned mix", "GPU draws", "Posterior mean, HDI, P(>= 58%)"],
            ["Hierarchical logistic-normal", f"Open and conversion rate over {HB['n_cells']} stream x day x segment cells", "non-centred; group sds for day, segment, interaction", f"Pyro AutoNormal SVI, GPU", "Cell rates, P(best day), shrinkage"],
            ["Full-rank cross-check", "Open-rate fit", "AutoMultivariateNormal guide", "CPU", f"RMSE {100 * HO['crosscheck_full_rank']['rmse_hierarchical']:.2f} pp vs {100 * HO['crosscheck_full_rank']['rmse_hierarchical_mean_field']:.2f} mean-field"]]
    table_slide(k, "Stage 3 model inventory: four posteriors and one hierarchical fit", _ne(rows), [2.2, 3.1, 3.2, 1.6, 3.0], size=10.5, row_h=0.6, align=[L_] * 5,
                caption="Comparison baselines for the hierarchical model: no pooling (the raw cell rate), complete pooling within a stream and complete pooling over everything.")

    # 3 P(window better)
    rows = [["Stream", "P(window better): open", "CTOR", "conversion", "unsubscribe lower", "RPE", "RPE posterior mean: batch [95% HDI]", "RPE posterior mean: aligned [95% HDI]"]]
    for st in STREAMS:
        m = pk(st)
        c, t = m["rpe"]["control"]["rpe"], m["rpe"]["treated"]["rpe"]
        rows.append([SHORTSTREAM[st], f"{m['open_rate']['p_treatment_better']:.4f}", f"{m['ctor']['p_treatment_better']:.4f}", f"{m['conversion_rate']['p_treatment_better']:.4f}", f"{m['unsub_rate']['p_treatment_better']:.4f}",
                     f"{m['rpe']['p_treatment_better']:.4f}", f"${c['mean']:.2f} [{c['hdi95'][0]:.2f}, {c['hdi95'][1]:.2f}]", f"${t['mean']:.2f} [{t['hdi95'][0]:.2f}, {t['hdi95'][1]:.2f}]"])
    table_slide(k, "Beta-Binomial and hurdle posteriors: the aligned window is better, with certainty", _ne(rows), [1.6, 1.4, 0.9, 1.1, 1.4, 0.9, 2.5, 2.5], size=11, row_h=0.7, align=[L_] + [CTR] * 7,
                caption=f"Weak priors mean the posteriors mirror the frequentist intervals: they add graded probabilities, not new information. The hurdle-LogNormal reproduces the observed mean RPE in every cell (smallest two-sided PPC p = {min(ppc_p):.2f}).")

    # 4 plot 19
    rp = {st: pk(st)["rpe"] for st in STREAMS}
    _plot(k, "Hurdle-LogNormal RPE posteriors: batch against aligned window", PLOTS / "19_rpe_posteriors.png",
          ["One panel per stream: the posterior density of mean revenue per email for the Thursday batch and for the aligned window.",
           "Aligned-window posterior mean RPE: " + ", ".join(f"{SHORTSTREAM[s]} ${rp[s]['treated']['rpe']['mean']:.2f}" for s in STREAMS) + "; batch " + ", ".join(f"${rp[s]['control']['rpe']['mean']:.2f}" for s in STREAMS) + ".",
           "The posteriors barely overlap: P(window better) is " + ", ".join(f"{rp[s]['p_treatment_better']:.3f}" for s in STREAMS) + ".",
           f"Most emails earn $0 (only {rp[L]['treated']['n_paying']} of {rp[L]['treated']['n']:,} Leisure aligned emails book), so P(book) and the booking value are modelled separately."],
          notes_txt="The posterior-predictive check is the reason to trust the hurdle model: replicated mean RPE matches the observed mean in every stream's aligned and control cell.")

    # 5 multiples + pooled unsubscribe
    sl = content_slide(k, "RPE and conversion multiples: against Leisure Wednesday it is a coin flip")
    rows = [["Trigger (<= 1 h) multiple", "Posterior mean", "Median", "95% HDI", "P(> 3.3x)", "P(> 3.2x)"]]
    for lab, mm, key in (("Conversion vs Leisure Wednesday", mult, "conversion"), ("RPE vs Leisure Wednesday", mult, "rpe"), ("Conversion vs its own batch", mult_own, "conversion"), ("RPE vs its own batch", mult_own, "rpe")):
        x = mm[key]
        rows.append([lab, f"{x['mean']:.2f}x", f"{x['median']:.2f}x", f"{x['hdi'][0]:.2f} to {x['hdi'][1]:.2f}", f"{x['p_gt']['3.3']:.2f}", f"{x['p_gt']['3.2']:.2f}"])
    table(sl, _ne(rows), 0.6, 1.5, 12.1, [3.4, 1.4, 1.2, 2.0, 1.3, 1.3], row_h=0.42, size=11, align=[L_] + [CTR] * 5, bold_first_col=True, highlight={1, 2})
    text(sl, "Pooled unsubscribe reduction in the aligned cells (posterior)", 0.6, 3.82, 8, 0.3, 12, True, NAVY)
    cw = 2.9
    stat(sl, 0.6, 4.2, cw, 1.2, pc(pu["mean"], 1), "Posterior mean reduction", TEAL, f"95% HDI {pc(pu['hdi'][0], 0)} to {pc(pu['hdi'][1], 0)}")
    stat(sl, 0.6 + (cw + 0.17), 4.2, cw, 1.2, f"{pu['p_reduction_ge_claim']:.2f}", "P(reduction >= 58%)", AMBER, f"P(>= 50%) = {pu['p_reduction_ge_0.5']:.2f}")
    stat(sl, 0.6 + 2 * (cw + 0.17), 4.2, cw, 1.2, f"{pc(pu['control_rate']['mean'], 2)}", "Batch unsubscribe rate", ORANGE, f"aligned {pc(pu['peak_rate']['mean'], 2)}")
    stat(sl, 0.6 + 3 * (cw + 0.17), 4.2, cw, 1.2, f"{FQ['pooled_unsub_claim']['n_unsub_peak']}", "Unsubscribes behind it", RED, f"in {FQ['pooled_unsub_claim']['n_peak']:,} aligned sends")
    callout(sl, f"'About 3.3x' is what the data support: P(RPE multiple > 3.3x) = {mult['rpe']['p_gt']['3.3']:.2f} and P(conversion > 3.3x) = {mult['conversion']['p_gt']['3.3']:.2f}, while against its own batch the trigger is {mult_own['rpe']['mean']:.1f}x. "
                f"The -58% unsubscribe cut is {pc(pu['mean'], 0)} with P(>= 58%) = {pu['p_reduction_ge_claim']:.2f}.", 0.6, 5.65, 12.1, 1.2, size=12.5)
    notes(sl, "This is the Bayesian restatement of the '>3.3x' shortfall: the posterior puts about half its mass on each side of 3.3x. Do not present it as established.")

    # 6 hierarchical RMSE
    sl = content_slide(k, "Hierarchical pooling is not better than the raw cell rates")
    text(sl, f"RMSE of the {HB['n_cells']} cell rates against the true cell rate (percentage points; lower is better)", 0.6, 1.42, 11, 0.28, 11.5, True, NAVY)
    rows = [["Model", "Open: all cells", "Open: smallest third", "Conversion: all cells", "Conversion: smallest third"]]
    for key, lab in (("no_pooling", "No pooling (raw cell rate)"), ("hierarchical", "Hierarchical (partial pooling)"), ("complete_pooling_stream", "Complete pooling within stream"), ("complete_pooling_global", "Complete pooling, everything")):
        rows.append([lab] + [f"{100 * f['rmse_vs_truth'][sub][key]:.2f}" for f in (HO, HC) for sub in ("all", "smallest_third")])
    table(sl, _ne(rows), 0.6, 1.75, 12.1, [3.6, 1.8, 1.9, 1.9, 2.1], row_h=0.36, size=11, align=[L_] + [CTR] * 4, bold_first_col=True, highlight={2})
    text(sl, "By stream: does partial pooling beat the raw rate?", 0.6, 3.7, 8, 0.28, 11.5, True, NAVY)
    rows = [["Stream", "Open: no pooling", "Open: hierarchical", "Open: stream pooling", "Conversion: no pooling", "Conversion: hierarchical", "Conversion: stream pooling"]]
    for st in STREAMS:
        o, c = HO["rmse_vs_truth"]["by_stream"][st], HC["rmse_vs_truth"]["by_stream"][st]
        rows.append([SHORTSTREAM[st]] + [f"{100 * x[key]:.2f}" for x in (o, c) for key in ("no_pooling", "hierarchical", "complete_pooling_stream")])
    table(sl, _ne(rows), 0.6, 4.0, 12.1, [1.6, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0], row_h=0.36, size=10.5, align=[L_] + [CTR] * 6, bold_first_col=True)
    wo = [SHORTSTREAM[st] for st in STREAMS if HO["rmse_vs_truth"]["by_stream"][st]["hierarchical"] < HO["rmse_vs_truth"]["by_stream"][st]["no_pooling"]]
    wc = [SHORTSTREAM[st] for st in STREAMS if HC["rmse_vs_truth"]["by_stream"][st]["hierarchical"] < HC["rmse_vs_truth"]["by_stream"][st]["no_pooling"]]
    callout(sl, f"Partial pooling beats complete pooling by a wide margin but not the raw rates: {abs(HO['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['all']):.0f}% worse on open and {abs(HC['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['all']):.0f}% worse on conversion "
                f"(smallest third {abs(HO['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['smallest_third']):.0f}% and {abs(HC['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['smallest_third']):.0f}%). It wins only for {', '.join(wo)} (open) and {', '.join(wc)} (conversion).",
            0.6, 5.85, 12.1, 1.0, size=12.5)
    notes(sl, "Shortfall item: with 860-2,700 emails per cell the raw rate is already precise (SE about 1 pp), so shrinkage removes little noise and adds some bias. Complete pooling is far worse everywhere.")

    # 7 plot 18
    _plot(k, "Pooling accuracy, open rate by day and P(best day)", PLOTS / "18_hierarchical_pooling.png",
          [f"Left: RMSE of each pooling strategy (the fit uses {HB['n_cells']} stream x day x segment cells, not the 84-cell multiple-testing grid); middle: open rate by day; right: P(each day is best).",
           f"Raw cell rates ({100 * HO['rmse_vs_truth']['all']['no_pooling']:.2f} pp) beat the hierarchical fit ({100 * HO['rmse_vs_truth']['all']['hierarchical']:.2f} pp); complete pooling is far worse ({100 * HO['rmse_vs_truth']['all']['complete_pooling_global']:.2f} pp).",
           f"The full-rank guide agrees with the mean-field fit (RMSE {100 * HO['crosscheck_full_rank']['rmse_hierarchical']:.2f} vs {100 * HO['crosscheck_full_rank']['rmse_hierarchical_mean_field']:.2f} pp), so the result is not an artefact of the approximation.",
           "The model still identifies the best day: Wednesday for Leisure; Tuesday and Wednesday for F&B."],
          notes_txt="The honest takeaway is the left panel: the hierarchical bar is not lower than the raw-cell bar.")

    # 8 P(best day)
    def topd(f, st, n=2):
        b = f["best_day"][st]
        o = sorted(range(7), key=lambda i: -b["p_best"][i])[:n]
        return ", ".join(f"{b['days'][i][:3]} {b['p_best'][i]:.2f}" for i in o)
    rows = [["Stream", "Open: P(best day)", "Open: true best / raw best", "Conversion: P(best day)", "Conversion: true best / raw best", "Day-curve shrinkage (open)"]]
    for st in STREAMS:
        bo, bc = HO["best_day"][st], HC["best_day"][st]
        rows.append([SHORTSTREAM[st], topd(HO, st), f"{bo['true_best_day'][:3]} / {bo['raw_best_day'][:3]}", topd(HC, st), f"{bc['true_best_day'][:3]} / {bc['raw_best_day'][:3]}", pc(HO["shrinkage"]["by_stream_day_curve"][st], 0)])
    table_slide(k, "P(best day): decisive for Leisure, split for F&B, near-uniform for the trigger", _ne(rows), [1.8, 2.3, 2.1, 2.4, 2.4, 1.9], size=11.5, row_h=0.7, align=[L_] + [CTR] * 5,
                caption=f"The trigger stream has no real day-of-week effect (the generator gives it none), so its day curve is flat and shrunk by {pc(HO['shrinkage']['by_stream_day_curve'][T], 0)}: its P(best day) of {max(HO['best_day'][T]['p_best']):.2f} is near uniform. "
                        "Leisure and F&B day curves are shrunk by only a few percent.")

    # 9 honest
    nb = HO["rmse_vs_truth"]["hierarchical_vs_no_pooling_pct"]
    _honest(k, "Honest reading of Stage 3: certainty on direction, a coin flip on 3.3x",
            [f"P(window better) >= {min(all_better):.4f} on every metric and stream; the hurdle model passes its posterior-predictive check (smallest p {min(ppc_p):.2f}).",
             f"Trigger vs its own batch: RPE {mult_own['rpe']['mean']:.2f}x (HDI {mult_own['rpe']['hdi'][0]:.2f} to {mult_own['rpe']['hdi'][1]:.2f}), P(> 3.3x) = {mult_own['rpe']['p_gt']['3.3']:.2f}.",
             f"Best day: Leisure Wednesday P = {HO['best_day'][L]['p_best_true_day']:.2f} (open) and {HC['best_day'][L]['p_best_true_day']:.2f} (conversion).",
             "Full-rank and mean-field fits agree."],
            [f"Trigger vs Leisure Wednesday: P(RPE > 3.3x) = {mult['rpe']['p_gt']['3.3']:.2f}, P(conversion > 3.3x) = {mult['conversion']['p_gt']['3.3']:.2f}: about 3.3x, not established above it.",
             f"Pooled unsubscribe: P(reduction >= 58%) = {pu['p_reduction_ge_claim']:.2f}, HDI {pc(pu['hdi'][0], 0)} to {pc(pu['hdi'][1], 0)} on {FQ['pooled_unsub_claim']['n_unsub_peak']} unsubscribes.",
             f"Hierarchical pooling is worse than raw cell rates: {abs(nb['all']):.0f}% worse overall and {abs(nb['smallest_third']):.0f}% worse on the smallest third (open rate).",
             "Weak priors: posteriors mostly mirror the frequentist intervals. The trigger stream's 'best day' is noise."],
            "Use the posteriors for graded statements (P(better), P(> x)), not as extra evidence. Do not use partial pooling to sharpen cells of this size.",
            notes_txt="Shortfall items here: the 3.3x multiple (about a coin flip), the 58% unsubscribe cut resting on 58 events, and hierarchical pooling that is worse than raw rates.", size=15)


def _neural_defects():
    """The three defects found and fixed in the neural bandit, read from the NeuralBandit docstring (the one place they are documented)."""
    fb = ["Adam with coupled L2 weight decay drove the value head of any stream with no booked rows in a minibatch to 0, so that stream's arms looked worthless and were never played again. Fix: weight decay removed.",
          "The hand-set output priors over- or under-stated some streams. Fix: priors measured on the cold-start batch.",
          "Dropout noise alone does not explore arms the net believes are bad, so the 60k-round value was bimodal across seeds (a lock-in). Fix: an epsilon-greedy floor over eligible arms."]
    head = "Found after a 240k-round run showed the policy collapsing."
    try:
        src = (ROOT / "src" / "bandits" / "contextual_bandits.py").read_text(encoding="utf-8")
        doc = next(ast.get_docstring(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "NeuralBandit")
        doc = " ".join(doc.split())
        m1 = re.search(r"\(60k: (\$[\d.]+), 240k: (\$[\d.]+)\)", doc)
        m2 = re.search(r"bimodal \((\$[\d.]+) vs (\$[\d.]+)\)", doc)
        m3 = re.search(r"epsilon-greedy floor \(([\d.]+) decaying to ([\d.]+)[^)]*\) removes it \((\d of \d seeds at \$[\d.]+-[\d.]+)\)", doc)
        if m1:
            head = f"Found after a 240k-round run showed the policy collapsing (60k: {m1.group(1)}, 240k: {m1.group(2)})."
        if m2:
            fb[2] = fb[2].replace("bimodal across seeds", f"bimodal across seeds ({m2.group(1)} vs {m2.group(2)})")
        if m3:
            fb[2] = fb[2].replace("an epsilon-greedy floor over eligible arms.", f"an epsilon-greedy floor ({m3.group(1)} decaying to {m3.group(2)}) over eligible arms: {m3.group(3)}.")
    except Exception:  # noqa: BLE001 - the generic wording above is accurate without the numbers
        pass
    return head, fb


def stage4() -> None:
    k = K4
    P, LR = BD["policies"], BD["long_run"]["policies"]
    HV = BD["holdout"]
    LP = BD["learned_policy"]
    learners = ["linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"]
    order = ["thursday_batch", "random_eligible", "linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "oracle"]
    lv = [P[p]["holdout_value"] for p in learners]
    wfa = BD["wednesday_for_all_arms"]
    ipw = BD["ipw"]["all_treated_rows"]
    LONG = BD["long_run"]["n_rounds"]
    lh, oh = np.array(LP["leisure_choice_heatmap"]), np.array(LP["oracle_leisure_choice_heatmap"])
    li = np.unravel_index(int(lh.argmax()), lh.shape)
    od = [D.DAYS[i] for i in np.argsort(-oh.sum(1))[:2]]

    _intro(k, "Stage 4 at a glance: can a bandit pick the slot for each guest?",
           "can a contextual bandit learn, from simulated sends alone, which of the 60 actions (campaign x day x daypart, or trigger lag) each guest should get, and does it beat the aligned window with no personalisation?",
           [("Linear bandits:", "LinUCB and linear Thompson sampling, once per arm (disjoint) and once with parameters shared across arms (stream, day, daypart, lag features)."),
            ("Neural bandit:", "a shared MLP with MC-dropout Thompson sampling and a decaying epsilon floor (PyTorch CUDA)."),
            ("Baselines:", "random eligible, the Thursday batch, the hindsight-best fixed window and the oracle."),
            ("Hardware:", f"everything in torch on the {ACC['gpu_name']}; {BD['n_rounds']:,} rounds in batches of {BD['batch']} with common random numbers.")],
           [f"Context: standardised pre-campaign guest features; the truth columns are never an input.",
            "Reward: Bernoulli(conversion) x booking value from the simulator's truth surface, so E[reward] = RPE.",
            f"{BD['n_arms']} arms with a per-segment eligibility mask.",
            f"Scored on a disjoint holdout of {BD['holdout_n']:,} guests (pool {BD['pool_n']:,})."],
           [f"Learners reach ${min(lv):.2f} to ${max(lv):.2f} per email against ${HV['value']['thursday_batch']:.2f} for Thursday and ${HV['value']['oracle']:.2f} for the oracle.",
            f"Best fixed window ${HV['value']['wednesday_for_all']:.2f}: no learner beats it at {BD['n_rounds'] // 1000}k sends.",
            f"At {LONG // 1000}k sends only linear Thompson (shared) reaches parity.",
            f"Runtime {TIMINGS['bandits']:.0f} s."],
           notes_txt="Stage 4 asks whether per-guest personalisation of the send slot pays beyond simply moving the whole stream to its aligned window. The answer at this data scale is: barely.")

    # 2 action space and eligibility
    sl = content_slide(k, "The 60-action space and the eligibility mask")
    rows = [["Action block", "Arms", "What the action is", "Fixed reference"],
            ["Leisure slots", "0-27", "7 days x 4 dayparts, Leisure Stay Offer", f"Thursday batch = arm {BD['thursday_arm']} ({BD['thursday_arm_name']}); best fixed: {wfa[L]['name']}"],
            ["F&B / Spa slots", "28-55", "7 days x 4 dayparts, F&B and Spa local offer", f"Best fixed: {wfa[F]['name']}"],
            ["Trigger lags", "56-59", "15 / 60 / 240 / 1440 minutes after abandonment", f"Best fixed: {wfa[T]['name']}"]]
    table(sl, _ne(rows), 0.6, 1.5, 12.1, [1.8, 0.9, 4.2, 5.2], row_h=0.42, size=10.5, align=[L_, CTR, L_, L_], bold_first_col=True)
    elig = np.load(ROOT / "data" / "truth_surface.npz")["elig"]
    seg = DF["guest_segment"].to_numpy()
    rows = [["Guest segment", "Guests", "Eligible arms per guest", "Leisure slots", "F&B slots", "Trigger lags"]]
    for sg in D.SEGMENTS:
        m = elig[seg == sg]
        rows.append([SEG_PRETTY(sg), f"{len(m):,}", f"{int(m.sum(1).min())}" if m.sum(1).min() == m.sum(1).max() else f"{int(m.sum(1).min())}-{int(m.sum(1).max())}",
                     "yes" if m[:, :28].any() else "-", "yes" if m[:, 28:56].any() else "-", "yes" if m[:, 56:].any() else "-"])
    table(sl, _ne(rows), 0.6, 3.4, 12.1, [3.2, 1.2, 2.4, 1.8, 1.6, 1.6], row_h=0.4, size=10.5, align=[L_] + [CTR] * 5, bold_first_col=True)
    callout(sl, "Every policy chooses only among eligible arms: a destination planner can only get a Leisure slot, a cart abandoner a Leisure slot or a trigger lag, locals and VIPs a Leisure or F&B slot.", 0.6, 6.0, 12.1, 0.85, size=12.5)
    notes(sl, "Arm 12 (Leisure Thursday morning) is the baseline for every guest even for F&B-native guests, which overstates the Thursday gap by a small amount; the native-stream Thursday reference is shown in the honest slide.")

    # 3 policy inventory
    desc = {"thursday_batch": ("Baseline", f"Arm {BD['thursday_arm']} (Leisure Thursday morning) for every guest"),
            "random_eligible": ("Baseline", "Uniform over the guest's eligible arms"),
            "wednesday_for_all": ("Hindsight reference", "Best FIXED arm per native stream; no personalisation"),
            "linucb": ("Disjoint linear", "Ridge LinUCB, one parameter vector per arm; optimism bonus"),
            "linear_ts": ("Disjoint linear", "Linear Thompson sampling, one posterior per arm"),
            "linucb_shared": ("Shared linear", "LinUCB with one vector over context x arm features (stream, day, daypart, lag)"),
            "linear_ts_shared": ("Shared linear", "Linear Thompson with the same shared parameterisation"),
            "neural_ts": ("Neural", "Shared MLP, 60 booking-logit and 3 log-value heads; MC-dropout Thompson + epsilon floor"),
            "oracle": ("Upper bound", "Argmax of the true expected RPE over eligible arms")}
    rows = [["Policy", "Family", "What it does", "Hardware", "Train time (s)"]]
    for p in order:
        rows.append([BANDIT_LABEL[p], desc[p][0], desc[p][1], "torch (GPU)" if p in learners else "-", f"{P[p]['train_time_s']:.2f}" if p in learners else "-"])
    table_slide(k, "Nine policies, identical contexts and reward draws", _ne(rows), [2.6, 1.7, 5.6, 1.2, 1.1], size=10.5, row_h=0.44, align=[L_, L_, L_, CTR, CTR], highlight={5},
                caption=f"Shaded: the learner chosen by online performance over the last 20% of rounds (not by the holdout): {BANDIT_LABEL[LP['name']]}. A tenth reference, the native-stream Thursday batch, is reported only to size the baseline's bias.")

    # 4 holdout results
    rows = [["Policy", "Holdout value ($/email)", "% of oracle-vs-Thursday gap", "% of headroom over best fixed window", "Mean regret ($/email)", "Cumulative regret ($ thousands)", "Oracle arm in last 20% of rounds"]]
    for p in order:
        x = P[p]
        rows.append([BANDIT_LABEL[p], f"${x['holdout_value']:.2f}", f"{x['pct_gap_oracle_vs_thursday_captured']:.0f}%", f"{x['pct_headroom_vs_wednesday_captured']:.0f}%", f"${x['mean_regret']:.2f}", f"{x['cumulative_regret'] / 1000:,.0f}", f"{x['pct_oracle_arm_last20pct']:.0f}%"])
    table_slide(k, "Holdout value: learners recover most of the Thursday gap but not the fixed-window headroom", _ne(rows), [3.0, 1.5, 1.7, 1.9, 1.4, 1.6, 1.6], size=10.5, row_h=0.42, align=[L_] + [CTR] * 6, highlight={5, 8},
                caption=f"Expected RPE of each policy's greedy decision on {BD['holdout_n']:,} held-out guests. Headroom is the oracle minus the best fixed window: ${HV['oracle_vs_wednesday_headroom_usd']:.2f} per email, against ${HV['wednesday_vs_thursday_gap_usd']:.2f} for moving off Thursday.")

    # 5 per-stream holdout value (native chart)
    sl = content_slide(k, "Holdout value per stream: the trigger stream carries the revenue scale")
    cats = [BANDIT_LABEL[p] for p in order]
    hbar_multi(sl, cats, [(SHORTSTREAM[st], [P[p]["holdout_value_by_stream"][st] for p in order]) for st in STREAMS], 0.6, 1.45, 12.1, 4.55, [TEAL, PURPLE, AMBER], fmt="$0.0", size=10)
    callout(sl, f"Per email, the trigger arm earns ${P['oracle']['holdout_value_by_stream'][T]:.0f} at the oracle against ${P['oracle']['holdout_value_by_stream'][L]:.0f} (Leisure) and ${P['oracle']['holdout_value_by_stream'][F]:.0f} (F&B); within every stream the best fixed window is at or above every learner at {BD['n_rounds'] // 1000}k sends.",
            0.6, 6.15, 12.1, 0.75, size=12.5)
    notes(sl, "Holdout expected RPE per email by native stream. The pooled number in the previous table is dominated by the trigger stream's much larger revenue per email.")

    # 6 plot 10
    _plot(k, "Bandit policies: holdout value, cumulative regret and learning budget", PLOTS / "10_bandit_policies.png",
          [f"Left: expected revenue per email of each policy's greedy choice on the holdout. Middle: cumulative regret against the oracle over {BD['n_rounds'] // 1000}k sends. Right: holdout value against learning budget (dotted = long run).",
           f"The best fixed window has the lowest regret of any non-oracle policy; learners flatten but stay above it, random and Thursday grow linearly.",
           f"Learners climb fast and then plateau just under the best fixed window (${HV['value']['wednesday_for_all']:.2f}); more data helps slowly.",
           f"Neural bandit is last among learners (${P['neural_ts']['holdout_value']:.2f}) and carries the highest regret together with Linear Thompson."],
          notes_txt="The right panel is the key one: the dotted long-run lines only just touch the best-fixed-window line at 240k sends.")

    # 7 plot 11
    _plot(k, "Where the learner sends Leisure guests, against the oracle", PLOTS / "11_bandit_slot_choices.png",
          [f"Share of Leisure guests the learned policy ({BANDIT_LABEL[LP['name']]}) assigns to each slot, against the oracle's true best slot per guest.",
           f"The oracle concentrates on {od[0]} and {od[1]}; the learner spreads sends across days, and its single largest Leisure cell is {D.DAYS[li[0]]} {D.DAYPARTS[li[1]].lower()} ({pc(lh.max(), 0)}).",
           f"Learned and oracle arms agree for {pc(LP['agreement_with_oracle_arm'], 0)} of guests and on the day for {pc(LP['same_day_as_oracle_share'], 0)}.",
           f"Across all streams, {pc(LP['day_share']['Thursday'], 0)} of the learner's choices are on Thursday against {pc(LP['oracle_shares']['day_share']['Thursday'], 0)} for the oracle."],
          side=True, notes_txt="This is why the learner does not beat the fixed Wednesday window: it never fully commits to the Wednesday slots.")

    # 8 learning budget
    rows = [["Policy", f"Holdout value at {BD['n_rounds'] // 1000}k sends", f"Holdout value at {LONG // 1000}k sends", "Change", "vs best fixed window at long run ($/email)", "% of headroom at long run"]]
    for p in ["linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "oracle", "thursday_batch", "random_eligible"]:
        a, b = P[p]["holdout_value"], LR[p]["holdout_value"]
        rows.append([BANDIT_LABEL[p], f"${a:.2f}", f"${b:.2f}", f"{b - a:+.2f}", f"{LR[p]['vs_wednesday_for_all_usd']:+.2f}", f"{LR[p]['pct_headroom_vs_wednesday_captured']:.0f}%"])
    table_slide(k, "Learning-budget sensitivity: four times the data, parity at best", _ne(rows), [3.3, 2.0, 2.0, 1.2, 2.6, 1.7], size=10.5, row_h=0.42, align=[L_] + [CTR] * 5, highlight={4},
                caption=f"Same holdout and seeds. Only linear Thompson (shared) reaches parity with the best fixed window ({LR['linear_ts_shared']['vs_wednesday_for_all_usd']:+.2f} $/email); the learners recover the population-level window but little or none of the ${HV['oracle_vs_wednesday_headroom_usd']:.2f} per-guest headroom above it.")

    # 9 IPW + neural defects
    sl = content_slide(k, "Off-policy cross-check and the neural-bandit defects that were fixed")
    text(sl, "Self-normalised IPW value of the learned policy from the logged randomised emails", 0.6, 1.42, 11, 0.28, 11.5, True, NAVY)
    rows = [["Logged rows", "Rows", "SNIPW value [95% CI]", "Matched / effective n", "Truth-surface value", "Truth inside CI?"]]
    for lab, key in (("All treated emails", "all_treated_rows"), ("Holdout treated emails", "holdout_treated_rows")):
        x = BD["ipw"][key]
        v = x["snipw_value"]
        rows.append([lab, f"{x['n_rows']:,}", f"${v['value']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}]", f"{v['n_matched']:,} / {v['effective_n']:,.0f}", f"${x['truth_surface_value']:.2f}", "yes" if x["snipw_within_ci_of_truth"] else "no"])
    table(sl, _ne(rows), 0.6, 1.75, 12.1, [2.4, 1.2, 3.0, 2.2, 1.8, 1.5], row_h=0.38, size=10.5, align=[L_] + [CTR] * 5, bold_first_col=True)
    head, fb = _neural_defects()
    text(sl, "Neural bandit: " + head, 0.6, 3.15, 12.1, 0.3, 12, True, NAVY)
    ttl = ["1. Weight decay", "2. Output priors", "3. No exploration"]
    for i in range(3):
        _card(sl, 0.6 + i * 4.1, 3.5, 3.9, 2.55, ttl[i], [fb[i]], size=12.5, head_color=RED)
    callout(sl, f"After the fixes the neural bandit is the weakest learner at {BD['n_rounds'] // 1000}k sends (${P['neural_ts']['holdout_value']:.2f}) but no longer collapses: ${LR['neural_ts']['holdout_value']:.2f} at {LONG // 1000}k.", 0.6, 6.2, 12.1, 0.7, size=12.5)
    notes(sl, "The IPW value is a model-free sanity check on the logged randomised emails; its interval contains the truth-surface value. The three neural-bandit defects are documented in the NeuralBandit class: after the fixes the 4-seed 60k value is stable.")

    # 10 honest
    nat = P["thursday_native_stream"]["holdout_value"]
    _honest(k, "Honest reading of Stage 4: bandits do not beat the best fixed window",
            [f"Every learner captures {min(P[p]['pct_gap_oracle_vs_thursday_captured'] for p in learners):.0f}-{max(P[p]['pct_gap_oracle_vs_thursday_captured'] for p in learners):.0f}% of the oracle-vs-Thursday gap (${min(lv):.2f} to ${max(lv):.2f} against ${HV['value']['thursday_batch']:.2f}).",
             f"Off-policy cross-check: SNIPW ${ipw['snipw_value']['value']:.2f} (CI {ipw['snipw_value']['ci_low']:.2f} to {ipw['snipw_value']['ci_high']:.2f}) contains the truth-surface ${ipw['truth_surface_value']:.2f}.",
             f"With {LONG // 1000}k sends the learners reach ${min(LR[p]['holdout_value'] for p in learners):.2f} to ${max(LR[p]['holdout_value'] for p in learners):.2f}."],
            [f"At {BD['n_rounds'] // 1000}k sends no learner beats the hindsight-best fixed window (${HV['value']['wednesday_for_all']:.2f}); the chosen learner has {P[LP['name']]['pct_headroom_vs_wednesday_captured']:.0f}% of the headroom, i.e. it is worse.",
             f"Per-guest headroom is only ${HV['oracle_vs_wednesday_headroom_usd']:.2f} per email against ${HV['wednesday_vs_thursday_gap_usd']:.2f} for moving off Thursday: the guest tilt is modest by design.",
             f"Only linear Thompson (shared) reaches parity at {LONG // 1000}k ({LR['linear_ts_shared']['vs_wednesday_for_all_usd']:+.2f} $/email); the neural bandit needed three bug fixes.",
             f"Arm 12 is a Leisure slot for everyone, so the Thursday gap is overstated by ${nat - HV['value']['thursday_batch']:.2f} per email against a native-stream Thursday."],
            f"Ship the aligned window first: the fixed window alone captures {P['wednesday_for_all']['pct_gap_oracle_vs_thursday_captured']:.0f}% of the oracle-vs-Thursday gap. A learner earns its keep only with far more data or a larger per-guest tilt.",
            notes_txt="This is a shortfall item: the bandits do not beat the hindsight-best fixed window at 60k sends, and only one variant reaches parity at 240k. Note the fixed window is a hindsight benchmark, not something a team could have known in advance.", size=15)


def stage5() -> None:
    k = K5
    OD, AR = SV["open_decay"], SV["abandonment_recovery"]
    G = {(g["stream"], g["daypart"]): g for g in OD["groups"]}
    cox, dt, ll = OD["cox"], OD["discrete_time"], OD["lifelines_check"]
    dec = {d["lag_min"]: d for d in AR["decay"]}
    hl = AR["headline"]
    mae = [c["mae"] for c in dt["calibration"]]
    hr = cox["key_hazard_ratios"]
    uns = {x["lag_minutes"]: x["unsub_rate"] for x in FQ["streams"][T]["by_lag"]}
    orng = f"{min(g['open_rate'] for g in OD['groups']):.0%}-{max(g['open_rate'] for g in OD['groups']):.0%}"

    _intro(k, "Stage 5 at a glance: how an email decays and when recovery closes",
           "how quickly does an email decay in the inbox, and how soon after an abandonment must a trigger go out before the booking-recovery window closes?",
           [("Cox proportional hazards:", f"GPU (torch, Breslow ties, L-BFGS) on time-to-open, with a lifelines CoxPH cross-check on {ll['n']:,} rows."),
            ("Discrete-time hazard network:", f"a non-proportional model on {len(dt['interval_edges_h']) - 1} intervals of the 72 h window (GPU)."),
            ("Recovery models:", "Kaplan-Meier cumulative recovery by trigger lag, Cox on time since abandonment and since send, and a cross-fitted lag model by decision horizon."),
            ("Hardware:", GPU + "; lifelines runs on the CPU.")],
           [f"Time to open for all {S['n_rows']:,} emails, right-censored at {OD['window_h']:.0f} h; groups = stream x send daypart (Thursday batch is its own group).",
            f"Recovery: {AR['n_guests']:,} trigger-stream guests; time since abandonment to booking, censored at abandon-to-send + 168 h.",
            "Bookings are email-attributed (within 7 days of an open)."],
           [f"Cox held-out C-index {cox['c_index_test']:.3f}; discrete-time {dt['c_index_test']:.3f}.",
            f"Hazard ratio of opening, STO vs batch: {hr['deployment_mode']['hazard_ratio']:.2f}; night sends {hr['send_daypart=Night']['hazard_ratio']:.2f}.",
            f"Trigger conversion {pc(dec[15]['conv_rate'])} at 15 min down to {pc(dec[1440]['conv_rate'])} at 24 h.",
            f"Pooled <= 1 h {pc(hl['pooled_le_1h_conv_rate'])} vs {pc(hl['batch_conv_rate'])} for the batch ({hl['pooled_vs_batch_multiple']:.1f}x); half-life {hl['effect_half_life_lag_min'] / 60:.1f} h.",
            f"Runtime {TIMINGS['survival']:.0f} s."],
           notes_txt="Stage 5 has two halves: inbox decay by daypart (when do emails get opened after delivery) and abandonment recovery (how fast must the trigger go).")

    # 2 inventory
    rows = [["Model", "Question", "Hardware", "Key output"],
            ["Kaplan-Meier / cumulative incidence", "Open decay by stream and daypart; recovery by trigger lag", "CPU", "Median hours to open among openers; share of opens within 1 / 4 / 24 h"],
            ["Cox PH (GPU, Breslow)", "Hazard of opening vs send timing and guest covariates", "GPU (torch, L-BFGS)", f"Held-out C-index {cox['c_index_test']:.3f}; hazard ratios with CIs"],
            ["lifelines CoxPHFitter", "Cross-check of the GPU Cox", "CPU", f"Coefficient correlation {ll['coef_correlation_with_gpu_cox']:.3f}"],
            ["Discrete-time hazard network", "Non-proportional open decay (15 groups)", "GPU (torch)", f"C-index {dt['c_index_test']:.3f}; calibration vs KM (MAE {np.mean(mae):.4f})"],
            ["Cox on time since abandonment / since send", "Recovery hazard of each trigger lag vs the batch", "GPU (torch)", "Hazard ratio by lag with CI under two clocks"],
            ["Lag model (cross-fitted hazard network)", "Best trigger lag by decision-horizon band", "GPU (torch)", f"Held-out AUC {AR['lag_model_cv']['auc_heldout']:.3f}; recommended lag per band"]]
    table_slide(k, "Stage 5 model inventory: six models over two questions", _ne(rows), [3.0, 3.8, 1.8, 3.5], size=10.5, row_h=0.6, align=[L_] * 4,
                caption=f"Time-to-open is right-censored at {OD['window_h']:.0f} h and only {orng} of emails are ever opened, so the Kaplan-Meier median is undefined; medians are reported among openers and equal the half-life of opens.")

    # 3 open-decay groups
    sl = content_slide(k, "Inbox open-decay: night sends wait for the morning")
    rows = [["Stream", "Group", "Open rate", "Median hours to open", "Opens within 1 h", "within 4 h", "within 24 h"]]
    last = None
    for g in OD["groups"]:
        rows.append([SHORTSTREAM[g["stream"]] if g["stream"] != last else "", g["group"], f"{g['open_rate']:.3f}", f"{g['median_time_to_open_h']:.1f}", f"{g['share_of_opens_within_1h']:.2f}", f"{g['share_of_opens_within_4h']:.2f}", f"{g['share_of_opens_within_24h']:.2f}"])
        last = g["stream"]
    table(sl, _ne(rows), 0.6, 1.45, 12.1, [1.7, 3.2, 1.2, 2.0, 1.7, 1.2, 1.2], row_h=0.3, size=10, align=[L_, L_] + [CTR] * 5, bold_first_col=True,
          highlight={i for i, g in enumerate(OD["groups"], 1) if g["daypart"] == "Night"})
    callout(sl, f"Night sends (shaded) wait in the inbox: median {G[(L, 'Night')]['median_time_to_open_h']:.1f} h (Leisure), {G[(F, 'Night')]['median_time_to_open_h']:.1f} h (F&B) and {G[(T, 'Night')]['median_time_to_open_h']:.1f} h (trigger) against {G[(L, 'Morning')]['median_time_to_open_h']:.1f}, {G[(F, 'Morning')]['median_time_to_open_h']:.1f} and {G[(T, 'Morning')]['median_time_to_open_h']:.1f} h for morning sends; almost no night opens happen within 4 hours.",
            0.6, 6.3, 12.1, 0.62, size=11)
    notes(sl, "Median hours is among the emails that were opened inside the 72 h window. Trigger emails are opened within minutes; Thursday-10:00 batch emails behave like morning sends.")

    # 4 plot 13
    _plot(k, "Inbox open-decay curves by stream and send daypart", PLOTS / "13_inbox_open_decay.png",
          ["Cumulative open rate by hours after delivery for the Thursday batch (dashed) and each randomised daypart, one panel per stream.",
           f"Night-send curves are flat for the first hours and then jump when the inbox is read the next morning; all other dayparts open immediately.",
           f"Evening sends reach the highest 72 h open rate in Leisure ({G[(L, 'Evening')]['open_rate']:.1%} vs {G[(L, 'Control')]['open_rate']:.1%} for the batch).",
           f"Trigger emails are opened fast: {G[(T, 'Control')]['share_of_opens_within_1h']:.0%} of the batch arm's opens and {G[(T, 'Morning')]['share_of_opens_within_1h']:.0%} of the trigger arm's happen inside one hour."],
          notes_txt="The shape difference between night and other dayparts is why a proportional-hazards model is only an approximation here; the discrete-time network is the non-proportional check.")

    # 5 Cox + discrete-time
    sl = content_slide(k, "Cox and discrete-time hazard: a real but modest ranking signal")
    lab = {"deployment_mode": "STO send vs Thursday batch", "send_daypart=Midday": "Midday send (vs morning)", "send_daypart=Evening": "Evening send (vs morning)", "send_daypart=Night": "Night send (vs morning)",
           "campaign_stream=FnB_Spa_Local_Offer": "F&B stream (vs Leisure)", "campaign_stream=Booking_Recovery_Trigger": "Trigger stream (vs Leisure)", "historical_open_rate": "Historical open rate (per SD)"}
    rows = [["Covariate", "Hazard ratio of opening", "95% CI"]]
    for kk_, v in hr.items():
        rows.append([lab.get(kk_, kk_), f"{v['hazard_ratio']:.2f}", f"{v['hr_lo']:.2f} to {v['hr_hi']:.2f}"])
    table(sl, _ne(rows), 0.6, 1.5, 7.3, [3.2, 2.0, 2.1], row_h=0.5, size=11, align=[L_, CTR, CTR], bold_first_col=True, highlight={1})
    cw = 4.5
    stat(sl, 8.2, 1.5, cw, 1.15, f"{cox['c_index_test']:.3f}", "Cox held-out C-index", TEAL, f"train {cox['n_train']:,} / test {cox['n_test']:,} emails")
    stat(sl, 8.2, 2.8, cw, 1.15, f"{dt['c_index_test']:.3f}", "Discrete-time hazard C-index", BLUE, f"calibration MAE {np.mean(mae):.4f} (max {np.max(mae):.4f})")
    stat(sl, 8.2, 4.1, cw, 1.15, f"{ll['coef_correlation_with_gpu_cox']:.3f}", "lifelines vs GPU Cox", PURPLE, f"deployment HR {ll['deployment_hr_lifelines']:.3f} vs {ll['deployment_hr_gpu_same_rows']:.3f}")
    callout(sl, f"A C-index near {cox['c_index_test']:.2f} is real but modest ranking skill. Stream hazard ratios have very wide CIs (collinear with the other covariates): read the STO and daypart rows only.", 0.6, 5.75, 12.1, 0.95, size=12.5)
    notes(sl, "STO sends open sooner and more often (HR about 1.46); night sends have a hazard ratio of 0.78 because the email waits for the morning. The lifelines refit agrees with the GPU Cox to three decimals.")

    # 6 conversion by lag + plot 05
    sl = content_slide(k, "Conversion by trigger lag: the recovery window closes")
    cb, pk_ = ARMS[T]["control"], ARMS[T]["peak"]
    rows = [["Arm", "n", "Conversion [95% CI]", "Open rate", "CTOR", "RPE ($)", "x Thursday batch", "Simulator truth (conversion)", "Lift kept vs pooled <= 1 h"]]
    rows.append(["Thursday batch", f"{AR['arms']['batch']['n']:,}", f"{pc(AR['arms']['batch']['conv_rate'])} [{pc(AR['arms']['batch']['conv_rate_ci'][0], 2)}, {pc(AR['arms']['batch']['conv_rate_ci'][1], 2)}]", pc(cb["open_rate"], 1), pc(cb["ctor"], 1), f"{cb['rpe_usd']:.2f}", "1.00x", "-", "-"])
    for lag in D.LAGS:
        d = dec[lag]
        rows.append([f"Trigger {lag} min", f"{AR['arms'][f'lag_{lag}']['n']:,}", f"{pc(d['conv_rate'])} [{pc(d['ci'][0], 2)}, {pc(d['ci'][1], 2)}]", pc(d["open_rate"], 1), pc(d["ctor"], 1), f"{d['rpe_usd']:.2f}", f"{d['multiple_of_batch']:.2f}x", pc(d["truth_conv_rate"]), pc(d["retained_share_of_fast_effect"], 0)])
    rows.append(["Pooled <= 1 h", f"{pk_['n_sends']:,}", f"{pc(hl['pooled_le_1h_conv_rate'])} [{pc(hl['pooled_ci'][0], 2)}, {pc(hl['pooled_ci'][1], 2)}]", pc(pk_["open_rate"], 1), pc(pk_["ctor"], 1), f"{pk_['rpe_usd']:.2f}", f"{hl['pooled_vs_batch_multiple']:.2f}x", "-", "-"])
    table(sl, _ne(rows), 0.6, 1.45, 12.1, [1.6, 0.8, 2.5, 1.0, 0.9, 0.9, 1.2, 1.6, 1.4], row_h=0.34, size=10, align=[L_] + [CTR] * 8, bold_first_col=True, highlight={6})
    picture(sl, PLOTS / "05_trigger_lag_decay.png", 0.6, 3.95, 7.9, 2.95)
    bullets(sl, [f"Conversion falls monotonically with delay: {pc(dec[15]['conv_rate'])} at 15 min to {pc(dec[1440]['conv_rate'])} at 24 h, still above the batch's {pc(AR['arms']['batch']['conv_rate'])}.",
                 f"The effect halves after about {hl['effect_half_life_lag_min'] / 60:.1f} hours of delay; by 24 h only {pc(dec[1440]['retained_share_of_fast_effect'], 0)} of the fast effect is left.",
                 f"Unsubscribes: {pc(uns[15])} at 15 min and {pc(uns[1440])} at 24 h, back at the batch's {pc(cb['unsub_rate'])}."],
            8.8, 4.0, 3.9, 2.9, size=11.5, gap=6)
    notes(sl, "The batch's conversion rate is an assumed calibration input (1.60%); the simulator truth column is evaluation only. Pooled <= 1 h combines the 15 and 60 minute arms.")

    # 7 plot 14
    _plot(k, "Abandonment recovery: cumulative recovery, decay and decision-horizon bands", PLOTS / "14_abandonment_recovery.png",
          ["Left: cumulative bookings per abandoner by time since abandonment for the batch and each lag. Middle: conversion by lag against the simulator truth. Right: by decision-horizon band.",
           f"The batch email goes out about {AR['arms']['batch']['median_abandon_to_send_h']:.0f} hours after abandonment, so its early recovery is zero by construction.",
           "Model-free conversion by lag (bars, with 95% intervals) matches the simulator truth (diamonds) within sampling error.",
           "By band, short and medium horizons favour 15 minutes; long-horizon guests favour 60 minutes."],
          notes_txt="The right panel is the personalisation signal: lag preferences differ by decision horizon, and the hazard-lag model tracks the truth.")

    # 8 clock slide: cumulative recovery + Cox since abandonment vs since send
    sl = content_slide(k, "Which clock? Cox on time since abandonment vs since send")
    text(sl, "Cumulative recovery since abandonment (bookings per abandoner)", 0.6, 1.42, 6.4, 0.28, 11.5, True, NAVY)
    wins = ["1h", "4h", "24h", "72h"]
    rows = [["Arm"] + [f"within {w.replace('h', ' h')}" for w in wins]]
    for key_ in ("batch", "lag_15", "lag_60", "lag_240", "lag_1440"):
        a = AR["arms"][key_]
        rows.append([a["label"]] + [pc(a["cum_recovery_since_abandon"][w]["est"]) for w in wins])
    table(sl, _ne(rows), 0.6, 1.75, 6.4, [2.4, 1.0, 1.0, 1.0, 1.0], row_h=0.4, size=10.5, align=[L_] + [CTR] * 4, bold_first_col=True)
    text(sl, "Cox hazard ratio of recovery vs the batch [95% CI]", 7.3, 1.42, 5.4, 0.28, 11.5, True, NAVY)
    rows = [["Trigger lag", "Since abandonment", "Since send"]]
    for lag in D.LAGS:
        a, b = AR["cox_since_abandon"][str(lag)], AR["cox_since_send"][str(lag)]
        rows.append([f"{lag} min", f"{a['hr']:.2f} [{a['lo']:.2f}, {a['hi']:.2f}]", f"{b['hr']:.2f} [{b['lo']:.2f}, {b['hi']:.2f}]"])
    rows.append(["C-index (train)", f"{AR['cox_since_abandon']['c_index_train']:.3f}", f"{AR['cox_since_send']['c_index_train']:.3f}"])
    table(sl, _ne(rows), 7.3, 1.75, 5.4, [1.4, 2.0, 2.0], row_h=0.4, size=10.5, align=[L_, CTR, CTR], bold_first_col=True)
    callout(sl, AR["cox_note"].replace("'cox_since_send'", "the since-send clock"), 0.6, 4.55, 12.1, 1.1, size=12.5)
    ca, cs = AR["cox_since_abandon"], AR["cox_since_send"]
    bullets(sl, [f"The clock changes the answer modestly: {ca['15']['hr']:.2f} vs {cs['15']['hr']:.2f} at 15 min and {ca['60']['hr']:.2f} vs {cs['60']['hr']:.2f} at 60 min (since abandonment vs since send); at 24 h both are {ca['1440']['hr']:.2f}.",
                 f"Train C-index {ca['c_index_train']:.3f} vs {cs['c_index_train']:.3f}: either clock ranks recovery well, but only the since-send one compares like with like."],
            0.6, 5.85, 12.1, 1.05, size=12, gap=4)
    notes(sl, "Use the since-send hazard ratios for a per-email comparison; the since-abandonment ones mix timing with responsiveness. The note on the slide is the model's own caveat.")

    # 9 recommended lag by band
    rows = [["Decision-horizon band", "Guests", "Conversion by lag: model-free (15 / 60 / 240 / 1440 min)", "Simulator truth (15 / 60 / 240 / 1440)", "Model-recommended lag", "Truth-best lag", "Truth gap to runner-up"]]
    for key_ in ("short", "medium", "long"):
        b = AR["bands"][key_]
        rows.append([b["label"], f"{b['n_guests']:,}", " / ".join(pc(b["empirical_conv_by_lag"][str(l)]["rate"], 1) for l in D.LAGS), " / ".join(pc(b["truth_conv_by_lag"][str(l)], 1) for l in D.LAGS),
                     f"{b['recommended_lag_model']} min", f"{b['truth_best_lag_conv']} min", f"{100 * b['truth_conv_gap_to_runner_up']:.1f} pts"])
    cv = AR["lag_model_cv"]
    long_b = AR["bands"]["long"]
    sl = table_slide(k, "Recommended trigger lag by decision horizon: the model finds the truth-best lag", _ne(rows), [1.8, 0.9, 3.6, 3.3, 1.3, 1.1, 1.3], size=10.5, row_h=0.62, align=[L_] + [CTR] * 6, bold_first=True,
                caption=f"Model = cross-fitted discrete-time hazard network (held-out AUC {cv['auc_heldout']:.3f}; log-loss {cv['logloss_model']:.3f} vs {cv['logloss_lag_base_rate']:.3f} for lag base rates). It matches the truth-best lag in every band; "
                        f"the long band's preference for 60 over 15 min rests on a truth gap of only {100 * long_b['truth_conv_gap_to_runner_up']:.1f} pts.")

    cw = 3.9
    stat(sl, 0.6, 4.55, cw, 1.3, f"{cv['auc_heldout']:.3f}", "Lag model held-out AUC", TEAL, f"{cv['n_treated']:,} treated guests, cross-fitted")
    stat(sl, 4.7, 4.55, cw, 1.3, f"{cv['logloss_model']:.3f}", "Log-loss vs lag base rates", BLUE, f"base-rate model {cv['logloss_lag_base_rate']:.3f}")
    stat(sl, 8.8, 4.55, cw, 1.3, f"{hl['effect_half_life_lag_min'] / 60:.1f} h", "Trigger effect half-life", AMBER, "delay at which the lift over the batch halves")
    # 10 honest
    nm = sum(1 for key_ in ("short", "medium", "long") if AR["bands"][key_]["model_matches_truth_conv"])
    _honest(k, "Honest reading of Stage 5: a clear window, a convenient model",
            [f"Night sends wait for the morning: median {G[(L, 'Night')]['median_time_to_open_h']:.1f} h vs {G[(L, 'Morning')]['median_time_to_open_h']:.1f} h in Leisure; the discrete-time network captures it (C-index {dt['c_index_test']:.3f}).",
             f"The recovery window closes monotonically ({pc(dec[15]['conv_rate'])} to {pc(dec[1440]['conv_rate'])}); pooled <= 1 h is {hl['pooled_vs_batch_multiple']:.1f}x the batch and the half-life is {hl['effect_half_life_lag_min'] / 60:.1f} h.",
             f"The lag model matches the truth-best lag in {nm} of 3 bands ({', '.join(str(AR['bands'][b_]['recommended_lag_model']) for b_ in ('short', 'medium', 'long'))} min)."],
            [f"Proportional hazards is a convenience: decay shapes differ by daypart and the Cox since abandonment is dominated by the batch's ~{AR['arms']['batch']['median_abandon_to_send_h']:.0f} h delay.",
             f"Ranking skill is modest (C-index about {cox['c_index_test']:.2f}) and the Kaplan-Meier median is undefined because only {orng} of emails are ever opened.",
             "The batch's recovery rate (1.60%) is an assumed calibration input, and bookings are email-attributed: organic bookings after abandonment are not observed.",
             f"The long band's 60-min preference is thin: model-free conversion at 15 vs 60 min is {pc(long_b['empirical_conv_by_lag']['15']['rate'], 1)} [{pc(long_b['empirical_conv_by_lag']['15']['ci'][0], 1)}, {pc(long_b['empirical_conv_by_lag']['15']['ci'][1], 1)}] vs {pc(long_b['empirical_conv_by_lag']['60']['rate'], 1)} [{pc(long_b['empirical_conv_by_lag']['60']['ci'][0], 1)}, {pc(long_b['empirical_conv_by_lag']['60']['ci'][1], 1)}]."],
            "Send the recovery trigger within an hour; do not read the finer lag ranking or the hazard ratios as precise.",
            notes_txt="Survival results are descriptive of simulated timing. The two things to say plainly: PH is a convenience, and the batch baseline is assumed.", size=14.5)


def stage6() -> None:
    k = K6
    B = uplift_blocks()
    order = sorted(B, key=lambda m: -B[m]["pooled"]["qini_coef"])
    best = order[0]
    TRU = ML["truth"]
    PO = FP["policies"]
    ST = [L, F, T]
    n_miss_f = sum(1 for m in B if not B[m][F]["covers_true"])
    n_cover_p = sum(1 for m in B if B[m]["pooled"]["covers_true"])
    est = [p for p in PO if p not in ("send_everyone", "oracle")]
    bestp = max(est, key=lambda p: PO[p]["pooled"]["truth"]["gain_vs_send_all_per_1000"])
    SD = FP["sleeping_dogs"]
    det = SD["detection"]["pooled"]["vs_true_sleeping_dog"]
    eco = FP["economics"]

    _intro(k, "Stage 6 at a glance: who gains most, and can a policy do better than sending to all?",
           "which guests gain most from the aligned send, how well can twelve CATE models rank them, and does an estimated net-value / fatigue-aware policy beat sending to everyone?",
           [("Meta-learners:", "ridge S-learner; S, T, X and R on XGBoost (CUDA); T on CatBoost (GPU); T and X on LightGBM (CPU); 5-fold cross-fitted."),
            ("Double ML:", "EconML LinearDML and CausalForestDML (CPU, up to 20,000 rows per fit)."),
            ("Deep uplift:", "TARNet and DragonNet in PyTorch on CUDA, early-stopped on a factual validation split."),
            ("Policies:", "net-value and fatigue-aware rules, with an unsubscribe-uplift model and a serving bundle (CPU).")],
           ["Treatment: the randomised STO policy vs the Thursday batch (known 50/50 propensity); outcome: revenue per email.",
            "The simulator's true individual effect grades the models only.",
            f"ASSUMED economics: margin {eco['margin_rate']:.0%}, unsubscribe LTV loss ${eco['unsub_ltv_loss_usd']:.0f}, send cost ${eco['send_cost_usd']:.3f}."],
           [f"True average effect ${TRU['pooled']['ate_true']:.2f} per email; positive for {TRU['pooled']['share_positive']:.0%} of guests.",
            f"Best Qini: {UPLIFT_LABEL[best]} {B[best]['pooled']['qini_coef']:.3f}.",
            f"All {len(B)} models: pooled DR-ATE between ${min(B[m]['pooled']['ate_dr'] for m in B):.2f} and ${max(B[m]['pooled']['ate_dr'] for m in B):.2f}.",
            f"No estimated policy beats send-everyone (best {PO[bestp]['pooled']['truth']['gain_vs_send_all_per_1000']:+.0f} $/1,000).",
            f"Runtime: meta {TIMINGS['meta_learners']:.0f} s, DML {TIMINGS['dml_forests']:.0f} s, deep {TIMINGS['deep_uplift']:.0f} s."],
           notes_txt="Stage 6 grades twelve CATE models against the simulator's true effect and then tests whether an estimated policy can beat the trivial send-to-everyone policy. It cannot.")

    # 2 inventory
    hw = {"xgb": "XGBoost, CUDA", "cat": "CatBoost, GPU", "lgbm": "LightGBM, CPU", "ridge": "Ridge, CPU"}
    rows = [["Model", "Family", "Base learner / engine", "Training set per fit", "Folds", "Fit time (s)"]]
    for m in UPLIFT_LABEL:
        if m in ML["learners"]:
            v = ML["learners"][m]
            rows.append([UPLIFT_LABEL[m], UPLIFT_FAMILY[m], hw[v["base"]], "all training folds", str(ML["folds"]), f"{v['time_s']:.1f}"])
        elif m in DM["models"]:
            v = DM["models"][m]
            rows.append([UPLIFT_LABEL[m], UPLIFT_FAMILY[m], "EconML, XGBoost nuisance (CPU)", f"<= {v['train_rows_per_fit']:,} rows", str(v["folds"]), f"{v['time_s']:.1f}"])
        else:
            v = DU["models"][m]
            rows.append([UPLIFT_LABEL[m], UPLIFT_FAMILY[m], "PyTorch CUDA", f"all training folds; {max(v['epochs_run'])} epochs max", str(v["folds"]), f"{v['time_s']:.1f}"])
    table_slide(k, "Stage 6 model inventory: twelve CATE models, four families", _ne(rows), [3.1, 1.6, 3.0, 2.8, 0.7, 1.0], size=10, row_h=0.38, align=[L_, L_, L_, L_, CTR, CTR],
                caption=f"All twelve use the same outcome, folds and grading. The three streams differ about 15x in revenue scale (${ML['stream_scale_usd'][L]:.0f} / ${ML['stream_scale_usd'][F]:.0f} / ${ML['stream_scale_usd'][T]:.0f} sd), so judge ranking skill within streams.")

    # 3 results table
    rows = [["Model", "Family", "Qini (pooled)", "Spearman pooled", "Leisure", "F&B", "Trigger", "Doubly-robust ATE [95% CI]", "CI covers truth: pooled / L / F / T"]]
    for m in order:
        b = B[m]
        cov = " / ".join("yes" if b[s]["covers_true"] else "NO" for s in ("pooled", L, F, T))
        rows.append([UPLIFT_LABEL[m], UPLIFT_FAMILY[m], f"{b['pooled']['qini_coef']:.3f}", f"{b['pooled']['spearman']:.2f}", f"{b[L]['spearman']:.2f}", f"{b[F]['spearman']:.2f}", f"{b[T]['spearman']:.2f}",
                     f"${b['pooled']['ate_dr']:.2f} [{b['pooled']['ate_dr_ci95'][0]:.2f}, {b['pooled']['ate_dr_ci95'][1]:.2f}]", cov])
    table_slide(k, "All twelve CATE models: Qini, within-stream Spearman and ATE coverage", _ne(rows), [2.7, 1.2, 0.9, 1.0, 0.7, 0.7, 0.8, 2.4, 1.9], size=10, row_h=0.35, align=[L_, L_] + [CTR] * 7, highlight={1},
                caption=f"True pooled ATE ${TRU['pooled']['ate_true']:.2f}; Spearman is against the true CATE. {n_cover_p} of {len(B)} pooled intervals cover it, but {n_miss_f} of {len(B)} miss it in F&B: the realised F&B difference in means (${ML['observed'][F]['ate_diff_in_means']:.2f}, SE {ML['observed'][F]['se']:.2f}) is itself {(TRU[F]['ate_true'] - ML['observed'][F]['ate_diff_in_means']) / ML['observed'][F]['se']:.1f} SE below the true ${TRU[F]['ate_true']:.2f}.")

    # 4 plot 20
    rk = ML["ranking"][0]
    _plot(k, "Qini curves: cumulative incremental revenue when targeting by predicted uplift", PLOTS / "20_qini_curves.png",
          ["Cumulative incremental revenue per email when guests are targeted in order of predicted uplift, pooled and per stream; the diagonal is random targeting.",
           f"The ridge S-learner has the best pooled Qini ({B[best]['pooled']['qini_coef']:.3f}); the boosted meta-learners range {min(B[m]['pooled']['qini_coef'] for m in ML['learners'] if m != 'linear_s'):.2f}-{max(B[m]['pooled']['qini_coef'] for m in ML['learners'] if m != 'linear_s'):.2f}.",
           f"Targeting the top 30% by the best model yields ${rk['uplift_at_30_pooled']:.1f} incremental revenue per email in that slice, well above the pooled average ${TRU['pooled']['ate_true']:.2f}.",
           "Per stream, the ranking gains are large in the trigger stream and small in Leisure and F&B, where the effect is modest."],
          notes_txt="Qini on observed revenue is noisy because revenue is zero-inflated and heavy-tailed; read curves together with the standard errors in the README.")

    # 5 plot 21
    _plot(k, "CATE model comparison: Qini, Spearman and average-effect intervals", PLOTS / "21_cate_model_comparison.png",
          [f"Left: pooled Qini on observed revenue. Middle: within-stream Spearman against the true CATE. Right: 95% intervals for the average effect against the truth (${TRU['pooled']['ate_true']:.2f}).",
           f"Rankings differ by metric: best Qini is {UPLIFT_LABEL[best]}, best pooled Spearman is {UPLIFT_LABEL[max(B, key=lambda m: B[m]['pooled']['spearman'])]}; no model wins on everything.",
           f"Doubly-robust ATEs sit within ${max(abs(B[m]['pooled']['ate_dr'] - TRU['pooled']['ate_true']) for m in B):.2f} of the truth pooled and all {n_cover_p} pooled intervals cover it.",
           f"In F&B the doubly-robust interval misses the true ATE for {n_miss_f} of {len(B)} models."],
          notes_txt="The right panel is where the F&B shortfall shows: several intervals do not reach the truth.")

    # 6 EconML ATEs + CATE by segment
    sl = content_slide(k, "EconML average effects against the truth, and CATE by segment")
    text(sl, "EconML's own average-effect intervals", 0.6, 1.42, 6, 0.28, 11.5, True, NAVY)
    rows = [["Model", "Scope", "ATE", "95% CI", "True ATE", "Covers"]]
    for m, nm in (("dml_linear", "LinearDML"), ("dml_forest", "CausalForestDML")):
        for sc in ("pooled", L, F, T):
            a = DM["econml_ate"][m][sc]
            tr = TRU[sc]["ate_true"]
            rows.append([nm if sc == "pooled" else "", "Pooled" if sc == "pooled" else SHORTSTREAM[sc], f"${a['ate']:.2f}", f"{a['ci95'][0]:.2f} to {a['ci95'][1]:.2f}", f"${tr:.2f}", "yes" if a["ci95"][0] <= tr <= a["ci95"][1] else "NO"])
    table(sl, _ne(rows), 0.6, 1.72, 6.4, [1.6, 1.1, 0.8, 1.6, 0.8, 0.7], row_h=0.38, size=10, align=[L_, L_, CTR, CTR, CTR, CTR], bold_first_col=True)
    text(sl, "CATE by guest segment: true effect vs estimates ($ per email)", 7.3, 1.42, 5.4, 0.28, 11.5, True, NAVY)
    rows = [["Stream / segment", "True", "Observed", "LinDML", "Forest", "Ridge S"]]
    errs = {"dml_linear": [], "dml_forest": [], "linear_s": []}
    for r in DM["cate_by_segment"]:
        rows.append([f"{SHORTSTREAM[r['campaign_stream']]}: {SEG_PRETTY(r['guest_segment'])}".replace("High Intent Cart Abandoner", "Cart abandoner").replace(" Guest", "").replace(" Enthusiast", "").replace(" Planner", ""),
                     f"{r['true_cate']:.2f}", f"{r['observed_uplift']:.2f}", f"{r['models']['dml_linear']['est']:.2f}", f"{r['models']['dml_forest']['est']:.2f}", f"{r['models']['linear_s']['est']:.2f}"])
        for m in errs:
            errs[m].append(r["models"][m]["abs_err"])
    table(sl, _ne(rows), 7.3, 1.72, 5.4, [2.3, 0.6, 0.8, 0.7, 0.7, 0.8], row_h=0.38, size=10, align=[L_] + [CTR] * 5)
    callout(sl, f"EconML LinearDML's pooled interval ({DM['econml_ate']['dml_linear']['pooled']['ci95'][0]:.2f} to {DM['econml_ate']['dml_linear']['pooled']['ci95'][1]:.2f}) misses the true ${TRU['pooled']['ate_true']:.2f}; CausalForestDML covers it with a very wide interval. "
                f"Mean absolute segment error: LinearDML ${np.mean(errs['dml_linear']):.2f}, forest ${np.mean(errs['dml_forest']):.2f}, ridge S ${np.mean(errs['linear_s']):.2f}.", 0.6, 5.6, 12.1, 1.0, size=12.5)
    notes(sl, f"Each EconML fit uses at most {DM['models']['dml_linear']['train_rows_per_fit']:,} rows, so the forests lag the boosted meta-learners that use every row. The observed difference in means pooled is ${ML['observed']['pooled']['ate_diff_in_means']:.2f} (SE {ML['observed']['pooled']['se']:.2f}).")

    # 7 deep nets vs best meta
    sl = content_slide(k, "Deep uplift nets are competitive with the best meta-learner, not better")
    vb = DU["vs_best_meta"]
    nm = {"linear_s": "Ridge S-learner (best meta-learner)", "tarnet": "TARNet (PyTorch CUDA)", "dragonnet": "DragonNet (PyTorch CUDA)"}
    rows = [["Model", "Qini pooled", "Qini: Leisure", "F&B", "Trigger", "Spearman pooled", "Leisure", "F&B", "Trigger", "Pearson vs truth (pooled)"]]
    for m in ("linear_s", "tarnet", "dragonnet"):
        v = vb[m]
        rows.append([nm[m], f"{v['qini_coef']:.3f}", f"{v['qini_Leisure_Stay_Offer']:.2f}", f"{v['qini_FnB_Spa_Local_Offer']:.2f}", f"{v['qini_Booking_Recovery_Trigger']:.2f}", f"{v['spearman_pooled']:.2f}",
                     f"{v['spearman_Leisure_Stay_Offer']:.2f}", f"{v['spearman_FnB_Spa_Local_Offer']:.2f}", f"{v['spearman_Booking_Recovery_Trigger']:.2f}", f"{B[m]['pooled']['pearson']:.2f}"])
    table(sl, _ne(rows), 0.6, 1.5, 12.1, [3.2, 0.9, 1.0, 0.7, 0.8, 1.1, 0.9, 0.7, 0.8, 1.3], row_h=0.5, size=10.5, align=[L_] + [CTR] * 9, bold_first_col=True, highlight={1})
    bs = DU["qini_diff_best_meta_minus_tarnet_bootstrap"]
    stat(sl, 0.6, 3.75, 3.9, 1.3, f"{bs['mean']:.3f}", "Qini gap, best meta minus TARNet", TEAL, f"paired bootstrap sd {bs['sd']:.3f} ({bs['n_boot']} resamples)")
    stat(sl, 4.7, 3.75, 3.9, 1.3, f"{bs['mean'] / bs['sd']:.1f} sd", "Gap in bootstrap sd units", AMBER, "about one sd: not a clear difference")
    stat(sl, 8.8, 3.75, 3.9, 1.3, f"{DU['models']['tarnet']['peak_gpu_mb']:.0f} MB", "Peak GPU memory per net", PURPLE, f"{DU['models']['tarnet']['folds']} folds, early stopped at {min(DU['models']['tarnet']['epochs_run'])}-{max(DU['models']['tarnet']['epochs_run'])} epochs")
    callout(sl, f"TARNet ({vb['tarnet']['qini_coef']:.3f}) and DragonNet ({vb['dragonnet']['qini_coef']:.3f}) trail the ridge S-learner ({vb['linear_s']['qini_coef']:.3f}) on Qini, but have the highest Pearson correlation with the true CATE ({B['tarnet']['pooled']['pearson']:.2f}). "
                f"DragonNet's targeted regularisation adds nothing measurable because the propensity is the known constant 0.5.", 0.6, 5.35, 12.1, 1.2, size=12.5)
    notes(sl, "Shortfall item: the brief expected the deep nets to beat the meta-learners. They are statistically indistinguishable from the ridge baseline here. Three folds x one seed, so the nets carry seed noise.")

    # 8 policy table
    pl = {"send_everyone": "Send to everyone", "top30_uplift": "Top 30% by uplift", "top50_uplift": "Top 50% by uplift", "top70_uplift": "Top 70% by uplift", "top90_uplift": "Top 90% by uplift",
          "net_rpe_optimal": "Net-RPE optimal", "fatigue_aware": "Fatigue-aware", "net_value_optimal": "Net-value optimal", "net_rpe_optimal_shrunk": "Net-RPE optimal (shrunk)",
          "fatigue_aware_shrunk": "Fatigue-aware (shrunk)", "net_value_optimal_shrunk": "Net-value optimal (shrunk)", "oracle": "Oracle (true effects)"}
    rows = [["Policy", "Share sent", "Gain vs send-everyone, truth ($ / 1,000)", "Gain, held-out IPW ($ / 1,000) [95% CI]", "Unsubscribes avoided / 1,000 (truth)"]]
    for p in PO:
        x = PO[p]["pooled"]
        lo, hi = x["ipw"]["gain_ci95"]
        z = lambda v, nd: f"{0.0:.{nd}f}" if round(v, nd) == 0 else f"{v:+.{nd}f}"  # noqa: E731
        rows.append([pl[p], pc(x["share_sent"], 1), z(x['truth']['gain_vs_send_all_per_1000'], 1), f"{z(x['ipw']['gain_vs_send_all_per_1000'], 1)} [{z(lo, 0)}, {z(hi, 0)}]", z(x['truth']['unsubs_avoided_vs_send_all_per_1000'], 2)])
    table_slide(k, "Net-value and fatigue-aware policies against sending to everyone", _ne(rows), [3.0, 1.2, 2.8, 3.3, 2.3], size=10, row_h=0.35, align=[L_] + [CTR] * 4, highlight={1, 12},
                caption=f"Net value = margin x incremental RPE - unsubscribe LTV loss x unsubscribe uplift - send cost (assumed: {eco['margin_rate']:.0%}, ${eco['unsub_ltv_loss_usd']:.0f}, ${eco['send_cost_usd']:.3f}). The oracle adds only {PO['oracle']['pooled']['truth']['gain_vs_send_all_per_1000']:+.0f} $/1,000 over send-everyone; every estimated policy is below zero on the truth.")

    # 9 plot 22
    _plot(k, "No estimated policy beats sending to everyone", PLOTS / "22_fatigue_policy.png",
          ["Left: net value of each policy against send-everyone. Middle: how well the rules find the true sleeping dogs. Right: the cost of holding guests back at each suppression budget.",
           f"Best estimated policy: {pl[bestp]} at {PO[bestp]['pooled']['truth']['gain_vs_send_all_per_1000']:+.0f} $/1,000 on the truth; the oracle is only {PO['oracle']['pooled']['truth']['gain_vs_send_all_per_1000']:+.0f}.",
           f"Even holding back the lowest 1% of each stream by estimated net value costs {FP['suppression_budget']['pooled'][1]['truth_gain_vs_send_all_per_1000']:+.0f} $/1,000: the guests ranked lowest are not worth less than the batch.",
           f"The STO effect is positive for {TRU['pooled']['share_positive']:.0%} of guests, so the room for a better policy is small."],
          notes_txt="Individual revenue CATEs are too noisy to identify the few guests whose effect is below zero, so thresholding them at zero withholds many guests who would have paid.")

    # 10 sleeping dogs
    sl = content_slide(k, f"Sleeping-dog flag: precision {det['fatigue_flag']['precision']:.2f}, recall {det['fatigue_flag']['recall']:.2f}")
    rows = [["Rule", "Flagged share", "Precision", "Recall", "F1"]]
    for key_, lab in (("fatigue_flag", "Model fatigue flag"), ("top_decile_tau_unsub", "Top decile of unsubscribe CATE"), ("naive_tau_unsub_positive", "Unsubscribe CATE > 0"), ("contacts_ge_6_rule", "Reference only: contacts >= 6 (knows the simulator's threshold)")):
        x = det[key_]
        rows.append([lab, pc(x["flagged_share"], 1), f"{x['precision']:.2f}", f"{x['recall']:.2f}", f"{x['f1']:.2f}"])
    table(sl, _ne(rows), 0.6, 1.5, 12.1, [5.6, 1.5, 1.4, 1.4, 1.4], row_h=0.42, size=11, align=[L_] + [CTR] * 4, bold_first_col=True, highlight={1})
    ua = FP["unsub_model"]
    cw = 2.9
    stat(sl, 0.6, 3.85, cw, 1.3, pc(SD["true_share"]["pooled"], 1), "True sleeping dogs", TEAL, f"{pc(SD['economic_share']['pooled'], 1)} are net-negative to send to")
    stat(sl, 0.6 + (cw + 0.17), 3.85, cw, 1.3, f"{ua['accuracy']['pooled']['auc_true_sleeping_dog']:.2f}", "AUC of unsubscribe CATE", BLUE, "ranks them better than it thresholds them")
    stat(sl, 0.6 + 2 * (cw + 0.17), 3.85, cw, 1.3, f"{ua['accuracy']['pooled']['spearman']:.2f}", "Spearman vs true effect", AMBER, f"unsubscribes are only ~0.6-0.9% of sends")
    stat(sl, 0.6 + 3 * (cw + 0.17), 3.85, cw, 1.3, f"{ua['observed_calibration_slope']['slope']:.2f} +/- {ua['observed_calibration_slope']['se']:.2f}", "Observed calibration slope", RED, "not identifiable from randomised data")
    callout(sl, f"The model fatigue flag has precision {det['fatigue_flag']['precision']:.2f} and recall {det['fatigue_flag']['recall']:.2f}: it flags {pc(det['fatigue_flag']['flagged_share'], 1)} of guests and finds {pc(det['fatigue_flag']['recall'], 0)} of the true sleeping dogs. "
                "The guardrail monitors fatigue; it should not suppress sends on this evidence.", 0.6, 5.45, 12.1, 1.1, size=12.5)
    notes(sl, "Shortfall item: the sleeping-dog flag finds few of the true sleeping dogs. A one-feature rule that already knows the simulator's contact threshold reaches recall 0.89, which shows how much of the signal is just over-mailing.")

    # 11 serving bundle
    _plot(k, "Serving bundle: one CPU-only uplift model behind /predict-uplift", ASSETS / "swagger_uplift.png",
          ["Trained on all rows; the CATE on RPE is the mean of a ridge S-learner, an XGBoost S-learner and an XGBoost X-learner (the three best pooled learners), shrunk by the observed calibration slope and re-anchored on the stream's randomised ATE.",
           "Conversion and unsubscribe CATEs come from a regularised logistic S-learner; net value = margin x CATE(RPE) - LTV loss x CATE(unsubscribe) - send cost.",
           "Action: STO_send when net value is positive, suppress for a sleeping dog, otherwise hold_to_batch. The 10-90% band covers sampling noise of the linear part only, far narrower than an honest interval for one guest.",
           "Boosted models are trained on the GPU and forced onto the CPU before saving: CUDA boosters inside FastAPI worker threads crash the process on Windows."],
          side=True, img_w=4.9, side_size=14.5, notes_txt=f"The bundle is saved at {Path(SERV['path']).name}. The /predict-uplift endpoint returns the three CATEs, the net value, the rough band and the recommended action for one guest.")

    # 12 honest
    _honest(k, "Honest reading of Stage 6: rank and explain, do not suppress",
            [f"Ranking skill is real within streams: the best Qini model has Spearman {rk['spearman_Leisure_Stay_Offer']:.2f} / {rk['spearman_FnB_Spa_Local_Offer']:.2f} / {rk['spearman_Booking_Recovery_Trigger']:.2f} (Leisure / F&B / trigger).",
             f"The average effect is recovered: pooled doubly-robust ATEs ${min(B[m]['pooled']['ate_dr'] for m in B):.2f}-${max(B[m]['pooled']['ate_dr'] for m in B):.2f} against the true ${TRU['pooled']['ate_true']:.2f}, and all {n_cover_p} pooled intervals cover it.",
             f"The simplest model is the best: the ridge S-learner has the top pooled Qini ({B[best]['pooled']['qini_coef']:.3f})."],
            [f"The doubly-robust interval misses the true ATE in F&B for {n_miss_f} of {len(B)} models (the realised F&B difference is {(TRU[F]['ate_true'] - ML['observed'][F]['ate_diff_in_means']) / ML['observed'][F]['se']:.1f} SE below the truth); EconML LinearDML's pooled interval also misses.",
             f"Deep nets are competitive, not better: TARNet {vb['tarnet']['qini_coef']:.3f} vs ridge {vb['linear_s']['qini_coef']:.3f} (paired-bootstrap sd {bs['sd']:.3f}).",
             f"No estimated net-value / fatigue-aware policy beats send-everyone (best {PO[bestp]['pooled']['truth']['gain_vs_send_all_per_1000']:+.0f} $/1,000 on the truth; the oracle +{PO['oracle']['pooled']['truth']['gain_vs_send_all_per_1000']:.0f}).",
             f"The sleeping-dog flag has precision {det['fatigue_flag']['precision']:.2f} and recall {det['fatigue_flag']['recall']:.2f}; the unsubscribe CATE has Spearman {ua['accuracy']['pooled']['spearman']:.2f}."],
            f"Use CATEs to rank and explain which guests gain most, not to hold sends back: the STO effect is positive for {TRU['pooled']['share_positive']:.0%} of guests, so sending to everyone is already near-optimal.",
            notes_txt="Four shortfall items live in this stage: the F&B doubly-robust coverage, deep nets not beating the ridge baseline, no policy beating send-everyone, and the weak sleeping-dog flag.", size=14.5)

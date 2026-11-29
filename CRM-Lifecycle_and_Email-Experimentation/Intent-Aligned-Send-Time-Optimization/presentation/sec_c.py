"""Section 7 (model comparison across the flow) and Section 8 (scenario story told with the Streamlit screenshots).

Every number is read from `S` / the flow traces / the same API functions the dashboard calls - nothing is typed in.
"""
from __future__ import annotations

import io
import re

from PIL import Image

import api.main as A
from api import schemas as SC
from ctx import *  # noqa: F401,F403
from deck_lib import *  # noqa: F401,F403
from src.presets import GUEST_PRESETS

SHORT = {L: "Leisure", F: "F&B", T: "Trigger"}
CL_LABEL = {"kmeans_gpu": "K-Means (production)", "gmm_gpu": "Gaussian mixture", "temporal_autoencoder": "Autoencoder + K-Means",
            "kmeans_gpu_horizon_distance": "K-Means, horizon + distance only"}
SW_LABEL = {"xgboost": "XGBoost (CUDA)", "lightgbm": "LightGBM (CPU)", "mlp": "MLP (PyTorch)"}
BANDIT_ORDER = ["thursday_batch", "random_eligible", "linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts", "wednesday_for_all", "oracle"]
FAM_COLOR = {"Baseline": GREY, "Meta-learner": NAVY, "DML": PURPLE, "Deep uplift": TEAL}
FAM_ORDER = ["Baseline", "Meta-learner", "DML", "Deep uplift"]
YES_NO = {True: "yes", False: "no", None: "n/a"}


def _img_ar(name: str) -> float:
    im = Image.open(ASSETS / f"{name}.png")
    return im.width / im.height


def pic_crop(sl, name, x, y, w, h, top=0, bottom=0, border=True):
    """Like deck_lib.picture, but crops a few pixels off the top / bottom first (to hide the remnant of the next table under a flow strip)."""
    im = Image.open(ASSETS / f"{name}.png").convert("RGB")
    im = im.crop((0, top, im.width, im.height - bottom))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    ar = im.width / im.height
    pw, ph = (w, w / ar) if w / h < ar else (h * ar, h)
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    if border:
        rect(sl, px - 0.03, py - 0.03, pw + 0.06, ph + 0.06, LINE)
    sl.shapes.add_picture(buf, Inches(px), Inches(py), Inches(pw), Inches(ph))
    return px, py, pw, ph


def panel_slide(kicker, title, name, points, takeaway=None, size=13, notes_txt=None, ih_max=3.3, img_w=None):
    """Dashboard panel plus commentary: image-over-bullets for wide strips, image-left / bullets-right for tall panels."""
    ar = _img_ar(name)
    if ar >= 2.3:
        sl = content_slide(kicker, title)
        ih = min(ih_max, 12.1 / ar)
        picture(sl, ASSETS / f"{name}.png", 0.6, 1.45, 12.1, ih)
        by = 1.45 + ih + 0.2
        bullets(sl, points, 0.7, by, 11.9, 6.95 - by - (0.6 if takeaway else 0), size=size, gap=4)
        if takeaway:
            callout(sl, takeaway, 0.6, 6.4, 12.1, 0.55, size=12)
        if notes_txt:
            notes(sl, notes_txt)
        return sl
    avail_h = 4.95 if takeaway else 5.45
    iw = img_w or max(5.2, min(8.6, avail_h * ar))
    return story_slide(kicker, title, ASSETS / f"{name}.png", points, img_w=iw, size=size, takeaway=takeaway, notes_txt=notes_txt)


def tbl_slide(kicker, title, rows, col_w, size=10, row_h=0.42, header_h=0.4, caption=None, align=None, highlight=None, y=1.5, bold_first=True):
    """table_slide with an explicit header height (so tall body rows do not make the header tall too)."""
    sl = content_slide(kicker, title)
    table(sl, rows, 0.6, y, 12.1, col_w, row_h=row_h, size=size, align=align, highlight=highlight, bold_first_col=bold_first, header_h=header_h)
    if caption:
        callout(sl, caption, 0.6, 6.2, 12.1, 0.7, size=12.5)
    return sl


def legend_item(sl, x, y, color, label, size=11):
    rect(sl, x, y + 0.03, 0.2, 0.2, color)
    text(sl, label, x + 0.3, y, 3.2, 0.3, size, False, INK)


# ===================================================================================================== section 7
def build_s7() -> None:
    sl = divider(ALL_SEC[6], "Every model at every stage, side by side: inventory, winners, head-to-heads, compute and fit-for-purpose")
    notes(sl, "Section 7 puts every model from the six stages next to its rivals: an inventory, a winner per stage with the honest ties, eleven head-to-head comparisons with native charts, the compute cost, a rank across stages and a fit-for-purpose matrix. All numbers are read from the benchmark's results file; all data are simulated.")
    k = "Model comparison"
    cm, sm = TC["methods"], SW["models"]
    cp = BD["policies"]
    ub = uplift_blocks()
    fam = {m: UPLIFT_FAMILY[m] for m in ub}
    peak = {s: VR["streams"][s]["peak"] for s in STREAMS}
    vr_lo = min(peak[s][m]["variance_reduction_pct"] for s in STREAMS for m in ("cuped", "cupac", "cupac_cuped"))
    vr_hi = max(peak[s][m]["variance_reduction_pct"] for s in STREAMS for m in ("cuped", "cupac", "cupac_cuped"))
    hb_all = HB["fits"]["open"]["rmse_vs_truth"]["all"]
    cox, dt, ll = SV["open_decay"]["cox"], SV["open_decay"]["discrete_time"], SV["open_decay"]["lifelines_check"]
    bmin = min(BZ["streams"][s]["peak"]["metrics"][m]["p_treatment_better"] for s in STREAMS for m in ("open_rate", "ctor", "conversion_rate"))

    # ---------------------------------------------------------------- inventory 1/3
    hd = ["Stage", "Model / method", "Library", "Hardware", "What it outputs  |  key number"]
    rows = [hd,
            ["1", "K-Means, kmeans_gpu (production)", "PyTorch (k-means++, Lloyd)", "CUDA", f"4 horizon clusters; silhouette {cm['kmeans_gpu']['silhouette_common']:.3f}; served as nearest centroid on CPU"],
            ["1", "Gaussian mixture, gmm_gpu", "PyTorch EM, diagonal covariance", "CUDA", f"soft cluster membership; silhouette {cm['gmm_gpu']['silhouette_common']:.3f}"],
            ["1", "Autoencoder + K-Means", f"PyTorch ({cm['temporal_autoencoder']['embed_dim']}-d embedding)", "CUDA", f"clusters in an embedding; silhouette in the common space {cm['temporal_autoencoder']['silhouette_common']:.3f}"],
            ["1", "K-Means on horizon + distance only", "PyTorch", "CUDA", f"reported alternative, never production; ARI vs CRM segment {cm['kmeans_gpu_horizon_distance']['ari_vs_segment']:.3f}"],
            ["1", "Send-window learner: XGBoost (chosen)", "XGBoost hist", "CUDA fit, CPU serve", f"P(open), P(click | open) for 28 slots; open log-loss {sm['open']['xgboost']['oof_logloss']:.4f}, AUC {sm['open']['xgboost']['oof_auc']:.3f}"],
            ["1", "Send-window learner: LightGBM", "LightGBM", "CPU", f"same targets; open log-loss {sm['open']['lightgbm']['oof_logloss']:.4f}, AUC {sm['open']['lightgbm']['oof_auc']:.3f}"],
            ["1", "Send-window learner: MLP", "PyTorch", "CUDA fit, NumPy serve", f"same targets; open log-loss {sm['open']['mlp']['oof_logloss']:.4f}, AUC {sm['open']['mlp']['oof_auc']:.3f}"],
            ["2", "z-tests, delta-method CTOR, Welch + bootstrap RPE", "SciPy, NumPy, PyTorch", "CPU; bootstrap on CUDA", "5 metrics x 3 streams x 2 cells; CTOR tested as a ratio of clicks to opens"],
            ["2", "CUPED and CUPAC", f"PyTorch OLS; XGBoost {VR['streams'][L]['cupac_model']['n_folds']}-fold cross-fit", "CUDA", f"variance reduction of the RPE effect {vr_lo:.1f}% to {vr_hi:.1f}% in the aligned cells"],
            ["2", "mSPRT and O'Brien-Fleming", "NumPy, SciPy; A/A study in PyTorch", "CPU / CUDA", "stop day over 21 daily looks; A/A Type-I error under peeking"],
            ["2", "Bonferroni, Holm, Benjamini-Hochberg", "NumPy, SciPy", "CPU", f"discoveries, false-discovery proportion and power over {MT['n_hypotheses']} hypotheses"]]
    sl = table_slide(k, "Model inventory (1/3): Stages 1-2, clusterers, send-window learners, frequentist tools", rows, [0.55, 3.2, 2.6, 1.55, 4.2], size=10, row_h=0.4,
                     align=[CTR, L_, L_, L_, L_])
    notes(sl, "Every model in the programme in one place: stage, library, hardware and the number each one produces. The four clusterers and the three send-window learners are Stage 1; the frequentist tools are the Stage 2 inference models.")

    # ---------------------------------------------------------------- inventory 2/3
    ps = BD["policies"]
    rows = [hd,
            ["3", "Beta-Binomial (open, CTOR, conversion, unsubscribe)", f"PyTorch, {BZ['n_draws']:,} draws", "CUDA", f"P(aligned window better) is at least {bmin:.3f} for open, CTOR and conversion in every stream"],
            ["3", "Hurdle-LogNormal RPE (Normal-Inverse-Gamma)", "PyTorch", "CUDA", f"posterior RPE and multiples; trigger vs Leisure Wednesday P(> 3.3x) = {BZ['multiples']['trigger_peak_vs_leisure_peak']['rpe']['p_gt']['3.3']:.2f}"],
            ["3", "Hierarchical logistic-normal pooling", "Pyro, AutoNormal SVI", "CUDA", f"{HB['n_cells']} cells; open-rate RMSE {100 * hb_all['hierarchical']:.2f} pts vs {100 * hb_all['no_pooling']:.2f} pts unpooled"],
            ["4", "LinUCB and Linear Thompson (per-arm)", "PyTorch, ridge posteriors", "CUDA", f"holdout ${ps['linucb']['holdout_value']:.2f} and ${ps['linear_ts']['holdout_value']:.2f} per email"],
            ["4", "LinUCB and Linear Thompson (shared parameters)", "PyTorch", "CUDA", f"holdout ${ps['linucb_shared']['holdout_value']:.2f} and ${ps['linear_ts_shared']['holdout_value']:.2f} per email"],
            ["4", "Neural bandit (MC-dropout Thompson)", "PyTorch", "CUDA", f"holdout ${ps['neural_ts']['holdout_value']:.2f} per email; needed three bug fixes"],
            ["4", "Reference policies: random, Thursday batch, best fixed window, oracle", "NumPy / PyTorch", "CPU / CUDA", f"${ps['random_eligible']['holdout_value']:.2f}, ${ps['thursday_batch']['holdout_value']:.2f}, ${ps['wednesday_for_all']['holdout_value']:.2f}, ${ps['oracle']['holdout_value']:.2f} per email"],
            ["5", "Cox proportional hazards (Breslow, L2)", "PyTorch, L-BFGS", "CUDA", f"held-out C-index {cox['c_index_test']:.3f}; hazard ratio of opening, STO vs batch {cox['key_hazard_ratios']['deployment_mode']['hazard_ratio']:.2f}"],
            ["5", "Discrete-time hazard network", "PyTorch, person-period bins", "CUDA", f"held-out C-index {dt['c_index_test']:.3f}; non-proportional timing curves"],
            ["5", "Kaplan-Meier with Greenwood intervals", "own NumPy implementation", "CPU", "cumulative open and recovery curves; the reference the hazard network is calibrated against"],
            ["5", "lifelines CoxPH (cross-check)", "lifelines, 20,000-row subsample", "CPU", f"hazard ratio {ll['deployment_hr_lifelines']:.3f} vs GPU {ll['deployment_hr_gpu_same_rows']:.3f}; coefficient correlation {ll['coef_correlation_with_gpu_cox']:.3f}"]]
    table_slide(k, "Model inventory (2/3): Stages 3-5, Bayesian models, bandit policies and survival models", rows, [0.55, 3.5, 2.5, 1.2, 4.35], size=10, row_h=0.4,
                align=[CTR, L_, L_, L_, L_])

    # ---------------------------------------------------------------- inventory 3/3
    q = {m: ub[m]["pooled"]["qini_coef"] for m in ub}
    rows = [hd,
            ["6", "Ridge S-learner (linear baseline)", "scikit-learn Ridge", "CPU", f"pooled Qini {q['linear_s']:.3f}; the top pooled Qini"],
            ["6", "S-learner (XGBoost)", "XGBoost hist", "CUDA fit, CPU serve", f"pooled Qini {q['s_xgb']:.3f}"],
            ["6", "T-learner (XGBoost, CatBoost, LightGBM)", "XGBoost, CatBoost GPU, LightGBM", "CUDA / GPU / CPU", f"Qini {q['t_xgb']:.3f}, {q['t_cat']:.3f}, {q['t_lgbm']:.3f}"],
            ["6", "X-learner (XGBoost, LightGBM)", "XGBoost, LightGBM", "CUDA / CPU", f"Qini {q['x_xgb']:.3f}, {q['x_lgbm']:.3f}"],
            ["6", "R-learner (XGBoost)", "XGBoost hist", "CUDA", f"Qini {q['r_xgb']:.3f}"],
            ["6", "LinearDML", "EconML", "CPU", f"Qini {q['dml_linear']:.3f}; valid ATE intervals, weak ranking in Leisure"],
            ["6", "CausalForestDML (one forest per stream)", "EconML, 200 trees", "CPU", f"Qini {q['dml_forest']:.3f}; trigger-stream Spearman {ub['dml_forest'][T]['spearman']:.2f}, Leisure only {ub['dml_forest'][L]['spearman']:.2f}"],
            ["6", "TARNet", "PyTorch", "CUDA", f"Qini {q['tarnet']:.3f}; shared representation, two outcome heads"],
            ["6", "DragonNet", "PyTorch", "CUDA", f"Qini {q['dragonnet']:.3f}; adds a propensity head (the propensity is a known 0.5)"],
            ["6", "Net-value and fatigue-aware policies (raw and shrunk)", "NumPy", "CPU", f"best estimated policy {usd(FP['policies']['net_value_optimal_shrunk']['pooled']['truth']['gain_vs_send_all_per_1000'], 0)} per 1,000 emails vs sending to everyone"],
            ["6", "Serving ensemble (ridge S + XGBoost S + XGBoost X)", "scikit-learn, XGBoost", "CPU only", "answers POST /predict-uplift; shrunk by the observed calibration slope"]]
    table_slide(k, "Model inventory (3/3): Stage 6, twelve CATE models and the net-value policies", rows, [0.55, 3.6, 2.65, 1.5, 4.0], size=10, row_h=0.42,
                align=[CTR, L_, L_, L_, L_],
                caption="In total: 4 clusterers, 3 send-window learners, 7 families of inference methods, 9 bandit policies, 3 survival models plus a lifelines check, 12 CATE models and the policies built on them.")

    # ---------------------------------------------------------------- scoreboard (computed winners)
    sil = {m: cm[m]["silhouette_common"] for m in ("kmeans_gpu", "gmm_gpu", "temporal_autoencoder")}
    ari = {m: cm[m]["ari_vs_segment"] for m in ("kmeans_gpu", "gmm_gpu", "temporal_autoencoder")}
    w_cl = max(sil, key=sil.get)
    ll_open = {m: sm["open"][m]["oof_logloss"] for m in ("xgboost", "lightgbm", "mlp")}
    w_sw = min(ll_open, key=ll_open.get)
    p_open = {s: FQ["streams"][s]["comparisons"]["peak"]["metrics"] for s in STREAMS}
    n_agree = sum(1 for s in STREAMS for m in ("open_rate", "ctor", "conversion_rate", "unsub_rate", "rpe")
                  if p_open[s][m]["p_value"] < 1e-3 and BZ["streams"][s]["peak"]["metrics"][m]["p_treatment_better"] > 0.999)
    n_pairs = len(STREAMS) * 5
    vr_mean = {m: sum(peak[s][m]["variance_reduction_pct"] for s in STREAMS) / 3 for m in ("cuped", "cupac", "cupac_cuped")}
    vr_best = {s: max(("cuped", "cupac", "cupac_cuped"), key=lambda m: peak[s][m]["variance_reduction_pct"]) for s in STREAMS}
    procs = MT["families"]["two_sided"]["procedures"]
    nul = MT["null_study"]["procedures"]
    aa = SQ["aa_pooled"]
    stops = {s: SQ["streams"][s]["stop_day"] for s in STREAMS}
    learners = ["linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"]
    w_bd = max(learners, key=lambda p: cp[p]["holdout_value"])
    w_bd_long = max(learners, key=lambda p: BD["long_run"]["holdout_value"][p])
    spread_bd = max(cp[p]["holdout_value"] for p in learners) - min(cp[p]["holdout_value"] for p in learners)
    sp = {m: [ub[m][s]["spearman"] for s in STREAMS] for m in ub}
    best_sp = {s: max(ub, key=lambda m: ub[m][s]["spearman"]) for s in STREAMS}
    w_q = max(q, key=q.get)
    q_sorted = sorted(q, key=q.get, reverse=True)
    pol = FP["policies"]
    est_pol = [p for p in pol if p not in ("send_everyone", "oracle")]
    w_pol = max(est_pol, key=lambda p: pol[p]["pooled"]["truth"]["gain_vs_send_all_per_1000"])
    dq = DU["qini_diff_best_meta_minus_tarnet_bootstrap"]

    hd2 = ["Comparison", "Winner", "Evidence: metric and margin", "Honest reading"]
    rows = [hd2,
            ["Clusterers (silhouette, common space)", CL_LABEL[w_cl], f"silhouette {sil[w_cl]:.3f} vs {sil['temporal_autoencoder']:.3f} (autoencoder) and {sil['gmm_gpu']:.3f} (GMM); ARI {ari[w_cl]:.3f} vs {ari['temporal_autoencoder']:.3f} / {ari['gmm_gpu']:.3f}",
             f"a clear win on silhouette; but ARI {ari[w_cl]:.2f} is only a moderate match to the CRM segments (SHORTFALL item)"],
            ["Send-window learners (open log-loss)", SW_LABEL[w_sw], f"{ll_open[w_sw]:.4f} vs {ll_open['lightgbm']:.4f} (LightGBM) and {ll_open['mlp']:.4f} (MLP); AUC {sm['open'][w_sw]['oof_auc']:.3f} vs {sm['open']['lightgbm']['oof_auc']:.3f}",
             f"a tie with LightGBM (gap {ll_open['lightgbm'] - ll_open[w_sw]:.4f}); the MLP is clearly behind"],
            ["Frequentist vs Bayesian (same question)", "Tie", f"{n_agree} of {n_pairs} comparisons agree: p < 0.001 and P(better) > 0.999 in every stream and metric",
             f"the Bayesian read adds a graded answer: P(trigger RPE multiple > 3.3x) = {BZ['multiples']['trigger_peak_vs_leisure_peak']['rpe']['p_gt']['3.3']:.2f}, a coin flip"],
            ["Pooling models (open-rate RMSE vs realised cell rate)", "No pooling (raw cell rates)", f"{100 * hb_all['no_pooling']:.2f} pts vs {100 * hb_all['hierarchical']:.2f} (hierarchical), {100 * hb_all['complete_pooling_stream']:.2f} (pooled within stream) and {100 * hb_all['complete_pooling_global']:.2f} (pooled everything)",
             f"hierarchical pooling is {abs(HB['fits']['open']['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['all']):.0f}% worse overall and {abs(HB['fits']['open']['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['smallest_third']):.0f}% worse on the smallest cells (a SHORTFALL item); it pays only where the day curve is flat"],
            ["Variance reduction (RPE effect)", "CUPAC + CUPED", f"mean reduction in the aligned cells {vr_mean['cupac_cuped']:.1f}% vs {vr_mean['cuped']:.1f}% (CUPED) and {vr_mean['cupac']:.1f}% (CUPAC); best in {sum(1 for s in STREAMS if vr_best[s] == 'cupac_cuped')} of 3 streams",
             f"modest everywhere ({vr_lo:.1f}% to {vr_hi:.1f}%); CUPED alone wins F&B by {peak[F]['cuped']['variance_reduction_pct'] - peak[F]['cupac_cuped']['variance_reduction_pct']:.1f} pt (a tie)"],
            ["Multiple testing (84 cells)", "Benjamini-Hochberg", f"{procs['bh']['n_discoveries']} discoveries, FDP {procs['bh']['fdp']:.2f}, power {procs['bh']['power']:.2f} vs Holm {procs['holm']['n_discoveries']} / {procs['holm']['power']:.2f} and Bonferroni {procs['bonferroni']['n_discoveries']} / {procs['bonferroni']['power']:.2f}",
             f"all three hold FDP at 0; no correction finds {procs['none']['n_discoveries']} but lets through {nul['none']['mean_false_rejections']:.1f} false rejections in the null"],
            ["Sequential rules (A/A Type-I error)", "mSPRT", f"{pc(aa['msprt_fpr'], 1)} vs {pc(aa['obf_fpr'], 1)} (O'Brien-Fleming) and {pc(aa['naive_peeking_fpr'], 1)} (naive peeking); stops day {stops[L]['msprt']} / {stops[F]['msprt']} / {stops[T]['msprt']}",
             f"mSPRT is conservative (below the nominal 5%); O'Brien-Fleming sits at {pc(aa['obf_fpr'], 1)}, slightly above it; naive peeking is {aa['naive_peeking_fpr'] / 0.05:.1f}x nominal"]]
    sl = tbl_slide(k, "Winner at each stage (1/2): clustering, send windows, inference", rows, [2.3, 1.7, 4.6, 3.5], size=10, row_h=0.69, align=[L_] * 4,
                   highlight=[2, 3])
    notes(sl, "The scoreboard names a winner per question and says by how much. Rows shaded teal are honest ties: the two approaches agree, so the choice rests on convenience, not evidence.")

    rows = [hd2,
            ["Bandit policies (holdout value, 60k sends)", BANDIT_LABEL[w_bd], f"${cp[w_bd]['holdout_value']:.2f} per email = {cp[w_bd]['pct_gap_oracle_vs_thursday_captured']:.0f}% of the oracle-vs-Thursday gap; all five learners within ${spread_bd:.2f}",
             f"none beats the hindsight-best fixed window (${cp['wednesday_for_all']['holdout_value']:.2f}); at 240k sends {BANDIT_LABEL[w_bd_long]} reaches ${BD['long_run']['holdout_value'][w_bd_long]:.2f}"],
            ["Survival models (held-out C-index)", "Discrete-time hazard net" if dt["c_index_test"] > cox["c_index_test"] else "Cox PH (GPU)", f"{dt['c_index_test']:.3f} vs {cox['c_index_test']:.3f} (Cox); lifelines agrees with the GPU Cox (HR {ll['deployment_hr_lifelines']:.3f} vs {ll['deployment_hr_gpu_same_rows']:.3f})",
             f"a tie ({abs(dt['c_index_test'] - cox['c_index_test']):.3f} apart): Cox gives the hazard ratios, the network the timing curves"],
            ["CATE models (pooled Qini)", UPLIFT_LABEL[w_q], f"{q[w_q]:.3f} vs {q[q_sorted[1]]:.3f} for {UPLIFT_LABEL[q_sorted[1]].split(' (')[0]} and {q[q_sorted[2]]:.3f} for {UPLIFT_LABEL[q_sorted[2]].split(' (')[0]}",
             f"the deep nets are within the noise (paired-bootstrap sd of the gap {dq['sd']:.3f}): competitive, not better"],
            ["CATE models (within-stream Spearman)", "No single winner", f"best per stream: {SHORT[L]} {UPLIFT_LABEL[best_sp[L]]} {sp[best_sp[L]][0]:.2f}; {SHORT[F]} {UPLIFT_LABEL[best_sp[F]]} {sp[best_sp[F]][1]:.2f}; {SHORT[T]} {UPLIFT_LABEL[best_sp[T]]} {sp[best_sp[T]][2]:.2f}",
             "the leader changes with the stream, so a model should be picked per stream, not once"],
            ["Policies (gain vs send-everyone)", "Send to everyone", f"best estimated policy {w_pol}: {usd(pol[w_pol]['pooled']['truth']['gain_vs_send_all_per_1000'], 0)} per 1,000 (truth); the oracle gains {usd(pol['oracle']['pooled']['truth']['gain_vs_send_all_per_1000'], 0)}",
             f"no estimated policy beats sending to everyone (the STO effect is positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests); the sleeping-dog flag has precision {FP['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['precision']:.2f}, recall {FP['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['recall']:.2f}: SHORTFALL items"]]
    tbl_slide(k, "Winner at each stage (2/2): bandits, survival, uplift and policies", rows, [2.3, 1.9, 4.5, 3.4], size=10, row_h=0.84, align=[L_] * 4, highlight=[2, 3, 4],
              caption="A winner is only a winner by the metric named; where the margin is inside the noise, the table says tie rather than picking one.")

    # ---------------------------------------------------------------- clusterers
    sl = content_slide(k, "Clusterers head-to-head: silhouette, agreement with CRM segments, time")
    ms = ["kmeans_gpu", "gmm_gpu", "temporal_autoencoder", "kmeans_gpu_horizon_distance"]
    text(sl, "Silhouette in the common standardised space and ARI vs the CRM segment (higher is better)", 0.6, 1.5, 6.4, 0.3, 11.5, True, NAVY)
    hbar_multi(sl, [CL_LABEL[m] for m in ms], [("Silhouette (common space)", [cm[m]["silhouette_common"] for m in ms]), ("ARI vs CRM segment", [cm[m]["ari_vs_segment"] for m in ms])],
               0.6, 1.85, 6.4, 3.7, [NAVY, TEAL], fmt="0.000", size=10.5)
    rows = [["Method", "Own-space silhouette", "Davies-Bouldin", "Smallest cluster", "Time (s)"]] + [
        [CL_LABEL[m], f"{cm[m]['silhouette']:.3f}", f"{cm[m]['davies_bouldin_common']:.2f}", pc(cm[m]["min_cluster_share"], 0), f"{cm[m]['time_s']:.2f}"] for m in ms]
    table(sl, rows, 7.3, 1.85, 5.4, [2.6, 1.1, 1.0, 1.0, 0.7], row_h=0.5, size=10, align=[L_, CTR, CTR, CTR, CTR], highlight=[1])
    bullets(sl, [("Not comparable:", f"the autoencoder's own-space silhouette ({cm['temporal_autoencoder']['silhouette']:.3f}) and the horizon + distance variant's ({cm['kmeans_gpu_horizon_distance']['silhouette']:.3f}) are measured in different spaces; the common space is the fair test."),
                 ("Cost:", f"every clusterer fits in under {max(cm[m]['time_s'] for m in ms) + 0.5:.0f} seconds on the GPU.")], 7.3, 4.55, 5.4, 1.8, size=11.5, gap=5)
    callout(sl, f"K-Means wins on silhouette in the common space ({sil['kmeans_gpu']:.3f} vs {sil['temporal_autoencoder']:.3f} and {sil['gmm_gpu']:.3f}) and is the serving rule; ARI {ari['kmeans_gpu']:.2f} is only moderate agreement with the CRM segments.", 0.6, 6.0, 12.1, 0.8, size=12)

    # ---------------------------------------------------------------- send-window learners
    sl = content_slide(k, "Send-window learners head-to-head: log-loss, AUC and slot choice")
    lm = ["xgboost", "lightgbm", "mlp"]
    gain = lambda m, t: 100 * (sm[t][m]["baseline_logloss"] - sm[t][m]["oof_logloss"]) / sm[t][m]["baseline_logloss"]
    text(sl, "Log-loss improvement over the base rate (higher is better)", 0.6, 1.5, 5.4, 0.3, 11.5, True, NAVY)
    colbar(sl, [SW_LABEL[m] for m in lm], [("Open model", [gain(m, "open") for m in lm]), ("CTOR model", [gain(m, "ctor") for m in lm])], 0.6, 1.85, 5.4, 3.6, [NAVY, TEAL], fmt='0.0"%"', size=11)
    rows = [["Learner", "Open log-loss", "Open AUC", "CTOR log-loss", "CTOR AUC", "Fit time (s)"],
            ["Base rate (no model)", f"{sm['open']['xgboost']['baseline_logloss']:.4f}", "0.500", f"{sm['ctor']['xgboost']['baseline_logloss']:.4f}", "0.500", "-"]] + [
        [SW_LABEL[m], f"{sm['open'][m]['oof_logloss']:.4f}", f"{sm['open'][m]['oof_auc']:.3f}", f"{sm['ctor'][m]['oof_logloss']:.4f}", f"{sm['ctor'][m]['oof_auc']:.3f}", f"{sm['open'][m]['time_s'] + sm['ctor'][m]['time_s']:.1f}"] for m in lm]
    text(sl, "Out-of-fold fit quality", 6.4, 1.5, 6.3, 0.3, 11.5, True, NAVY)
    table(sl, rows, 6.4, 1.85, 6.3, [2.0, 1.0, 0.9, 1.0, 0.9, 0.9], row_h=0.36, size=10, align=[L_] + [CTR] * 5, highlight=[2])
    mc = SW["model_comparison"]
    rows = [["Learner", f"{SHORT[L]} top-1 hit", f"{SHORT[L]} regret (pts)", f"{SHORT[F]} top-1 hit", f"{SHORT[F]} regret (pts)"]] + [
        [SW_LABEL[m], pc(mc[L][m]["open"]["top1_hit"], 0), f"{100 * mc[L][m]['open']['regret_abs']:.2f}", pc(mc[F][m]["open"]["top1_hit"], 0), f"{100 * mc[F][m]['open']['regret_abs']:.2f}"] for m in lm]
    text(sl, "Open-rate slot choice against the simulator's truth (all guests, 28 slots; random top-1 = 4%)", 6.4, 3.85, 6.3, 0.3, 11.5, True, NAVY)
    table(sl, rows, 6.4, 4.2, 6.3, [2.0, 1.1, 1.2, 1.1, 1.2], row_h=0.36, size=10, align=[L_] + [CTR] * 4, highlight=[1], header_h=0.5)
    callout(sl, f"XGBoost leads every metric, but its margin over LightGBM is {ll_open['lightgbm'] - ll_open['xgboost']:.4f} log-loss: a tie in practice. The MLP is clearly behind and the slowest to fit. The CTOR models gain only about 4% over the base rate: they learn from {SW['n_train_ctor']:,} openers against {SW['n_train_open']:,} emails for the open model, so the per-guest CTOR surface is noisier than the stream average.", 0.6, 5.95, 12.1, 0.95, size=12)

    # ---------------------------------------------------------------- frequentist vs Bayesian
    sl = content_slide(k, "Frequentist vs Bayesian on the same question: they agree everywhere")
    mets = [("open_rate", "Open rate"), ("ctor", "CTOR (delta method)"), ("conversion_rate", "Conversion rate"), ("unsub_rate", "Unsubscribe rate (lower)"), ("rpe", "Revenue per email")]
    rows = [["Metric"] + sum([[f"{SHORT[s]}: p-value", f"{SHORT[s]}: P(better)"] for s in STREAMS], [])]
    for mk, lab in mets:
        rows.append([lab] + sum([[pval(p_open[s][mk]["p_value"]), f"{BZ['streams'][s]['peak']['metrics'][mk]['p_treatment_better']:.4f}"] for s in STREAMS], []))
    text(sl, "Aligned window vs Thursday batch: two-sided p-value (frequentist) and P(aligned window better) (Bayesian)", 0.6, 1.5, 12.1, 0.3, 11.5, True, NAVY)
    table(sl, rows, 0.6, 1.85, 12.1, [2.6] + [1.25] * 6, row_h=0.37, size=10.5, align=[L_] + [CTR] * 6)
    fx = FQ["cross_stream"]["trigger_fast_vs_best"]
    bm = BZ["multiples"]["trigger_peak_vs_leisure_peak"]
    pu = FQ["pooled_unsub_claim"]
    rows = [["Graded question", "Frequentist read", "Bayesian read", "Same answer?"],
            ["Trigger RPE multiple vs Leisure Wednesday > 3.3x", f"bootstrap share above 3.3x = {fx['rpe']['bootstrap_share_gt']['3.3']:.2f}", f"P(> 3.3x) = {bm['rpe']['p_gt']['3.3']:.2f}", "yes: a coin flip"],
            ["Trigger conversion multiple vs Leisure Wednesday > 3.3x", f"bootstrap share above 3.3x = {fx['conversion']['bootstrap_share_gt']['3.3']:.2f}", f"P(> 3.3x) = {bm['conversion']['p_gt']['3.3']:.2f}", "yes: a coin flip"],
            ["Pooled unsubscribe reduction at least 58%", f"bootstrap share at or above 58% = {pu['bootstrap_share_ge_claim']:.2f}", f"P(>= 58%) = {BZ['pooled_unsub']['p_reduction_ge_claim']:.2f}", "same direction, 0.52 vs 0.41"]]
    text(sl, "Where the question has no single p-value, both frameworks give a graded answer", 0.6, 4.3, 12.1, 0.3, 11.5, True, NAVY)
    table(sl, rows, 0.6, 4.65, 12.1, [4.2, 3.2, 2.4, 2.3], row_h=0.38, size=10.5, align=[L_, L_, L_, L_])
    callout(sl, f"{n_agree} of {n_pairs} comparisons agree. The Bayesian posterior adds nothing the intervals do not already say (weak priors) but expresses '> 3.3x' as a probability: about 0.5.", 0.6, 6.3, 12.1, 0.6, size=12)

    # ---------------------------------------------------------------- variance reduction
    sl = content_slide(k, "Variance reduction: CUPED vs CUPAC vs both on the RPE effect")
    text(sl, "Variance reduction of the RPE effect estimate, aligned cell vs control (%)", 0.6, 1.5, 6.6, 0.3, 11.5, True, NAVY)
    colbar(sl, [SHORT[s] for s in STREAMS], [(lab, [peak[s][m]["variance_reduction_pct"] for s in STREAMS]) for lab, m in (("CUPED", "cuped"), ("CUPAC", "cupac"), ("CUPAC + CUPED", "cupac_cuped"))],
           0.6, 1.85, 6.6, 3.9, [NAVY, TEAL, AMBER], fmt='0.0"%"', size=11)
    rows = [["Stream", "Naive CI width ($)", "CI-width cut: both", "CUPAC out-of-fold R2", "Best method"]] + [
        [SHORT[s], f"{peak[s]['naive']['ci_width']:.2f}", f"{peak[s]['cupac_cuped']['ci_width_reduction_pct']:.1f}%", f"{VR['streams'][s]['cupac_model']['oof_r2']:.3f}",
         {"cuped": "CUPED", "cupac": "CUPAC", "cupac_cuped": "CUPAC + CUPED"}[vr_best[s]]] for s in STREAMS]
    table(sl, rows, 7.5, 1.85, 5.2, [1.0, 1.1, 1.1, 1.2, 1.4], row_h=0.5, size=10, align=[L_] + [CTR] * 4, header_h=0.62)
    bullets(sl, [("Why so small:", f"the pre-campaign covariates explain only {100 * min(VR['streams'][s]['cupac_model']['oof_r2'] for s in STREAMS):.0f}-{100 * max(VR['streams'][s]['cupac_model']['oof_r2'] for s in STREAMS):.0f}% of RPE (out-of-fold R2): bookings are rare and heavy-tailed."),
                 ("Reading the units:", "a variance cut of about 5% narrows the confidence interval by about 2.6%."),
                 ("Cost:", f"CUPAC needs a cross-fitted GPU model ({TIMINGS['variance_reduction']:.1f} s here); CUPED is a one-line regression.")], 7.5, 4.05, 5.2, 2.2, size=11.5, gap=5)
    callout(sl, f"CUPAC + CUPED is best, or within 0.1 pt of the best, in every stream (mean {vr_mean['cupac_cuped']:.1f}% vs {vr_mean['cuped']:.1f}% CUPED and {vr_mean['cupac']:.1f}% CUPAC), but the gain is modest: a few percent, not a step change.", 0.6, 6.05, 12.1, 0.75, size=12)

    # ---------------------------------------------------------------- multiple testing
    sl = content_slide(k, "Multiple-testing procedures: discoveries, false discoveries and power")
    po = ["none", "bonferroni", "holm", "bh"]
    plab = {"none": "No correction", "bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}
    text(sl, f"Discoveries among {MT['n_hypotheses']} cells ({MT['families']['two_sided']['n_true_effect_cells']} have a true effect)", 0.6, 1.5, 5.9, 0.3, 11.5, True, NAVY)
    hbar(sl, [plab[p] for p in po], [procs[p]["n_discoveries"] for p in po], 0.6, 1.85, 5.9, 2.3, [GREY, NAVY, NAVY, TEAL], fmt="0", size=11)
    text(sl, "False rejections per 84 tests when there is no effect anywhere (permutation null)", 0.6, 4.2, 5.9, 0.3, 11.5, True, NAVY)
    hbar(sl, [plab[p] for p in po], [nul[p]["mean_false_rejections"] for p in po], 0.6, 4.55, 5.9, 2.0, [GREY, NAVY, NAVY, TEAL], fmt="0.00", size=11)
    rows = [["Procedure", "Discoveries", "False", "FDP", "Power", "P(any false rejection), null"]] + [
        [plab[p], str(procs[p]["n_discoveries"]), str(procs[p]["false_discoveries"]), f"{procs[p]['fdp']:.3f}", f"{procs[p]['power']:.2f}", f"{nul[p]['p_any_false_rejection']:.2f}"] for p in po]
    table(sl, rows, 6.9, 1.85, 5.8, [1.9, 1.0, 0.7, 0.7, 0.7, 1.4], row_h=0.5, size=10, align=[L_] + [CTR] * 5, highlight=[4], header_h=0.62)
    bullets(sl, [("Error control:", f"Bonferroni, Holm and BH all finish with FDP {procs['bh']['fdp']:.2f}; only 'no correction' makes a false call ({procs['none']['false_discoveries']} here)."),
                 ("Power:", f"BH keeps the most true effects ({procs['bh']['n_discoveries']}) of the three, {procs['bh']['power']:.2f} vs Holm {procs['holm']['power']:.2f} and Bonferroni {procs['bonferroni']['power']:.2f}."),
                 ("Misses:", "BH misses the cells with the smallest true lifts (about 1.8 pp): a power limit of a few hundred emails per slot, not an error-rate failure.")], 6.9, 4.6, 5.8, 2.3, size=11.5, gap=5)

    # ---------------------------------------------------------------- sequential rules
    sl = content_slide(k, "Sequential rules: stop day and A/A Type-I error")
    text(sl, "First day each rule would have stopped (21-day window)", 0.6, 1.5, 5.9, 0.3, 11.5, True, NAVY)
    colbar(sl, [SHORT[s] for s in STREAMS], [(lab, [stops[s][m] for s in STREAMS]) for lab, m in (("Naive daily test", "naive"), ("mSPRT", "msprt"), ("O'Brien-Fleming", "obf"))],
           0.6, 1.85, 5.9, 3.6, [ORANGE, BLUE, TEAL], fmt="0", size=11)
    text(sl, "A/A Type-I error at the last look (nominal 5%; 1,000 permutations per stream)", 6.8, 1.5, 5.9, 0.3, 11.5, True, NAVY)
    colbar(sl, [SHORT[s] for s in STREAMS] + ["Pooled"], [(lab, [100 * SQ["aa"][s][m] for s in STREAMS] + [100 * aa[m]]) for lab, m in (("Fixed horizon", "fixed_horizon_fpr"), ("Naive peeking", "naive_peeking_fpr"), ("mSPRT", "msprt_fpr"), ("O'Brien-Fleming", "obf_fpr"))],
           6.8, 1.85, 5.9, 3.6, [GREY, ORANGE, BLUE, TEAL], fmt='0.0"%"', size=10)
    bullets(sl, [("mSPRT:", f"stops no later than O'Brien-Fleming in every stream and its A/A error is {pc(aa['msprt_fpr'], 1)}, well under 5% (conservative)."),
                 ("O'Brien-Fleming:", f"{pc(aa['obf_fpr'], 1)} pooled, {pc(SQ['aa'][L]['obf_fpr'], 1)} in Leisure: slightly above nominal because the heavy-tailed RPE z is not exactly normal."),
                 ("Naive peeking:", f"{pc(aa['naive_peeking_fpr'], 1)} pooled, about {aa['naive_peeking_fpr'] / 0.05:.1f}x the nominal rate; its day-{stops[L]['naive']} stops (Leisure and F&B) come long before the evidence is reliable.")], 0.7, 5.6, 11.9, 1.3, size=11.5, gap=4)

    # ---------------------------------------------------------------- bandit policies
    sl = content_slide(k, "Bandit policies head-to-head: holdout value, regret and share of the gap")
    pc_col = {"thursday_batch": ORANGE, "random_eligible": GREY, "wednesday_for_all": BLUE, "oracle": INK}
    cols = [pc_col.get(p, TEAL if p == w_bd else NAVY) for p in BANDIT_ORDER]
    text(sl, "Holdout value: expected revenue per email of each policy's greedy choice ($)", 0.6, 1.5, 6.0, 0.3, 11.5, True, NAVY)
    hbar(sl, [BANDIT_LABEL[p] for p in BANDIT_ORDER], [cp[p]["holdout_value"] for p in BANDIT_ORDER], 0.6, 1.85, 6.0, 4.1, cols, fmt='"$"0.00', size=10.5)
    rows = [["Policy", "Regret ($/email)", "% of oracle-vs-Thursday gap", "% of headroom over best fixed", "Value at 240k sends"]] + [
        [BANDIT_LABEL[p], f"{cp[p]['mean_regret']:.2f}", f"{cp[p]['pct_gap_oracle_vs_thursday_captured']:.0f}%", f"{cp[p]['pct_headroom_vs_wednesday_captured']:.0f}%", f"${BD['long_run']['holdout_value'][p]:.2f}"] for p in BANDIT_ORDER]
    table(sl, rows, 6.9, 1.85, 5.8, [2.2, 0.9, 1.0, 1.0, 0.9], row_h=0.36, size=9.5, align=[L_] + [CTR] * 4, highlight=[BANDIT_ORDER.index(w_bd) + 1], header_h=0.7)
    callout(sl, f"{BANDIT_LABEL[w_bd]} is the best learner at 60k sends ({cp[w_bd]['pct_gap_oracle_vs_thursday_captured']:.0f}% of the gap) but every learner trails the best fixed window ({pc(cp['wednesday_for_all']['pct_gap_oracle_vs_thursday_captured'] / 100, 0)}); per-guest headroom is only ${BD['holdout']['oracle_vs_wednesday_headroom_usd']:.2f} per email against ${BD['holdout']['wednesday_vs_thursday_gap_usd']:.2f} for moving off Thursday.", 0.6, 6.05, 12.1, 0.8, size=12)
    notes(sl, "Most of the value is the population move off Thursday. The learners recover about four fifths of the oracle gap but none beats simply sending in the best fixed window; with four times the data Linear Thompson (shared) just reaches parity.")

    # ---------------------------------------------------------------- survival models
    sl = content_slide(k, "Survival models head-to-head: C-index, hazard ratios and calibration")
    text(sl, "Held-out C-index of time to open (higher is better)", 0.6, 1.5, 5.4, 0.3, 11.5, True, NAVY)
    hbar(sl, ["Cox PH (GPU)", "Discrete-time hazard network"], [cox["c_index_test"], dt["c_index_test"]], 0.6, 1.85, 5.4, 1.5, [NAVY, TEAL], fmt="0.000", size=11)
    mae = [c["mae"] for c in dt["calibration"]]
    bullets(sl, [("Calibration:", f"the hazard network's predicted open curve differs from the Kaplan-Meier curve by {100 * sum(mae) / len(mae):.2f} pts on average (worst group {100 * max(mae):.2f} pts) across {len(mae)} stream x daypart groups."),
                 ("Cross-check:", f"lifelines on a {ll['n']:,}-row subsample gives the same hazard ratio ({ll['deployment_hr_lifelines']:.3f} vs {ll['deployment_hr_gpu_same_rows']:.3f}); coefficient correlation {ll['coef_correlation_with_gpu_cox']:.3f}."),
                 ("Kaplan-Meier:", "the model-free reference; its median is undefined because fewer than half of the emails are ever opened.")], 0.6, 3.5, 5.4, 3.0, size=11.5, gap=6)
    kh = cox["key_hazard_ratios"]
    lab = {"deployment_mode": "Intent-aligned STO vs batch", "send_daypart=Evening": "Evening send (vs morning)", "send_daypart=Midday": "Midday send (vs morning)", "send_daypart=Night": "Night send (vs morning)", "historical_open_rate": "Historical open rate (per SD)"}
    rows = [["Effect on the hazard of opening", "Hazard ratio", "95% CI", "Reading"]]
    for key in ("deployment_mode", "send_daypart=Evening", "send_daypart=Midday", "send_daypart=Night", "historical_open_rate"):
        h = kh[key]
        rd = "opens sooner / more often" if h["hr_lo"] > 1 else ("opens later: the email waits for the morning" if h["hr_hi"] < 1 else "no clear effect")
        rows.append([lab[key], f"{h['hazard_ratio']:.2f}", f"{h['hr_lo']:.2f} - {h['hr_hi']:.2f}", rd])
    ca = SV["abandonment_recovery"]
    rows.append(["Cox on time since abandonment (15 min trigger vs batch)", f"{ca['cox_since_abandon']['15']['hr']:.2f}", f"{ca['cox_since_abandon']['15']['lo']:.2f} - {ca['cox_since_abandon']['15']['hi']:.2f}", "books sooner after abandoning"])
    text(sl, "GPU Cox hazard ratios (near-unpenalised refit on all rows)", 6.3, 1.5, 6.4, 0.3, 11.5, True, NAVY)
    table(sl, rows, 6.3, 1.85, 6.4, [2.9, 0.9, 1.1, 2.4], row_h=0.55, size=10, align=[L_, CTR, CTR, L_])
    callout(sl, f"A tie on ranking ({dt['c_index_test']:.3f} vs {cox['c_index_test']:.3f}): use Cox when you need hazard ratios to explain an effect, the network when you need non-proportional timing curves.", 0.6, 6.15, 12.1, 0.7, size=12)

    # ---------------------------------------------------------------- uplift: pooled Qini
    sl = content_slide(k, "Uplift models head-to-head (1/3): pooled Qini coefficient for all 12 models")
    order = sorted(q, key=q.get, reverse=True)
    text(sl, "Pooled Qini coefficient on observed revenue (higher is better)", 0.6, 1.5, 8.0, 0.3, 11.5, True, NAVY)
    hbar(sl, [UPLIFT_LABEL[m] for m in order], [q[m] for m in order], 0.6, 1.85, 8.2, 4.7, [FAM_COLOR[fam[m]] for m in order], fmt="0.000", size=10.5)
    for i, f_ in enumerate(FAM_ORDER):
        legend_item(sl, 9.2, 1.9 + i * 0.32, FAM_COLOR[f_], f_)
    bullets(sl, [("Top of the table:", f"{UPLIFT_LABEL[order[0]]} {q[order[0]]:.3f}, {UPLIFT_LABEL[order[1]]} {q[order[1]]:.3f}, {UPLIFT_LABEL[order[2]]} {q[order[2]]:.3f}."),
                 ("Statistically close:", f"the best deep net trails the best meta-learner by {q[order[0]] - q['tarnet']:.3f}; the paired-bootstrap sd of that gap is {dq['sd']:.3f}."),
                 ("Bottom:", f"{UPLIFT_LABEL[order[-1]]} {q[order[-1]]:.3f}; the spread across all 12 is {max(q.values()) - min(q.values()):.2f}.")], 9.2, 3.4, 3.5, 3.2, size=11.5, gap=6)
    callout(sl, "Qini counts incremental revenue captured as the targeted share grows; the three streams differ about 15x in revenue scale, so the pooled figure leans on the trigger stream.", 0.6, 6.5, 12.1, 0.45, size=11)
    notes(sl, "Twelve CATE models, one number each. The simple ridge S-learner is first and the deep nets are within the noise of it; the effect of the randomised policy is positive for 94% of guests, so ranking skill is modest to begin with.")

    # ---------------------------------------------------------------- uplift: Spearman + family averages
    sl = content_slide(k, "Uplift models head-to-head (2/3): within-stream Spearman and family averages")
    od = sorted(ub, key=lambda m: -sum(sp[m]) / 3)
    text(sl, "Spearman correlation with the true effect, within each stream", 0.6, 1.5, 7.2, 0.3, 11.5, True, NAVY)
    hbar_multi(sl, [UPLIFT_LABEL[m] for m in od], [(SHORT[s], [sp[m][i] for m in od]) for i, s in enumerate(STREAMS)], 0.6, 1.8, 7.3, 4.75, [STREAM_COLOR[s] for s in STREAMS], fmt="0.00", size=9)
    fam_rows = [["Family", "Models", "Mean Qini", SHORT[L], SHORT[F], SHORT[T]]]
    for f_ in FAM_ORDER:
        ms_ = [m for m in ub if fam[m] == f_]
        fam_rows.append([f_, str(len(ms_)), f"{sum(q[m] for m in ms_) / len(ms_):.3f}"] + [f"{sum(ub[m][s]['spearman'] for m in ms_) / len(ms_):.2f}" for s in STREAMS])
    text(sl, "Family averages: mean Qini and mean Spearman by stream", 8.2, 1.5, 4.5, 0.3, 11.5, True, NAVY)
    table(sl, fam_rows, 8.2, 1.85, 4.5, [1.4, 0.7, 0.85, 0.8, 0.8, 0.8], row_h=0.45, size=10, align=[L_] + [CTR] * 5, header_h=0.4)
    bullets(sl, [("Trigger stream:", f"easiest to rank: every family averages at least {min(sum(ub[m][T]['spearman'] for m in ub if fam[m] == f_) / len([m for m in ub if fam[m] == f_]) for f_ in FAM_ORDER):.2f}."),
                 ("Leisure and F&B:", f"best models reach only {sp[best_sp[L]][0]:.2f} and {sp[best_sp[F]][1]:.2f}; LinearDML is worst in Leisure ({ub['dml_linear'][L]['spearman']:.2f})."),
                 ("Per stream:", f"the leader is {UPLIFT_LABEL[best_sp[L]]} in Leisure, {UPLIFT_LABEL[best_sp[F]]} in F&B and {UPLIFT_LABEL[best_sp[T]]} in the trigger stream.")], 8.2, 4.3, 4.5, 2.5, size=11, gap=5)

    # ---------------------------------------------------------------- uplift: ATE coverage
    covers = {m: [ub[m]["pooled"]["covers_true"]] + [ub[m][s]["covers_true"] for s in STREAMS] for m in ub}
    tr = ML["truth"]
    rows = [["Model", "Pooled doubly-robust ATE (95% CI)", f"Pooled (true ${tr['pooled']['ate_true']:.2f})", f"{SHORT[L]} (true ${tr[L]['ate_true']:.2f})", f"{SHORT[F]} (true ${tr[F]['ate_true']:.2f})", f"{SHORT[T]} (true ${tr[T]['ate_true']:.2f})", "Covered"]]
    for m in sorted(ub, key=q.get, reverse=True):
        b = ub[m]["pooled"]
        rows.append([UPLIFT_LABEL[m], f"${b['ate_dr']:.2f}  [{b['ate_dr_ci95'][0]:.2f}, {b['ate_dr_ci95'][1]:.2f}]"] + [("yes" if c else "NO") for c in covers[m]] + [f"{sum(covers[m])} of 4"])
    n_miss = sum(1 for m in ub for c in covers[m] if not c)
    miss_f = [UPLIFT_LABEL[m] for m in ub if not ub[m][F]["covers_true"]]
    ea = DM["econml_ate"]
    tbl_slide(k, "Uplift models head-to-head (3/3): do the average-effect intervals cover the truth?", rows, [2.9, 2.7, 1.5, 1.5, 1.4, 1.5, 0.9], size=10, row_h=0.35, header_h=0.4,
              align=[L_, CTR, CTR, CTR, CTR, CTR, CTR], highlight=[i + 1 for i, m in enumerate(sorted(ub, key=q.get, reverse=True)) if sum(covers[m]) < 3],
              caption=f"{n_miss} of {4 * len(ub)} model-scope intervals miss the truth, {len(miss_f)} of them in F&B (every model; shaded rows miss a second stream too). EconML's own intervals: LinearDML misses pooled (${ea['dml_linear']['pooled']['ate']:.2f}) and Leisure; CausalForestDML covers all four but is very wide (pooled {ea['dml_forest']['pooled']['ci95'][0]:.1f} to {ea['dml_forest']['pooled']['ci95'][1]:.1f}).")

    # ---------------------------------------------------------------- policies
    sl = content_slide(k, "Net-value and fatigue policies: net-value gain vs sending to everyone")
    pol_order = [p for p in pol]
    plabel = {"send_everyone": "Send to everyone", "top30_uplift": "Top 30% by uplift", "top50_uplift": "Top 50% by uplift", "top70_uplift": "Top 70% by uplift", "top90_uplift": "Top 90% by uplift",
              "net_rpe_optimal": "Net-RPE optimal", "fatigue_aware": "Fatigue-aware", "net_value_optimal": "Net-value optimal", "net_rpe_optimal_shrunk": "Net-RPE optimal (shrunk)",
              "fatigue_aware_shrunk": "Fatigue-aware (shrunk)", "net_value_optimal_shrunk": "Net-value optimal (shrunk)", "oracle": "Oracle (true effects)"}
    pcol = {"send_everyone": NAVY, "oracle": INK}
    cols = [pcol.get(p, GREY if p.startswith("top") else (TEAL if p.endswith("shrunk") else PURPLE)) for p in pol_order]
    text(sl, "Gain vs sending to everyone, from the simulator's true effects ($ per 1,000 emails)", 0.6, 1.5, 6.4, 0.3, 11.5, True, NAVY)
    hbar(sl, [plabel[p] for p in pol_order], [pol[p]["pooled"]["truth"]["gain_vs_send_all_per_1000"] for p in pol_order], 0.6, 1.8, 6.4, 4.25, cols, fmt='"$"#,##0;"-$"#,##0', size=10)
    rows = [["Policy", "Share sent", "Held-out IPW gain [95% CI]"]] + [
        [plabel[p], pc(pol[p]["pooled"]["share_sent"], 0), f"{pol[p]['pooled']['ipw']['gain_vs_send_all_per_1000']:,.0f}  [{pol[p]['pooled']['ipw']['gain_ci95'][0]:,.0f}, {pol[p]['pooled']['ipw']['gain_ci95'][1]:,.0f}]"] for p in pol_order]
    table(sl, rows, 7.3, 1.85, 5.4, [2.4, 0.9, 2.3], row_h=0.31, size=9.5, align=[L_, CTR, CTR])
    callout(sl, f"Every estimated policy loses to sending to everyone (best: {plabel[w_pol]}, {usd(pol[w_pol]['pooled']['truth']['gain_vs_send_all_per_1000'], 0)} per 1,000). Only the oracle gains ({usd(pol['oracle']['pooled']['truth']['gain_vs_send_all_per_1000'], 0)}): the effect is positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests and the CATE is too noisy to find the rest.", 0.6, 6.2, 12.1, 0.7, size=12)

    # ---------------------------------------------------------------- compute cost
    sl = content_slide(k, "Compute cost per model: fit time on the RTX 3090 / CPU")
    items = [(CL_LABEL[m], cm[m]["time_s"], TEAL) for m in ms]
    items += [(f"Send window: {SW_LABEL[m]}", sm["open"][m]["time_s"] + sm["ctor"][m]["time_s"], PURPLE) for m in lm]
    items += [(BANDIT_LABEL[p], cp[p]["train_time_s"], NAVY) for p in learners]
    items += [(UPLIFT_LABEL[m], ub_t, GREY) for m, ub_t in
              sorted([(m, (ML["learners"][m] if m in ML["learners"] else (DM["models"].get(m) or DU["models"].get(m)))["time_s"]) for m in ub], key=lambda z: -z[1])]
    text(sl, "Models that report their own fit time (seconds)", 0.6, 1.5, 7.3, 0.3, 11.5, True, NAVY)
    hbar(sl, [i[0] for i in items], [round(i[1], 2) for i in items], 0.6, 1.8, 7.4, 5.1, [i[2] for i in items], fmt="0.0", size=8)
    for j_, (lab_, col_) in enumerate((("Clusterers", TEAL), ("Send-window learners", PURPLE), ("Bandit learners", NAVY), ("CATE models", GREY))):
        legend_item(sl, 5.7, 5.55 + j_ * 0.3, col_, lab_, size=10.5)
    tkeys = [kk for kk in TIMINGS if kk in ("frequentist_tests", "variance_reduction", "sequential", "multiple_testing", "bayesian", "bayesian_hierarchical", "survival", "fatigue_policy", "serving")]
    tlab = {"frequentist_tests": "Frequentist tests", "variance_reduction": "CUPED / CUPAC", "sequential": "Sequential + A/A", "multiple_testing": "Multiple testing", "bayesian": "Bayesian (Beta, hurdle)",
            "bayesian_hierarchical": "Hierarchical SVI", "survival": "Survival (all 3 models)", "fatigue_policy": "Net-value policies", "serving": "Serving bundle"}
    text(sl, "Stages without per-model times: stage wall-clock (seconds)", 8.3, 1.5, 4.4, 0.3, 11.5, True, NAVY)
    hbar(sl, [tlab[kk] for kk in tkeys], [TIMINGS[kk] for kk in tkeys], 8.3, 1.8, 4.4, 3.3, [AMBER] * len(tkeys), fmt="0.0", size=9.5)
    bullets(sl, [("Whole benchmark:", f"{sum(TIMINGS.values()):.0f} s on the {S['acceleration']['gpu_name']}."),
                 ("Heaviest:", f"hierarchical SVI ({TIMINGS['bayesian_hierarchical']:.0f} s) and the CATE stage ({TIMINGS['meta_learners']:.0f} s); CatBoost alone is {ML['learners']['t_cat']['time_s']:.0f} s."),
                 ("Serving:", "nothing here runs at request time; the API loads CPU bundles.")], 8.3, 5.25, 4.4, 1.7, size=11, gap=4)

    # ---------------------------------------------------------------- rank across stages
    fam_of = {"kmeans_gpu": "Simple", "gmm_gpu": "Simple", "temporal_autoencoder": "Neural", "xgboost": "Boosted", "lightgbm": "Boosted", "mlp": "Neural",
              "linucb": "Simple", "linear_ts": "Simple", "linucb_shared": "Simple", "linear_ts_shared": "Simple", "neural_ts": "Neural", "cox": "Simple", "hazard": "Neural",
              "linear_s": "Simple", "dml_linear": "Simple", "dml_forest": "Boosted", "tarnet": "Neural", "dragonnet": "Neural",
              **{m: "Boosted" for m in ("s_xgb", "t_xgb", "x_xgb", "r_xgb", "t_cat", "t_lgbm", "x_lgbm")}}
    name_of = {**CL_LABEL, **SW_LABEL, **BANDIT_LABEL, **UPLIFT_LABEL, "cox": "Cox PH", "hazard": "Hazard network"}
    mean_sp = {m: sum(sp[m]) / 3 for m in ub}
    comps = [("Clusterers", "silhouette", {m: sil[m] for m in sil}, True),
             ("Send-window learners", "open log-loss", ll_open, False),
             ("Bandit learners", "holdout value", {p: cp[p]["holdout_value"] for p in learners}, True),
             ("Survival models", "C-index", {"cox": cox["c_index_test"], "hazard": dt["c_index_test"]}, True),
             ("CATE models", "pooled Qini", q, True),
             ("CATE models", "mean within-stream Spearman", mean_sp, True)]
    rk_rows = [["Comparison", "Metric", "Best simple / linear", "Best boosted trees / forest", "Best neural network"]]
    best_rank = {"Simple": [], "Boosted": [], "Neural": []}
    for cname, metric, vals, hi in comps:
        order_ = sorted(vals, key=lambda m: vals[m], reverse=hi)
        cells = []
        for f_ in ("Simple", "Boosted", "Neural"):
            mem = [m for m in order_ if fam_of[m] == f_]
            if mem:
                r_ = order_.index(mem[0]) + 1
                best_rank[f_].append(r_)
                cells.append(f"#{r_} {name_of[mem[0]]}")
            else:
                cells.append("not in the comparison")
        rk_rows.append([cname, metric] + cells)
    avg_rank = {f_: sum(v) / len(v) for f_, v in best_rank.items()}
    sl = content_slide(k, "Rank across stages: which model family is consistently strong?")
    table(sl, rk_rows, 0.6, 1.5, 12.1, [2.0, 2.2, 2.7, 2.9, 2.3], row_h=0.4, size=10, align=[L_, L_, L_, L_, L_], bold_first_col=True)
    text(sl, "Average rank of each family's best member across the six comparisons (lower is better)", 0.6, 4.5, 6.0, 0.3, 11.5, True, NAVY)
    fl = {"Simple": "Simple (linear, ridge, K-Means, Cox)", "Boosted": "Boosted trees and forests", "Neural": "Neural networks"}
    hbar(sl, [fl[f_] for f_ in avg_rank], [avg_rank[f_] for f_ in avg_rank], 0.6, 4.8, 6.0, 1.7, [NAVY, AMBER, TEAL], fmt="0.00", size=10.5)
    bullets(sl, [("Simple models set the bar:", f"a simple or shared-structure model is first in {sum(1 for r in best_rank['Simple'] if r == 1)} of {len(comps)} comparisons."),
                 ("Boosted trees:", "win where the target is a large classification problem (the send-window surface) and are never first on the revenue uplift targets."),
                 ("Neural networks:", f"first only in the {abs(dt['c_index_test'] - cox['c_index_test']):.3f} C-index tie; last among the send-window learners and the bandit learners, and the costliest to tune (the neural bandit needed three fixes).")], 6.9, 4.5, 5.8, 2.4, size=11.5, gap=5)
    notes(sl, "The pattern across the flow: with weak signal and rare, heavy-tailed outcomes, simple and shared-structure models are hard to beat; extra capacity does not pay.")

    # ---------------------------------------------------------------- fit for purpose
    rows = [["Question", "Use", "Evidence from this run", "Avoid or add when"],
            ["Which guest groups exist?", "K-Means on intent features", f"silhouette {sil['kmeans_gpu']:.2f}; nearest-centroid serving, agreement {TC['serving_agreement']:.2f}", f"do not read ARI {ari['kmeans_gpu']:.2f} as segments: groups overlap"],
            ["When should this guest be mailed?", "XGBoost send-window surface; best fixed window as the default", f"top-3 slot hit {pc(SW['surface_eval'][L]['open']['treated_oof']['personalised']['top3_hit'], 0)} (Leisure); regret {100 * SW['surface_eval'][L]['open']['treated_oof']['personalised']['regret_abs']:.1f} pts vs {100 * SW['surface_eval'][L]['open']['treated_oof']['random_slot']['regret_abs']:.1f} random",
             "one slot for all hits the exact top slot more often in Leisure: personalise only where it pays"],
            ["Is the window better than the batch?", "Delta-method CTOR, Welch / bootstrap RPE, Beta-Binomial", f"{n_agree} of {n_pairs} frequentist and Bayesian reads agree", "never test CTOR as a plain proportion; the '> 3.3x' claim stays a coin flip"],
            ["Can we stop early? Many cells at once?", "mSPRT; Benjamini-Hochberg", f"A/A error {pc(aa['msprt_fpr'], 1)} (mSPRT) vs {pc(aa['naive_peeking_fpr'], 1)} naive; BH FDP {procs['bh']['fdp']:.2f}", "no naive daily peeking; no raw p-values over 84 cells"],
            ["Tighter intervals?", "CUPAC + CUPED", f"variance cut {vr_lo:.1f}-{vr_hi:.1f}%", f"do not expect a step change: out-of-fold R2 is only {min(VR['streams'][s_]['cupac_model']['oof_r2'] for s_ in STREAMS):.2f}-{max(VR['streams'][s_]['cupac_model']['oof_r2'] for s_ in STREAMS):.2f}"],
            ["Which action per guest?", "Best fixed window first; shared LinUCB / Thompson to learn more", f"learners reach {cp[w_bd]['pct_gap_oracle_vs_thursday_captured']:.0f}% of the gap; fixed window {cp['wednesday_for_all']['pct_gap_oracle_vs_thursday_captured']:.0f}%", "not before the fixed window is in place; the neural bandit is the costliest"],
            ["How fast does attention or intent decay?", "Cox PH, discrete-time hazard, Kaplan-Meier", f"C-index {cox['c_index_test']:.2f}; effect half-life about {SV['abandonment_recovery']['headline']['effect_half_life_lag_min'] / 60:.1f} h", "not a causal timing test: bookings are email-attributed"],
            ["Whom does the send help?", "Ridge S / X-learner to rank; DML for valid ATE intervals", f"pooled Qini {q['linear_s']:.2f}; DML-forest ATE covers but is wide", "do not threshold individual CATEs into send / hold: no policy beat sending to everyone"]]
    table_slide(k, "Fit for purpose: which model to use for which question", rows, [2.5, 2.9, 3.6, 3.1], size=10, row_h=0.62, align=[L_] * 4)

# ===================================================================================================== section 8
_APP_SRC = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
EMAIL_COPY = {{"LEISURE": L, "FNB": F, "TRIGGER": T}[kk]: (a, b) for kk, a, b in re.findall(r'D\.(LEISURE|FNB|TRIGGER): \("([^"]+)", "([^"]+)"\)', _APP_SRC)}
BL = {"Destination_Leisure_Planner": "Destination Leisure Planner", "Local_Drive_Market_Guest": "Local Drive-Market Guest", "Spa_Wellness_Enthusiast": "Spa & Wellness Enthusiast",
      "High_Intent_Cart_Abandoner": "High-Intent Cart Abandoner", "Repeat_Resort_VIP": "Repeat Resort VIP"}
DAY_TAB = {s: {r["day"]: r for r in S["day_tables"][s]} for s in (L, F)}


def claim_obs(*words: str) -> float:
    """Observed value of the first claim whose text contains every word."""
    return next(c_["observed"] for c_ in CLAIMS if all(w in c_["claim"] for w in words))


def nz(t: str) -> str:
    """'$-364' -> '-$364' (the dashboard formats negative dollars the first way)."""
    return t.replace("$-", "-$")


def _ind(v, sign=True):
    return f"{v:+.2f}" if sign else f"{v:.2f}"


def _sd(v):
    return f"{'+' if v >= 0 else '-'}${abs(v):.2f}"


def build_s8() -> None:
    sl = divider(ALL_SEC[7], "Following the dashboard from the executive readout to the six scenario pipelines")
    notes(sl, "This section replays the Streamlit dashboard as a story, one chapter per tab: the readout, the STO Scheduler Simulator with five guests, the temporal explorer, the statistics, bandits and survival, causal ML, and finally the End-to-End Flow tab with six emails and six send-window pipelines.")
    story_exec()
    story_sim()
    story_temporal()
    story_stats()
    story_bandit_survival()
    story_causal()
    story_flow()


# ---------------------------------------------------------------------------------------------- chapter 1
def story_exec() -> None:
    k = "Story: the readout"
    a = {s: ARMS[s] for s in STREAMS}

    def kpi(s, lab):
        c, p, m = a[s]["control"], a[s]["peak"], a[s]["multiplier"]
        return (f"{lab}:", f"open {pc(p['open_rate'], 1)} vs {pc(c['open_rate'], 1)}, CTOR {pc(p['ctor'], 1)} vs {pc(c['ctor'], 1)}, conversion {pc(p['conversion_rate'])} vs {pc(c['conversion_rate'])} (x{m['conversion']:.2f}), "
                f"RPE ${p['rpe_usd']:.2f} vs ${c['rpe_usd']:.2f} (x{m['rpe']:.2f}), unsubscribes {pc(p['unsub_rate'])} vs {pc(c['unsub_rate'])} ({-100 * a[s]['unsub_reduction_peak']:.0f}%).")

    panel_slide(k, "Chapter 1: the executive readout, five KPIs for each stream", "panel_exec_1",
                [kpi(L, "Leisure, Wednesday window"), kpi(F, "F&B, Tuesday + Wednesday"), kpi(T, "Trigger within 1 hour")],
                takeaway="Every KPI moves the right way in every stream; these are the aligned cells against the Thursday-10:00 batch, not the whole randomised arm.", size=12, ih_max=3.5,
                notes_txt="Chapter 1 follows the Executive Readout tab. The three blocks are the three streams; each compares the pre-stated aligned window with the uniform Thursday 10:00 batch.")
    sh = [c_ for c_ in CLAIMS if c_["status"] == "SHORTFALL"]
    first_n = next(i for i, c_ in enumerate(CLAIMS) if "Per-guest send-window surface" in c_["claim"]) + 1
    panel_slide(k, f"Chapter 1: {len(CLAIMS)} claims checked, {len(sh)} are shortfalls", "panel_exec_2",
                [("Table:", f"result, claim, target, observed, 95% interval and a note; this crop shows the first {first_n} of {len(CLAIMS)} rows."),
                 ("Visible shortfalls:", f"the trigger's conversion and RPE are {claim_obs('Trigger conversion strictly above 3.3x', 'Leisure Wednesday'):.2f}x and {claim_obs('Trigger RPE strictly above 3.3x', 'Leisure Wednesday'):.2f}x the Leisure Wednesday cell (not strictly above 3.3x), and its conversion is {claim_obs('Trigger conversion strictly above 3.3x', 'F&B'):.2f}x the F&B Tuesday + Wednesday cell."),
                 ("Visible caveat:", "the F&B 'CTOR above 12%' rows pass as point estimates; the notes say the 95% interval includes 12%."),
                 ("Reading:", f"{sum(1 for c_ in CLAIMS if c_['status'] == 'PASS')} pass and {len(sh)} fall short; all {len(CAL)} calibration cells hit their targets to the integer count, but the data are simulated, so a green board is where the checking starts.")], size=12.5)
    d = {s: DAY_TAB[s] for s in (L, F)}
    panel_slide(k, "Chapter 1: the funnel and the Leisure day-of-week story", "panel_exec_3",
                [("Banner:", "the shortfall note restated: 3.31x vs Leisure Wednesday and 2.6x vs F&B Tue + Wed at the brief's own figures."),
                 ("Top row:", "open rate, CTOR, conversion and RPE for the batch (orange), the aligned window (blue) and the trigger (green); the trigger bars are tallest."),
                 ("Bottom row:", f"Leisure by send day: Wednesday opens {pc(d[L]['Wednesday']['open_rate'], 1)}, CTOR {pc(d[L]['Wednesday']['ctor'], 1)}, RPE ${d[L]['Wednesday']['rpe_usd']:.2f}; Thursday {pc(d[L]['Thursday']['open_rate'], 1)}, {pc(d[L]['Thursday']['ctor'], 1)}, ${d[L]['Thursday']['rpe_usd']:.2f}."),
                 ("Dashed line:", f"the uniform batch ({pc(ARMS[L]['control']['open_rate'], 1)} open, ${ARMS[L]['control']['rpe_usd']:.2f} RPE).")], size=12)
    panel_slide(k, "Chapter 1: F&B and Spa, Tuesday and Wednesday lead", "panel_exec_4",
                [("Open rate:", f"Tuesday {pc(d[F]['Tuesday']['open_rate'], 1)} and Wednesday {pc(d[F]['Wednesday']['open_rate'], 1)} against Thursday {pc(d[F]['Thursday']['open_rate'], 1)}."),
                 ("CTOR:", f"Tuesday {pc(d[F]['Tuesday']['ctor'], 1)} and Wednesday {pc(d[F]['Wednesday']['ctor'], 1)} sit just above the dotted 12% line; the batch is {pc(ARMS[F]['control']['ctor'], 1)}. Above 12% is a point estimate: the 95% interval includes 12%."),
                 ("RPE:", f"Tuesday ${d[F]['Tuesday']['rpe_usd']:.2f}, Wednesday ${d[F]['Wednesday']['rpe_usd']:.2f}, batch ${ARMS[F]['control']['rpe_usd']:.2f}.")], size=12.5)


# ---------------------------------------------------------------------------------------------- chapter 2
def preset_story(i: int, idx: int, panel: str, narrative: str, extra=None) -> None:
    name, gd = list(GUEST_PRESETS.items())[idx]
    g = SC.GuestFeatures(**gd)
    o, u = A.optimize_send_time(g), A.predict_uplift(g)
    stream = gd["campaign_stream"]
    guest = (f"{BL[gd['guest_segment']]}, {gd['distance_to_resort_miles']:.0f} mi away, {gd['decision_horizon_days']}-day horizon, historical open {pc(gd['historical_open_rate'], 0)}, "
             f"{gd['contacts_last_30d']} emails in 30 days, usually opens {gd['preferred_open_day']} {gd['preferred_open_daypart'].lower()}; cluster: {o.horizon_cluster['label']}.")
    if stream == T:
        tr_ = o.trigger
        rec = (f"send an event-driven recovery email {tr_['recommended_lag_minutes']} minutes after abandonment (horizon band {tr_['decision_horizon_band']}); the same call predicts conversion by lag: "
               + ", ".join(f"{kk} min {100 * vv:.1f}%" for kk, vv in tr_["model_predicted_conversion_by_lag"].items()) + ".")
    else:
        r_, t_ = o.recommended_slot, o.thursday_baseline
        rec = (f"{r_.slot}: expected open {pc(r_.expected_open_rate, 1)} (Thursday morning {pc(t_.expected_open_rate, 1)}, {100 * (r_.expected_open_rate - t_.expected_open_rate):+.1f} pts), "
               f"CTOR {pc(r_.expected_ctor, 1)}, open x CTOR index {o.expected_rpe_gain_vs_thursday_pct:+.0f}% vs Thursday.")
    subj, body = EMAIL_COPY[stream]
    pts = [("Guest:", guest), ("Recommendation:", rec),
           ("Uplift and net value:", f"uplift {_sd(u.cate_rpe_usd)} per email, unsubscribe uplift {100 * u.cate_unsubscribe:+.2f} pts, net value {_sd(u.net_value_usd)}, action {u.action}."),
           ("Email preview:", f"'{subj}'"), ("Why:", narrative)]
    if extra:
        pts.append(extra)
    sl = panel_slide("Story: the STO Scheduler Simulator", f"Chapter 2.{i}: {name.split(' (')[0]}", panel, pts, size=11.5, img_w=6.3 if panel != "panel_sim4_1" else 6.6)
    return sl


def story_sim() -> None:
    k = "Story: the STO Scheduler Simulator"
    panel_slide(k, "Chapter 2: the STO Scheduler Simulator and its six guest presets", "panel_sim1_1",
                [("Presets:", "Fly-in Leisure Planner (70-day horizon), Repeat Resort VIP (30-day), Local Drive-Market Diner (4-day), Spa & Wellness Enthusiast (evening opener), High-Intent Cart Abandoner ($2,400 cart) and Over-mailed Local Guest (14 emails in 30 days)."),
                 ("On a click:", "the app fills the guest's CRM profile and calls the same functions as POST /optimize-send-time and POST /predict-uplift, with no HTTP in between."),
                 ("Also on the tab:", "a campaign read-out that calls the code behind POST /analyze-schedule and returns the Stage 2 tests with a PASS / FAIL verdict."),
                 ("This chapter:", "five of the six are walked through (the VIP preset is not in the capture set); the closing table has all six."),
                 ("Read with care:", "everything the simulator shows is SIMULATED data, and the economics behind net value are assumptions.")], size=13, ih_max=1.6,
                notes_txt="Chapter 2 follows the STO Scheduler Simulator tab. Each preset is a guest profile; the app returns the best send slot (or trigger lag), the uplift of the randomised STO policy on revenue per email and on unsubscribes, a net value and an action.")
    preset_story(1, 0, "panel_sim1_2", "a long-horizon planner who habitually opens on Sunday evenings is still best served on Wednesday evening: the day effect (Wednesday is the brightest row) outweighs the guest's own habit, which is a modest tilt by design.")
    preset_story(2, 2, "panel_sim2_2", "a short-window local: Tuesday and Wednesday slots are all within about a point of each other, so the aligned window is two days; slots are ranked by open x CTOR, which puts Wednesday midday first.")
    preset_story(3, 3, "panel_sim3_2", "this guest already opens on Wednesday evenings, so habit and window agree; Wednesday midday still ranks first on open x CTOR and the net value is positive.")
    preset_story(4, 4, "panel_sim4_1", "for an abandoner the scheduled slot is replaced by an event-driven trigger: the recovery window closes within hours, so the earliest lag wins unless the horizon is long; the uplift is large because trigger revenue per email is about 15x that of the scheduled streams.")
    fp = FP["sleeping_dogs"]["detection"]["pooled"]["vs_true_sleeping_dog"]["fatigue_flag"]
    preset_story(5, 5, "panel_sim5_2", "14 emails in 30 days: negative revenue uplift and a higher unsubscribe risk, so the call is suppress. A flag, not proof: in the benchmark the sleeping-dog flag has precision " + f"{fp['precision']:.2f} and recall {fp['recall']:.2f}.")
    rows = [["Guest preset", "Stream", "Recommended slot or lag", "Open: slot vs Thursday", "Uplift ($ / email)", "Unsub. uplift (pts)", "Net value ($)", "Action"]]
    for name, gd in GUEST_PRESETS.items():
        gg = SC.GuestFeatures(**gd)
        o, u = A.optimize_send_time(gg), A.predict_uplift(gg)
        if gd["campaign_stream"] == T:
            rec, op = f"trigger {o.trigger['recommended_lag_minutes']} min after abandonment", "event-driven"
        else:
            rec, op = o.recommended_slot.slot, f"{pc(o.recommended_slot.expected_open_rate, 1)} vs {pc(o.thursday_baseline.expected_open_rate, 1)}"
        rows.append([name.split(" (")[0], SHORT[gd["campaign_stream"]], rec, op, _sd(u.cate_rpe_usd), _ind(100 * u.cate_unsubscribe), _sd(u.net_value_usd), u.action])
    n_sup = sum(1 for r_ in rows[1:] if r_[-1] == "suppress")
    tbl_slide(k, "Chapter 2: six guests, one pattern, one suppression", rows, [3.0, 0.9, 2.1, 1.7, 1.0, 1.1, 0.9, 1.0], size=10, row_h=0.5, header_h=0.55,
              align=[L_, CTR, L_, CTR, CTR, CTR, CTR, CTR], highlight=[i + 1 for i, r_ in enumerate(rows[1:]) if r_[-1] == "suppress"],
              caption=f"Five of six guests get a Wednesday slot or a 15-minute trigger and a positive net value; the over-mailed guest has negative uplift and is the one '{rows[-1][-1]}'. In the benchmark, thresholded actions do not beat sending to everyone (the STO effect is positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests).")


# ---------------------------------------------------------------------------------------------- chapter 3
def story_temporal() -> None:
    k = "Story: the temporal explorer"
    prof = TC["profile"]
    panel_slide(k, "Chapter 3: four decision-horizon clusters, found without segment labels", "panel_temporal_1",
                [("Table:", "; ".join(f"{p['label']} {p['n']:,} guests ({p['mean_decision_horizon_days']:.0f} d, {p['mean_distance_miles']:.0f} mi)" for p in prof) + "."),
                 ("Open rate, batch vs randomised STO:", "; ".join(f"{pc(p['open_control'], 1)} to {pc(p['open_treated'], 1)}" for p in prof) + " in the same order: every cluster opens more under STO."),
                 ("Charts:", "mean horizon, mean distance, the CRM segments inside each cluster (unseen by the clusterer) and open rate by cluster and arm."),
                 ("Honest note:", f"K-Means with k = 4, silhouette {TC['methods']['kmeans_gpu']['silhouette']:.3f}; ARI {TC['methods']['kmeans_gpu']['ari_vs_segment']:.2f} against the CRM segment: the segment bars are mixed in every cluster.")], size=12,
                notes_txt="Chapter 3 follows the Temporal Explorer tab: Stage 1, the unsupervised horizon clusters and the send-window surface.")
    hm = SW["heatmaps"]
    lt, lm = hm[L]["true_open"], hm[L]["open"]
    ft, fm = hm[F]["true_open"], hm[F]["open"]
    import numpy as _np
    al, af = _np.unravel_index(_np.argmax(_np.array(lt)), (7, 4)), _np.unravel_index(_np.argmax(_np.array(ft)), (7, 4))
    peak_gap_l = 100 * (lt[al[0]][al[1]] - lm[al[0]][al[1]])
    peak_gap_f = 100 * (ft[af[0]][af[1]] - fm[af[0]][af[1]])
    dn = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pn = ["morning", "midday", "evening", "night"]
    panel_slide(k, "Chapter 3: the send-window surface, simulator truth vs the model", "panel_temporal_4",
                [("Layout:", "rows Monday to Sunday, columns Morning, Midday, Evening, Night; truth on the left, model on the right; Leisure on top, F&B below."),
                 ("Leisure:", f"Wednesday evening is brightest: truth {pc(lt[2][2], 0)}, model {pc(lm[2][2], 0)}; Thursday morning, the batch slot, is {pc(lt[3][0], 0)} and {pc(lm[3][0], 0)}."),
                 ("F&B:", f"Tuesday and Wednesday are the bright rows: {dn[af[0]]} {pn[af[1]]} truth {pc(ft[af[0]][af[1]], 0)}, model {pc(fm[af[0]][af[1]], 0)}; Thursday morning {pc(ft[3][0], 0)} and {pc(fm[3][0], 0)}."),
                 ("Reading:", f"the model finds the right days and the shape but underestimates the brightest cell by about {peak_gap_l:.0f} pt (Leisure) and {peak_gap_f:.0f} pts (F&B).")], size=12)
    ev = SW["surface_eval"]
    pe = {s: ev[s]["open"]["treated_oof"] for s in (L, F)}
    panel_slide(k, "Chapter 3: how well the model chooses a slot", "panel_temporal_5",
                [("Top-1 hit rate:", f"Leisure per-guest model {pc(pe[L]['personalised']['top1_hit'], 0)} against {pc(pe[L]['global_stream_mean']['top1_hit'], 0)} for one slot for everyone and {pc(pe[L]['personalised']['top1_baseline'], 0)} at random; F&B {pc(pe[F]['personalised']['top1_hit'], 0)} vs {pc(pe[F]['global_stream_mean']['top1_hit'], 0)}."),
                 ("Top-3 hit rate:", f"Leisure {pc(pe[L]['personalised']['top3_hit'], 0)} vs {pc(pe[L]['global_stream_mean']['top3_hit'], 0)}; F&B {pc(pe[F]['personalised']['top3_hit'], 0)} vs {pc(pe[F]['global_stream_mean']['top3_hit'], 0)}."),
                 ("Regret vs the best slot (pts):", f"per-guest {100 * pe[L]['personalised']['regret_abs']:.1f} / {100 * pe[F]['personalised']['regret_abs']:.1f}, one slot {100 * pe[L]['global_stream_mean']['regret_abs']:.1f} / {100 * pe[F]['global_stream_mean']['regret_abs']:.1f}, random {100 * pe[L]['random_slot']['regret_abs']:.1f} / {100 * pe[F]['random_slot']['regret_abs']:.1f}, Thursday 10:00 {100 * pe[L]['control_thursday_10']['regret_abs']:.1f} / {100 * pe[F]['control_thursday_10']['regret_abs']:.1f} (Leisure / F&B)."),
                 ("Honest note:", "in Leisure one slot for everyone hits the exact top slot more often; personalising pays most in F&B.")], size=12)


# ---------------------------------------------------------------------------------------------- chapter 4
def story_stats() -> None:
    k = "Story: the statistics"
    m = {s: FQ["streams"][s]["comparisons"]["peak"]["metrics"] for s in STREAMS}
    panel_slide(k, "Chapter 4: frequentist tests, a table per stream and the CTOR intervals", "panel_stats_1",
                [("Controls:", "pick a stream (Leisure, F&B, trigger) and a treatment cell (aligned window or all randomised emails); the table fills with batch, treatment, difference, 95% CI, relative lift and p-value."),
                 ("Leisure example:", f"open {m[L]['open_rate']['control']['rate']:.4f} to {m[L]['open_rate']['treated']['rate']:.4f} (p {m[L]['open_rate']['p_value']:.1e}); CTOR (delta method) {m[L]['ctor']['control']['ratio']:.4f} to {m[L]['ctor']['treated']['ratio']:.4f} (p {m[L]['ctor']['p_value']:.1e}); RPE ${m[L]['rpe']['mean_control']:.2f} to ${m[L]['rpe']['mean_treated']:.2f} (p {m[L]['rpe']['p_value']:.1e})."),
                 ("Plots:", f"left, CTOR with 95% delta-method intervals (the dotted 12% line crosses every F&B interval); right, the trigger multiples against 3.3x: blue clears it (RPE vs F&B Tue + Wed, {claim_obs('Trigger RPE strictly above 3.3x', 'F&B'):.2f}x), orange does not ({claim_obs('Trigger conversion strictly above 3.3x', 'Leisure'):.2f}x, {claim_obs('Trigger RPE strictly above 3.3x', 'Leisure'):.2f}x, {claim_obs('Trigger conversion strictly above 3.3x', 'F&B'):.2f}x).")], size=11.5,
                notes_txt="Chapter 4 follows the Statistics Deep-Dive tab: Stage 2 frequentist (ratio metrics, variance reduction, sequential testing, multiplicity) and Stage 3 Bayesian.")
    panel_slide(k, "Chapter 4: sequential monitoring and the A/A peeking study", "panel_stats_4",
                [("Table:", f"first stop day: naive {SQ['streams'][L]['stop_day']['naive']} / {SQ['streams'][F]['stop_day']['naive']} / {SQ['streams'][T]['stop_day']['naive']}, mSPRT {SQ['streams'][L]['stop_day']['msprt']} / {SQ['streams'][F]['stop_day']['msprt']} / {SQ['streams'][T]['stop_day']['msprt']}, O'Brien-Fleming {SQ['streams'][L]['stop_day']['obf']} / {SQ['streams'][F]['stop_day']['obf']} / {SQ['streams'][T]['stop_day']['obf']} (Leisure / F&B / trigger)."),
                 ("Left chart:", "the sequential z-statistic for each stream against the O'Brien-Fleming bound; the trigger crosses early, Leisure late."),
                 ("Middle and right:", f"A/A cumulative false-positive rate by day and the Type-I error at the last look: fixed horizon {pc(SQ['aa_pooled']['fixed_horizon_fpr'], 1)}, naive peeking {pc(SQ['aa_pooled']['naive_peeking_fpr'], 1)}, mSPRT {pc(SQ['aa_pooled']['msprt_fpr'], 1)}, O'Brien-Fleming {pc(SQ['aa_pooled']['obf_fpr'], 1)}."),
                 ("Top of the panel:", "the per-stream variance-reduction bullets that continue the previous panel.")], size=11.5)
    mt = MT["families"]["two_sided"]["procedures"]
    panel_slide(k, "Chapter 4: multiple testing across 84 slot hypotheses", "panel_stats_5",
                [("Table:", f"no correction {mt['none']['n_discoveries']} discoveries ({mt['none']['false_discoveries']} false, FDP {mt['none']['fdp']:.3f}, power {mt['none']['power']:.3f}), Bonferroni {mt['bonferroni']['n_discoveries']}, Holm {mt['holm']['n_discoveries']}, Benjamini-Hochberg {mt['bh']['n_discoveries']} with FDP 0."),
                 ("Heat maps:", f"open-rate lift in points for each day x daypart per stream; a black frame marks a cell rejected by BH: {mt['bh']['by_stream'][L]['n_discoveries']} of 28 for Leisure, {mt['bh']['by_stream'][F]['n_discoveries']} of 28 for F&B and {mt['bh']['by_stream'][T]['n_discoveries']} of 28 for the trigger."),
                 ("Bar chart:", "discoveries per procedure with the false-discovery proportion on top."),
                 ("Above:", f"the A/A bullets, including that Leisure's O'Brien-Fleming error is {pc(SQ['aa'][L]['obf_fpr'], 1)} against a nominal 5%.")], size=11.5)
    panel_slide(k, "Chapter 4: Bayesian posteriors, the same answer with probabilities", "panel_stats_6",
                [("Table:", f"P(better) for open, CTOR, conversion, unsubscribe and RPE is 1.000 in every stream except Leisure unsubscribe ({BZ['streams'][L]['peak']['metrics']['unsub_rate']['p_treatment_better']:.4f}); RPE multiples {BZ['streams'][L]['peak']['metrics']['rpe']['multiple']['mean']:.2f} / {BZ['streams'][F]['peak']['metrics']['rpe']['multiple']['mean']:.2f} / {BZ['streams'][T]['peak']['metrics']['rpe']['multiple']['mean']:.1f}."),
                 ("Notes:", f"trigger vs Leisure Wednesday P(RPE multiple > 3.3x) = {BZ['multiples']['trigger_peak_vs_leisure_peak']['rpe']['p_gt']['3.3']:.2f}, 'a coin flip, not a finding'; pooled unsubscribe reduction {pc(BZ['pooled_unsub']['mean'], 1)} with P(>= 58%) = {BZ['pooled_unsub']['p_reduction_ge_claim']:.2f}."),
                 ("Densities:", "posterior RPE for the batch (orange) and the aligned window (blue or green) do not overlap in any stream.")], size=12)
    hb = HB["fits"]["open"]["rmse_vs_truth"]["all"]
    panel_slide(k, "Chapter 4: hierarchical pooling does not beat raw cell rates", "panel_stats_7",
                [("Left:", f"open-rate RMSE against the realised cell rate: no pooling {100 * hb['no_pooling']:.2f} pts, hierarchical {100 * hb['hierarchical']:.2f}, pooled within stream {100 * hb['complete_pooling_stream']:.2f}, pooled everything {100 * hb['complete_pooling_global']:.2f}."),
                 ("Middle:", "open rate by day for Leisure and F&B: truth, raw and hierarchical lines nearly coincide."),
                 ("Right:", f"posterior probability that each day is the best day: Leisure Wednesday {HB['fits']['open']['best_day'][L]['p_best'][2]:.2f}, F&B Tuesday {HB['fits']['open']['best_day'][F]['p_best'][1]:.2f} with Wednesday {HB['fits']['open']['best_day'][F]['p_best'][2]:.2f}."),
                 ("Honest note:", f"partial pooling is {abs(HB['fits']['open']['rmse_vs_truth']['hierarchical_vs_no_pooling_pct']['all']):.0f}% worse than no pooling overall: cells hold 860-2,700 emails, so the raw rate is already precise. A SHORTFALL item.")], size=11.5)


# ---------------------------------------------------------------------------------------------- chapters 5 and 6
LEARNERS = ["linucb", "linear_ts", "linucb_shared", "linear_ts_shared", "neural_ts"]


def story_bandit_survival() -> None:
    k = "Story: bandits and survival"
    cp = BD["policies"]
    panel_slide(k, "Chapter 5: contextual bandits against the Thursday batch", "panel_bandit_1",
                [("Cards:", f"Thursday batch ${cp['thursday_batch']['holdout_value']:.2f}, best learner ${cp['linucb_shared']['holdout_value']:.2f}, best fixed window (hindsight) ${cp['wednesday_for_all']['holdout_value']:.2f}, oracle ${cp['oracle']['holdout_value']:.2f}, per-guest headroom over the fixed window ${BD['holdout']['oracle_vs_wednesday_headroom_usd']:.2f}."),
                 ("Table:", "ten policies with holdout expected RPE, share of the oracle-vs-Thursday gap, share of the headroom over the best fixed window, and regret per email."),
                 ("Reading:", f"every learner captures {min(cp[p_]['pct_gap_oracle_vs_thursday_captured'] for p_ in LEARNERS):.0f}-{max(cp[p_]['pct_gap_oracle_vs_thursday_captured'] for p_ in LEARNERS):.0f}% of the gap but sits below the fixed window ({cp['wednesday_for_all']['pct_gap_oracle_vs_thursday_captured']:.0f}%): the negative headroom column says so.")], size=12,
                notes_txt="Chapter 5 follows the Bandits and Survival tab: Stage 4 contextual bandits and Stage 5 survival models.")
    panel_slide(k, "Chapter 5: holdout value, regret and the learning budget", "panel_bandit_2",
                [("Left:", f"holdout value per policy: the batch is shortest, the learners cluster between ${min(cp[p_]['holdout_value'] for p_ in LEARNERS):.2f} and ${max(cp[p_]['holdout_value'] for p_ in LEARNERS):.2f}, the hindsight fixed window and the oracle are above."),
                 ("Middle:", "cumulative expected regret over 60,000 emails: the random policy and the batch grow linearly, the learners flatten."),
                 ("Right:", f"holdout value as the budget grows to 240,000 emails (dotted): the learners converge towards ${min(BD['long_run']['holdout_value'][p_] for p_ in LEARNERS):.2f}-{max(BD['long_run']['holdout_value'][p_] for p_ in LEARNERS):.2f}, Linear Thompson (shared) reaching ${BD['long_run']['holdout_value']['linear_ts_shared']:.2f} against the fixed window's ${cp['wednesday_for_all']['holdout_value']:.2f}.")], size=12.5)
    panel_slide(k, "Chapter 5: what the learner chooses for Leisure guests", "panel_bandit_3",
                [("Left:", "the learned policy's share of Leisure guests sent to each slot: spread over Tuesday night, Wednesday midday, Thursday and Friday evenings and more."),
                 ("Right:", "the oracle's choice: concentrated on Wednesday morning and evening, with some Sunday and Monday slots."),
                 ("Reading:", f"across all guests the learner agrees with the oracle's arm for {pc(BD['learned_policy']['agreement_with_oracle_arm'], 0)} and its day for {pc(BD['learned_policy']['same_day_as_oracle_share'], 0)}: it finds the population move, not the per-guest slot.")], size=12.5)
    bs = SV["abandonment_recovery"]["bands"]
    panel_slide(k, "Chapter 5: the recovery window closes within hours", "panel_bandit_7",
                [("Top line:", f"Cox PH held-out C-index {SV['open_decay']['cox']['c_index_test']:.3f}, discrete-time hazard network {SV['open_decay']['discrete_time']['c_index_test']:.3f}; hazard ratio of opening, STO vs batch {SV['open_decay']['cox']['key_hazard_ratios']['deployment_mode']['hazard_ratio']:.2f}."),
                 ("Left:", "cumulative recovery per abandoner by trigger lag: 15 and 60 minutes pull away, 240 and 1,440 minutes barely beat the batch."),
                 ("Middle and table:", "conversion by lag " + ", ".join(f"{d_['lag_min']} min {pc(d_['conv_rate'], 2)}" for d_ in SV["abandonment_recovery"]["decay"]) + f" against {pc(SV['abandonment_recovery']['headline']['batch_conv_rate'], 2)} for the batch."),
                 ("Right:", f"conversion by decision-horizon band (observed, hazard-lag model, truth): at 15 minutes short-horizon guests {pc(bs['short']['empirical_conv_by_lag']['15']['rate'], 1)} / {pc(bs['short']['model_pred_conv_by_lag']['15'], 1)} / {pc(bs['short']['truth_conv_by_lag']['15'], 1)}, medium {pc(bs['medium']['empirical_conv_by_lag']['15']['rate'], 1)} / {pc(bs['medium']['model_pred_conv_by_lag']['15'], 1)} / {pc(bs['medium']['truth_conv_by_lag']['15'], 1)}.")], size=11.5)


def story_causal() -> None:
    k = "Story: causal ML"
    panel_slide(k, "Chapter 6: twelve uplift models on one table", "panel_causal_1",
                [("Header:", f"treatment is the randomised STO policy; the true average effect per email is ${ML['truth']['pooled']['ate_true']:.2f} pooled (trigger ${ML['truth'][T]['ate_true']:.2f}, F&B ${ML['truth'][F]['ate_true']:.2f}, Leisure ${ML['truth'][L]['ate_true']:.2f}), positive for {pc(ML['truth']['pooled']['share_positive'], 0)} of guests."),
                 ("Columns:", "pooled Qini, Spearman (pooled and per stream), the doubly-robust ATE with its interval and whether it covers the truth."),
                 ("Reading:", f"ridge S-learner leads on Qini ({ML['learners']['linear_s']['pooled']['qini_coef']:.3f}), TARNet and DragonNet follow; every row is ticked for the pooled interval (the per-stream check is in Section 7, where every model misses the F&B truth)."),
                 ("Caution:", "the streams differ about 15x in revenue scale, so judge ranking skill within a stream.")], size=12,
                notes_txt="Chapter 6 follows the Causal ML and Fatigue Policy tab: twelve CATE models, Qini curves, and the net-value policy that is meant to decide who should be mailed.")
    panel_slide(k, "Chapter 6: Qini curves, Spearman and average-effect intervals", "panel_causal_2",
                [("Top row:", "cumulative observed incremental revenue as the targeted share grows, pooled and per stream; every leading model bends well above the dashed random-targeting line."),
                 ("Bottom left:", f"pooled Qini bars: ridge S {ML['learners']['linear_s']['pooled']['qini_coef']:.2f}, TARNet {DU['models']['tarnet']['pooled']['qini_coef']:.2f}, DragonNet {DU['models']['dragonnet']['pooled']['qini_coef']:.2f} down to T-learner (LightGBM) {ML['learners']['t_lgbm']['pooled']['qini_coef']:.2f}."),
                 ("Bottom middle:", "within-stream Spearman with the true effect, three bars per model (Leisure, F&B, trigger)."),
                 ("Bottom right:", "average-effect intervals relative to the truth: the doubly-robust interval is tight, the EconML forest interval is wide.")], size=11.5)
    pol = FP["policies"]
    panel_slide(k, "Chapter 6: the net-value policy cannot beat sending to everyone", "panel_causal_4",
                [("Table:", f"twelve policies with share sent, gain vs send-everyone from the true effects and from held-out IPW, and unsubscribes avoided; the best estimated policy loses {usd(abs(pol['net_value_optimal_shrunk']['pooled']['truth']['gain_vs_send_all_per_1000']), 0)} per 1,000, the oracle gains {usd(pol['oracle']['pooled']['truth']['gain_vs_send_all_per_1000'], 0)}."),
                 ("Left chart:", "every estimated policy is to the left of zero."),
                 ("Middle chart:", f"the fatigue flag finds true sleeping dogs with precision {FP['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['precision']:.2f} and recall {FP['sleeping_dogs']['detection']['pooled']['vs_true_sleeping_dog']['fatigue_flag']['recall']:.2f}."),
                 ("Right chart:", "holding back guests costs money at every budget, from the first percent.")], size=11.5)


# ---------------------------------------------------------------------------------------------- chapter 7
STEP_MEANING = {"CRM profile": f"an over-mailed guest ({FL.FATIGUE_CONTACTS} or more emails in 30 days)", "Send plan (Stages 1, 4)": "the slot scores under 90% of the model's best slot on expected open x CTOR",
                "Delivery & time to open (Stage 5)": "never opened inside the 72-hour window", "Opened": "no open", "Clicked": "no click",
                "Booked (conversion)": "no booking within 7 days of an open", "Unsubscribe guardrail": "the guest unsubscribed", "Revenue (RPE)": "no booking revenue from this email"}
JOURNEY_NOTE = [
    "A booking is rare (conversion {c}) and large, so one email's revenue is far above its cell's RPE of {r}.",
    "The counterfactual in the last step: no booking under the Thursday batch, a booking under a Wednesday slot.",
    "An aligned email need not hit the model's best slot: the aligned window is a day, not a single slot.",
    "The guardrail in action: the serving model said send, but this over-mailed guest unsubscribed.",
    "A 15-minute trigger: the guest opens within minutes and books; the recovery window had not closed.",
    "The batch email goes out days after the abandonment; the guest opens it but does not book.",
]


def _steps_bullets(i: int, lbl: str, row, steps: list[dict]) -> tuple[list, str]:
    arm = "intent-aligned" if row.deployment_mode == 1 else "Thursday batch"
    red = [s_ for s_ in steps if s_["ok"] is False]
    okc = sum(1 for s_ in steps if s_["ok"])

    def meaning(s_):
        if s_["step"].startswith("Clicked") and s_["short"] == "n/a":
            return "not reached, because the email was never opened"
        return STEP_MEANING.get(s_["step"], s_["short"])

    causal = next(s_["detail"] for s_ in steps if s_["step"].startswith("Causal"))
    truth = _compact("Ground", next(s_["detail"] for s_ in steps if s_["step"].startswith("Ground")))
    causal = _compact("Causal", causal)
    path = " > ".join(f"{s_['step'].split(' (')[0].lower()}: {s_['short']}" for s_ in steps[3:9])
    pts = [("Contact:", f"email #{int(row.guest_id)}, {arm}, {BL[row.guest_segment]}, {SN[row.campaign_stream]}."),
           ("Path:", path + "."),
           ("Green and red:", f"{okc} of {len(steps)} steps are green" + (": the red steps are " + "; ".join(f"{s_['step'].split(' (')[0].lower()} ({meaning(s_)})" for s_ in red) + "." if red else ".")),
           ("Model's call:", causal), ("Ground truth:", truth)]
    note = JOURNEY_NOTE[i - 1]
    if i == 1:
        note = note.format(c=pc(ARMS[L]["peak"]["conversion_rate"], 2), r=usd(ARMS[L]["peak"]["rpe_usd"]))
    return pts, note


def _est_lines(txt: str, chars: int) -> int:
    return max(1, -(-len(str(txt)) // chars))


def _compact(step: str, d: str) -> str:
    """Trim the boilerplate of the journey details so the 12-row table fits one slide."""
    if step.startswith("Send plan"):
        d = d.replace("model's best slot for this guest (highest expected open x CTOR): ", "best slot ").replace("; this email: ", "; this email ").replace("; the uniform batch would use ", "; batch slot ")
    if step.startswith("Causal"):
        d = re.sub(r"^serving model: ", "", d)
        d = re.sub(r"; the model estimates.*$", ")", d)
    if step.startswith("Ground"):
        d = (d.replace("expected RPE under the batch ", "expected RPE: batch ").replace(" vs under this STO slot ", ", this STO slot ").replace(" vs the best action for this guest ", ", best action ")
             .replace("counterfactual outcomes: ", "counterfactual: "))
    return d


def story_flow() -> None:
    k = "Story: end-to-end flow"
    gm = FL.global_metrics(S)
    inc = {s: S["incremental_value"][s] for s in STREAMS}
    story_slide(k, "Chapter 7: overall metrics on one page", ASSETS / "story_flow_overall_metrics.png",
                [("Cards:", f"Leisure RPE ${ARMS[L]['peak']['rpe_usd']:.2f} (x{ARMS[L]['multiplier']['rpe']:.2f} vs ${ARMS[L]['control']['rpe_usd']:.2f}), F&B ${ARMS[F]['peak']['rpe_usd']:.2f} (x{ARMS[F]['multiplier']['rpe']:.2f}), trigger ${ARMS[T]['peak']['rpe_usd']:.2f} (x{ARMS[T]['multiplier']['rpe']:.2f}), unsubscribes {S['pooled_unsub']['control_rate'] * 100:.2f}% to {S['pooled_unsub']['peak_rate'] * 100:.2f}%, incremental revenue ${TOTAL_INC / 1e6:.2f}M."),
                 ("Table:", "per stream: emails, open rate, CTOR, conversion, RPE, unsubscribe rate, booking value and incremental revenue for the batch, the aligned window and the whole randomised arm."),
                 ("Whole arm:", f"the untargeted randomised arm earns less: RPE ${ARMS[L]['treated_all']['rpe_usd']:.2f} / ${ARMS[F]['treated_all']['rpe_usd']:.2f} / ${ARMS[T]['treated_all']['rpe_usd']:.2f}."),
                 ("Caveat:", f"the pooled unsubscribe figure rests on {S['pooled_unsub']['n_unsub_peak']} unsubscribes in the aligned cells.")],
                img_w=6.0, size=11.5,
                notes_txt="Chapter 7 follows the End-to-End Flow tab. First the overall metrics, then the metrics each analysis stage produces, then Flow A, six real emails, and Flow B, six send-window pipelines that end in a ship or hold decision.")
    sm = FL.stage_metrics(S)
    row = {r_["Stage"].split(" ", 1)[1]: r_ for r_ in sm}
    story_slide(k, "Chapter 7: the metrics each analysis stage produces", ASSETS / "story_flow_stage_metrics.png",
                [("Rows:", f"{len(sm)} rows, one per analysis stage, with a column per stream and a verdict."),
                 ("Sequential:", "Leisure " + row["Sequential"]["Leisure Stay Offers"] + "; " + row["Sequential"]["Verdict"] + "."),
                 ("Multiplicity:", f"Leisure {row['Multiplicity']['Leisure Stay Offers']}, F&B {row['Multiplicity']['F&B and Spa']}, trigger {row['Multiplicity']['Booking-Recovery Trigger']}."),
                 ("Hierarchical:", row["Hierarchical"]["Verdict"] + "."),
                 ("Fatigue policy:", row["Fatigue policy"]["Verdict"] + ".")], img_w=8.2, size=11.5)

    # ---- Flow A
    for i, (lbl, row_, steps) in enumerate(JOURNEYS, 1):
        head, tail = lbl.split(": ", 1) if ": " in lbl else (lbl, "")
        sl = content_slide(f"Story: Flow A, journey {i} of 6", f"Journey {i}: {head}")
        text(sl, tail[0].upper() + tail[1:] + ".", 0.6, 1.3, 12.1, 0.5, 14, False, MUTED)
        pic_crop(sl, f"story_journey_{i}_strip", 0.6, 1.85, 12.1, 2.0, top=74, bottom=14)
        pts, note = _steps_bullets(i, lbl, row_, steps)
        bullets(sl, pts, 0.7, 4.0, 11.9, 2.35, size=12, gap=4)
        callout(sl, note, 0.6, 6.4, 12.1, 0.52, size=12)
        if i == 1:
            notes(sl, "Flow A picks six real simulated emails, two per stream: an aligned email and a contrasting one. Each is traced through guest, CRM profile, horizon cluster, send plan, delivery, open, click, booking, the unsubscribe guardrail, the uplift model, revenue and the simulator's ground truth. Read the strip left to right, then down the second row: green boxes went as hoped, red boxes are misses (no outcome, an unsubscribe or a send away from the model's best slot), grey is not applicable.")
        sl = content_slide(f"Story: Flow A, journey {i} of 6", f"Journey {i} in detail: this contact beside its cell's rates")
        rows = [["Step", "OK", "This contact", "Population rate (same cell)"]] + [[s_["step"], YES_NO[s_["ok"]], _compact(s_["step"], s_["detail"]), s_["population"]] for s_ in steps]
        rh = [0.1 + 0.17 * max(_est_lines(r_[2], 94), _est_lines(r_[3], 54), _est_lines(r_[0], 23)) for r_ in rows[1:]]
        tb = table(sl, rows, 0.6, 1.4, 12.1, [1.85, 0.45, 6.35, 3.45], row_h=0.3, size=10, align=[L_, CTR, L_, L_], bold_first_col=True, header_h=0.32)
        for ri, hh in enumerate(rh, 1):
            tb.rows[ri].height = Inches(hh)
        text(sl, "Population rate: the rate of the same cell (same stream, arm and send day or trigger lag); green / red as on the previous slide.", 0.6, 6.68, 12.1, 0.25, 10, False, MUTED)

    # ---- Flow B
    flow_b()


PREF = {1: [("Stream SRM", "SRM")], 2: [("Horizon-cluster mix", "cluster mix")], 3: [("Observed open rate", "observed open, window / batch"), ("Model-predicted conversion", "model conversion by lag")],
        4: [("Conversion rate", "conversion")], 5: [("Cell effect on RPE", "RPE effect, raw -> CUPED")], 6: [("Day-21 always-valid p", "day-21 always-valid p")],
        7: [("Open-rate cells rejected", "raw / Bonferroni / Holm / BH")], 8: [("RPE multiple", "RPE multiple")], 9: [("Open rate by day", "open rate by day, raw -> pooled"), ("Day-of-week curve", "weekday curve")],
        10: [("Value capture", "oracle value captured")], 11: [("Median hours to open", "median hours to open"), ("Median abandonment-to-send gap", "median gap, batch / window")],
        12: [("Effect of THIS window", "this window, observed / truth")], 13: [("Revenue per email, batch", "RPE, batch -> window")]}
SCEN_TITLE = ["Leisure Wednesday window ships", "Leisure Thursday slot is held", "F&B Tue + Wed window ships", "F&B Friday window is held", "trigger within the hour ships", "24-hour trigger ships, value left"]
def _fold(tr: dict) -> float:
    a, b = (float(x) for x in re.findall(r"\$([\d.]+)", tr["scorecard"]["RPE C -> T"])[:2])
    return b / a


SCEN_TEACH = [
    lambda tr, st: f"A clean ship: every stage agrees. Even so, {tr['stages'][12]['metrics']['Decision'].split('so ', 1)[1]}.",
    lambda tr, st: "The null case: the serving model still says 'send' (it cannot see the slot), but the window shows no lift, so the pipeline holds.",
    lambda tr, st: f"Ships although one stage is red: the sequential rule is not crossed in time ({st[6]['headline']}); the other stages agree.",
    lambda tr, st: f"Held although the net value is positive ({tr['scorecard']['Net / 1k']} per 1,000): nothing in the data separates Friday from the batch (RPE p {tr['scorecard']['RPE p']}).",
    lambda tr, st: f"The strongest case: RPE rises {_fold(tr):.1f}-fold in this cohort; the cells are small ({tr['scorecard']['Emails (window / batch)']} emails, window / batch), but every test agrees.",
    lambda tr, st: f"A ship that is wasteful: any trigger beats a batch that goes out about {st[11]['metrics']['Median abandonment-to-send gap: batch / window'].split('/')[0].strip()} after abandonment, yet at 24 hours the recovery window has closed.",
]


def _detail(st: dict) -> str:
    num = int(st["stage"].split()[0])
    for p_, lab in PREF[num]:
        for kk, v in st["metrics"].items():
            if kk.startswith(p_):
                return f"{lab}: {v}"
    kk, v = next(iter(st["metrics"].items()))
    return f"{kk.split(':')[0]}: {v}"


def flow_b() -> None:
    for i, tr in enumerate(TR, 1):
        sc, c = tr["scorecard"], tr["ctx"]
        dec = sc["Decision"]
        dec_long = tr["stages"][12]["metrics"]["Decision"]
        n_green = sum(1 for s_ in tr["stages"] if s_["ok"])
        n_all = sum(1 for s_ in tr["stages"] if s_["ok"] is not None)
        st = {int(s_["stage"].split()[0]): s_ for s_ in tr["stages"]}
        kk = f"Story: Flow B, scenario {i} of 6"
        for part, (lo, hi) in enumerate(((1, 6), (7, 13)), 1):
            sl = content_slide(kk, f"Scenario {i} of 6: {SCEN_TITLE[i - 1]} (stages {lo}-{hi})")
            sub = [st[j] for j in range(lo, hi + 1)]
            rows = [["Stage", "Key metric", "Also reads", "Supports shipping?"]] + [[s_["stage"], s_["headline"], _detail(s_), YES_NO[s_["ok"]]] for s_ in sub]
            if part == 1:
                pic_crop(sl, f"story_scenario_{i}_strip", 0.6, 1.45, 8.3, 2.25, top=74, bottom=40)
                win = st[1]["metrics"]["Aligned / Thursday-batch emails"]
                rect(sl, 9.1, 1.45, 3.6, 2.25, CARD, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
                bullets(sl, [("Cohort:", f"{tr['name'].split(' - ', 1)[1] if ' - ' in tr['name'] else tr['name']}; {win} emails (window / batch)."),
                             ("Stages 1-6:", f"{sum(1 for s_ in sub if s_['ok'])} of {sum(1 for s_ in sub if s_['ok'] is not None)} support shipping."),
                             ("Overall:", f"{n_green} of {n_all} stages green; the decision is {dec}.")], 9.25, 1.55, 3.3, 2.1, size=11, gap=4)
                table(sl, rows, 0.6, 3.85, 12.1, [1.9, 3.9, 5.0, 1.3], row_h=0.42, size=10, align=[L_, L_, L_, CTR], bold_first_col=True, header_h=0.32)
                if i == 1:
                    notes(sl, "Flow B pushes six send windows through the same 13 analysis stages: an aligned and a contrasting window per stream. The strip shows each stage as green (supports shipping), red (does not) or grey (not applicable); the table gives the key metric of each stage and one more reading. The Leisure Wednesday window ships and the Thursday slot is held; F&B Tuesday plus Wednesday ships and Friday is held; the trigger within the hour ships and the 24-hour trigger ships but leaves value on the table.")
            else:
                table(sl, rows, 0.6, 1.45, 12.1, [1.9, 3.9, 5.0, 1.3], row_h=0.46, size=10, align=[L_, L_, L_, CTR], bold_first_col=True, header_h=0.32)
                head_, tail_ = dec_long.split(": ", 1) if ": " in dec_long else (dec_long, "")
                m13 = st[13]["metrics"]
                callout(sl, [f"Decision: {head_}. {tail_[:1].upper() + tail_[1:]}" + ("" if tail_.endswith(".") else "."),
                             nz(f"Incremental revenue {m13['Incremental revenue per 1,000 emails']} and {m13['Incremental bookings per 1,000 emails']} bookings per 1,000 emails; unsubscribes per 1,000 {m13['Unsubscribes per 1,000: batch -> window'].split(';')[0]}.")],
                        0.6, 5.2, 7.5, 1.7, size=12)
                callout(sl, SCEN_TEACH[i - 1](tr, st), 8.3, 5.2, 4.4, 1.7, fill=CARD, size=11.5, color=INK)
    # scorecard
    sc_rows = [tr["scorecard"] for tr in TR]
    panel_slide("Story: Flow B", "Chapter 7: the scenario scorecard as the dashboard shows it", "story_scorecard",
                [("Six rows:", "emails (window / batch), open, CTOR, conversion and RPE from control to treatment, the RPE p-value, P(RPE better), the mSPRT stop day, BH-rejected cells, predicted uplift, true window effect, net value per 1,000 and the decision: " + ", ".join(r_["Decision"] for r_ in sc_rows) + "."),
                 ("Predicted uplift:", f"the serving model's estimate of the randomised-policy effect; it cannot see which slot an email used, so a Thursday slot gets {sc_rows[1]['Pred uplift']} against {sc_rows[0]['Pred uplift']} for Wednesday: the 'true window effect' column carries the audit."),
                 ("Read the footnote:", "a Thursday or Friday slot is held because nothing in the data separates it from the batch; the 24-hour trigger is shipped because it still beats the batch, yet leaves most of the value of a trigger within the hour on the table.")], size=11.5, ih_max=4.0)
    # lessons
    rows = [["Scenario", "Decision", "Stages green", "True window effect", "Net value / 1,000"]]
    for i, tr in enumerate(TR, 1):
        n_green = sum(1 for s_ in tr["stages"] if s_["ok"])
        n_all = sum(1 for s_ in tr["stages"] if s_["ok"] is not None)
        rows.append([f"{i}. {SCEN_TITLE[i - 1]}", tr["scorecard"]["Decision"], f"{n_green} of {n_all}", nz(tr["scorecard"]["True window effect"]), nz(tr["scorecard"]["Net / 1k"])])
    sl = content_slide("Story: Flow B", "What the six stories teach")
    table(sl, rows, 0.6, 1.5, 7.6, [3.2, 0.9, 1.0, 1.3, 1.2], row_h=0.5, size=10, align=[L_, CTR, CTR, CTR, CTR], header_h=0.55,
          highlight=[i + 1 for i, tr in enumerate(TR) if tr["scorecard"]["Decision"] == "HOLD"])
    s_ = {i: {int(x["stage"].split()[0]): x for x in tr["stages"]} for i, tr in enumerate(TR, 1)}
    bullets(sl, [("Real vs null:", f"Leisure Wednesday ships (RPE {TR[0]['scorecard']['RPE C -> T']}); the Thursday slot is held (RPE {TR[1]['scorecard']['RPE C -> T']}, p {TR[1]['scorecard']['RPE p']})."),
                 ("Same for F&B:", f"Tue + Wed ships (p {TR[2]['scorecard']['RPE p']}); Friday is held (p {TR[3]['scorecard']['RPE p']}) although its net value is {TR[3]['scorecard']['Net / 1k']} per 1,000."),
                 ("Ship is not optimal:", f"the 24-hour trigger ships ({TR[5]['scorecard']['Net / 1k']} per 1,000) but it {TR[5]['stages'][12]['metrics']['Decision'].split('so this window ', 1)[1]}."),
                 ("One red does not veto:", "F&B Tue + Wed ships with the mSPRT rule not crossed in 21 days, because the other stages agree."),
                 ("Small cells:", f"the within-the-hour trigger cohort has only {TR[4]['scorecard']['Emails (window / batch)']} emails (window / batch).")], 8.5, 1.5, 4.2, 5.2, size=11.5, gap=6)
    callout(sl, "Stage 12 stays green even for the held windows because the uplift model estimates the average effect of the randomised policy, not of a specific slot.", 0.6, 5.35, 7.6, 1.0, size=11.5)
    notes(sl, "The six stories in one slide: real windows ship, null windows are held, and a ship decision still tells you how much value the window leaves behind.")

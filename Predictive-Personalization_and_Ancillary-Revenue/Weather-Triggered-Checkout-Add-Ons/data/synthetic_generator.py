"""GPU-accelerated generator of hotel checkout sessions for the weather-triggered add-on experiment.

Every session carries *potential outcomes* under both arms (so the true individual effect is known for
evaluating CATE models) and the realised outcome of the arm it was randomised into.  Nested bisection on
the logistic intercepts/slopes makes the realised arm means hit the benchmark targets exactly:

    attach 18.5% -> 27.8% | ancillary $21.40 -> $55.60 | AOV $275.80 -> $310.00 (+12.4%)
    completion ~84.2% both arms | on-site refunds 4.8% -> 1.9% of attached orders

Runs on CUDA via PyTorch when available, otherwise on the torch CPU backend.

    python data/synthetic_generator.py [--n 100000] [--out data/sessions.parquet]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import domain as D  # noqa: E402
from src.utils.gpu_backend import get_device, get_logger, load_config, log_acceleration_status  # noqa: E402

log = get_logger("data.generator")
OUT_DEFAULT = ROOT / "data" / "sessions.parquet"


def _bisect(f, lo: float, hi: float, target: float, iters: int = 48) -> float:
    """Root of an increasing function f(x) = target."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate(n: int | None = None, seed: int | None = None, p_treat: float = 0.5,
             cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    n = n or cfg["experiment"]["n_sessions"]
    seed = cfg["experiment"]["seed"] if seed is None else seed
    dev = get_device()
    log_acceleration_status("data.generator")
    log.info("generating %d sessions on %s", n, dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    U = lambda *s: torch.rand(*s, generator=g, device=dev)           # noqa: E731
    N = lambda *s: torch.randn(*s, generator=g, device=dev)          # noqa: E731
    T = cfg["targets"]
    t = lambda a: torch.as_tensor(a, device=dev)                      # noqa: E731

    # ---------- context -------------------------------------------------------------------------
    z = N(n)                                                           # latent "spender" trait
    prop = torch.multinomial(t(D.PROPERTY_PROBS).float().expand(n, -1), 1, generator=g).squeeze(1)
    seg = torch.multinomial(t(D.SEGMENT_BY_PROPERTY).float()[prop], 1, generator=g).squeeze(1)
    cond = torch.multinomial(t(D.WEATHER_BY_PROPERTY)[prop], 1, generator=g).squeeze(1)
    los = torch.clamp(torch.round(torch.exp(t([1.1, 1.6, 0.7, 1.35, 0.9])[seg] + 0.45 * N(n))), 1, 10)
    lead = torch.clamp(torch.round(-torch.log(U(n).clamp_min(1e-6)) * 22.0), 0, 90)
    cert = D.forecast_certainty(lead)

    rate = t([1.0, 0.9, 1.3, 0.8, 1.2])[prop]
    excess = rate * los ** 0.6 * torch.exp(0.45 * z + 0.30 * N(n))
    luxury = U(n) < 0.03                                               # rare suite upgrades -> long tail
    excess = torch.where(luxury, excess * (4.0 + 3.0 * U(n)), excess)
    k0 = 74.4 / excess.mean()

    hist = torch.where(U(n) > 0.30, torch.exp(3.0 + 0.5 * z + t([0.1, 0.0, 0.2, 0.15, 0.0])[seg] + 0.5 * N(n)),
                       torch.zeros(n, device=dev))
    browse = torch.sigmoid(0.9 * z + 0.8 * N(n))
    browse_c = (browse - 0.5) * 2
    hist_z = torch.log1p(hist)
    hist_z = (hist_z - hist_z.mean()) / hist_z.std()

    precip_mu = t([0.08, 0.85, 0.45, 0.30, 0.03])[cond]
    precip = torch.clamp(precip_mu + (1 - cert) * 0.35 * N(n) + 0.06 * N(n), 0, 1)
    temp_mu = t([78.0, 66.0, 30.0, 62.0, 97.0])[cond] + t([4.0, -8.0, 0.0, 0.0, 2.0])[prop] * (cond != 2)
    temp = torch.clamp(temp_mu + 6.0 * N(n), 20, 102)
    uv = torch.clamp(torch.round(t([8.0, 3.0, 2.0, 4.0, 10.0])[cond] + N(n)), 1, 11)

    variant = (U(n) < p_treat).long()
    obs1, obs0 = variant == 1, variant == 0

    # ---------- slates ---------------------------------------------------------------------------
    sysfit = D.systematic_fit(cond, prop, seg, lead)                   # what the engine can see
    true_fit = sysfit + 0.35 * N(n, D.N_ITEMS)                         # + idiosyncratic taste
    slate0 = t(D.STATIC_MENU).expand(n, -1)
    slate1 = torch.topk(sysfit, 3, dim=1).indices
    fit0 = true_fit.gather(1, slate0).mean(1)
    fit1 = true_fit.gather(1, slate1).mean(1)

    # ---------- attach (nested bisection: intercept a, slope beta) ------------------------------------
    u_att = U(n)
    cov = 0.8 * browse_c + 0.25 * hist_z
    p_att = lambda a, b, fit, c=None: torch.sigmoid(a + b * fit + (cov if c is None else c))  # noqa: E731

    def solve_a(b: float) -> float:
        return _bisect(lambda a: (u_att[obs0] < p_att(a, b, fit0[obs0], cov[obs0])).double().mean().item(),
                       -12, 6, T["attach_rate"]["control"])

    def treat_rate(b: float) -> float:
        a = solve_a(b)
        return (u_att[obs1] < p_att(a, b, fit1[obs1], cov[obs1])).double().mean().item()

    beta = _bisect(treat_rate, 0.0, 6.0, T["attach_rate"]["treatment"], iters=30)
    a_att = solve_a(beta)
    pa0, pa1 = p_att(a_att, beta, fit0), p_att(a_att, beta, fit1)
    att0, att1 = u_att < pa0, u_att < pa1

    # ---------- primary item chosen + extra items + spend ----------------------------------------------
    def primary(slate):
        w = torch.softmax(2.0 * true_fit.gather(1, slate), dim=1)
        return slate.gather(1, torch.multinomial(w, 1, generator=g)).squeeze(1)

    item0, item1 = primary(slate0), primary(slate1)
    price = t(D.PRICES)
    nights_f = 1.0 + 0.03 * (los - 1)
    q_of = lambda fit: torch.sigmoid(3.0 * (fit - 1.0))                  # noqa: E731
    q0, q1 = q_of(fit0), q_of(fit1)
    ue1, ue2 = U(n), U(n)
    noise = torch.exp(0.2 * N(n) - 0.02) * torch.exp(0.45 * z)
    rho = 0.78                                                         # avg redemption after bundle promos

    def raw_spend(item, q, att):
        extra = (ue1 < q).float() + (ue2 < q).float()
        return att.float() * rho * price[item] * nights_f * (1 + extra) * noise

    sp0, sp1 = raw_spend(item0, q0, att0), raw_spend(item1, q1, att1)

    # ---------- completion (arm independent) -------------------------------------------------------
    u_comp = U(n)
    lin_c = 0.5 * browse_c + 0.2 * z
    c0 = _bisect(lambda c: (u_comp < torch.sigmoid(c + lin_c)).double().mean().item(), -6, 8,
                 T["checkout_completed"])
    completed = u_comp < torch.sigmoid(c0 + lin_c)
    comp_obs1, comp_obs0 = completed & obs1, completed & obs0

    # ---------- refunds among attached orders ------------------------------------------------------
    u_ref = U(n)
    unsuit = lambda item: torch.relu(0.8 - t(D.W_AFF)[cond, item])          # noqa: E731
    un0, un1 = unsuit(item0), unsuit(item1)
    m0, m1 = obs0 & att0 & completed, obs1 & att1 & completed

    def ref_p(r, gam, un):
        return torch.sigmoid(r + gam * un)

    gam = 2.5                                  # refund log-odds per unit of weather/add-on mismatch
    r0 = _bisect(lambda r: (u_ref[m0] < ref_p(r, gam, un0[m0])).double().mean().item(), -30, 4,
                 T["refund_rate"]["control"])
    r1 = _bisect(lambda r: (u_ref[m1] < ref_p(r, gam, un1[m1])).double().mean().item(), -30, 4,
                 T["refund_rate"]["treatment"])
    r_ref = {"control": r0, "treatment": r1}
    pr0, pr1 = ref_p(r0, gam, un0), ref_p(r1, gam, un1)
    ref0, ref1 = u_ref < pr0, u_ref < pr1

    # ---------- exact revenue calibration ----------------------------------------------------------
    s0 = T["ancillary_revenue"]["control"] / sp0[comp_obs0].mean()
    s1 = T["ancillary_revenue"]["treatment"] / sp1[comp_obs1].mean()
    sp0, sp1 = sp0 * s0, sp1 * s1
    base_target = T["aov"]["control"] - T["ancillary_revenue"]["control"]
    assert abs(base_target - (T["aov"]["treatment"] - T["ancillary_revenue"]["treatment"])) < 1e-6

    def solve_k(mask):
        f = lambda k: torch.clamp(180.0 + k * excess[mask], 180, 2400).double().mean().item()  # noqa: E731
        return _bisect(f, 0.0, 10 * k0.item(), base_target)

    kk0, kk1 = solve_k(comp_obs0), solve_k(comp_obs1)
    k_arm = torch.where(obs1, torch.as_tensor(kk1, device=dev), torch.as_tensor(kk0, device=dev))
    base = torch.clamp(180.0 + k_arm * excess, 180, 2400)

    # ---------- realised outcomes ------------------------------------------------------------------
    obs = lambda a1, a0: torch.where(obs1, a1, a0)                        # noqa: E731
    attached = obs(att1, att0)
    anc = obs(sp1, sp0) * completed
    refunded = obs(ref1, ref0) & attached & completed
    item_obs = obs(item1, item0)
    tov = (base + obs(sp1, sp0)) * completed
    margin = t(D.MARGIN)[item_obs] * anc * (~refunded) - 0.0 * anc
    slate_obs = torch.where(obs1[:, None], slate1, slate0)

    # ---------- true individual effects (expected, on completed orders) -----------------------------
    sw = lambda slate: torch.softmax(2.0 * true_fit.gather(1, slate), dim=1)          # noqa: E731
    e_price = lambda slate: (sw(slate) * price[slate]).sum(1)                         # noqa: E731
    e_sp = lambda pa, slate, q, s: pa * rho * e_price(slate) * nights_f * (1 + 2 * q) * torch.exp(0.45 * z) * s  # noqa: E731
    tau_aov = e_sp(pa1, slate1, q1, s1) - e_sp(pa0, slate0, q0, s0)

    f = lambda x: x.detach().cpu().numpy()                                            # noqa: E731
    cond_n, prop_n, seg_n = np.array(D.CONDITIONS), np.array(D.PROPERTIES), np.array(D.SEGMENTS)
    df = pd.DataFrame({
        "session_id": np.arange(n),
        "variant": f(variant).astype(np.int8), "day": f(1 + torch.randint(0, cfg["experiment"]["duration_days"], (n,), device=dev, generator=g)).astype(np.int8),
        "property_type": prop_n[f(prop)], "guest_segment": seg_n[f(seg)],
        "length_of_stay_nights": f(los).astype(np.int8), "base_room_cart_usd": np.round(f(base), 2),
        "lead_time_days": f(lead).astype(np.int16),
        "historical_ancillary_spend_usd": np.round(f(hist), 2), "pre_checkout_browse_score": np.round(f(browse), 4),
        "forecast_condition": cond_n[f(cond)], "precipitation_prob": np.round(f(precip), 3),
        "temp_high_f": np.round(f(temp), 1), "uv_index": f(uv).astype(np.int8),
        "slate_1": f(slate_obs[:, 0]).astype(np.int8), "slate_2": f(slate_obs[:, 1]).astype(np.int8),
        "slate_3": f(slate_obs[:, 2]).astype(np.int8), "primary_item": f(item_obs).astype(np.int8),
        "ancillary_attached": f(attached).astype(np.int8),
        "ancillary_revenue_usd": np.round(f(anc), 2),
        "total_order_value_usd": np.round(f(tov), 2),
        "checkout_completed": f(completed).astype(np.int8),
        "ancillary_refunded_onsite": f(refunded).astype(np.int8),
        "net_margin_usd": np.round(f(margin), 2),
        "true_cate_aov": np.round(f(tau_aov), 4), "true_cate_attach": np.round(f(pa1 - pa0), 4),
        "true_p_attach_ctrl": np.round(f(pa0), 4), "true_p_attach_trt": np.round(f(pa1), 4),
    })
    hl = torch.log1p(hist)
    df.attrs["calibration"] = {"hist_log_mean": float(hl.mean()), "hist_log_std": float(hl.std()), "rho": rho,
                               "refund_gamma": gam, "refund_intercept": r_ref, "q_slope": 3.0, "q_mid": 1.0,
                               "beta": beta, "a_attach": a_att,
                               "spend_scalar": {"control": float(s0), "treatment": float(s1)},
                               "cart_scalar": {"control": kk0, "treatment": kk1}}
    log.info("calibration: %s", df.attrs["calibration"])
    return df


def calibration_report(df: pd.DataFrame) -> pd.DataFrame:
    done = df[df.checkout_completed == 1]
    rows = []
    for v, name in [(0, "control"), (1, "treatment")]:
        a, d = df[df.variant == v], done[done.variant == v]
        att = d[d.ancillary_attached == 1]
        rows.append({"arm": name, "n": len(a), "attach_rate": a.ancillary_attached.mean(),
                     "ancillary_rev_per_order": d.ancillary_revenue_usd.mean(), "aov": d.total_order_value_usd.mean(),
                     "checkout_completed": a.checkout_completed.mean(),
                     "refund_rate_of_attached": att.ancillary_refunded_onsite.mean()})
    return pd.DataFrame(rows).set_index("arm")


def save_dataset(df: pd.DataFrame, out: str | Path = OUT_DEFAULT) -> None:
    """Persist sessions + the calibration parameters the simulators (bandits/ranker) reuse."""
    import json
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    (out.parent / "calibration.json").write_text(json.dumps(df.attrs["calibration"], indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    a = ap.parse_args()
    df = generate(a.n)
    save_dataset(df, a.out)
    rep = calibration_report(df)
    print(rep.to_string(float_format=lambda x: f"{x:,.4f}"))
    print("AOV lift: %+.2f%%" % (100 * (rep.aov["treatment"] / rep.aov["control"] - 1)))
    log.info("wrote %s (%d rows)", a.out, len(df))


if __name__ == "__main__":
    main()

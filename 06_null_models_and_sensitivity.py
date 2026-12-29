"""Analyses requested in the third review round. Run after 03_dyad_drift_censoring.py.

A. Null models for the dyadic statistics. Are the short between-athlete intervals,
   the two-athlete exchanges and the correlation between the two athletes'
   between-exchange intervals more than two independent onset series would give
   when superimposed? Two nulls, both keeping each athlete's own series intact:
     shift    - Athlete B's onsets are shifted circularly within the round by a
                random offset (5 s to L - 5 s of effective time); A is unchanged.
     permute  - within every stretch of uninterrupted play, each athlete keeps
                her first onset and her own intervals, in random order.
   Every statistic is recomputed on each surrogate with the same code as on the data.

B. Single-process alternatives to the two-component mixture of the combined
   intervals: exponential, gamma, Weibull and log-normal, compared with a
   two-component log-normal mixture by AIC and BIC, and by a parametric bootstrap
   of the log-likelihood difference under each single-process model. A further
   single-process reference is the shift surrogate of part A (two independent
   series superimposed).

C. Tempo estimators and informative censoring. Three estimators of tempo are
   defined and decomposed, and the interval distribution is bounded under the two
   extreme assumptions about what interrupted intervals would have done.
"""
import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

from common import DATA, OUT, actions, load_events, merged_onsets, round_length, stoppages

warnings.filterwarnings("ignore")
X = json.load(open(OUT / "exchanges.json"))
THETA = X["theta"]
SHORT = 0.75
FLOOR = 0.05
N_SURR = 5000
N_BOOT = 1000
res = {}


# ---------------------------------------------------------------- helpers


def round_inputs(ev):
    """Per round: onset times of A and B, effective times of the stoppages, round length."""
    acts, stops = actions(ev), stoppages(ev)
    out = {}
    for rnd in (1, 2):
        sub = acts[acts["round"] == rnd]
        out[rnd] = dict(A=np.sort(sub[sub.athlete == "A"].eff.values.astype(float)),
                        B=np.sort(sub[sub.athlete == "B"].eff.values.astype(float)),
                        stops=np.sort(stops[stops["round"] == rnd].eff_at.values.astype(float)),
                        L=round_length(ev, rnd))
    return out


def seg_of(t, stop_at):
    """Stretch of uninterrupted play an effective time falls in (0 = before the first stoppage)."""
    return np.searchsorted(stop_at, t, side="left")


def merged(tA, tB, stop_at):
    """Combined series: times, who ('A', 'B' or 'AB'), segment; identical timestamps merged."""
    t = np.round(np.concatenate([tA, tB]), 2)
    lab = np.array(["A"] * len(tA) + ["B"] * len(tB))
    ut = np.unique(t)
    who = []
    for u in ut:
        w = set(lab[t == u])
        who.append("AB" if len(w) == 2 else next(iter(w)))
    return ut, np.array(who), seg_of(ut, stop_at)


def dyad_counts(tA, tB, stop_at, theta=THETA):
    """The dyadic statistics of Section 5.6 for one round, from the two onset series."""
    t, who, seg = merged(tA, tB, stop_at)
    n = len(t)
    gap = np.diff(t)
    same = seg[1:] == seg[:-1]
    short = same & (gap < SHORT)
    cross = short & np.array([len(who[i]) == 1 and len(who[i - 1]) == 1 and who[i] != who[i - 1]
                              for i in range(1, n)])
    link = same & (gap <= theta)
    # exchanges: maximal runs of linked onsets
    groups, cur = [], [0]
    for i in range(1, n):
        if link[i - 1]:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    ex = [g for g in groups if len(g) >= 2]
    joint = [g for g in ex if {"A", "B"} <= set("".join(who[i] for i in g))]
    in_joint = np.zeros(n, bool)
    for g in joint:
        in_joint[g] = True
    out = dict(n_intervals=int(same.sum()), n_short=int(short.sum()), n_cross=int(cross.sum()),
               n_ties=int((who == "AB").sum()), n_le_theta=int(link.sum()),
               n_exchanges=len(ex), n_joint=len(joint), intervals=gap[same].tolist())
    for ath in "AB":
        idx = np.array([i for i in range(n) if ath in who[i]])
        out[f"onsets_{ath}"] = len(idx)
        out[f"answered_{ath}"] = int(in_joint[idx].sum())
        tot = sh = 0
        for a, b in zip(idx[:-1], idx[1:]):
            if seg[a] == seg[b]:
                tot += 1
                sh += int(in_joint[a] and in_joint[b])
        out[f"own_{ath}"], out[f"shared_{ath}"] = tot, sh
    pa, pb = [], []
    for g0, g1 in zip(joint[:-1], joint[1:]):
        if seg[g0[0]] != seg[g1[0]]:
            continue
        pa.append(next(t[i] for i in g1 if "A" in who[i]) - next(t[i] for i in g0 if "A" in who[i]))
        pb.append(next(t[i] for i in g1 if "B" in who[i]) - next(t[i] for i in g0 if "B" in who[i]))
    out["pair_A"], out["pair_B"] = pa, pb
    # nearest onset of the opponent within the same stretch of play
    sA, sB = seg_of(tA, stop_at), seg_of(tB, stop_at)
    near = []
    for x, sx, y, sy in ((tA, sA, tB, sB), (tB, sB, tA, sA)):
        for v, s in zip(x, sx):
            cand = y[sy == s]
            if len(cand):
                near.append(float(np.abs(cand - v).min()))
    out["nearest"] = near
    return out


def pool_stats(per_round):
    """Pool the two rounds into the statistics that are compared with the surrogates."""
    s = lambda k: sum(r[k] for r in per_round)
    pa = np.concatenate([r["pair_A"] for r in per_round])
    pb = np.concatenate([r["pair_B"] for r in per_round])
    near = np.concatenate([r["nearest"] for r in per_round])
    n_on = s("onsets_A") + s("onsets_B")
    return dict(
        n_short=s("n_short"), n_cross=s("n_cross"), n_ties=s("n_ties"),
        share_le_theta=s("n_le_theta") / s("n_intervals"),
        n_exchanges=s("n_exchanges"), n_joint=s("n_joint"),
        share_onsets_in_joint=(s("answered_A") + s("answered_B")) / n_on,
        share_own_intervals_shared=(s("shared_A") + s("shared_B")) / (s("own_A") + s("own_B")),
        n_pairs=len(pa),
        pair_r=float(np.corrcoef(pa, pb)[0, 1]) if len(pa) >= 3 else np.nan,
        pair_r_log=float(np.corrcoef(np.log(pa), np.log(pb))[0, 1]) if len(pa) >= 3 else np.nan,
        pair_median_abs_diff=float(np.median(np.abs(pa - pb))) if len(pa) else np.nan,
        nearest_median=float(np.median(near)),
        share_nearest_le_theta=float((near <= THETA).mean()))


def shift_surrogate(inp, rng):
    L = inp["L"]
    u = rng.uniform(5.0, L - 5.0)
    return inp["A"], np.sort(np.round((inp["B"] + u) % L, 2))


def permute_surrogate(inp, rng):
    out = []
    for ath in "AB":
        t = inp[ath]
        seg = seg_of(t, inp["stops"])
        new = []
        for s in np.unique(seg):
            x = t[seg == s]
            if len(x) > 2:
                x = x[0] + np.concatenate([[0.0], np.cumsum(rng.permutation(np.diff(x)))])
            new.append(x)
        out.append(np.sort(np.round(np.concatenate(new), 2)))
    return out[0], out[1]


def null_summary(obs, sims, keys_upper, keys_lower):
    out = {}
    for k in keys_upper + keys_lower:
        v = np.array([s[k] for s in sims], float)
        ok = np.isfinite(v)
        v = v[ok]
        lo, hi = np.percentile(v, [2.5, 97.5])
        if k in keys_upper:
            p = (1 + (v >= obs[k]).sum()) / (1 + len(v))
        else:
            p = (1 + (v <= obs[k]).sum()) / (1 + len(v))
        out[k] = dict(observed=float(obs[k]), null_mean=float(v.mean()), null_median=float(np.median(v)),
                      null_lo=float(lo), null_hi=float(hi), p=float(p), n_valid=int(ok.sum()))
    return out


UPPER = ["n_short", "n_cross", "n_ties", "share_le_theta", "n_exchanges", "n_joint", "share_onsets_in_joint",
         "share_own_intervals_shared", "n_pairs", "pair_r", "pair_r_log", "share_nearest_le_theta"]
LOWER = ["nearest_median", "pair_median_abs_diff"]

# ---------------------------------------------------------------- A. null models
nullres = {}
shift_intervals = None
for coder, path in (("coder1", DATA / "event_log_coder1.csv"), ("coder2", DATA / "event_log_coder2.csv")):
    inp = round_inputs(load_events(path))
    obs_rounds = [dyad_counts(inp[r]["A"], inp[r]["B"], inp[r]["stops"]) for r in (1, 2)]
    obs = pool_stats(obs_rounds)
    block = dict(observed=obs)
    for name, fn in (("shift", shift_surrogate), ("permute", permute_surrogate)):
        rng = np.random.default_rng(20261229 + (0 if name == "shift" else 1))
        sims, pooled_iv = [], []
        for _ in range(N_SURR):
            rr = []
            for r in (1, 2):
                a, b = fn(inp[r], rng)
                rr.append(dyad_counts(a, b, inp[r]["stops"]))
            sims.append(pool_stats(rr))
            if coder == "coder1" and name == "shift" and len(pooled_iv) < 200:
                pooled_iv.append(np.concatenate([x["intervals"] for x in rr]))
        block[name] = null_summary(obs, sims, UPPER, LOWER)
        if pooled_iv:
            shift_intervals = pooled_iv
    nullres[coder] = block
res["null_models"] = dict(n_surrogates=N_SURR, theta=THETA, short=SHORT, **nullres)

# ---------------------------------------------------------------- B. single-process models
ev = load_events()
acts = actions(ev)
pool = []
by_round = {}
for rnd, sub in acts.groupby("round"):
    m = merged_onsets(sub)
    gap = np.diff(m.eff.values)
    same = m.seg.values[1:] == m.seg.values[:-1]
    by_round[int(rnd)] = np.clip(gap[same], FLOOR, None)
    pool.append(by_round[int(rnd)])
pool = np.concatenate(pool)


def fit_single(x):
    """Maximum-likelihood fits of four single-process interval models (location fixed at 0)."""
    out = {}
    out["exponential"] = (stats.expon.logpdf(x, 0, x.mean()).sum(), 1)
    a, _, sc_g = stats.gamma.fit(x, floc=0)
    out["gamma"] = (stats.gamma.logpdf(x, a, 0, sc_g).sum(), 2)
    c, _, sc = stats.weibull_min.fit(x, floc=0)
    out["weibull"] = (stats.weibull_min.logpdf(x, c, 0, sc).sum(), 2)
    lx = np.log(x)
    mu, sd = lx.mean(), lx.std(ddof=0)
    out["lognormal"] = ((stats.norm.logpdf(lx, mu, sd) - lx).sum(), 2)
    pars = dict(exponential=(x.mean(),), gamma=(a, sc_g),
                weibull=(c, sc), lognormal=(mu, sd))
    return out, pars


def fit_mixture(x, n_init=20, seed=1):
    """Two-component log-normal mixture (Gaussian mixture on ln x); log-likelihood on the scale of x."""
    lx = np.log(x).reshape(-1, 1)
    g = GaussianMixture(2, n_init=n_init, random_state=seed).fit(lx)
    return float(g.score_samples(lx).sum() - lx.sum()), g


def ic(ll, k, n):
    return dict(loglik=float(ll), k=k, aic=float(2 * k - 2 * ll), bic=float(k * np.log(n) - 2 * ll))


def simulate(model, pars, n, rng):
    if model == "exponential":
        x = rng.exponential(pars[0], n)
    elif model == "gamma":
        x = rng.gamma(pars[0], pars[1], n)
    elif model == "weibull":
        x = pars[1] * rng.weibull(pars[0], n)
    else:
        x = np.exp(rng.normal(pars[0], pars[1], n))
    return np.clip(np.round(x, 2), FLOOR, None)


def compare(x, boot=True, seed=7):
    n = len(x)
    single, pars = fit_single(x)
    ll_mix, g = fit_mixture(x)
    tab = {m: ic(ll, k, n) for m, (ll, k) in single.items()}
    tab["mixture2_lognormal"] = ic(ll_mix, 5, n)
    best_bic = min(v["bic"] for v in tab.values())
    best_aic = min(v["aic"] for v in tab.values())
    for v in tab.values():
        v["d_aic"], v["d_bic"] = v["aic"] - best_aic, v["bic"] - best_bic
    out = dict(n=n, models=tab, parameters={k: [float(p) for p in v] for k, v in pars.items()},
               mixture=dict(means_s=np.exp(np.sort(g.means_.ravel())).tolist(),
                            weights=g.weights_[np.argsort(g.means_.ravel())].tolist()))
    if boot:
        rng = np.random.default_rng(seed)
        bt = {}
        for m in single:
            t_obs = ll_mix - single[m][0]
            t_null = []
            for _ in range(N_BOOT):
                xs = simulate(m, pars[m], n, rng)
                s2, _ = fit_single(xs)
                t_null.append(fit_mixture(xs, n_init=3, seed=0)[0] - s2[m][0])
            t_null = np.array(t_null)
            bt[m] = dict(loglik_gain_observed=float(t_obs), null_median=float(np.median(t_null)),
                         null_975=float(np.percentile(t_null, 97.5)),
                         p=float((1 + (t_null >= t_obs).sum()) / (1 + N_BOOT)))
        out["bootstrap_vs_single"] = bt
    return out


models = dict(pooled=compare(pool), R1=compare(by_round[1], boot=False), R2=compare(by_round[2], boot=False))
# the same comparison on shift surrogates: two independent series superimposed, a single-process reference
sur = []
for xs in shift_intervals:
    xs = np.clip(xs, FLOOR, None)
    s, _ = fit_single(xs)
    llm, _ = fit_mixture(xs, n_init=3, seed=0)
    n = len(xs)
    bic_single = min(k * np.log(n) - 2 * ll for ll, k in s.values())
    sur.append(dict(d_bic=float(bic_single - (5 * np.log(n) - 2 * llm)), share_le_theta=float((xs <= THETA).mean())))
obs_single_bic = min(v["bic"] for k, v in models["pooled"]["models"].items() if k != "mixture2_lognormal")
obs_adv = obs_single_bic - models["pooled"]["models"]["mixture2_lognormal"]["bic"]
adv = np.array([s["d_bic"] for s in sur])
models["shift_surrogates"] = dict(
    n=len(sur), observed_bic_advantage_of_mixture=float(obs_adv), null_median=float(np.median(adv)),
    null_lo=float(np.percentile(adv, 2.5)), null_hi=float(np.percentile(adv, 97.5)),
    share_surrogates_favouring_mixture=float((adv > 0).mean()),
    p=float((1 + (adv >= obs_adv).sum()) / (1 + len(adv))))
res["interval_models"] = models

# exchange size: how many onsets, and hence intervals, an exchange holds (comment 3)
spans = pd.read_csv(OUT / "exchange_spans.csv")
sz = spans["size"].values
res["exchange_size"] = dict(n_exchanges=int(len(sz)), mean_onsets=float(sz.mean()), median_onsets=float(np.median(sz)),
                            n_size2=int((sz == 2).sum()), n_size3=int((sz == 3).sum()), n_size4plus=int((sz >= 4).sum()),
                            share_single_interval=float((sz == 2).mean()), max=int(sz.max()),
                            by_round={f"R{r}": dict(n=int((spans["round"] == r).sum()),
                                                    mean=float(spans[spans["round"] == r]["size"].mean()),
                                                    n_size2=int(((spans["round"] == r) & (spans["size"] == 2)).sum()))
                                      for r in (1, 2)})

# ---------------------------------------------------------------- C. tempo and censoring
stops = stoppages(ev)


def poisson_rate_ci(n, exposure_min):
    lo = stats.chi2.ppf(0.025, 2 * n) / 2 if n > 0 else 0.0
    hi = stats.chi2.ppf(0.975, 2 * n + 2) / 2
    return [float(lo / exposure_min), float(hi / exposure_min)]


def km_quantiles(t, obs, qs=(0.25, 0.5, 0.75)):
    t, obs = np.asarray(t, float), np.asarray(obs, bool)
    ut = np.unique(t[obs])
    s, S = 1.0, []
    for u in ut:
        s *= 1 - ((t == u) & obs).sum() / (t >= u).sum()
        S.append(s)
    S = np.array(S)
    out = []
    for q in qs:
        idx = np.where(S <= 1 - q)[0]
        out.append(float(ut[idx[0]]) if len(idx) else float("nan"))
    tau = float(t.max())
    grid = np.concatenate([[0.0], ut[ut < tau], [tau]])
    surv = np.concatenate([[1.0], S[ut < tau]])
    return out, float(np.sum(np.diff(grid) * surv))


tempo = {}
for rnd in (1, 2):
    L = round_length(ev, rnd)
    st = stops[stops["round"] == rnd]
    bounds = np.concatenate([[0.0], np.sort(st.eff_at.values.astype(float)), [L]])
    reasons = list(st.sort_values("eff_at").reason.values) + ["Round end"]
    sub = acts[acts["round"] == rnd]
    series = {a: np.sort(sub[sub.athlete == a].eff.values.astype(float)) for a in "AB"}
    series["AB"] = merged_onsets(sub).eff.values.astype(float)
    for name, t in series.items():
        seg = seg_of(t, bounds[1:-1])
        comp, wait, wait_reason, lat, empty = [], [], [], [], 0.0
        for s in range(len(bounds) - 1):
            x = t[seg == s]
            if len(x) == 0:
                empty += bounds[s + 1] - bounds[s]
                continue
            lat.append(x[0] - bounds[s])
            comp += np.diff(x).tolist()
            w = bounds[s + 1] - x[-1]
            if w > 0:
                wait.append(w)
                wait_reason.append(reasons[s])
        comp, wait, lat = np.array(comp), np.array(wait), np.array(lat)
        n = len(t)
        n_seg = len(lat)
        times = np.concatenate([comp, wait])
        obs = np.concatenate([np.ones(len(comp), bool), np.zeros(len(wait), bool)])
        longest = float(times.max())
        (q1, med, q3), rmean = km_quantiles(times, obs)
        lo_t = np.concatenate([comp, wait])                                   # lower bound: ended when interrupted
        hi_t = np.concatenate([comp, np.full(len(wait), np.inf)])             # upper bound: outlast every interval seen
        qlo = np.percentile(lo_t, [25, 50, 75])
        hi_sorted = np.sort(hi_t)
        qhi = [float(hi_sorted[int(np.ceil(q * len(hi_sorted))) - 1]) for q in (0.25, 0.5, 0.75)]
        tempo[f"{name}R{rnd}"] = dict(
            onsets=n, effective_s=float(L), n_segments_with_onset=n_seg,
            n_complete=int(len(comp)), n_interrupted=int(len(wait)),
            time_complete=float(comp.sum()), time_waiting=float(wait.sum()), time_latency=float(lat.sum()),
            time_no_onset=float(empty),
            check_sum=float(comp.sum() + wait.sum() + lat.sum() + empty),
            tempo_count=float(60 * n / L), tempo_count_ci=poisson_rate_ci(n, L / 60),
            tempo_exclusion=float(60 * len(comp) / comp.sum()),
            tempo_at_risk=float(60 * len(comp) / (comp.sum() + wait.sum())),
            latency_median=float(np.median(lat)), completed_median=float(np.median(comp)),
            waits_by_cause={r: int(sum(1 for x in wait_reason if x == r)) for r in sorted(set(wait_reason))},
            median=dict(ended_when_interrupted=float(qlo[1]), kaplan_meier=med, outlast_all=qhi[1]),
            q3=dict(ended_when_interrupted=float(qlo[2]), kaplan_meier=q3, outlast_all=qhi[2]),
            mean_to_longest=dict(ended_when_interrupted=float(lo_t.mean()), kaplan_meier=rmean,
                                 outlast_all=float(np.concatenate([comp, np.full(len(wait), longest)]).mean())),
            longest_s=longest)
res["tempo"] = tempo
res["stoppage_causes"] = stops.groupby("reason").size().to_dict()

json.dump(res, open(OUT / "round3.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- printed summary
print("== A. null models (both rounds pooled; one-sided p)")
for coder in ("coder1", "coder2"):
    for name in ("shift", "permute"):
        print(f"-- {coder} / {name}")
        for k, v in nullres[coder][name].items():
            print(f"  {k:28s} obs {v['observed']:7.3f} | null mean {v['null_mean']:7.3f} "
                  f"({v['null_lo']:.3f} to {v['null_hi']:.3f}) p {v['p']:.4f} n {v['n_valid']}")
print("== B. interval models")
for k in ("pooled", "R1", "R2"):
    print(k, "n", models[k]["n"], "mixture modes", [round(v, 2) for v in models[k]["mixture"]["means_s"]])
    for m, v in models[k]["models"].items():
        print(f"  {m:20s} logL {v['loglik']:8.2f} k {v['k']} AIC {v['aic']:7.2f} BIC {v['bic']:7.2f} "
              f"dAIC {v['d_aic']:6.2f} dBIC {v['d_bic']:6.2f}")
for m, v in models["pooled"]["bootstrap_vs_single"].items():
    print(f"  bootstrap vs {m:12s} gain {v['loglik_gain_observed']:.2f} null median {v['null_median']:.2f} "
          f"97.5% {v['null_975']:.2f} p {v['p']:.4f}")
print("  shift surrogates", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in models["shift_surrogates"].items()})
print("exchange size", res["exchange_size"])
print("== C. tempo")
for k, v in tempo.items():
    print(f"{k:5s} N {v['onsets']} L {v['effective_s']:.2f} segs {v['n_segments_with_onset']} complete {v['n_complete']} "
          f"interrupted {v['n_interrupted']} | time complete {v['time_complete']:.1f} waiting {v['time_waiting']:.1f} "
          f"latency {v['time_latency']:.1f} empty {v['time_no_onset']:.1f} sum {v['check_sum']:.2f}")
    print(f"      tempo count {v['tempo_count']:.1f} ({v['tempo_count_ci'][0]:.1f}-{v['tempo_count_ci'][1]:.1f}) "
          f"exclusion {v['tempo_exclusion']:.1f} at-risk {v['tempo_at_risk']:.1f} | latency median {v['latency_median']:.2f} "
          f"completed median {v['completed_median']:.2f} | causes {v['waits_by_cause']}")
    print(f"      median {v['median']} q3 {v['q3']} mean {v['mean_to_longest']}")
print(res["stoppage_causes"])

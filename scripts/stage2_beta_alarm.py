"""S2BA: the beta_error alarm that stopped run S2b at phase C step 8550, measured (task S2BA, 2026-10-13).

The alarm (mdfm/train/loop.py ALARMS, "beta_error": ("log", "above", 2.0, 1000)) reads one number per 'log' record:
loop.health() on the first micro-step of the record's interval (log_every optimizer steps), the raw (not EMA)
weights in eval mode, the mean over the micro-step's windows with a body truth (synthetic AMASS windows,
losses.truth_mask) and over the 16 shape dimensions of |mu_b - beta_true|, mu_b the window's own posterior mean (not
pooled per subject). This script measures how noisy that number is, where its line comes from in the logs, what the
record that stopped S2b held, and what other readings of the same line would have done on every log that carries it.

Plan decision P10 (2026-11-25): parts 2 and 3 (--replay, --panel, --stage1-plans: the plans and the renders of the
synthetic AMASS bodies of the v1 body store, the SMPL+H skeleton) left with that store and that body; part 1 runs as
before, and the committed results.json keeps the three parts as written. Parts (each number of summary.md comes from
results.json of this folder):
1. Logs (always): every cache/runs/*/log.jsonl; per run and phase the records that carry beta_error, their spread,
   the records above the line from the alarm's first step (1,000) on, the lag-1 autocorrelation, the noise of
   successive differences, the linear trend; pooled per phase kind with an exact 95 percent interval on the share of
   records above 2.0; the readings of READINGS on every log (fired or not, first step, the largest value of the
   reading's statistic); their false-alarm projection on a phase C of 35,754 steps (i.i.d. records: exact for k
   consecutive records, by resampling the pooled phase C records for the others).
2. Composition (--replay): the phase C sampler of S2a and S2b replayed plan by plan from its fresh state (plans only,
   no window read: data/sampler.MixtureSampler.plan), checked at every checkpoint of the run against the checkpoint's
   sampler state (generator, step, credits, window tally); for each 'log' record the plan of its health micro-step
   (index 2 x (step - log_every), micro_per_step 2): windows, truth windows, distinct bodies (take, first knot),
   render pairs, distinct AMASS persons; beside it the logged value. Also every plan's truth windows (their
   distribution), and with --stage1-plans N the plans of v1's phase A and phase B samplers (configs of
   cache/runs/phaseA_root_full/ckpt_B_032044.pt) for the same counts.
3. Recompute (--replay with --panel): the truth windows of chosen health plans rendered on the CPU exactly as
   sampler.materialize renders them (the plan's synthetic items, body_store.windows, the renderer with
   numpy default_rng([plan seed, 1])), collated apart (the encoder attends within a window: model/masks.py, so a
   window's mu_b does not depend on the others) and encoded under chosen weights: the start (v1's phase B end,
   migrated to the stage-2 names as Trainer.init_stage2 migrates it, raw weights) and the raw weights of the S2a and
   S2b checkpoints. Validation: a record whose health weights are a checkpoint's (the record 50 steps after it, the
   start for the record at step 50) is recomputed against its logged value. Every S2b health plan is also encoded
   under fixed weights (the start and S2b ckpt_C_008000): the spread of the record at fixed weights, against the
   logged spread.

Reads (read only): log.jsonl and checkpoints of the run folders (torch.load weights_only, mmap), configs/stage2_s2a.yaml
and configs/stage2_s2b.yaml, the stores' tables and, for --panel, the synthetic AMASS bodies of the training split
(body store) that the plans name. No lockbox, EVAL, CODY or care_pd record, no real window, no GPU.

Run (mdfm environment, CPU):
  CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 python scripts/stage2_beta_alarm.py [--write]
Writes reports/bench/stage2_beta_alarm/results.json, summary.md and _provenance.json with --write.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.dirname(HERE)
if TREE not in sys.path:
    sys.path.insert(0, TREE)

TASK = "S2BA"
OUT = os.path.join("reports", "bench", "stage2_beta_alarm")
RUNS_DIR = os.path.join("cache", "runs")
START = os.path.join("cache", "runs", "phaseA_root_full", "ckpt_B_032044.pt")
LINE, FIRST = 2.0, 1000                    # loop.ALARMS["beta_error"]: above 2.0 from step 1,000 of the phase
PHASE_C_STEPS = 35754                      # stage2.steps of configs/stage2_s2a.yaml and stage2_s2b.yaml
LOG_EVERY = 50
STAGE2 = {"stage2_s2a": "configs/stage2_s2a.yaml", "stage2_s2b": "configs/stage2_s2b.yaml"}
ALARM_RECORD = ("stage2_s2b", 8550)
# readings of the line on a series of records: (name, kind, parameter); 'single' is the loop's today
READINGS = (("single", "consecutive", 1), ("consecutive_2", "consecutive", 2), ("consecutive_3", "consecutive", 3),
            ("mean_3", "mean", 3), ("mean_5", "mean", 5), ("median_5", "median", 5))
# phase kinds pooled for the rates: the reference runs of the program in that phase
POOLS = {"A": ("phaseA_fix_full", "phaseA_root_1", "phaseA_root_full", "pilot_v1_s2"),
         "B": ("phaseA_root_full", "pilot_v1_s2", "pilot_f2l2", "pilot_f2l4", "pilot_e1_jepa"),
         "C": ("stage2_s2a", "stage2_s2b")}
SIM_N, SIM_SEED = 20000, 20261013          # resampled phase C series for the false-alarm projection
PANEL = {"stage2_s2b": [50, 2050, 4050, 6050, 8050] + list(range(8100, 8551, 50)),
         "stage2_s2a": [50, 2050, 4050] + list(range(5550, 6001, 50))}
PANEL_CKPTS = {"stage2_s2a": [2000, 4000, 6000], "stage2_s2b": [2000, 4000, 6000, 8000, 8550]}
FIXED = ("start", "stage2_s2b:8000")       # weights under which every S2b health plan is encoded
BOOT_N, BOOT_SEED = 10000, 20261013


def rel(p):
    return os.path.relpath(os.path.abspath(p), TREE).replace("\\", "/")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def fnum(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------- part 1: the logs
def series(recs):
    """{phase: [(step, value)]} of the 'log' records' health.beta_error, the last record of each step (a resumed call
    logs a step again), in step order; the None values counted apart ({phase: n})."""
    by, none = {}, {}
    for r in recs:
        if r.get("event") != "log":
            continue
        ph, st = r.get("phase"), int(r.get("step", -1))
        b = (r.get("health") or {}).get("beta_error")
        if b is None:
            if "health" in r:
                none[ph] = none.get(ph, 0) + 1
            continue
        by.setdefault(ph, {})[st] = float(b)
    return {ph: sorted(d.items()) for ph, d in by.items()}, none


def reading_values(vals, kind, k):
    """The statistic of a reading at each record of a series of values (records before the alarm's first step left
    out by the caller): 'consecutive' the smallest of the last k values (the reading fires when it is above the
    line: k consecutive records above it), 'mean' the mean of the last k, 'median' their median; None until k
    records exist."""
    out = []
    for i in range(len(vals)):
        if i + 1 < k:
            out.append(None)
            continue
        w = vals[i + 1 - k:i + 1]
        out.append(float(min(w)) if kind == "consecutive" else float(np.mean(w)) if kind == "mean"
                   else float(np.median(w)))
    return out


def readings(steps, vals, line=LINE, first=FIRST):
    """{reading: {fired, first_step, max_statistic, margin}} of READINGS on one phase's series (records from `first`
    on)."""
    keep = [(s, v) for s, v in zip(steps, vals) if s >= first]
    st = [s for s, _ in keep]
    vs = [v for _, v in keep]
    out = {}
    for name, kind, k in READINGS:
        stat = reading_values(vs, kind, k)
        fired = [s for s, x in zip(st, stat) if x is not None and x > line]
        m = max((x for x in stat if x is not None), default=None)
        out[name] = {"fired": bool(fired), "first_step": fired[0] if fired else None, "n_fired": len(fired),
                     "max_statistic": m, "margin": None if m is None else line - m}
    return out


def ols(x, y):
    """(slope, its standard error) of y on x by least squares."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return None, None
    xc = x - x.mean()
    b = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    res = y - y.mean() - b * xc
    se = float(math.sqrt((res ** 2).sum() / (len(x) - 2) / (xc ** 2).sum()))
    return b, se


def phase_stats(steps, vals, line=LINE, first=FIRST):
    s, v = np.asarray(steps), np.asarray(vals, float)
    m = s >= first
    out = {"records": int(len(v)), "steps": [int(s.min()), int(s.max())] if len(s) else None,
           "log_every": int(np.median(np.diff(s))) if len(s) > 1 else None, "from_first": int(m.sum())}
    if m.sum() >= 2:
        w = v[m]
        slope, se = ols(s[m], w)
        d = np.diff(w)
        ac = float(np.corrcoef(w[:-1], w[1:])[0, 1]) if len(w) > 2 else None
        out.update(mean=float(w.mean()), sd=float(w.std(ddof=1)), median=float(np.median(w)),
                   p95=float(np.quantile(w, 0.95)), p99=float(np.quantile(w, 0.99)), min=float(w.min()),
                   max=float(w.max()), max_step=int(s[m][int(np.argmax(w))]), above=int((w > line).sum()),
                   lag1_autocorrelation=ac, diff_sd_over_sqrt2=float(d.std(ddof=1) / math.sqrt(2)),
                   slope_per_1000_steps=None if slope is None else 1000.0 * slope,
                   slope_se_per_1000_steps=None if se is None else 1000.0 * se,
                   z_of_max=float((w.max() - w.mean()) / w.std(ddof=1)))
    return out


def binom_cdf(k, n, p):
    """P(X <= k), X ~ Binomial(n, p)."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    lp, lq = math.log(p), math.log1p(-p)
    return float(sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp
                              + (n - i) * lq) for i in range(0, k + 1)))


def clopper_pearson(k, n, level=0.95):
    """Exact interval of a binomial share k / n, by bisection on the binomial distribution."""
    a = (1 - level) / 2

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    low = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) < a)
    high = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) > a)
    return [low, high]


def p_no_run(n, k, p):
    """P(no k consecutive successes in n i.i.d. trials of success probability p), exact (dynamic programme)."""
    state = np.zeros(k)
    state[0] = 1.0
    for _ in range(int(n)):
        new = np.zeros(k)
        new[0] = state.sum() * (1 - p)
        new[1:] = state[:-1] * p
        state = new
    return float(state.sum())


def records_in_phase(steps=PHASE_C_STEPS, every=LOG_EVERY, first=FIRST):
    """The 'log' records of a phase of `steps` steps from the alarm's first step on."""
    return len([s for s in range(every, steps + 1, every) if s >= first])


def projection(pool, line=LINE, steps=PHASE_C_STEPS, n_sim=SIM_N, seed=SIM_SEED):
    """False alarms of each reading over one phase C of `steps` steps of i.i.d. records: per record the share p of
    the pooled phase C records above the line and its exact upper bound; P(the reading fires at least once) exact
    for k consecutive records at both, and by n_sim resampled series of the pooled records for every reading."""
    n = records_in_phase(steps)
    k_above = int((np.asarray(pool) > line).sum())
    p = k_above / len(pool)
    ci = clopper_pearson(k_above, len(pool))
    out = {"records_per_phase": n, "pool": len(pool), "above": k_above, "p": p, "p_interval": ci, "readings": {}}
    from numpy.lib.stride_tricks import sliding_window_view
    rng = np.random.default_rng(seed)
    pool = np.asarray(pool, float)
    fires = {name: 0 for name, _, _ in READINGS}
    for _ in range(int(n_sim)):
        s = pool[rng.integers(len(pool), size=n)]
        for name, kind, k in READINGS:
            if kind == "consecutive":
                hit = np.convolve((s > line).astype(int), np.ones(k, int), "valid").max() >= k
            elif kind == "mean":
                hit = (np.convolve(s, np.ones(k) / k, "valid") > line).any()
            else:
                hit = (np.median(sliding_window_view(s, k), axis=1) > line).any()
            fires[name] += int(bool(hit))
    for name, kind, k in READINGS:
        r = {"resampled_fire_share": fires[name] / n_sim}
        if kind == "consecutive":
            r.update(exact_fire_at_p=1 - p_no_run(n, k, p), exact_fire_at_p_high=1 - p_no_run(n, k, ci[1]))
        out["readings"][name] = r
    return out


def logs_part(tree=TREE):
    runs, empty = {}, []
    for path in sorted(glob.glob(os.path.join(tree, RUNS_DIR, "*", "log.jsonl"))):
        name = os.path.basename(os.path.dirname(path))
        if name.startswith("._"):
            continue
        recs = read_jsonl(path)
        by, none = series(recs)
        if not by:
            empty.append(name)
            continue
        alarms = [{"step": r.get("step"), "phase": r.get("phase"), "alarms": r.get("alarms")}
                  for r in recs if r.get("event") == "alarm"]
        ent = {"log": rel(path), "sha256": sha256_file(path), "none_values": none, "alarm_events": alarms,
               "phases": {}}
        for ph, sv in by.items():
            st, vs = [s for s, _ in sv], [v for _, v in sv]
            ent["phases"][ph] = dict(phase_stats(st, vs), readings=readings(st, vs))
        runs[name] = ent
    pools = {}
    for kind, names in POOLS.items():
        vals = []
        for n in names:
            sv = None
            if n in runs:
                path = os.path.join(tree, RUNS_DIR, n, "log.jsonl")
                sv = series(read_jsonl(path))[0].get(kind)
            vals += [v for s, v in (sv or []) if s >= FIRST]
        a = int((np.asarray(vals) > LINE).sum()) if vals else 0
        pools[kind] = {"runs": list(names), "records": len(vals), "above": a,
                       "share": a / len(vals) if vals else None,
                       "interval": clopper_pearson(a, len(vals)) if vals else None,
                       "mean": float(np.mean(vals)) if vals else None,
                       "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None}
    pool_c = []
    for n in POOLS["C"]:
        pool_c += [v for s, v in series(read_jsonl(os.path.join(tree, RUNS_DIR, n, "log.jsonl")))[0].get("C", [])
                   if s >= FIRST]
    s2b = dict(series(read_jsonl(os.path.join(tree, RUNS_DIR, "stage2_s2b", "log.jsonl")))[0]["C"])
    s2a = dict(series(read_jsonl(os.path.join(tree, RUNS_DIR, "stage2_s2a", "log.jsonl")))[0]["C"])
    common = sorted(s for s in set(s2a) & set(s2b) if s >= FIRST)
    compare = {"steps": [common[0], common[-1]] if common else None, "records": len(common),
               "s2a_mean": float(np.mean([s2a[s] for s in common])), "s2b_mean": float(np.mean([s2b[s] for s in common])),
               "s2a_sd": float(np.std([s2a[s] for s in common], ddof=1)),
               "s2b_sd": float(np.std([s2b[s] for s in common], ddof=1))}
    d = np.array([s2b[s] for s in common]) - np.mean([s2b[s] for s in common])
    e = np.array([s2a[s] for s in common]) - np.mean([s2a[s] for s in common])
    se = math.sqrt(d.var(ddof=1) / len(d) + e.var(ddof=1) / len(e))
    compare.update(difference=compare["s2b_mean"] - compare["s2a_mean"], difference_se=se)
    by_k = {}
    for name, sv in (("stage2_s2a", s2a), ("stage2_s2b", s2b)):
        rows = []
        for lo in range(1000, max(sv) + 1, 1000):
            w = [v for s, v in sv.items() if lo <= s < lo + 1000]
            if w:
                rows.append({"from": lo, "to": lo + 950, "records": len(w), "mean": float(np.mean(w)),
                             "max": float(np.max(w))})
        by_k[name] = rows
    early = {n: float(np.mean([v for s, v in sv.items() if s < FIRST])) for n, sv in (("stage2_s2a", s2a),
                                                                                     ("stage2_s2b", s2b))}
    alarm_rec = {"value": s2b.get(ALARM_RECORD[1]),
                 "rank_in_run": int(sum(1 for v in s2b.values() if v >= s2b.get(ALARM_RECORD[1], 0))),
                 "previous": [{"step": s, "value": s2b[s]} for s in sorted(s2b) if ALARM_RECORD[1] - 300 <= s
                              < ALARM_RECORD[1]]}
    return {"runs": runs, "no_beta_error": empty, "pools": pools, "projection_C": projection(pool_c),
            "s2a_vs_s2b": compare, "by_thousand": by_k, "before_first_mean": early, "alarm_record": alarm_rec,
            "records_per_phase_C": records_in_phase()}


# ---------------------------------------------------------------- part 2: the plans
# ---------------------------------------------------------------- part 3: recompute on the CPU
TAIL_DRAWS, TAIL_BOOT = 20, 200


# ---------------------------------------------------------------- summary
def summary_md(R):
    L = ["# The beta_error alarm of run S2b (task S2BA)", "",
         "Dev diagnostic, not a gate read. Every number below is in results.json of this folder, written by "
         "scripts/stage2_beta_alarm.py.", ""]
    lg = R["logs"]
    L += ["## 1. The logs", "",
          f"Line {LINE} from step {FIRST} of the phase (mdfm/train/loop.py ALARMS). Records from step {FIRST} on.", "",
          "| run | phase | records | mean | sd | max (step) | above 2.0 | lag-1 autocorr. | diff. sd / sqrt 2 | "
          "slope per 1000 steps (se) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, ent in sorted(lg["runs"].items()):
        for ph, st in sorted(ent["phases"].items()):
            if "mean" not in st:
                L.append(f"| {name} | {ph} | {st['from_first']} | | | | | | | |")
                continue
            L.append(f"| {name} | {ph} | {st['from_first']} | {st['mean']:.3f} | {st['sd']:.3f} | {st['max']:.3f} "
                     f"({st['max_step']}) | {st['above']} | {fnum(st['lag1_autocorrelation'])} | "
                     f"{st['diff_sd_over_sqrt2']:.3f} | {fnum(st['slope_per_1000_steps'], 4)} "
                     f"({fnum(st['slope_se_per_1000_steps'], 4)}) |")
    L += ["", "Logs without a beta_error record: " + ", ".join(lg["no_beta_error"]) + ".", "",
          "Pooled per phase kind (records from step 1,000 on; exact 95 percent interval of the share above 2.0):", ""]
    for k, p in lg["pools"].items():
        L.append(f"- phase {k} ({', '.join(p['runs'])}): {p['records']} records, {p['above']} above 2.0, share "
                 f"{fnum(p['share'], 4)} [{fnum(p['interval'][0], 4)}, {fnum(p['interval'][1], 4)}]; mean "
                 f"{fnum(p['mean'])}, sd {fnum(p['sd'])}")
    ar = lg["alarm_record"]
    L += ["", f"The record of the stop: S2b step {ALARM_RECORD[1]}, {ar['value']:.4f}, rank {ar['rank_in_run']} of "
              f"the run's records; the six before it: " + ", ".join(f"{x['step']} {x['value']:.3f}"
                                                                    for x in ar["previous"]) + "."]
    c = lg["s2a_vs_s2b"]
    L += ["", "## 2. S2a against S2b", "",
          f"Common steps {c['steps'][0]} to {c['steps'][1]} ({c['records']} records each): S2a mean {c['s2a_mean']:.3f} "
          f"(sd {c['s2a_sd']:.3f}), S2b mean {c['s2b_mean']:.3f} (sd {c['s2b_sd']:.3f}); S2b minus S2a "
          f"{c['difference']:+.3f} (se {c['difference_se']:.3f}). Mean before step 1,000: S2a "
          f"{lg['before_first_mean']['stage2_s2a']:.3f}, S2b {lg['before_first_mean']['stage2_s2b']:.3f}.", "",
          "| run | steps | records | mean | max |", "|---|---|---|---|---|"]
    for name, rows in lg["by_thousand"].items():
        for r in rows:
            L.append(f"| {name} | {r['from']} to {r['to']} | {r['records']} | {r['mean']:.3f} | {r['max']:.3f} |")
    L += ["", "## 3. Readings of the line on every log", "",
          "A reading fires when its statistic is above 2.0 (records from step 1,000 on): single, the loop's today; "
          "consecutive_k, k records in a row above the line; mean_k and median_k, the mean and median of the last k "
          "records.", "", "| run | phase | " + " | ".join(n for n, _, _ in READINGS) + " |",
          "|---|---|" + "---|" * len(READINGS)]
    for name, ent in sorted(lg["runs"].items()):
        for ph, st in sorted(ent["phases"].items()):
            cells = []
            for n, _, _ in READINGS:
                r = st["readings"][n]
                if r["max_statistic"] is None:
                    cells.append("n/a")
                else:
                    cells.append(f"{'FIRES at ' + str(r['first_step']) if r['fired'] else 'no'} (max "
                                 f"{r['max_statistic']:.3f})")
            L.append(f"| {name} | {ph} | " + " | ".join(cells) + " |")
    pj = lg["projection_C"]
    L += ["", f"Projection on one phase C of {PHASE_C_STEPS:,} steps ({pj['records_per_phase']} records from step "
              f"1,000), records i.i.d. from the pooled phase C records ({pj['pool']}, {pj['above']} above 2.0; p "
              f"{pj['p']:.4f}, exact interval [{pj['p_interval'][0]:.4f}, {pj['p_interval'][1]:.4f}]): the share of "
              f"phases in which each reading fires at least once.", "",
          "| reading | resampled pooled records | exact at p | exact at p's upper bound |", "|---|---|---|---|"]
    for n, kind, k in READINGS:
        r = pj["readings"][n]
        L.append(f"| {n} | {r['resampled_fire_share']:.4f} | {fnum(r.get('exact_fire_at_p'), 4)} | "
                 f"{fnum(r.get('exact_fire_at_p_high'), 4)} |")
    if R.get("replay"):
        L += ["", "## 4. What each record held (plan replay)", ""]
        for run, rp in R["replay"].items():
            bad = [c for c in rp["checks"] if not c["all"]]
            how = "yes, every one" if not bad else ("not at " + ", ".join(
                f"{c['checkpoint']} (" + ", ".join(f"{a} {'equal' if c[a] else 'differs'}" for a in
                                                   ("step", "rng", "credit", "window_tally") if a in c)
                + (f"; tally difference {c['tally_difference']}" if c.get("tally_difference") else "") + ")"
                for c in bad) + ": the plans of the segment that ends there are left out (the plans alone do not "
                "reproduce the training's draws there; sampler.materialize, which the replay does not run, can drop a "
                "planned window and so move the window tally), and the next segment starts from the checkpoint's state")
            L.append(f"- {run}: {rp['plans']} plans replayed in {rp['seconds']:.0f} s, {rp['plans_verified']} verified; "
                     f"sampler state equal to the checkpoint's at {', '.join(str(c['checkpoint']) for c in rp['checks'])}: "
                     f"{how}. Every verified plan: truth windows mean "
                     f"{rp['plans_truth']['mean']:.2f}, median {rp['plans_truth']['median']:.0f}; share of plans with at "
                     f"most 2, 4 truth windows {rp['plans_truth']['share_le']['2']:.4f}, "
                     f"{rp['plans_truth']['share_le']['4']:.4f}; with at most 1, 2 AMASS persons "
                     f"{rp['plans_truth']['persons_share_le']['1']:.4f}, {rp['plans_truth']['persons_share_le']['2']:.4f}.")
            a = rp.get("association")
            if a:
                L.append(f"  Verified health records from step 1,000 ({a['records']}): Spearman of the logged value with the "
                         f"truth windows {a['spearman_truth']:+.3f}, with the persons {a['spearman_persons']:+.3f}; "
                         + "; ".join(f"{b['persons']} persons: {b['records']} records, mean {b['mean']:.3f}, max "
                                     f"{b['max']:.3f}" for b in a["by_persons"]) + ".")
        rec = R["replay"]["stage2_s2b"]["records"].get(ALARM_RECORD[1]) or \
            R["replay"]["stage2_s2b"]["records"].get(str(ALARM_RECORD[1]))
        if rec:
            L.append(f"- The record of the stop (S2b step {ALARM_RECORD[1]}, plan {rec['plan']}): {rec['windows']} "
                     f"windows, {rec['truth']} with a body truth, {rec['bodies']} bodies ({rec['pairs']} render pairs), "
                     f"{rec['persons']} AMASS persons ({', '.join(rec['person_ids'])}).")
        if R.get("stage1_plans"):
            for ph, s in R["stage1_plans"].items():
                L.append(f"- v1's phase {ph} sampler, {s['plans']} plans: windows mean {s['windows_mean']:.1f}, truth "
                         f"windows mean {s['truth_mean']:.2f} (median {s['truth_median']:.0f}), AMASS persons mean "
                         f"{s['persons_mean']:.2f}; share with at most 2 persons {s['persons_share_le']['2']:.4f}.")
    pn = R.get("panel")
    if pn:
        L += ["", "## 5. Recomputed on the CPU", "",
              f"Migration plan of the start {pn['plan_sha256'][:12]}..., the runs' init_stage2 plan "
              f"{pn['plan_sha256_logged'][:12]}...: {'equal' if pn['plan_matches'] else 'DIFFERENT'}. "
              f"{pn['rendered']} truth sets rendered.", "", "Validation (recomputed at the record's own weights):", ""]
        for v in pn["validation"]:
            L.append(f"- {v['run']} step {v['step']} under {v['weights']}: {v['recomputed']:.4f} against logged "
                     f"{v['logged']:.4f} (difference {v['difference']:+.5f})")
        L += ["", "Every S2b health record from step 1,000 under fixed weights:", ""]
        for w, f in pn["fixed_weights"].items():
            L.append(f"- {w}: {f['records']} records, mean {f['mean']:.3f}, sd {f['sd']:.3f}, max {f['max']:.3f}, "
                     f"above 2.0: {f['above']}")
            tm = f.get("tail_model")
            if tm:
                pj = tm["projection"]
                L.append(f"  Cluster model ({tm['plans']} replayed S2b plans x {TAIL_DRAWS} draws; clusters per size "
                         f"{tm['clusters']}): share of records above 2.0 {tm['p']:.5f} [{tm['interval'][0]:.5f}, "
                         f"{tm['interval'][1]:.5f}]; over {pj['records_per_phase']} records of a phase C, P(fires) "
                         + ", ".join(f"{k} {pj[k]['fire_at_p']:.4f} (at the upper bound {pj[k]['fire_at_p_high']:.4f})"
                                     for k in ("consecutive_1", "consecutive_2", "consecutive_3")) + ".")
        ap = pn.get("alarm_plan")
        if ap:
            L += ["", f"The stop's micro-step (persons {', '.join(ap['persons'])}; mean |beta_true| per window "
                      f"{', '.join(f'{x:.3f}' for x in ap['beta_size'])}; panel windows' mean |beta_true| median "
                      f"{pn['beta_size']['median']:.3f}, 90th percentile {pn['beta_size']['p90']:.3f}, max "
                      f"{pn['beta_size']['max']:.3f}):", ""]
            for w, v in ap["values"].items():
                L.append(f"- {w}: {v:.4f} (windows {', '.join(f'{x:.3f}' for x in ap['per_window'][w])})")
        where = "; ".join(f"{run} records {', '.join(str(s) for s in ss)}" for run, ss in PANEL.items())
        L += ["", f"Panel windows ({where}), mean per-window error and paired difference against the start (person "
                  f"clusters, 95 percent interval of {BOOT_N} resamples); start mean "
                  f"{fnum(pn['panel_start_mean_error'])}:", ""]
        for w, p in pn["paired_vs_start"].items():
            L.append(f"- {w}: mean {p['mean_error']:.3f}, minus start {p['difference_vs_start']:+.3f} "
                     f"[{p['interval'][0]:+.3f}, {p['interval'][1]:+.3f}] ({p['windows']} windows, {p['clusters']} "
                     f"clusters)")
        L += ["", f"Under S2b ckpt_C_008000, over {pn['windows_8000']} truth windows: correlation of a window's error "
                  f"with its mean |beta_true| {fnum(pn['error_vs_beta_size_corr_8000'])}; highest mean errors: "
                  + ", ".join(f"{t['person']} {t['mean_error']:.3f} ({t['windows']} windows)"
                              for t in pn["top_persons_8000"]) + "."]
    return "\n".join(L) + "\n"


def write(R, out_dir):
    from mdfm.gates import common
    text = summary_md(R)
    common.assert_no_em_dash(text, "summary.md")
    os.makedirs(out_dir, exist_ok=True)
    common.write_text(os.path.join(out_dir, "results.json"), json.dumps(R, indent=1, allow_nan=False, default=str) + "\n")
    common.write_text(os.path.join(out_dir, "summary.md"), text)
    try:
        spec = importlib.util.spec_from_file_location("_s2ba_stamp", os.path.join(HERE, "moveatlas_stamp.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        stamp = {"head": mod.stamp().get("head")}
    except Exception as e:  # noqa: BLE001  (reported; the measurement reads no MoveAtlas file)
        stamp = {"error": f"{type(e).__name__}: {e}"}
    prov = {"script": "scripts/stage2_beta_alarm.py", "task": TASK, "label": "dev diagnostic, not a gate read",
            "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": sys.version.split()[0], "moveatlas_stamp": stamp,
            "code_sha256": common.code_sha256([os.path.abspath(__file__)]), "argv": R.get("argv"),
            "environment": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")}}
    common.write_text(os.path.join(out_dir, "_provenance.json"), json.dumps(prov, indent=1) + "\n")
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    R = {"task": TASK, "label": "dev diagnostic, not a gate read", "argv": sys.argv[1:] if argv is None else argv,
         "line": LINE, "first_step": FIRST, "logs": logs_part(TREE)}
    text = summary_md(R)
    print(text)
    if a.write:
        write(R, os.path.join(TREE, a.out))
    return 0

if __name__ == "__main__":
    sys.exit(main())

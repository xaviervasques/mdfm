"""Bradykinesia measurement benchmark on the synthetic patient's truth (docs/notes/PUBLICATION_STRATEGY_2026-11-29.md
section 4, item 1, its third family after tremor_v1 and gait_v1): a standard cycle-detection reading of the repeated
tasks of MDS-UPDRS 3.4 to 3.8 run on the catalogue's bradykinesia clips, scored against the cycles and pauses each
clip was built from.

Clips: the catalogue set's brady_* clips (finger tapping 3.4, hand movements 3.5, pronation-supination 3.6, toe
tapping 3.7, leg agility 3.8; level 0, decrement, interruptions, arrest and slowing ladders), built here
(scripts/render_skeleton_catalogue.py set_specs). Truth (the truth record's params): the cycles (count, start, period,
amplitude), the pauses (hesitations and arrests: their number), the rate.

Channels (the same points on two clocks):
- video: the clip's catalogue data file (<store>/synth_viewer/catalogue_open, the page's 30 frames per second, 1 mm
  rounding) with isotropic 3D keypoint noise KEYPOINT_SD_MM (0, 3, 6 mm), as a pose estimator gives;
- marker: the same points from the build at the body's rate (100 Hz, exact), as an optical marker system gives.
Task signal (TASK_SIGNAL), from points only: finger tapping the index-to-thumb tip distance; hand movements the index
tip to wrist distance; pronation-supination the rotation of the hand's index-to-pinky base line about the forearm
(elbow to wrist), unwrapped; toe tapping the toe tip's height; leg agility the ankle's height.
Reading (the usual cycle detection, none of its constants set on the truth):
- polarity: the signal turned so that the movement goes up from the rest it starts in (the median of its first 0.2 s
  above the mid-range: turned), since a cycle leaves the rest posture and returns to it;
- the task frequency f0: the Welch peak in BAND_HZ of the signal less its mean;
- cycles: the signal's peaks (scipy.signal.find_peaks) at least MIN_GAP_PERIODS / f0 apart and of prominence at least
  PROMINENCE_SHARE of the signal's 5 to 95 percent range; a cycle's amplitude is its peak less the lowest value since
  the previous peak (the first: since the task's start);
- rate: (cycles - 1) / (last peak - first peak);
- interruptions: peak intervals longer than PAUSE_FACTOR times the median interval;
- decrement: the mean amplitude of the last three cycles over the first three (ratio; truth from the truth's cycle
  amplitudes), a decrement read when the ratio is below DECREMENT_RATIO.
Scores per channel: the cycle count exact (10), the interruption count exact, the rate's relative error, the ratio's
error, the decrement call against the truth's; by task, criterion and grade.
Outputs reports/synth/benchmark/brady_v1/: clips.csv, summary.json, summary.md.

    PYTHONDONTWRITEBYTECODE=1 USERPROFILE=... CUDA_VISIBLE_DEVICES=-1 <conda>/envs/mdfm/python.exe
        scripts/synth_brady_benchmark.py [--only SUBSTRING ...]
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

OUT = os.path.join(ROOT, "reports", "synth", "benchmark", "brady_v1")
DATA_FROM = "<store>/synth_viewer/catalogue_open"
SEED = 20261202                 # [cfg]
KEYPOINT_SD_MM = (0.0, 3.0, 6.0)   # [cfg] the video keypoint's 3D noise (tremor_v1's levels)
BAND_HZ = (0.4, 6.0)            # [cfg] the task frequencies searched (the slowest ladders near 0.5 Hz, tapping 3.7)
WELCH_S = 4.0                   # [cfg]
MIN_GAP_PERIODS = 0.5           # [cfg] two peaks at least half a period apart
PROMINENCE_SHARE = 0.3          # [cfg] of the 5 to 95 percent range
PAUSE_FACTOR = 1.5              # [cfg] an interval this many times the median is an interruption
DECREMENT_RATIO = 0.85          # [cfg] the last three cycles under this share of the first three: a decrement
N_EDGE = 3                      # cycles averaged at each end
TASK_OF = {"ft": "finger_tapping", "hm": "hand_movements", "ps": "pronation_supination", "tt": "toe_tapping",
           "la": "leg_agility"}
TASK_SIGNAL = {"finger_tapping": "index-to-thumb tip distance", "hand_movements": "index tip to wrist distance",
               "pronation_supination": "hand base line's rotation about the forearm",
               "toe_tapping": "toe tip height", "leg_agility": "ankle height"}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def task_signal(P, names, task, side):
    """(T,) the task signal of points P (T, N, 3) in mm (TASK_SIGNAL)."""
    ix = {n: i for i, n in enumerate(names)}

    def p(n):
        return P[:, ix[f"{side}_{n}"]]
    if task == "finger_tapping":
        return np.linalg.norm(p("index_tip") - p("thumb_tip"), axis=1)
    if task == "hand_movements":
        return np.linalg.norm(p("index_tip") - p("wrist"), axis=1)
    if task == "pronation_supination":
        ax = p("wrist") - p("elbow")
        ax = ax / np.linalg.norm(ax, axis=1, keepdims=True)
        v = p("pinky1") - p("index1")
        v = v - np.sum(v * ax, axis=1, keepdims=True) * ax
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        u0 = v[0]
        w0 = np.cross(ax[0], u0)
        ang = np.arctan2(np.sum(v * w0, axis=1), np.sum(v * u0, axis=1))
        return np.degrees(np.unwrap(ang))
    if task == "toe_tapping":
        return p("toe_tip")[:, 1]
    if task == "leg_agility":
        return p("ankle")[:, 1]
    raise ValueError(task)


def read_cycles(x, fs, t_start=0.0):
    """{'f0', 'n_cycles', 'rate_hz', 'n_interruptions', 'ratio', 'amplitudes'} of a task signal (module docstring)."""
    x = np.asarray(x, np.float64)
    k0 = int(round(t_start * fs))
    y = x[k0:] - np.mean(x[k0:])
    rest = float(np.median(y[:max(1, int(0.2 * fs))]))       # the task starts from rest: excursions point away from it
    if rest > 0.5 * (float(np.max(y)) + float(np.min(y))):
        y = -y
    f, pw = signal.welch(y, fs=fs, nperseg=min(len(y), int(WELCH_S * fs)))
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    f0 = float(f[int(np.argmax(np.where(band, pw, -np.inf)))])
    rng = float(np.percentile(y, 95) - np.percentile(y, 5))
    pk, _ = signal.find_peaks(y, distance=max(1, int(MIN_GAP_PERIODS * fs / f0)), prominence=PROMINENCE_SHARE * rng)
    amps, prev = [], 0
    for k in pk:
        amps.append(float(y[k] - np.min(y[prev:k + 1])))
        prev = k
    n = len(pk)
    rate = (n - 1) / ((pk[-1] - pk[0]) / fs) if n >= 2 else None
    iv = np.diff(pk) / fs
    n_int = int(np.sum(iv > PAUSE_FACTOR * np.median(iv))) if len(iv) >= 2 else 0
    ratio = (float(np.mean(amps[-N_EDGE:]) / np.mean(amps[:N_EDGE])) if n >= 2 * N_EDGE and np.mean(amps[:N_EDGE]) > 0
             else None)
    return {"f0": f0, "n_cycles": n, "rate_hz": rate, "n_interruptions": n_int, "ratio": ratio, "amplitudes": amps}


def truth_of(params):
    """{'n_cycles', 'n_pauses', 'rate_hz', 'ratio', 'start_s'} of a bradykinesia truth's params."""
    cyc = params.get("cycles") or []
    amp = [c.get("amplitude", c.get("amplitude_deg")) for c in cyc]
    amp = [float(a) for a in amp if a is not None]
    ratio = float(np.mean(amp[-N_EDGE:]) / np.mean(amp[:N_EDGE])) if len(amp) >= 2 * N_EDGE else None
    return {"n_cycles": len(cyc) or params.get("n_cycles"), "n_pauses": int(params.get("n_hesitations") or 0)
            + int(params.get("n_arrests") or 0), "rate_hz": params.get("rate_hz") or params.get("level0_hz"),
            "ratio": ratio, "start_s": float(params.get("start_s") or 0.0)}


def data_points(clip):
    p = f"{DATA_FROM}/data/SYNTHETIC_{clip}_skeleton.json.gz"
    if not os.path.exists(p):
        return None, None, None
    with gzip.open(p, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    s = d["skeleton"]
    a = np.asarray(s["positions_mm_delta"], dtype=np.float64).reshape(s["n_frames"], s["n_points"], 3)
    return np.cumsum(a, axis=0), s["names"], float(s["fps"])


def _q(v, q):
    return round(float(np.quantile(v, q)), 4) if len(v) else None


def summarise(rows):
    out = {}
    for ch in sorted({r["channel"] for r in rows}):
        rs = [r for r in rows if r["channel"] == ch]

        def block(v):
            rate = [abs(r["rate_rel_error"]) for r in v if r["rate_rel_error"] is not None]
            rat = [abs(r["ratio_error"]) for r in v if r["ratio_error"] is not None]
            dec = [r for r in v if r["decrement_call"] is not None and r["true_decrement"] is not None]
            return {"clips": len(v), "cycles_exact": sum(r["n_cycles"] == r["true_n_cycles"] for r in v),
                    "interruptions_exact": sum(r["n_interruptions"] == r["true_n_pauses"] for r in v),
                    "rate_abs_rel_error_median": _q(rate, 0.5), "ratio_abs_error_median": _q(rat, 0.5),
                    "decrement_call_right": sum(r["decrement_call"] == r["true_decrement"] for r in dec),
                    "decrement_calls": len(dec)}
        out[ch] = {"all": block(rs), "by_task": {t: block([r for r in rs if r["task"] == t])
                                                 for t in sorted({r["task"] for r in rs})},
                   "by_criterion": {c: block([r for r in rs if r["criterion"] == c])
                                    for c in sorted({r["criterion"] for r in rs})}}
    return out


def git_head():
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def md(meta, summary, left_out):
    L = ["# Bradykinesia measurement benchmark on the synthetic patient's truth (version 1)", "",
         f"SYNTHETIC clips, no person. scripts/synth_brady_benchmark.py at {meta['git_head']} (SHA-256 "
         f"{meta['script_sha256'][:12]}), synth code {meta['synth_code_sha256'][:12]}, seed {SEED}; "
         f"{meta['clips_read']} clips read, {len(left_out)} left out (listed in summary.json).", "",
         "Truth: the cycles and pauses each clip was built from. Reading: Welch frequency, peak detection, "
         f"interruptions as intervals over {PAUSE_FACTOR} times the median, decrement as the last three cycles' mean "
         f"amplitude over the first three's (called under {DECREMENT_RATIO}). Channels: video at the page's 30 fps "
         "with 0, 3 or 6 mm keypoint noise; marker at the body's 100 Hz, exact.", "",
         "| channel | clips | cycles exact | interruptions exact | rate, abs relative error median | decrement ratio, "
         "abs error median | decrement call right |", "|---|---|---|---|---|---|---|"]
    for ch, s in summary.items():
        a = s["all"]
        L.append(f"| {ch} | {a['clips']} | {a['cycles_exact']} | {a['interruptions_exact']} | "
                 f"{a['rate_abs_rel_error_median']} | {a['ratio_abs_error_median']} | {a['decrement_call_right']} of "
                 f"{a['decrement_calls']} |")
    for key, title in (("by_task", "task"), ("by_criterion", "criterion")):
        L += ["", f"## By {title}", "", f"| channel | {title} | clips | cycles exact | interruptions exact | rate error "
              "median | ratio error median | decrement call right |", "|---|---|---|---|---|---|---|---|"]
        for ch, s in summary.items():
            for k, a in s[key].items():
                L.append(f"| {ch} | {k} | {a['clips']} | {a['cycles_exact']} | {a['interruptions_exact']} | "
                         f"{a['rate_abs_rel_error_median']} | {a['ratio_abs_error_median']} | "
                         f"{a['decrement_call_right']} of {a['decrement_calls']} |")
    if left_out:
        L += ["", "## Left out", ""] + [f"- {c}: {w}" for c, w in sorted(left_out.items())]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None, help="clip id substrings")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    torch.set_num_threads(4)
    R = _load("render_skeleton_catalogue_for_brady_bench", "scripts/render_skeleton_catalogue.py")
    all_specs = R.set_specs("catalogue", list(R.DEFAULT_MODULES))
    specs = [s for s in all_specs if s.clip_id.startswith("brady_")]
    if a.only:
        specs = [s for s in specs if any(o in s.clip_id for o in a.only)]
    state = R.CodeState(all_specs, [])
    rows, left_out, t0 = [], {}, time.time()
    for k, s in enumerate(specs):
        code = s.clip_id.split("_")[2]
        task = TASK_OF.get(code)
        body, truth = s.build()
        p = truth.get("params") or {}
        side = p.get("side")
        if task is None or side not in ("left", "right") or p.get("task", task) != task:
            left_out[s.clip_id] = f"task {p.get('task')!r} side {side!r}: not one of the five tasks on one side"
            continue
        tr = truth_of(p)
        crit = p.get("criterion") or ("level 0" if truth.get("grade") in (0, None) else "")
        base = {"clip_id": s.clip_id, "task": task, "criterion": crit, "grade": truth.get("grade"), "side": side,
                "true_n_cycles": tr["n_cycles"], "true_n_pauses": tr["n_pauses"],
                "true_rate_hz": None if tr["rate_hz"] is None else round(float(tr["rate_hz"]), 4),
                "true_ratio": None if tr["ratio"] is None else round(tr["ratio"], 4),
                "true_decrement": None if tr["ratio"] is None else tr["ratio"] < DECREMENT_RATIO}
        rng = np.random.default_rng([SEED, k])
        chans = []
        sk = R.catalogue_skeleton(body, fps=float(body.rate))
        chans.append(("marker_100hz", 1000.0 * np.asarray(sk.positions), list(sk.names), float(body.rate)))
        Pv, nv, fps = data_points(s.clip_id)
        if Pv is None:
            left_out[s.clip_id + " (video)"] = "no catalogue data file"
        else:
            for sd in KEYPOINT_SD_MM:
                chans.append((f"video_{sd:g}mm", Pv + rng.normal(0.0, sd, Pv.shape), nv, fps))
        for ch, P, names, fs in chans:
            r = read_cycles(task_signal(P, names, task, side), fs, max(0.0, tr["start_s"] - 0.25))
            rel = (None if r["rate_hz"] is None or not tr["rate_hz"] else
                   round((r["rate_hz"] - float(tr["rate_hz"])) / float(tr["rate_hz"]), 4))
            rows.append({**base, "channel": ch, "f0_hz": round(r["f0"], 3), "n_cycles": r["n_cycles"],
                         "rate_hz": None if r["rate_hz"] is None else round(r["rate_hz"], 4), "rate_rel_error": rel,
                         "n_interruptions": r["n_interruptions"],
                         "ratio": None if r["ratio"] is None else round(r["ratio"], 4),
                         "ratio_error": (None if r["ratio"] is None or tr["ratio"] is None
                                         else round(r["ratio"] - tr["ratio"], 4)),
                         "decrement_call": None if r["ratio"] is None else r["ratio"] < DECREMENT_RATIO})
        got = [x for x in rows if x["clip_id"] == s.clip_id]
        print(f"{s.clip_id}: truth {tr['n_cycles']} cycles {tr['n_pauses']} pauses; " + ", ".join(
            f"{x['channel']} {x['n_cycles']}c {x['n_interruptions']}p" for x in got) + f" ({time.time() - t0:.0f} s)",
            flush=True)
    summary = summarise(rows)
    with open(os.path.abspath(__file__), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    meta = {"label": "SYNTHETIC (no person)", "script": "scripts/synth_brady_benchmark.py", "script_sha256": sha,
            "git_head": git_head(), "synth_code_sha256": state.synth, "data_from": DATA_FROM,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "clips_read": len({r["clip_id"] for r in rows}),
            "config": {"seed": SEED, "keypoint_sd_mm": KEYPOINT_SD_MM, "band_hz": BAND_HZ, "welch_s": WELCH_S,
                       "min_gap_periods": MIN_GAP_PERIODS, "prominence_share": PROMINENCE_SHARE,
                       "pause_factor": PAUSE_FACTOR, "decrement_ratio": DECREMENT_RATIO, "n_edge": N_EDGE,
                       "task_signal": TASK_SIGNAL}}
    os.makedirs(a.out, exist_ok=True)
    cols = list(rows[0]) if rows else ["clip_id"]
    with open(os.path.join(a.out, "clips.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({**meta, "summary": summary, "left_out": left_out}, f, indent=1)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(meta, summary, left_out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

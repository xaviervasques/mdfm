"""The readings of the open-body gait pass (2026-11-23) that mdfm/synth/gait.py's comments cite: three of the
motions section 20.7 of docs/OPEN_BODY_PORT_DESIGN.md left open (the start hesitation's steps in place, the scissoring
knees and kick, the sensory ataxic clearance), each read as committed, with the former
values put back (dataclasses.replace or the module constants patched for the call) and under the tries of the pass.

Sections (all by default, or those named with --only; each section's commit and time in 'measured'):
- hesitation: gait.start_hesitation(1) on the test's 10 s walk (seed SEED + 6): per step in place (toe-off before
  3.2 s) the knee (thigh-shank angle) over its standing value and the ankle's rise, the ankles' range in place, the
  arm swing in place over walking, gait.validity; committed, former (the walk's joint-space swing, the 15 deg roll,
  the walk's pelvic obliquity) and the tries (the 15 deg roll, the walk's obliquity, each with the foot path);
- scissor: gait.spastic_diplegic(2) and (1) on the tests' 10 s walk (seed 3) against the healthy walk (11 s, seed 7):
  gait.scissor_record's knee distance in mid swing, hard gap and guard, the test's outward kick (the swing hip's
  frontal angle beyond its toe-off and heel-strike values, gait initiation and the stop left out), the mid-swing hip
  adduction components; committed, former (SCISSOR 10 deg and 15 deg over the whole swing), the former without the
  guard (where the legs meet in each swing) and the tries;
- sensory: the sensory ataxic clips (spec.build): the read-back's clearance, swing knee and contact pitch, the
  continuity check's largest acceleration, where the read minimum clearance lies in each read swing; committed
  (SENSORY_HIP_PEAK_SHARE), former (0.72) and the tries (0.75, 0.78).

Output: reports/openbody/gait_pass_checks.json (numbers only; no mesh, shape or model array). CPU; procedural bodies
on the catalogue's one body; no store, lockbox, EVAL, CODY or care_pd record is read.

    PYTHONDONTWRITEBYTECODE=1 python scripts/openbody_gait_pass_checks.py [--only s] [--out file] [--merge files]

(python: the mdfm environment's, <conda>/envs/mdfm/python.exe.)
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "reports", "openbody", "gait_pass_checks.json")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def _head():
    r = subprocess.run(["git", "-c", f"safe.directory={ROOT.replace(os.sep, '/')}", "-C", ROOT, "rev-parse", "--short",
                        "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or None


def _r(x, n=3):
    return None if x is None else round(float(x), n)


@contextmanager
def _patched(**consts):
    """gait's module constants set to the given values for the block, restored after it."""
    from mdfm.synth import gait as GA
    old = {k: getattr(GA, k) for k in consts}
    for k, v in consts.items():
        setattr(GA, k, v)
    try:
        yield GA
    finally:
        for k, v in old.items():
            setattr(GA, k, v)


def _checks(GA, b, info):
    v = GA.validity(b, info)
    c = v["continuity"]
    return {"gait_ok": bool(v["gait"]["ok"]), "limits_outside": int(v["limits_outside"]),
            "legs_ok": bool(v["legs"]["ok"]), "continuity_ok": bool(c["ok"]),
            "peak_acc_m_s2": _r(c["peak_acc_m_s2"], 2),
            "knee_rate_deg_s": _r(max(c["knee_rate_left_deg_s"], c["knee_rate_right_deg_s"]), 1)}


# ---------------------------------------------------------------- the start hesitation
def _hesitation_read(over=None, **consts):
    with _patched(**consts) as GA:
        p, _ = GA.start_hesitation(1)
        p = replace(p, **(over or {}))
        b, info = GA.generate(p, duration_s=10.0, start_at_s=1.0, stop_at_s=7.0, seed=GA.SEED + 6)
        J = b.joints().numpy()
        psi = info["heading_rad"]
        fwd = np.stack([np.sin(psi), np.cos(psi)], -1)
        rng = {}
        for name, (a, c) in (("in_place", (1.8, 3.2)), ("walking", (6.5, 8.5))):
            k = slice(int(a * b.rate), int(c * b.rate))
            w = [((J[k, wr][:, [0, 2]] - J[k, 0][:, [0, 2]]) * fwd[k]).sum(-1) for wr in (20, 21)]
            rng[name] = max(float(np.ptp(x)) for x in w)
        heel = J[int(1.8 * b.rate):int(3.2 * b.rate), [7, 8], 1]
        out = {"arm_range_in_place_over_walking": _r(rng["in_place"] / rng["walking"]),
               "ankle_range_in_place_m": _r(heel.max() - heel.min(), 4), "steps_in_place": []}
        for s in GA.SIDES:
            h, kn, an = GA.LEG[s][:3]
            u, v = J[:, h] - J[:, kn], J[:, an] - J[:, kn]
            cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
            knee = 180.0 - np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            k_st = int(0.5 * b.rate)
            sk, sa = float(knee[:k_st].mean()), float(J[:k_st, an, 1].mean())
            for w in info["swings"][s]:
                if w["k_to"] / b.rate >= 3.2:
                    continue
                k0, k1 = w["k_to"], w["k_hs"]
                out["steps_in_place"].append({"side": s, "toe_off_s": _r(k0 / b.rate, 2),
                                              "knee_over_standing_deg": _r(knee[k0:k1 + 1].max() - sk, 2),
                                              "ankle_rise_mm": _r(1000 * (J[k0:k1 + 1, an, 1].max() - sa), 1),
                                              "foot_path": bool(w.get("min_jerk", False)),
                                              "lift_gain_deg": _r(w["gain_deg"], 2),
                                              "early_gain_deg": _r(w["early_gain_deg"], 2)})
        st = out["steps_in_place"]
        out["knee_over_standing_range_deg"] = [min(x["knee_over_standing_deg"] for x in st),
                                               max(x["knee_over_standing_deg"] for x in st)]
        out["ankle_rise_range_mm"] = [min(x["ankle_rise_mm"] for x in st), max(x["ankle_rise_mm"] for x in st)]
        out.update(_checks(GA, b, info))
    return out


def hesitation():
    from mdfm.synth import gait as GA
    g1, _ = GA.parkinsonian(1)
    lo = GA.stepped((15.0, 15.0, GA.pair(g1.liftoff_pitch_deg)[0]), (1.0,) + GA.HESITATION_LIFTOFF_RAMP_S)
    former = {"swing_foot_path_m": 0.0, "pelvis_obliquity_deg": g1.pelvis_obliquity_deg, "liftoff_pitch_deg": (lo, lo)}
    return {"committed": _hesitation_read(),
            "former": _hesitation_read(former),
            "tries": {"the foot path, the toe-off roll at 15 deg": _hesitation_read(HESITATION_LIFTOFF_DEG=15.0),
                      "the foot path, the walk's pelvic obliquity": _hesitation_read(
                          HESITATION_OBLIQUITY_DEG=GA.pair(g1.pelvis_obliquity_deg)[0])},
            "constants": {k: getattr(GA, k) for k in ("HESITATION_LIFT_M", "HESITATION_LIFTOFF_DEG",
                                                      "HESITATION_OBLIQUITY_DEG")},
            "test_bounds": {"knee_over_standing_deg": 20.0, "ankle_rise_mm": 25.0, "ankle_range_in_place_m": 0.05,
                            "arm_range_in_place_over_walking": 0.3}}


# ---------------------------------------------------------------- scissoring
def _excursion(GA, b, info):
    """The scissoring test's outward kick: the largest swing hip abduction beyond its toe-off and heel-strike values."""
    R = b.local_R().numpy()
    out = []
    for side, h, sg in (("left", 1, 1.0), ("right", 2, -1.0)):
        _, d, _ = GA._xzy_angles(R[:, h])
        for s_ in info["swings"][side]:
            k0, k1 = s_["k_to"], s_["k_hs"]
            if k0 < 150 or k1 > b.T - 150:
                continue
            out.append(float((sg * d[k0:k1 + 1]).max() - max(sg * d[k0], sg * d[k1])))
    return max(out)


def _scissor_read(lv, table=None, shares=None, over=None, **consts):
    if table:
        consts["SCISSOR"] = table
    if shares:
        consts["SCISSOR_ROTATION_SHARE"] = shares
    with _patched(**consts) as GA:
        from mdfm.synth.body import components_deg as comp
        p = replace(GA.spastic_diplegic(lv), **(over or {}))
        b, info = GA.generate(p, duration_s=10.0, start_at_s=1.0, stop_at_s=7.5, seed=3)
        r = GA.scissor_record(b, info)
        o = {k: r[k] for k in ("knee_distance_mid_swing_median_m", "knee_distance_mid_swing_min_m", "hard_gap_min_m",
                               "touch_share")}
        o = {k: _r(v, 4) for k, v in o.items()}
        g = r["guard_added_abduction_deg"]
        o["guard_added_abduction_deg"] = {"median": _r(g["median"], 3), "max": _r(g["max"], 3),
                                          "n_swings": g["n_swings"]}
        o["kick_deg"] = _r(_excursion(GA, b, info), 3)
        c = comp(b.rot6d)
        sw = info["swing_weight"]
        o["mid_swing_hip_adduction_component_deg"] = {"left": _r(c[sw[:, 0] > 0.9, 1, 2].mean(), 2),
                                                      "right": _r(c[sw[:, 1] > 0.9, 2, 2].mean(), 2)}
        o["guard_bump_at_share"] = sorted({round(x, 2) for g_ in info["leg_guard"] for x in g_["bump_at_share"]})
        o.update(_checks(GA, b, info))
    return o


def _scissor_contacts(lv, table):
    """The former level's legs without the guard: per swing the deepest hard contact, where in the swing, which pair,
    and the span of the swing closer than SCISSOR_GAP_M."""
    from mdfm.synth import legcontact as LC
    with _patched(SCISSOR=table, SCISSOR_ROTATION_SHARE={1: None, 2: None}) as GA:
        p = replace(GA.spastic_diplegic(lv), leg_gap_m=None)
        b, info = GA.generate(p, duration_s=10.0, start_at_s=1.0, stop_at_s=7.5, seed=3)
        g = LC.leg_gap(b)
        hard = np.asarray(g["hard_m"])
        out = []
        for side in GA.SIDES:
            for s_ in info["swings"][side]:
                k0, k1 = s_["k_to"], s_["k_hs"]
                n = k1 - k0
                seg = hard[k0:k1 + 1]
                k = int(np.argmin(seg))
                close = np.flatnonzero(seg < GA.SCISSOR_GAP_M)
                out.append({"side": side, "toe_off_s": _r(k0 / b.rate, 2), "hard_min_mm": _r(1000 * seg.min(), 1),
                            "at_share": _r(k / n, 2), "pair": LC.pair_name(g["where_hard"][k0 + k]),
                            "closer_than_gap_share": [_r(close[0] / n, 2), _r(close[-1] / n, 2)] if len(close)
                            else None})
    return out


def scissor():
    from mdfm.synth import gait as GA
    hb, hinfo = GA.generate(GA.NORMAL, duration_s=11.0, start_at_s=1.0, stop_at_s=8.5, seed=7)
    h = GA.scissor_record(hb, hinfo)
    out = {"healthy": {k: _r(h[k], 4) for k in ("knee_distance_mid_swing_median_m", "hard_gap_min_m")}}
    out["healthy"]["kick_deg"] = _r(_excursion(GA, hb, hinfo), 3)
    former = dict(GA.SCISSOR)
    former[2] = (0.0, 10.0, 15.0, 18.0)
    none = {1: None, 2: None}
    out["level_2"] = {"committed": _scissor_read(2),
                      "former": _scissor_read(2, former, none)}
    out["level_1"] = {"committed": _scissor_read(1), "former": _scissor_read(1)}
    out["former_level_2_without_the_guard"] = _scissor_contacts(2, former)

    def tab(add, rot):
        t = dict(GA.SCISSOR)
        t[2] = (t[2][0], add, rot) + tuple(t[2][3:])
        return t
    out["tries"] = {
        "level 2, 10 deg of adduction, 20 deg of rotation peaking at 0.25": _scissor_read(2, tab(10.0, 20.0)),
        "level 2, 10 deg of adduction, 25 deg of rotation peaking at 0.25": _scissor_read(2, tab(10.0, 25.0)),
        "level 1, its 8 deg of rotation peaking at 0.25": _scissor_read(1, shares={1: 0.25, 2: 0.25}),
        "level 1, 12 deg of rotation peaking at 0.25": _scissor_read(1, shares={1: 0.25, 2: 0.25},
                                                                     over={"swing_rotation_deg": (12.0, 12.0)})}
    out["constants"] = {"SCISSOR": {str(k): list(v) for k, v in GA.SCISSOR.items()},
                        "SCISSOR_ROTATION_SHARE": {str(k): v for k, v in GA.SCISSOR_ROTATION_SHARE.items()}}
    out["test_bounds"] = {"knee_distance_below_healthy_by_m": 0.03, "kick_over_healthy_deg": 2.0,
                          "guard_median_below_deg": 2.0, "hard_gap_touch_below_m": 0.005,
                          "mid_swing_hip_adduction_component_beyond_deg": 1.0}
    return out


# ---------------------------------------------------------------- the sensory ataxic gait
def _min_places(GA, b):
    """Per read swing of the left foot (measure_gait's stance runs at FLOOR_TOL_M) the share of the read swing where
    its lowest sole point is lowest inside the read window (0.25 to 0.85)."""
    J, G = (x.numpy() for x in b.fk())
    fk = (torch.from_numpy(J), torch.from_numpy(G))
    lows = np.stack([GA.sole_cloud_points(b, s, fk)[..., 1].min(-1) for s in GA.SIDES], -1)
    floor = float(np.median(lows.min(1)))
    st = lows[:, 0] <= floor + GA.FLOOR_TOL_M
    runs = [r for r in GA._runs(st) if r[1] - r[0] >= max(3, int(round(0.08 * b.rate)))]
    out = []
    for (a0, b0), (a1, b1) in zip(runs, runs[1:]):
        sw = np.arange(b0, a1 + 1)
        s = (sw - sw[0]) / max(len(sw) - 1, 1)
        m = (s >= 0.25) & (s <= 0.85)
        x = np.where(m, lows[sw, 0] - floor, np.inf)
        out.append(_r(s[int(np.argmin(x))], 2))
    return out


def _sensory_read(eyes, share, **consts):
    with _patched(SENSORY_HIP_PEAK_SHARE=share, **consts) as GA:
        cid = {"open": "gait_E8_sensory_ataxic_eyes_open", "closed": "gait_E19_sensory_ataxic_eyes_closed"}[eyes]
        spec = next(s for s in GA.specs() if s.clip_id == cid)
        b, tr = spec.build()
        rb = tr["params"]["read_back"]
        o = {k: _r(rb.get(k), 4) for k in ("clearance_left_m", "clearance_right_m", "knee_swing_left_deg",
                                            "contact_pitch_left_deg", "step_width_m")}
        v = tr["validity"]
        o.update({"gait_ok": bool(v["gait"]["ok"]), "balance_ok": bool(v["gait"].get("balance_ok")),
                  "peak_acc_m_s2": _r(v["continuity"]["peak_acc_m_s2"], 2)})
        pl = _min_places(GA, b)
        o["read_min_at_share"] = pl
        o["read_min_at_0.83_to_0.85"] = int(sum(0.83 <= x <= 0.85 for x in pl))
    return o


def sensory():
    from mdfm.synth import gait as GA
    c = GA.SENSORY_HIP_PEAK_SHARE
    return {"committed": {"hip_peak_share": c, "open": _sensory_read("open", c), "closed": _sensory_read("closed", c)},
            "former": {"hip_peak_share": 0.72, "open": _sensory_read("open", 0.72),
                       "closed": _sensory_read("closed", 0.72)},
            "tries": {f"hip_peak_share {x:g}": {"open": _sensory_read("open", x)} for x in (0.75, 0.78)},
            "test_bound_m": 0.05, "continuity_bound_m_s2": GA.PEAK_ACC_MAX_M_S2}


SECTIONS = {"hesitation": hesitation, "scissor": scissor, "sensory": sensory}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(SECTIONS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=OUT, help="the output file (sections run in parallel processes write their own "
                                               "and are merged with --merge)")
    ap.add_argument("--merge", nargs="*", default=None, help="merge these section files into --out and stop")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rec = {}
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            rec = json.load(f)
    rec.setdefault("measured", {})
    if a.merge is not None:
        for p in a.merge:
            with open(p, encoding="utf-8") as f:
                part = json.load(f)
            for k, v in part.items():
                if k == "measured":
                    rec["measured"].update(v)
                elif k != "script":
                    rec[k] = v
    else:
        torch.set_num_threads(a.threads)
        for name in (a.only or list(SECTIONS)):
            t0 = time.time()
            rec[name] = SECTIONS[name]()
            rec["measured"][name] = {"mdfm_commit": _head(), "seconds": round(time.time() - t0, 1),
                                     "at": datetime.datetime.now().isoformat(timespec="seconds")}
            with open(a.out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(rec, f, indent=1)
            print("wrote", name, rec["measured"][name], flush=True)
    rec["script"] = "scripts/openbody_gait_pass_checks.py"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()

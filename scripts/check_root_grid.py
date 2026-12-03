"""Discretization check of the decoder's integrated root (reports/bench/root_motion_diagnosis.md, fix 1, the test
test_root_operator_reproduces_a_true_walk): the true grid rates of train-store windows put through the decoder's
fixed operator (mdfm.model.decoder.integrate_root, cumulative trapezoid from the centre knot, then hermite_on_grid)
against the true window-frame yaw and pelvis at every knot.

Rates compared, at grid steps STEPS knots:
- central: the rates of the plan, central differences at the grid knot (k - 1, k + 1), the heading-frame
  velocity in the true yaw at the knot;
- interval: the rates of mdfm.train.losses.truth_root_grid, the mean yaw rate and pelvis velocity over the grid
  interval centred on the knot, the velocity in the heading frame of the truth's integrated yaw (the decoder's
  targets).

Windows (plan docs/MODEL_OPEN_PORT_PLAN.md step M4): the train view of the open body store
(mdfm/data/open_body_store.OpenTrainStore, takes over the residual bound refused): N_SAMPLE person-balanced 10 s
windows (seed SEED), the first CIRCLE takes whose key names a turn or a circle, the first KIT style100 forward walks
(key starting 'Neutral_FW'), each from its first knot. Lines per set: pelvis position error (m) and yaw error (deg)
over every valid knot (mean, 99th percentile, max), and the share of windows whose largest error exceeds the plan's
lines (5 cm, 2 deg). v1 read the train split of the AMASS body store (BMLrub circle walks, KIT walking takes; the
default before --body open existed), which left with plan decision P10; --body open is still accepted.

Writes reports/bench_open/root_grid.md and reports/bench_open/root_grid.json. CPU, about a minute. No lockbox, EVAL or CODY
record is read.

Run: <conda>/envs/mdfm/python.exe scripts/check_root_grid.py
"""
import datetime
import json
import math
import os
import sys

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
import mdfm  # noqa: E402,F401  (sets the torch cache folder before torch is imported)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mdfm.body.rotations import rot6d_to_matrix, yaw_angle  # noqa: E402
from mdfm.model import decoder as D  # noqa: E402
from mdfm.model.mfm import KnotBody  # noqa: E402
from mdfm.train import losses as LS  # noqa: E402
from mdfm.train import provenance as PV  # noqa: E402

OUT = os.path.join(TREE, "reports", "bench")
STEPS = (25, 10)
N_SAMPLE = 400
SEED = 1
CIRCLE = 3
KIT = 5
RATE = 100.0
LINES = (0.05, math.radians(2.0))       # the plan's lines: 5 cm, 2 deg at every knot


def central_rates(truth, g, rate):
    """(omega (G,), u (G, 2)): central differences at the grid knots, the velocity in the true yaw at the knot."""
    L = truth.lengths.long()[g.w]
    k = torch.minimum(torch.maximum(g.k, torch.zeros_like(g.k)), L - 1)
    k0, k1 = (k - 1).clamp_min(0), torch.minimum(k + 1, L - 1)
    dt = (k1 - k0).double().clamp_min(1.0) / rate
    yaw = lambda kk: yaw_angle(rot6d_to_matrix(truth.rot6d[g.w, kk, 0]))          # noqa: E731
    omega = LS._wrap(yaw(k1) - yaw(k0)) / dt
    v = (truth.transl[g.w, k1] - truth.transl[g.w, k0])[:, [0, 2]] / dt[:, None]
    return omega, D.yaw_rotate(v, -yaw(k))


def errors(truth, step, kind, rate=RATE):
    """(position error (M,) m, yaw error (M,) rad, window of each knot (M,)) of the operator at every valid knot."""
    lengths = truth.lengths.long()
    g = D.grid_of(lengths, step)
    if kind == "central":
        omega, u = central_rates(truth, g, rate)
    else:
        tg = LS.truth_root_grid(truth, rate, lengths, step)
        omega, u = tg.omega, tg.u
    h = step / rate
    psi_g, X_g, V = D.integrate_root(omega, u, g, h)
    w, k = D.all_knots(lengths)
    psi = D.hermite_on_grid(psi_g, omega, g, w, k, h, step)
    X = D.hermite_on_grid(X_g, V, g, w, k, h, step)
    c = (lengths // 2)[w]
    yaw = lambda kk: yaw_angle(rot6d_to_matrix(truth.rot6d[w, kk, 0]))            # noqa: E731
    ey = LS._wrap(psi - (yaw(k) - yaw(c))).abs()
    ex = (X - (truth.transl[w, k] - truth.transl[w, c])[:, [0, 2]]).norm(dim=-1)
    return ex, ey, w


def summary(ex, ey, w, W):
    mx = torch.zeros(W, dtype=ex.dtype).index_reduce(0, w, ex, "amax", include_self=False)
    my = torch.zeros(W, dtype=ey.dtype).index_reduce(0, w, ey, "amax", include_self=False)
    q = lambda x, p: float(np.percentile(x.numpy(), 100 * p))                     # noqa: E731
    return {"windows": int(W), "knots": int(ex.numel()),
            "pos_mean_m": float(ex.mean()), "pos_p99_m": q(ex, 0.99), "pos_max_m": float(ex.max()),
            "yaw_mean_deg": math.degrees(float(ey.mean())), "yaw_p99_deg": math.degrees(q(ey, 0.99)),
            "yaw_max_deg": math.degrees(float(ey.max())),
            "windows_over_5cm": float((mx > LINES[0]).double().mean()),
            "windows_over_2deg": float((my > LINES[1]).double().mean())}


def knot_body(bw):
    return KnotBody(bw.rot6d.double(), bw.transl.double(), None, bw.betas, bw.gender, bw.lengths.long())


def main():
    global OUT
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    if "--body" in sys.argv and sys.argv[sys.argv.index("--body") + 1] != "open":
        sys.exit("--body: the open body only (the v1 AMASS body store left with plan decision P10)")
    from mdfm.data.open_body_store import OpenTrainStore
    store = OpenTrainStore()
    OUT = os.path.join(TREE, "reports", "bench_open")
    t = store.takes
    sets = {"sample": store.sample(np.random.default_rng(SEED), N_SAMPLE)}
    circ = [i for i in t.index if any(w in str(t.at[i, "key"]).lower() for w in ("turn", "circle"))][:CIRCLE]
    kit = [i for i in t.index if t.at[i, "source"] == "style100"
           and str(t.at[i, "key"]).startswith("Neutral_FW")][:KIT]
    sets["circle_walks"] = store.windows(np.asarray(circ, np.int64), np.zeros(len(circ), np.int64))
    sets["kit_walks"] = store.windows(np.asarray(kit, np.int64), np.zeros(len(kit), np.int64))
    takes = {"circle_walks": [str(t.at[i, "take_id"]) for i in circ],
             "kit_walks": [str(t.at[i, "take_id"]) for i in kit]}
    res = {}
    for step in STEPS:
        for kind in ("central", "interval"):
            for name, bw in sets.items():
                ex, ey, w = errors(knot_body(bw), step, kind)
                res[f"{step}_{kind}_{name}"] = {"step": step, "rates": kind, "set": name,
                                                **summary(ex, ey, w, len(bw.lengths))}
                r = res[f"{step}_{kind}_{name}"]
                print(f"step {step} {kind} {name}: pos mean {r['pos_mean_m']:.4f} max {r['pos_max_m']:.4f} m, yaw mean "
                      f"{r['yaw_mean_deg']:.2f} max {r['yaw_max_deg']:.2f} deg", flush=True)
    doc = {"script": "scripts/check_root_grid.py", "run_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "moveatlas_head": PV.moveatlas_head(), "body": "open",
           "body_store_index_sha256": store.hashes()["store_hashes_sha256"],
           "seed": SEED,
           "decoder_grid_knots": D.GRID_KNOTS, "lines": {"pos_m": LINES[0], "yaw_deg": math.degrees(LINES[1])},
           "takes": takes, "results": res}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "root_grid.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    L = ["# Discretization check of the integrated root", "",
         f"Written by scripts/check_root_grid.py on {doc['run_at']} (reports/bench/root_motion_diagnosis.md, fix 1). "
         f"MoveAtlas {doc['moveatlas_head'][:7]}, body-store index SHA-256 {doc['body_store_index_sha256'][:12]}. The "
         "true grid rates of train-store windows through the decoder's operator (cumulative trapezoid from the centre "
         "knot, cubic Hermite at the knots) against the true window-frame pelvis and yaw at every knot. Rates: "
         "'central', central differences at the grid knot (the diagnosis' text); 'interval', the mean rates over the "
         "grid interval (mdfm.train.losses.truth_root_grid, the decoder's targets). Lines of the diagnosis: 5 cm and "
         "2 deg at every knot.", "",
         f"Sets: {N_SAMPLE} subject-balanced windows (seed {SEED}); circle walks {', '.join(takes['circle_walks'])}; "
         f"KIT walks {', '.join(takes['kit_walks'])} (10 s from their first knot).", "",
         "| grid step (knots) | rates | set | windows | pos mean m | pos p99 m | pos max m | yaw mean deg | "
         "yaw p99 deg | yaw max deg | windows over 5 cm | windows over 2 deg |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.values():
        L.append(f"| {r['step']} | {r['rates']} | {r['set']} | {r['windows']} | {r['pos_mean_m']:.4f} | "
                 f"{r['pos_p99_m']:.4f} | "
                 f"{r['pos_max_m']:.4f} | {r['yaw_mean_deg']:.2f} | {r['yaw_p99_deg']:.2f} | {r['yaw_max_deg']:.2f} | "
                 f"{r['windows_over_5cm']:.3f} | {r['windows_over_2deg']:.3f} |")
    L += ["", f"The decoder uses GRID_KNOTS = {D.GRID_KNOTS} with the interval rates. Every number above comes from "
          "reports/bench/root_grid.json.", ""]
    with open(os.path.join(OUT, "root_grid.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"wrote {os.path.relpath(OUT, TREE)}/root_grid.md and root_grid.json")


if __name__ == "__main__":
    main()

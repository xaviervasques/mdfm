"""Tests of the G1 harness, mdfm/gates/g1.py (B4.11): the analytic self-tests of spec section 6, the rule
draft against the code, the refusals of G1Set (other splits, CODY names, the lockbox outside mdfm/gates) and the
manifest's input-code check. The v1 AMASS build, read and population prior end to end left with the AMASS modules
(plan decision P10); the open sets are tested in tests/test_g1_open*.py. No test reads the lockbox.

B4.20 (task T21): the option rules of scripts/eval_g1_dev.py (--save-conformal never on a partial run nor with
--conformal-file; the default run keeps its not_evaluated list), and scripts/summarize_inference_mode.py: the 12
modes with the default first, the criterion's ranking (G1a, then S(12) within the tie band), the criterion written
once and before any mode folder, and the table from fake cell reports down to the selected mode."""
import json
import math
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from mdfm import paths
from mdfm.data.canonical import Refused
from mdfm.eval import conformal
from mdfm.gates import common, g1


# ---------------------------------------------------------------- rule draft and parameters
def _rule_table():
    with open(g1.RULE_PATH, encoding="utf-8") as f:
        text = f.read()
    block = text.split("<!-- params:begin -->")[1].split("<!-- params:end -->")[0]
    out = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0] not in ("key", "---"):
            out[cells[0]] = json.loads(cells[1])
    return text, out


def test_the_rule_table_equals_the_code_and_the_rule_is_an_unregistered_draft():
    text, table = _rule_table()
    assert table == g1.PARAMS
    assert common.rule_status(text)[0] != "approved" and "DRAFT" in common.rule_status(text)[0]
    assert common.EM_DASH not in text
    # the dated version (docs/rules/G1_RULE_2026-11-12.md) is registered under the gate since 2026-11-12; this draft
    # file itself never is
    draft = os.path.normcase(os.path.abspath(g1.RULE_PATH))
    assert all(os.path.normcase(os.path.abspath(os.path.join(paths.TREE, r["path"]))) != draft for r in common.registry()
               if r["gate"] == g1.GATE)


def test_window_starts_keep_a_last_window_of_at_least_2_s():
    assert g1.window_starts(199) == []
    assert g1.window_starts(200) == [(0, 200)]
    assert g1.window_starts(1000) == [(0, 1000)]
    assert g1.window_starts(1199) == [(0, 1000)]
    assert g1.window_starts(1200) == [(0, 1000), (1000, 200)]
    assert g1.window_starts(2537) == [(0, 1000), (1000, 1000), (2000, 537)]


def test_window_seed_is_fixed_by_take_window_and_configuration():
    a = g1.window_seed("SFU/x_poses.npz", 0, "c" * 64)
    assert a == g1.window_seed("SFU/x_poses.npz", 0, "c" * 64) and 0 <= a < 2 ** 63
    assert len({a, g1.window_seed("SFU/x_poses.npz", 1, "c" * 64), g1.window_seed("SFU/y_poses.npz", 0, "c" * 64),
                g1.window_seed("SFU/x_poses.npz", 0, "d" * 64)}) == 4


# ---------------------------------------------------------------- analytic self-tests (spec section 6)
def _bodies(n, seed=0):
    """n frames of 22 body-like joints (m): a fixed skeleton-sized cloud plus per-frame motion."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.35, (22, 3))
    base[0] = 0.0
    x = base[None] + rng.normal(0.0, 0.05, (n, 22, 3))
    return x + rng.normal(0.0, 1.0, (n, 1, 3)) * np.array([1.0, 0.1, 1.0])


def test_a_pure_yaw_offset_gives_mpjpe_zero():
    truth = _bodies(300)
    for th in (0.0, 0.7, -2.5, math.pi):
        pred = g1.turn_y(truth - truth[:, :1], th) + np.array([3.0, 0.2, -1.0])
        err, fit = g1.mpjpe_yaw(pred, truth)
        assert err.max() < 1e-12
        assert abs(math.remainder(fit + th, 2 * math.pi)) < 1e-9
    # a tilt is not absorbed
    tilt = np.array([[1, 0, 0], [0, math.cos(0.2), -math.sin(0.2)], [0, math.sin(0.2), math.cos(0.2)]])
    assert g1.mpjpe_yaw((truth - truth[:, :1]) @ tilt.T, truth)[0].mean() > 0.01


def test_a_pure_scale_gives_pa_mpjpe_zero():
    rng = np.random.default_rng(1)
    truth = _bodies(200)[:, g1.CANON15]
    q = np.linalg.qr(rng.normal(size=(200, 3, 3)))[0]
    q = q * np.sign(np.linalg.det(q))[:, None, None]                   # proper rotations per frame
    pred = 1.37 * np.einsum("nij,nkj->nki", q, truth) + rng.normal(size=(200, 1, 3))
    assert g1.procrustes_errors(pred, truth).max() < 1e-10
    assert g1.procrustes_errors(truth * np.array([-1.0, 1.0, 1.0]), truth).mean() > 0.01   # no reflection
    assert np.allclose(g1.procrustes_errors(np.zeros((15, 3)), truth),
                       np.linalg.norm(truth - truth.mean(1, keepdims=True), axis=-1).mean(-1))


def test_isotropic_noise_on_pelvis_relative_joints_gives_45_7_mm():
    rng = np.random.default_rng(2)
    truth = _bodies(20000, seed=3)
    rel = truth - truth[:, :1]
    noise = rng.normal(0.0, 0.030, rel.shape)
    noise[:, 0] = 0.0
    err, _ = g1.mpjpe_yaw(rel + noise, truth)
    expect = 21 / 22 * 30.0 * math.sqrt(8 / math.pi)
    assert abs(1000 * err.mean() - expect) < 0.3 and abs(expect - 45.7) < 0.01
    world, _ = g1.mpjpe_yaw(truth + rng.normal(0.0, 0.030, truth.shape), truth)
    assert abs(1000 * world.mean() - math.sqrt(2) * expect) < 0.4 and abs(math.sqrt(2) * expect - 64.6) < 0.05


def test_the_closed_form_yaw_equals_a_brute_force_search_to_0_1_degree():
    rng = np.random.default_rng(4)
    grid = np.radians(np.arange(-180.0, 180.0, 0.01))
    for seed in range(4):
        truth = _bodies(8, seed=10 + seed)
        truth = truth - truth[:, :1]
        pred = g1.turn_y(truth, rng.uniform(-math.pi, math.pi)) + rng.normal(0.0, 0.03, truth.shape)
        th = g1.yaw_fit(truth, pred)
        c, s = np.cos(grid)[:, None, None], np.sin(grid)[:, None, None]
        px, pz, tx, tz = pred[..., 0].ravel(), pred[..., 2].ravel(), truth[..., 0].ravel(), truth[..., 2].ravel()
        cost = ((c[:, :, 0] * px + s[:, :, 0] * pz - tx) ** 2 + (-s[:, :, 0] * px + c[:, :, 0] * pz - tz) ** 2).sum(-1)
        best = grid[int(np.argmin(cost))]
        assert abs(math.degrees(math.remainder(th - best, 2 * math.pi))) <= 0.1


def test_a_predictive_of_the_right_sigma_covers_0_90():
    rng = np.random.default_rng(5)
    cov = np.array([[0.004, 0.001, 0.0], [0.001, 0.003, 0.0005], [0.0, 0.0005, 0.002]])
    L = np.linalg.cholesky(cov)
    mu = np.array([0.2, -0.1, 0.3])
    draw = lambda *s: mu + rng.standard_normal(s + (3,)) @ L.T  # noqa: E731
    y = draw(20000)
    exact = g1.predictive_scores(draw(20000), y, 1.0, energy=False)
    assert abs(exact["covered"].mean() - 0.90) <= 0.02 and not exact["degenerate"].any()
    # 64 draws per knot under-cover; the conformal factor fitted on calibration knots restores 0.90
    cal_y, cal_d = draw(5000), draw(5000, 64)
    m, c = conformal.moment_match(cal_d)
    c64 = conformal.ellipsoid_factor(conformal.mahalanobis(cal_y, m, c)[0])
    test = g1.predictive_scores(draw(5000, 64), draw(5000), c64, energy=False)
    assert c64 > 1.0 and abs(test["covered"].mean() - 0.90) <= 0.02
    raw = g1.predictive_scores(draw(5000, 64), draw(5000), 1.0, energy=False)
    assert raw["covered"].mean() < test["covered"].mean()


def test_truth_as_prediction_scores_zero_and_its_predictive_is_degenerate():
    truth = _bodies(50, seed=6)
    yaw = np.random.default_rng(7).uniform(-3, 3, 50)
    wrist = g1.wrist_truth(truth, yaw)
    pred = {"joints_six": truth, "joints_camera": truth, "wrist": np.repeat(wrist[:, None], 64, 1), "wrist_six": None}
    m = g1.score_window(truth, yaw, pred, {"wrist": 1.0})
    assert m["g1a_m"] < 1e-12 and m["g1a15_m"] < 1e-12 and m["g1c_m"] < 1e-9 and m["g1c22_m"] < 1e-9
    assert m["energy_m"] == 0.0 and m["coverage"] == 0.0 and m["degenerate"] == 50 and m["width_m"] < 1e-12
    assert math.isnan(m["width6_m"])


def test_heading_points_put_the_pelvis_heading_on_plus_z():
    from mdfm.body.rotations import rot_y, yaw_angle
    th = torch.tensor([0.3, -2.0, 3.0], dtype=torch.float64)
    R = rot_y(th)
    fwd = (R @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)).numpy()     # the heading of each body
    assert np.allclose(g1.heading_points(fwd, np.zeros(3), yaw_angle(R).numpy()), [[0, 0, 1]] * 3, atol=1e-12)


class _Stub:
    name, sha256, train_persons_sha256 = "stub", "e" * 64, "f" * 64
    train_persons = frozenset()


def _table(rows):
    base = {"window": 0, "take_id": "t", "archive": "a", "task": 0, "n": 100, "g1a_m": 0.0, "g1a15_m": 0.0,
            "g1c_m": 0.0, "g1c22_m": 0.0, "coverage": 0.9, "degenerate": 0, "width_m": 0.1, "energy_m": 0.05,
            "width6_m": float("nan")}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_a_person_with_1000_windows_counts_once_in_the_lines():
    t = _table([{"person_id": "p1", "g1a_m": 0.010, "g1c_m": 0.070}] * 1000
               + [{"person_id": "p2", "g1a_m": 0.050, "g1c_m": 0.010}])
    a, b, c = g1.lines(t, t, _Stub(), "0" * 64)
    assert a.point == pytest.approx(30.0) and c.point == pytest.approx(40.0) and a.n_persons == 2
    assert a.verdict == "pass" and c.verdict == "pass" and a.interval[0] <= a.point <= a.interval[1]
    # G1b: coverage 0.9 passes the coverage line but its own energy score is the prior's: no pass
    assert b.point == pytest.approx(0.9) and b.verdict == "undetermined"
    assert b.extra["energy_ratio_to_prior"] == pytest.approx(1.0) and b.extra["width_bound_met"] is None
    better = t.assign(energy_m=0.03, width6_m=0.08)
    b2 = g1.lines(better, t, _Stub(), "0" * 64)[1]
    assert b2.verdict == "pass" and b2.extra["width_ratio_to_six_imu"] == pytest.approx(1.25)
    kill = g1.lines(t.assign(g1a_m=0.08, coverage=0.5), t, _Stub(), "0" * 64)
    assert kill[0].verdict == "kill" and kill[1].verdict == "kill"


# ---------------------------------------------------------------- refusals
def test_other_splits_and_cody_names_are_refused():
    for bad in ("train", "excluded_smplx", "cody_1"):
        with pytest.raises(Refused):
            g1.G1Set(bad)


def test_a_manifest_refuses_shards_of_another_input_code(tmp_path):
    base = tmp_path / "dev"
    for a, code in (("A", "1" * 64), ("B", "2" * 64)):
        (base / a).mkdir(parents=True)
        (base / a / "shard.json").write_text(json.dumps({"config_sha256": "c" * 64, "code_sha256": code, "n_windows": 1,
                                                         "n_knots": 200, "render": False, "persons_sha256": "p" * 64}),
                                             encoding="utf-8")
        (base / a / "windows.csv").write_text(f"person_id\nperson_{a}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="input code"):
        g1.write_manifest("dev", str(tmp_path), ["A", "B"])
    assert not (base / "manifest.json").exists()
    m = g1.write_manifest("dev", str(tmp_path), ["A"])
    assert m["code_sha256"] == "1" * 64 and m["shards"]["A"]["code_sha256"] == "1" * 64 and m["n_persons"] == 1


def test_lockbox_set_refused_outside_mdfm_gates_even_with_the_flag():
    with pytest.raises(Refused):
        g1.G1Set("lockbox")
    with pytest.raises(Refused):
        g1.G1Set("lockbox", allow_lockbox=True)


def test_conformal_refuses_other_splits():
    class Set:
        split = "dev"
    with pytest.raises(Refused):
        g1.fit_conformal(Set(), _Stub())


# ---------------------------------------------------------------- B4.20: eval_g1_dev options, the inference mode
def _script(name):
    import importlib.util
    old = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    try:                                                            # eval_g1_dev sets the variable at import
        spec = importlib.util.spec_from_file_location(f"{name}_t21", os.path.join(paths.TREE, "scripts", f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        else:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = old
    return mod


def test_eval_g1_dev_option_rules_and_the_default_not_evaluated_list():
    S = _script("eval_g1_dev")
    base = ["--checkpoint", "x.pt"]
    a = S.parse(base)
    assert S.check_args(a) is None and not a.save_conformal and a.conformal_file is None and not a.secondary_rows
    assert a.abs_limit_takes == 2 and a.abs_steps == 200 and a.refine_steps == 20 and not a.no_pool
    assert S.NOT_EVALUATED == ["zero refinement steps (a run with --refine-steps 0)", "acc-only wrist",
                               "truth re-rendered and re-scored", "analysis by synthesis"]
    assert "limit-takes" in S.check_args(S.parse(base + ["--save-conformal", "--limit-takes", "2"]))
    assert "give one" in S.check_args(S.parse(base + ["--save-conformal", "--conformal-file", "c.json"]))
    assert S.check_args(S.parse(base + ["--conformal-file", "c.json", "--limit-takes", "2"])) is None
    assert S.check_args(S.parse(base + ["--abs-limit-takes", "-1"])) is not None
    # not_evaluated: the four model rows leave it only with --secondary-rows; the rows that G1_RULE section 8 gained
    # on 2026-10-05 and that the script never computes stay in it in both cases (review of T21)
    assert S.not_evaluated(False) == S.NOT_EVALUATED + S.NOT_COMPUTED_HERE
    assert S.not_evaluated(True) == S.NOT_COMPUTED_HERE and len(S.NOT_COMPUTED_HERE) == 3
    text = " ".join(S.NOT_COMPUTED_HERE)
    assert "one score per calib person" in text and "camera detections" in text and "treadmill" in text
    with open(g1.RULE_PATH, encoding="utf-8") as f:
        rule = " ".join(f.read().split())
    for k in ("one score per calib person", "share of valid camera detections", "lockbox takes flagged as treadmill"):
        assert k in rule and k in text


def test_eval_g1_dev_saves_the_conformal_file_last_and_checks_its_hash(tmp_path):
    import inspect
    from mdfm.eval import infer as IF
    S = _script("eval_g1_dev")
    src = inspect.getsource(S.main)
    # the record is built after the calib fit; the file is written after every output of the run
    assert "I.save_conformal(" not in src and src.count("save_conformal_last(") == 1
    assert src.index("save_conformal_last(") > src.index('"_provenance.json"') > src.index("common.write(results")
    assert src.index("I.conformal_record(") < src.index("g1.score(dset, pred")
    rec = {"format": IF.CONFORMAL_FORMAT, "factors": {"wrist": {"c": 1.5}}, "note": "café"}
    sha = common.sha256_bytes(IF.conformal_text(rec).encode("utf-8"))
    p = S.save_conformal_last(IF, common, str(tmp_path / "run" / "conformal_x.json"), rec, sha)
    assert common.sha256_file(p) == sha and open(p, "rb").read().endswith(b"\n")
    with pytest.raises(FileExistsError):
        S.save_conformal_last(IF, common, p, rec, sha)
    with pytest.raises(RuntimeError, match="states"):
        S.save_conformal_last(IF, common, str(tmp_path / "other.json"), rec, "0" * 64)
    assert not os.path.exists(tmp_path / "other.json")
    with pytest.raises(ValueError, match="not a conformal record"):
        IF.conformal_text({"format": "x"})


def test_inference_modes_and_the_criterion_ranking():
    M = _script("summarize_inference_mode")
    ms = M.modes()
    assert len(ms) == 12 and len({m[0] for m in ms}) == 12 and ms[0][0] == M.DEFAULT_MODE == "ema_s20_pool"
    assert {(w, s, p) for _, w, s, p in ms} == {(w, s, p) for w in ("ema", "model") for s in (0, 5, 20)
                                                for p in (True, False)}
    assert M.mode_args("model", 0, False) == ["--weights", "model", "--refine-steps", "0", "--no-pool"]
    rows = [{"mode": "A", "g1a_mm": 60.0, "s12_cm": 20.0}, {"mode": "B", "g1a_mm": 61.5, "s12_cm": 19.0},
            {"mode": "C", "g1a_mm": 62.5, "s12_cm": 18.0}, {"mode": "D", "g1a_mm": None, "s12_cm": 1.0},
            {"mode": "E", "g1a_mm": 70.0, "s12_cm": None}, {"mode": "F", "g1a_mm": 70.5, "s12_cm": 25.0},
            {"mode": "G", "g1a_mm": float("nan"), "s12_cm": 2.0}]
    # B and A tie with the best (60 + 2.1): the lower S(12) first; C opens the next group; F and E tie and E has
    # no S(12); D and G have no finite G1a and are not ranked
    assert M.rank_modes(rows, 2.1) == ["B", "A", "C", "F", "E"]
    assert M.rank_modes(rows, 0.0) == ["A", "B", "C", "E", "F"]
    assert M.rank_modes(rows, 100.0)[:3] == ["C", "B", "A"]
    cell = {"checkpoint_sha256": "s", "weights": "ema", "refine_steps": 20, "shape_pooling": "per take",
            "limit_takes": 2}
    assert M.matches(cell, "s", "ema", 20, True, "g1", 2) and not M.matches(cell, "s", "ema", 20, True, "g1", None)
    assert not M.matches(cell, "t", "ema", 20, True, "g1", 2) and not M.matches(cell, "s", "ema", 5, True, "g1", 2)
    assert M.matches(dict(cell, shape_pooling="per trial"), "s", "ema", 20, True, "g3")


def _fake_cells(M, out, sha, values, full=()):
    """G1 and G3 reports of eval_g1_dev and eval_g3_dev as the table reads them: values {mode: (g1a, s12)}."""
    for name, w, s, p in M.modes():
        if name not in values:
            continue
        g1a, s12 = values[name]
        for kind, lt in (("g1_lt2", 2), ("g1_full", None)):
            if kind == "g1_full" and name not in full:
                continue
            d = os.path.join(out, name, kind)
            os.makedirs(d)
            doc = {"checkpoint": {"sha256": sha}, "partial_run": {"limit_takes": lt} if lt else None,
                   "sets": {"dev": {"windows": 26 if lt else 3358, "persons": 3 if lt else 23,
                                    "takes": 6 if lt else 1005}, "calib": {"windows": 29 if lt else 2187}},
                   "inference": {"weights": w, "refine_steps": s, "shape_pooling": "per take" if p else "none"},
                   "lines": [{"line": "G1a six IMUs MPJPE", "point": g1a - (0 if lt else 10), "interval": [1, 2]},
                             {"line": "G1b single wrist coverage", "point": 0.9,
                              "extra": {"band_width_mm": 300.0, "energy_score_mm": 90.0}},
                             {"line": "G1c single camera PA-MPJPE", "point": 40.0}]}
            with open(os.path.join(d, "g1.json"), "w", encoding="utf-8") as f:
                json.dump(doc, f)
            with open(os.path.join(d, "_provenance.json"), "w", encoding="utf-8") as f:
                json.dump({"run_at": "2099-01-01T00:00:00"}, f)
        d = os.path.join(out, name, "g3_dev")
        os.makedirs(d)
        doc = {"checkpoint": {"sha256": sha, "weights": w},
               "inference": {"weights": w, "refine_steps": s, "shape_pooling": "per trial" if p else "none"},
               "lines": {"dev": {"model": {"stride_mae_cm": {"point": s12}, "speed_mae_m_s": {"point": 0.2},
                                           "ic_median_ms_walkway": {"point": 14.0}}}}}
        with open(os.path.join(d, "g3_dev.json"), "w", encoding="utf-8") as f:
            json.dump(doc, f)
        pp = ["row,predictor,line,person_id,value"]
        for i, pid in enumerate(["weargait:WHC003", "weargait:WHC026"] + [f"weargait:NLS{k:03d}" for k in range(12)]):
            off = 5.0 if i < 2 else 0.0
            pp += [f"dev,model,stride_mae_cm,{pid},{s12 + off}", f"dev,model,speed_mae_m_s,{pid},0.2"]
        with open(os.path.join(d, "per_person.csv"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(pp) + "\n")


def test_the_criterion_is_written_once_before_any_run_and_the_table_selects_a_mode(tmp_path):
    M = _script("summarize_inference_mode")
    missing = [v for v in M.CRITERION_INPUTS.values() if not os.path.exists(os.path.join(paths.TREE, v))]
    ckpt = os.path.join(paths.TREE, M.CHECKPOINT)
    if missing or not os.path.exists(ckpt + ".sha256"):
        pytest.skip(f"criterion inputs or the reference checkpoint's sidecar not found: {missing[:2]}")
    blocked = tmp_path / "blocked"
    os.makedirs(blocked / "ema_s20_pool")
    with pytest.raises(SystemExit, match="precede every run"):
        M.stage_criterion(str(blocked), M.CHECKPOINT)
    out = str(tmp_path / "im")
    doc = M.stage_criterion(out, M.CHECKPOINT)
    b = doc["band"]
    assert b["band_mm"] == pytest.approx(2.0 * abs(b["g1a_a_mm"] - b["g1a_b_mm"])) and b["band_mm"] > 0
    assert doc["attainability"]["rows"] and doc["attainability"]["reading"]
    text = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert "Criterion (stated before any run" in text and "grid incomplete, 0 of 12" in text and "\u2014" not in text
    assert "--limit-takes 2 selection holds 26 dev windows of 3 persons in 6 takes" in text
    with pytest.raises(SystemExit, match="written once"):
        M.stage_criterion(out, M.CHECKPOINT)
    sha = doc["checkpoint"]["sha256"]
    band = b["band_mm"]
    logs = []
    log = lambda *m: logs.append(" ".join(str(x) for x in m))  # noqa: E731

    def no_child(*a, **k):
        raise AssertionError("no child process may run here")
    M.run_child = no_child
    # three modes on the grid; the default and model_s20_pool tie on G1a and S(12) decides; ema_s05_pool is far
    vals = {"ema_s20_pool": (60.0, 20.0), "model_s20_pool": (60.0 + 0.5 * band, 19.0), "ema_s05_pool": (75.0, 10.0)}
    _fake_cells(M, out, sha, vals, full=("ema_s20_pool",))
    # an incomplete grid (3 of 12 modes): a provisional ranking, no two best modes, no selection, --grid exits 1
    # and --full refuses to run (the review of T21: a partial grid never selects)
    res = M.tabulate(out, M.CHECKPOINT, failed=[M.failure("ema_s00_pool/g1_lt2", 1, "grid")])
    assert res["ranking"] == ["model_s20_pool", "ema_s20_pool", "ema_s05_pool"]
    assert not res["grid_complete"] and len(res["grid_missing"]) == 18 and res["grid_modes_with_both_reports"] == 3
    assert res["ranking_status"].startswith("provisional") and res["best_two"] == []
    assert res["selected"]["mode"] is None and "grid incomplete, 3 of 12" in res["selected"]["status"]
    assert M.grid_exit(res, log) == 1 and M.stage_full(out, M.CHECKPOINT, 1, log) == 1
    assert "grid incomplete" in logs[-1]
    assert [(f["mode"], f["of_the_best_two"]) for f in res["full"]] == [("ema_s20_pool", False)]
    # the grid's failure survives the tabulate of a later stage (stage_full passes no failure of its own)
    res = M.tabulate(out, M.CHECKPOINT)
    assert [f["cell"] for f in res["failed"]] == ["ema_s00_pool/g1_lt2"] and res["failed"][0]["exit"] == 1
    text = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert "ema_s00_pool/g1_lt2 (grid, exit 1" in text and "Provisional ranking" in text
    assert "26 dev windows of 3 persons in 6 takes" in text and "much smaller set" in text
    assert "Application of the criterion" in text and M.APPLICATION[0] in text
    row = next(r for r in res["grid"] if r["mode"] == "model_s20_pool")
    assert row["s12_cm"] == pytest.approx(19.0) and row["s14_cm"] == pytest.approx(19.0 + 10.0 / 14)
    assert row["rank"] == 1
    assert res["criterion_before_every_run"] is True and res["criterion_text_matches_script"] is True
    # the other nine modes arrive (one with a non-finite G1a: present, not ranked under rule 3): the grid is
    # complete, the failure is gone with its cell, --grid exits 0, the full run of the second best is missing
    rest = {n: (80.0 + i, 15.0) for i, (n, *_) in enumerate(M.modes()) if n not in vals}
    rest["model_s00_nopool"] = (float("nan"), 15.0)
    _fake_cells(M, out, sha, rest)
    res = M.tabulate(out, M.CHECKPOINT)
    assert res["grid_complete"] and res["grid_missing"] == [] and res["failed"] == []
    assert len(res["ranking"]) == 11 and "model_s00_nopool" not in res["ranking"]
    assert res["ranking_status"] == "final" and res["best_two"] == ["model_s20_pool", "ema_s20_pool"]
    assert res["selected"]["mode"] is None and "model_s20_pool" in res["selected"]["status"]
    assert M.grid_exit(res, log) == 0 and [f["of_the_best_two"] for f in res["full"]] == [True]
    assert M.stage_full(out, M.CHECKPOINT, 2, log) == 0 and "already in" in logs[-1]   # ema_s20_pool's full run
    # the full run of the second best mode arrives: same full G1a, so S(12) selects it
    d = os.path.join(out, "model_s20_pool", "g1_full")
    os.makedirs(d)
    shutil.copy(os.path.join(out, "ema_s20_pool", "g1_full", "_provenance.json"), d)
    full = json.load(open(os.path.join(out, "ema_s20_pool", "g1_full", "g1.json"), encoding="utf-8"))
    full["inference"]["weights"] = "model"
    with open(os.path.join(d, "g1.json"), "w", encoding="utf-8") as f:
        json.dump(full, f)
    res = M.tabulate(out, M.CHECKPOINT)
    assert res["selected"]["mode"] == "model_s20_pool" and len(res["full"]) == 2
    text = open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    assert "model_s20_pool: selected under the criterion" in text and "\u2014" not in text
    assert open(os.path.join(out, "table.csv"), encoding="utf-8").readline().startswith("mode,weights")

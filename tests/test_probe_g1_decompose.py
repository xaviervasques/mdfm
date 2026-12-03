"""Tests of scripts/probe_g1_decompose.py (weekend task T05) on inputs made from tests/model_fixture.py. The bodies of
the row tests stand on the open body's latent skeleton at u = 0 (they stood on the v1 SMPL+H rest skeleton until
plan decision P10, 2026-11-25; every assertion is a property of the row functions, not of the skeleton). The tests of
the pipeline on a tiny v1 model (main_pass, the partial passes, the oracle6 columns on the decoded body, the default
pass against the base version) and of TruthBodies left with the v1 SMPL+H model and the AMASS sets (plan decision
P10). What they covered, as written then:

- the row functions: g1a_parts equals the harness's g1.mpjpe_yaw; truth as the prediction scores 0 on every row
  (G1a, heading-frame MPJPE, PA-MPJPE, both substitution readings, the floor's kinematic path); a global
  substitution of every segment gives the truth back whatever the window yaw; the decoder's root yaw path keeps a
  constant-rate turn;
- the pipeline on a fake G1 set: with the model's own posterior-mean body as the truth every row of the main pass
  is 0 (bar the draws and the amortized row); with the truth's root tilted away, the true-root substitution never
  raises the error, in either reading, on any window; the partial passes (60 steps, analysis by synthesis from
  the prior) and the acc-only wrist row run and give finite values; the acc-only window masks the gyro only;
- assemble writes every key that scripts/weekend_branch.py reads, as numbers, with per_take records that it pairs
  by take id; the lockbox mix is an estimate from archive counts that weighs the lockbox archives by persons, on
  the scale of g1a_mm (a dev set of one task and one archive gives g1a_mm back), the knot-weighted variant
  beside it; the J1 check names the checkpoint match, the inference settings that differ and the difference on
  the windows both runs scored;
- TruthBodies rebuilds the stored truth of a dev take from its cached raw npz (skipped without the G1 dev set).
- the opt-in oracle6 rows (task ORI6): the default pass, decompose.json and decompose.md equal those of the script
  before the task (its base commit, read with git show), and the default pass equals the opt-in pass on every
  default column; the oracle6 columns of main_pass equal a recomputation outside it (draws keyed by window index,
  the truth placed by its G1a yaw, the pooled betas), on a truth whose six segments carry most of the error;
  oracle6_globals replaces the six instrumented segments only, and on the tiny model's decoded body the forward
  kinematics keeps every other segment's global rotation and every joint those segments do not place; the heading
  error draws are a function of the registered seed and the window only, with the scales and the re-referencing of
  the draft; the levels are the draft's; the reading follows the prediction's order; the
  prediction check refuses a changed file; the direct transfer of the attainability check and its noise cost.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from mdfm import paths
from mdfm.body.rotations import axis_angle_to_matrix, rot_y, yaw_angle
from mdfm.body.joints import fk
from mdfm.eval import infer as I
from mdfm.gates import g1

import model_fixture as MF

TREE = paths.TREE
sys.path.insert(0, os.path.join(TREE, "scripts"))
import probe_g1_decompose as P  # noqa: E402

N = 150


# ---------------------------------------------------------------- bodies
def _body(n=N, seed=0, tilt_deg=0.0, turn_rad_s=0.0):
    """Local rotations (n, 22, 3, 3) float64 of a moving body (small joint swings), its root tilted by tilt_deg about
    x and turning at turn_rad_s about y."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n, dtype=torch.float64) / 100.0
    amp = 0.3 * torch.rand(22, 3, generator=g, dtype=torch.float64)
    ph = 6.0 * torch.rand(22, 3, generator=g, dtype=torch.float64)
    aa = amp[None] * torch.sin(2 * math.pi * 0.8 * t[:, None, None] + ph[None])
    R = axis_angle_to_matrix(aa)
    tilt = axis_angle_to_matrix(torch.tensor([math.radians(tilt_deg), 0.0, 0.0], dtype=torch.float64))
    R[:, 0] = rot_y(turn_rad_s * t) @ tilt @ R[:, 0]
    return R


def _joints(R, beta=None, gender=1):
    """Joints, root yaw and global rotations of local rotations R on the open latent skeleton at u = 0 (module
    docstring); beta and gender are not read."""
    from mdfm.body.openbody import LatentSkeletonBank
    rest = LatentSkeletonBank(torch.float64).rest(torch.zeros(1, 6, dtype=torch.float64))[0]
    pos, Rg = fk(R, torch.zeros(R.shape[0], 3, dtype=torch.float64), rest)
    return pos.numpy(), yaw_angle(Rg[:, 0]).numpy(), Rg


def test_g1a_parts_equal_the_harness():
    rng = np.random.default_rng(0)
    t = rng.standard_normal((50, 22, 3))
    p = t + 0.05 * rng.standard_normal((50, 22, 3))
    knot, joint = P.g1a_parts(p, t)
    ref, _ = g1.mpjpe_yaw(p, t)
    assert np.allclose(knot, ref, atol=1e-12)
    assert joint.shape == (22,) and joint[0] == 0.0 and math.isclose(joint.mean(), knot.mean(), rel_tol=1e-12)


def test_truth_as_the_prediction_gives_zero_on_every_row():
    R = _body(tilt_deg=10.0, turn_rad_s=0.4)
    J, yaw, Rg = _joints(R)
    m = P.window_metrics(J, J, yaw, yaw)
    assert all(abs(m[k]) < 1e-9 for k in ("g1a_m", "pa_m", "pa15_m", "heading_m") + P.JOINT_COLS)
    for joints in [(0,)] + list(P.GROUPS.values()):
        loc = P.substitute(R, R, joints)
        glob = P.substitute_global(Rg, Rg, joints, torch.zeros(N, dtype=torch.float64))
        for Rs in (loc, glob):
            assert P.g1a_of(_joints(Rs)[0], J) < 1e-9
    # every segment substituted gives the truth back, whatever the yaw that turns one frame onto the other
    th = torch.full((N,), 0.7, dtype=torch.float64)
    other = _body(seed=5)
    _, _, Rg_o = _joints(other)
    Rs = P.substitute_global(Rg_o, Rg, tuple(range(22)), th)
    assert P.g1a_of(_joints(Rs)[0], J) < 1e-9
    # the decoder's root yaw path keeps a constant-rate turn of a tilted root, and the tilt
    t = torch.arange(N, dtype=torch.float64) / 100.0
    root = rot_y(0.4 * t - 0.3) @ axis_angle_to_matrix(torch.tensor([0.2, 0.0, 0.0], dtype=torch.float64))
    psi = P.truth_root_yaw_path(root)
    assert np.abs(psi - (0.4 * t - 0.3).numpy()).max() < 1e-9
    assert torch.allclose(P.with_root_yaw(root, psi), root, atol=1e-9)


def test_acc_only_windows_mask_the_gyro_only():
    s = FakeG1Set("dev")
    full = I.g1_windows(s, 1, ("wrist",))["wrist"].streams[0]
    acc = P.acc_only_windows(s, 1).streams[0]
    assert np.array_equal(acc.values[..., :3], full.values[..., :3])
    assert not acc.values[..., 3:6].any() and full.values[..., 3:6].any()
    assert acc.chan_mask[:, :3].all() and not acc.chan_mask[:, 3:].any()


# ---------------------------------------------------------------- the pipeline on a tiny model
class FakeG1Set:
    """Two takes of two 1.5 s windows each: six-IMU inputs from model_fixture.imu_stream; the truth of each window
    set by `bodies` {window: (R_local (n, 22, 3, 3), betas (16,), gender)} (a still mean pose by default)."""

    def __init__(self, split="dev", bodies=None):
        self.split = split
        rows = []
        for t, take in enumerate(("A/take_a_poses.npz", "A/take_b_poses.npz")):
            for k in range(2):
                rows.append({"window": len(rows), "take_id": take, "archive": "A", "subject_ns": f"amass:A:S{t}",
                             "person_id": f"amass:person:A:S{t}", "gender": "male", "task": 0, "k": k,
                             "start": k * N, "n": N})
        self.windows = pd.DataFrame(rows)
        self.bodies = bodies or {}

    def __len__(self):
        return len(self.windows)

    @property
    def persons(self):
        return sorted(self.windows["person_id"].unique())

    def inputs(self, i):
        s = MF.imu_stream(N / 100.0 + 0.05, sites=tuple(range(6)), seed=int(i))
        imu = np.ascontiguousarray(s.values[:N, :, :6]).astype(np.float32)
        nc = len(np.arange(0, (N - 1) / 100 + 1e-9, 1 / 30))
        cam = MF.SKELETON15[None, :, :2].repeat(nc, 0).astype(np.float32)
        return {"imu": imu, "imu_valid": np.ones((N, 6), bool), "cam": cam, "cam_valid": np.ones((nc, 15), bool),
                "cam_fps": 30.0, "cam_scale": 120.0, "cam_params": np.zeros(21)}

    def body(self, i):
        if int(i) in self.bodies:
            return self.bodies[int(i)]
        R = torch.eye(3, dtype=torch.float64).expand(N, 22, 3, 3).clone()
        return R, np.zeros(16), 1

    def truth(self, i):
        R, beta, gender = self.body(i)
        J, yaw, _ = _joints(R, beta, gender)
        return J, yaw

    def truth_of(self, i):
        R, beta, gender = self.body(i)
        return {"R_local": R.numpy(), "betas": np.asarray(beta, dtype=np.float64), "gender": gender}


# ---------------------------------------------------------------- assembly
def _tables():
    rng = np.random.default_rng(1)
    rows = []
    for t in range(6):
        for k in range(3):
            r = {"window": len(rows), "take_id": f"X/take{t}", "archive": ("EyesJapanDataset", "HDM05", "SFU")[t % 3],
                 "person_id": f"p{t % 4}", "task": (0, 2, 11)[t % 3], "n": 1000 - 100 * k}
            base = 0.08 + 0.01 * rng.standard_normal()
            for _, col, _ in P.FULL_ROWS:
                r[col] = base - 0.01 * rng.random()
            r["g1a_m"] = base
            for c in P.JOINT_COLS:
                r[c] = base * (0 if c == "j00_m" else 22 / 21)
            r["motion_m"] = rng.random()
            rows.append(r)
    table = pd.DataFrame(rows)
    part = table[table["take_id"].isin(["X/take0", "X/take1"])][["window", "take_id", "archive", "person_id", "task",
                                                                  "n", "g1a_m"]].copy()
    part["refine20_m"] = part["g1a_m"] + 0.001          # the 20-step value in the partial blocks
    part["refine60_m"] = part["refine20_m"] - 0.012
    part["abs_m"] = part["refine20_m"] + 0.03
    return table, part


def test_assemble_writes_every_key_the_branch_rule_reads():
    table, part = _tables()
    meta = {"partial_label": "first 2 takes", "j1": {"path": "x", "g1a_mm": None}, "checkpoint": {}}
    res = P.assemble(table, part, {"reason": "skipped"}, meta)
    for k in ("g1a_mm", "true_root_orient_mm", "true_betas_mm", "refine0_mm", "refine20_mm", "refine60_mm", "abs_mm",
              "best_of_16_mm", "floor_mm", "lockbox_mix_mm"):
        assert isinstance(res[k], float) and math.isfinite(res[k]), k
    for k in ("by_task", "by_archive", "by_group", "per_take"):
        assert res[k]
    assert set(res["by_task"]) == {"walk", "stand", "unknown"} and set(res["by_archive"]) == {"EyesJapanDataset",
                                                                                              "HDM05", "SFU"}
    assert res["refine20_mm"] == res["g1a_mm"]
    # the partial rows are paired with the 20-step value of the partial blocks, not with the full pass
    assert math.isclose(res["rows"]["refine60"]["delta_mm"], 12.0, rel_tol=1e-9)
    assert math.isclose(res["rows"]["abs"]["delta_mm"], -30.0, rel_tol=1e-9)
    assert math.isclose(res["rows"]["refine20_full_blocks"]["delta_mm"], 1.0, rel_tol=1e-9)
    assert res["rows"]["refine20_partial"]["delta_mm"] is None
    assert math.isclose(res["refine20_partial_mm"] - res["rows"]["refine20_full_blocks"]["point_mm"], 1.0,
                        rel_tol=1e-9)
    assert res["rows"]["refine60"]["partial"] == "first 2 takes" and res["rows"]["g1a"]["partial"] is None
    share = sum(v["share_of_g1a_mm"] for v in res["by_group"].values() if isinstance(v, dict) and "joints" in v)
    assert math.isclose(share, res["g1a_mm"], rel_tol=1e-9)
    pt = {r["take_id"]: r for r in res["per_take"]}
    assert len(pt) == 6 and all(r["knots"] == 2700 for r in pt.values())
    assert "refine60_mm" in pt["X/take0"] and "refine60_mm" not in pt["X/take3"]
    assert math.isclose(pt["X/take0"]["refine20_mm"] - pt["X/take0"]["g1a_mm"], 1.0, rel_tol=1e-9)
    assert pt["X/take0"]["refine20_mm"] == pt["X/take0"]["refine20_partial_mm"]
    assert pt["X/take3"]["refine20_mm"] == pt["X/take3"]["g1a_mm"]
    # a partial table without its own 20-step column falls back to the full pass (refine20_partial = g1a)
    res0 = P.assemble(table, part.drop(columns=["refine20_m"]), {"reason": "skipped"}, meta)
    assert res0["refine20_partial_mm"] == res0["rows"]["refine20_full_blocks"]["point_mm"]
    assert math.isclose(res0["rows"]["refine60"]["delta_mm"], 11.0, rel_tol=1e-9)
    text = P.markdown(dict(res, rule_sha256="r", rule_status="DRAFT", moveatlas_head="h",
                           checkpoint={"path": "c", "sha256": "s", "weights": "ema", "phase": "B", "step": 5},
                           sets={"dev": {"windows": 18, "knots": 1, "persons": 4, "takes": 6, "manifest_sha256": "m"}},
                           truth_check={"takes": 6, "max_deviation_mm": 0.0}, timing_s={"all": 1.0},
                           hashes={"run_code_files": ["a"], "run_code_sha256": "x", "scoring_code_sha256": "y"}))
    assert chr(0x2014) not in text and "## Attribution" in text and "lockbox" in text.lower()
    wb_path = os.path.join(TREE, "scripts", "weekend_branch.py")
    if os.path.exists(wb_path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("weekend_branch_for_t05", wb_path)
        wb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wb)
        a, _ = wb.take_values(res, "refine20_mm")
        b, _ = wb.take_values(res, "refine60_mm")
        assert len(a) == 6 and set(b) == {"X/take0", "X/take1"}
        assert all(math.isclose(a[t] - b[t], 12.0, rel_tol=1e-9) for t in b)


def test_lockbox_mix_is_an_estimate_from_archive_counts():
    # the person-weighted group values (the G1 statistic, the default) and the knot-weighted ones differ by 7 mm
    by_task = {k: {"g1a_mm": v - 7.0, "g1a_person_mm": v, "n_windows": 3, "n_persons": 1}
               for k, v in (("unknown", 90.0), ("sport_dance", 100.0), ("adl", 80.0))}
    by_archive = {k: {"g1a_mm": v - 7.0, "g1a_person_mm": v, "n_windows": 3, "n_persons": 1}
                  for k, v in (("EyesJapanDataset", 70.0), ("HDM05", 95.0), ("SFU", 110.0))}
    m = P.lockbox_mix(by_task, by_archive, 85.0)
    k = P.lockbox_mix(by_task, by_archive, 78.0, weighting="knot")
    assert m["weighting"] == "person" and k["weighting"] == "knot"
    assert math.isclose(m["estimate_by_task_mm"] - k["estimate_by_task_mm"], 7.0, rel_tol=1e-9)
    assert math.isclose(m["estimate_by_archive_mm"] - k["estimate_by_archive_mm"], 7.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        P.lockbox_mix(by_task, by_archive, 85.0, weighting="windows")
    arch = P.read_archives()
    lock = {a for a, v in arch.items() if v["split"] == "lockbox"}
    assert set(m["weights"]) == lock and math.isclose(sum(m["weights"].values()), 1.0)
    persons = pd.read_csv(P.PERSONS_CSV)
    lp = persons[persons["split"] == "lockbox"]
    n = len(lp)
    assert m["lockbox_persons"] == n
    # a person counts once: an archive's share is its persons, those shared with another archive at one half
    lists = [a.split(";") for a in lp["archives"]]
    assert any(len(x) > 1 for x in lists)
    for a in lock:
        alone = sum(x == [a] for x in lists)
        shared = sum(a in x and len(x) == 2 for x in lists)
        assert m["weights"][a] == pytest.approx((alone + shared / 2) / n)
        assert alone + shared <= arch[a]["persons"]
    assert "estimate" in m["label"]
    for a in lock:
        task = P.LOCKBOX_ARCHIVE_TASK[a]
        assert m["values_by_task_mm"][a] == (by_task[task]["g1a_person_mm"] if task in by_task else 85.0)
        assert k["values_by_task_mm"][a] == (by_task[task]["g1a_mm"] if task in by_task else 78.0)
        assert ("no dev window" in m["task_of"][a]) == (task not in by_task)
        assert m["dev_group_size_by_task"][a] == ({"windows": 3, "persons": 1} if task in by_task else "all windows")
        if arch[a]["hours"] == 0:
            assert m["values_by_archive_mm"][a] == 85.0 and m["dev_group_size_by_archive"][a] == "all windows"
    assert any(arch[a]["hours"] == 0 for a in lock) and any(P.LOCKBOX_ARCHIVE_TASK[a] not in by_task for a in lock)
    assert 80.0 <= m["estimate_by_task_mm"] <= 100.0 and 70.0 <= m["estimate_by_archive_mm"] <= 110.0


def test_lockbox_mix_is_on_the_scale_of_g1a():
    """A dev set of one task and one archive, whose knot-weighted mean differs from its G1 statistic: the lockbox
    mix gives back g1a_mm (the G1 statistic), whatever the weights; the knot-weighted variant gives the
    knot-weighted mean."""
    table, part = _tables()
    table = table.assign(task=11, archive="HDM05")
    table["g1a_m"] = np.where(table["person_id"] == "p0", 0.15, 0.05)
    table["n"] = np.where(table["person_id"] == "p0", 1000, 100)
    res = P.assemble(table, None, {"reason": "skipped"}, {"j1": {"path": "x", "g1a_mm": None}})
    kw = 1000 * float(np.average(table["g1a_m"], weights=table["n"]))
    assert abs(res["g1a_mm"] - kw) > 10.0
    lm = res["lockbox_mix"]
    for key in ("estimate_by_task_mm", "estimate_by_archive_mm"):
        assert math.isclose(lm[key], res["g1a_mm"], rel_tol=1e-9), key
        assert math.isclose(lm["knot_weighted"][key], kw, rel_tol=1e-9), key
    assert res["lockbox_mix_mm"] == lm["estimate_by_task_mm"] and lm["weighting"] == "person"


def test_j1_check_names_the_checkpoint_the_settings_and_the_shared_windows(tmp_path):
    table, _ = _tables()
    inf = {"refine_steps": 20, "points_per_stream": 256, "batch_windows": 32, "block_windows": 32, "seed": 7,
           "shape_pooling": "per take", "weights": "ema"}
    j1 = dict(inf, batch_windows=64, block_windows=64)
    g1a = 1000 * P.pwm(table, "g1a_m")
    doc = {"lines": [{"line": "G1a six IMUs MPJPE", "point": g1a + 1.5}], "checkpoint": {"sha256": "abc"},
           "inference": j1, "partial_run": None}
    path = tmp_path / "g1.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    w = table[["window", "g1a_m"]].iloc[:9].copy()
    w["g1a_m"] = w["g1a_m"] + 0.002
    w.to_csv(tmp_path / "windows.csv", index=False, encoding="utf-8")
    out = P.j1_check(str(path), table, "abc", inf)
    assert math.isclose(out["difference_mm"], -1.5, abs_tol=1e-9) and out["within_2mm"] is True
    assert out["checkpoint_matches"] is True and out["windows_compared"] == 9
    assert out["settings_differ"] == {"batch_windows": [64, 32], "block_windows": [64, 32]}
    assert math.isclose(out["same_windows_difference_mm"], -2.0, abs_tol=1e-9)
    assert math.isclose(out["max_window_difference_mm"], 2.0, abs_tol=1e-9)
    assert P.j1_check(str(path), table, "other", inf)["checkpoint_matches"] is False
    assert P.j1_check(str(tmp_path / "missing.json"), table)["g1a_mm"] is None
    res = P.assemble(table, None, {"reason": "skipped"}, {"j1": out})
    text = P.markdown(dict(res, rule_sha256="r", rule_status="DRAFT", moveatlas_head="h",
                           checkpoint={"path": "c", "sha256": "abc", "weights": "ema", "phase": "B", "step": 5},
                           sets={"dev": {"windows": 18, "knots": 1, "persons": 4, "takes": 6, "manifest_sha256": "m"}},
                           truth_check={"takes": 6, "max_deviation_mm": 0.0}, timing_s={"all": 1.0},
                           hashes={"run_code_files": ["a"], "run_code_sha256": "x", "scoring_code_sha256": "y"}))
    assert "Same checkpoint: yes" in text and "batch_windows 64 there, 32 here" in text
    assert "on the 9 windows both scored, difference -2.00 mm" in text and chr(0x2014) not in text


# ---------------------------------------------------------------- the opt-in oracle6 rows (task ORI6)
SIX = P.ORACLE6_SEGMENTS
OTHERS = [j for j in range(22) if j not in SIX]
LEVELS = {"L1": {s: {"offset": 2.0 + i, "slow": 1.0 + 0.5 * i, "fast": 0.5 + 0.25 * i}
                 for i, s in enumerate(g1.SITES)}}
LEVELS["L2"] = {s: {k: 2.0 * v for k, v in d.items()} for s, d in LEVELS["L1"].items()}


def _report_meta(res):
    return dict(res, rule_sha256="r", rule_status="DRAFT", moveatlas_head="h",
                checkpoint={"path": "c", "sha256": "s", "weights": "ema", "phase": "B", "step": 5},
                sets={"dev": {"windows": 18, "knots": 1, "persons": 4, "takes": 6, "manifest_sha256": "m"}},
                truth_check={"takes": 6, "max_deviation_mm": 0.0}, timing_s={"all": 1.0},
                hashes={"run_code_files": ["a"], "run_code_sha256": "x", "scoring_code_sha256": "y"})


def test_oracle6_globals_replace_the_six_segments_only():
    assert list(g1.SITES) == ["head", "lower_back", "wrist_L", "wrist_R", "shank_L", "shank_R"]
    assert [P.BODY_JOINTS[j] for j in SIX] == ["head", "pelvis", "left_elbow", "right_elbow", "left_knee",
                                               "right_knee"]
    _, _, Rp = _joints(_body(seed=1, tilt_deg=15.0, turn_rad_s=0.3))
    _, _, Rt = _joints(_body(seed=2, tilt_deg=-10.0, turn_rad_s=-0.2))
    th = torch.linspace(-1.0, 2.0, N, dtype=torch.float64)
    T = rot_y(-th)[:, None] @ Rt[:, list(SIX)]
    psi = torch.as_tensor(np.random.default_rng(0).normal(0, 0.1, (N, 6)))
    up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    for mode in ("exact", "noisy", "tilt", "heading"):
        out = P.oracle6_globals(Rp, Rt, th, mode, psi if mode == "noisy" else None)
        assert torch.equal(out[:, OTHERS], Rp[:, OTHERS]), mode
        S = out[:, list(SIX)]
        assert torch.allclose(S.transpose(-1, -2) @ S, torch.eye(3, dtype=torch.float64).expand_as(S), atol=1e-9)
        if mode == "exact":
            assert torch.allclose(S, T, atol=1e-12)
        elif mode == "noisy":
            assert torch.allclose(S, rot_y(psi) @ T, atol=1e-12)
        elif mode == "tilt":       # the true tilt (the vertical seen from the segment), a turn of T about +y
            assert torch.allclose(S.transpose(-1, -2) @ up, T.transpose(-1, -2) @ up, atol=1e-9)
        else:                      # the decoded tilt
            P6 = Rp[:, list(SIX)]
            assert torch.allclose(S.transpose(-1, -2) @ up, P6.transpose(-1, -2) @ up, atol=1e-9)
    # a decoded orientation that is a turn of the truth about +y: tilt gives the decoded one, heading the truth
    turn = rot_y(torch.full((N, 6), 0.8, dtype=torch.float64))
    Rq = Rp.clone()
    Rq[:, list(SIX)] = turn @ T
    assert torch.allclose(P.oracle6_globals(Rq, Rt, th, "tilt")[:, list(SIX)], turn @ T, atol=1e-9)
    assert torch.allclose(P.oracle6_globals(Rq, Rt, th, "heading")[:, list(SIX)], T, atol=1e-9)
    with pytest.raises(ValueError):
        P.oracle6_globals(Rp, Rt, th, "noisy")
    with pytest.raises(ValueError):
        P.oracle6_globals(Rp, Rt, th, "other")


def test_oracle6_noise_model_is_seeded():
    a = P.oracle6_unit_draws(5, 700)
    b = P.oracle6_unit_draws(5, 700)
    c = P.oracle6_unit_draws(6, 700)
    for k in ("offset", "wander", "fast"):
        assert np.array_equal(a[k], b[k]) and not np.array_equal(a[k], c[k]), k
    # the registered seed (prediction.txt section 2): default_rng((20261006, window)), the offsets drawn first
    assert P.ORACLE6_SEED == 20261006
    assert np.array_equal(a["offset"], np.random.default_rng([20261006, 5]).standard_normal(6))
    assert not np.array_equal(P.oracle6_unit_draws(5, 700, seed=1)["offset"], a["offset"])
    assert a["wander"].shape == (700, 6) and np.allclose(a["wander"].mean(0), 0.0, atol=1e-9)
    assert np.allclose(P._moving_average(a["wander"], int(P.RATE * P.ORACLE6_SMOOTH_S)).std(0), 1.0, atol=1e-9)
    assert not P.oracle6_unit_draws(5, 1)["wander"].any()
    ref = list(g1.SITES).index(P.ORACLE6_REF)
    psi = P.oracle6_psi(a, LEVELS["L1"])
    assert psi.shape == (700, 6) and psi[350, ref] == 0.0
    # the scales of the draft's levels: each component times its level, minus the reference at the centre
    lv = {k: np.array([LEVELS["L1"][s][k] for s in g1.SITES]) for k in P.ORACLE6_LEVEL_KEYS}
    raw = a["offset"] * lv["offset"] + a["wander"] * lv["slow"] + a["fast"] * lv["fast"]
    assert np.allclose(np.rad2deg(psi), raw - raw[350, ref], atol=1e-9)
    zero = {s: {k: 0.0 for k in P.ORACLE6_LEVEL_KEYS} for s in g1.SITES}
    assert not P.oracle6_psi(a, zero).any()
    off = dict(zero, wrist_L={"offset": 3.0, "slow": 0.0, "fast": 0.0})
    col = np.rad2deg(P.oracle6_psi(a, off))[:, list(g1.SITES).index("wrist_L")]
    assert np.allclose(col, 3.0 * a["offset"][list(g1.SITES).index("wrist_L")], atol=1e-12)
    long = P.oracle6_unit_draws(9, 200000)
    assert abs(float(np.sqrt(np.mean(long["fast"] ** 2))) - 1.0) < 0.01


def test_oracle6_levels_reading_and_prediction_check(tmp_path):
    if not os.path.exists(os.path.join(P.ORACLE6_LEVELS_DIR, "cross_sites.csv")):
        pytest.skip("reports/orientation_sources not found")
    L = P.oracle6_levels()
    # the draft's L1 (proposal section 2.1, controls, Balance) and L2 ratio (3.216 over 1.495)
    assert L["L1"]["head"] == {"offset": 2.736, "slow": 1.957, "fast": 1.453}
    assert L["L1"]["lower_back"] == {"offset": 0.404, "slow": 0.0, "fast": 0.0}
    assert L["L1"]["shank_L"] == {"offset": 1.9, "slow": 1.614, "fast": 1.476}
    assert L["L1"]["shank_R"] == {"offset": 1.97, "slow": 1.802, "fast": 1.551}
    assert L["L1"]["wrist_L"] == {"offset": 4.968, "slow": 3.891, "fast": 2.726}
    assert L["L1"]["wrist_R"] == {"offset": 4.954, "slow": 3.594, "fast": 2.209}
    assert math.isclose(L["ratio_L2"], 3.216 / 1.495, rel_tol=1e-12)
    assert math.isclose(L["L2"]["wrist_L"]["slow"], 3.891 * 3.216 / 1.495, rel_tol=1e-12)
    kill = g1.PARAMS["g1a_kill_mm"]
    assert kill == 70.0
    assert P.oracle6_reading(69.0, 70.0) == "CROSSES" and P.oracle6_reading(71.0, 69.0) == "CROSSES"
    assert P.oracle6_reading(69.99, 70.01) == "NEAR"
    assert P.oracle6_reading(70.0, 71.0) == "CANNOT" and P.oracle6_reading(75.0, 76.0) == "CANNOT"
    assert P.oracle6_reading(None, 60.0) is None
    p = tmp_path / "prediction.txt"
    p.write_bytes(b"reading\n")
    sha = hashlib.sha256(b"reading\n").hexdigest()
    (tmp_path / "prediction.sha256").write_text(f"{sha}  prediction.txt  hashed 2026-10-06T08:00:00\n",
                                                encoding="utf-8")
    chk = P.oracle6_prediction_check(str(p))
    assert chk["matches"] and chk["sha256"] == sha and chk["hashed_at"] == "2026-10-06T08:00:00"
    p.write_bytes(b"reading changed\n")
    with pytest.raises(ValueError):
        P.oracle6_prediction_check(str(p))
    with pytest.raises(ValueError):
        P.oracle6_prediction_check(str(tmp_path / "missing.txt"))


def test_oracle6_block_in_decompose_json_and_md():
    table, part = _tables()
    rng = np.random.default_rng(4)
    for _, col, _, _, _ in P.ORACLE6_ROWS:
        table[col] = table["g1a_m"] - 0.01 * rng.random(len(table))
    meta = {"partial_label": "first 2 takes", "j1": {"path": "x", "g1a_mm": None}, "checkpoint": {},
            "oracle6": {"seed": P.ORACLE6_SEED, "reference_sensor": P.ORACLE6_REF, "levels": LEVELS,
                        "prediction": {"path": "p", "sha256": "h", "hashed_at": "t"}}}
    res = P.assemble(table, part, {"reason": "skipped"}, meta)
    o6 = res["oracle6"]
    assert set(o6["rows"]) == {r[0] for r in P.ORACLE6_ROWS}
    assert o6["exact_mm"] == o6["rows"]["oracle6_exact"]["point_mm"]
    assert o6["noisy_mm"] == o6["rows"]["oracle6_noisy"]["point_mm"]
    assert o6["noisy_upper_mm"] == o6["rows"]["oracle6_noisy"]["interval_mm"][1]
    assert o6["reading"] == P.oracle6_reading(o6["exact_mm"], o6["noisy_mm"])
    assert o6["segments"]["wrist_L"] == "left_elbow" and o6["segments"]["lower_back"] == "pelvis"
    assert set(o6["by_task"]) == {"walk", "stand", "unknown"} and "oracle6_noisy_mm" in o6["by_task"]["walk"]
    assert o6["seed"] == P.ORACLE6_SEED and o6["prediction"]["sha256"] == "h"
    text = P.markdown(_report_meta(res))
    assert "## Six-segment orientation oracle" in text and f"Reading: {o6['reading']}" in text
    assert chr(0x2014) not in text and chr(0x2013) not in text
    # without the columns: no block, no section, the rows of the default report only
    res0 = P.assemble(table.drop(columns=[r[1] for r in P.ORACLE6_ROWS]), part, {"reason": "skipped"}, meta)
    assert "oracle6" not in res0 and "Six-segment" not in P.markdown(_report_meta(res0))


class _TruthSet:
    """truth(i) of FakeG1Set windows with moving bodies, for the attainability check."""

    def __init__(self):
        self.s = FakeG1Set("dev", {j: (_body(seed=10 + j, tilt_deg=5.0), np.zeros(16), 1) for j in range(4)})

    def truth(self, i):
        return self.s.truth(i)


def _transfer_table():
    table, _ = _tables()
    table = table.iloc[:4].assign(window=range(4), n=N).reset_index(drop=True)
    for j, cname in enumerate(P.JOINT_COLS):
        table[cname] = 0.0 if j == 0 else 0.01 * j
    table["g1a_m"] = table[list(P.JOINT_COLS)].mean(axis=1)
    e = {j: 0.01 * j for j in range(22)}
    want = (e[1] + e[2] + e[3] + (e[7] - e[4]) + (e[8] - e[5]) + (e[20] - e[18]) + (e[21] - e[19])) / 22
    return table, want


def test_direct_transfer_of_the_attainability_check():
    # an arm joint takes the error of the collar under the arms group, of the elbow under the six segments; the
    # joints placed by the root take the pelvis's 0; a foot, placed by a decoded segment, keeps its own
    arms = P.GROUPS["arms"]
    assert P.transfer_target(P.BODY_JOINTS.index("left_wrist"), arms) == P.BODY_JOINTS.index("left_collar")
    assert P.transfer_target(P.BODY_JOINTS.index("left_wrist"), SIX) == P.BODY_JOINTS.index("left_elbow")
    assert P.transfer_target(P.BODY_JOINTS.index("left_foot"), SIX) == P.BODY_JOINTS.index("left_foot")
    assert all(P.transfer_target(j, SIX) == 0 for j in (1, 2, 3))
    table, want = _transfer_table()
    assert np.allclose(P.transfer_gain(table, SIX), want, atol=1e-15)
    # the alternative descendant rule: a joint below a transferred one gains that joint's reduction
    e = lambda j: 0.01 * j  # noqa: E731
    assert np.allclose(P.transfer_gain(table, (4,), descendants=True), 2 * (e(7) - e(4)) / 22, atol=1e-15)
    assert np.allclose(P.transfer_gain(table, (0,), descendants=True), (4 * e(1) + 4 * e(2) + 13 * e(3)) / 22,
                       atol=1e-15)
    assert np.allclose(P.transfer_gain(table, (0,)), (e(1) + e(2) + e(3)) / 22, atol=1e-15)


def test_attainability_check_on_a_fake_decompose_folder(tmp_path):
    table, want = _transfer_table()
    dec = tmp_path / "dec"
    dec.mkdir()
    g = 1000 * P.pwm(table, "g1a_m")
    rows = {r: {"delta_mm": 1.0 + i, "delta_interval_mm": [0.5, 2.0 + i]}
            for i, r in enumerate(("true_root_orient", "sub_legs", "sub_spine_head", "sub_arms"))}
    (dec / "decompose.json").write_text(json.dumps({"g1a_mm": g, "rows": rows, "hashes": {}, "moveatlas_head": "h"}),
                                        encoding="utf-8")
    table.to_csv(dec / "windows.csv", index=False, encoding="utf-8")
    zero = {s: {k: 0.0 for k in P.ORACLE6_LEVEL_KEYS} for s in g1.SITES}
    res = P.oracle6_attain(str(dec), {"L1": zero, "L2": LEVELS["L1"]}, _TruthSet())
    assert res["windows"] == 4 and res["persons"] == 2
    assert math.isclose(res["needed_gain_mm"], g - 70.0, rel_tol=1e-12)
    assert math.isclose(res["six"]["gain_mm"]["direct"], 1000 * float(want), rel_tol=1e-9)
    assert math.isclose(sum(res["six"]["parts_mm"].values()), res["six"]["gain_mm"]["direct"], rel_tol=1e-9)
    assert res["six"]["parts_mm"]["head"] == 0.0
    assert res["six"]["gain_mm"]["optimistic"] > res["six"]["gain_mm"]["direct"]
    shift = 1000 * ((0.07 - 0.04) + (0.08 - 0.05)) / 22       # the feet gain their ankles' reduction
    assert math.isclose(res["six"]["gain_mm"]["feet_shift"] - res["six"]["gain_mm"]["direct"], shift, rel_tol=1e-9)
    for name, c in res["calibration"].items():
        assert math.isclose(c["ratio"], c["measured_mm"] / c["estimate_mm"], rel_tol=1e-12), name
    assert res["noise"]["L1"]["quadrature_mm"] == pytest.approx(0.0, abs=1e-12)
    assert res["noise"]["L1"]["bound_mm"] == 0.0
    n2 = res["noise"]["L2"]
    assert 0.0 < n2["quadrature_mm"] <= n2["bound_mm"]
    assert n2["sigma_deg"]["lower_back"] == pytest.approx(math.sqrt(2 * (1.5 ** 2 + 0.75 ** 2)))
    assert n2["sigma_deg"]["wrist_L"] == pytest.approx(math.sqrt(4.0 ** 2 + 2.0 ** 2 + 1.0 ** 2
                                                                 + 3.0 ** 2 + 1.5 ** 2 + 0.75 ** 2))
    for k, v in res["six"]["exact_estimate_mm"].items():
        assert math.isclose(v, g - res["six"]["gain_mm"][k], rel_tol=1e-12)
        assert res["expected_reading"][k] == P.oracle6_reading(v, res["noisy_estimate_mm"]["L1"][k])

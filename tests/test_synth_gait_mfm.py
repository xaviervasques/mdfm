"""scripts/synth_gait_mfm.py: the scoring of the model's strides against gait_v1's true strides (no model, no body
build)."""
import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod():
    spec = importlib.util.spec_from_file_location("synth_gait_mfm_test", os.path.join(ROOT, "scripts",
                                                                                     "synth_gait_mfm.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _walk(T=400, rate=100.0, v=1.2):
    """A left ankle moving forward at v m/s on z, identity rotations."""
    J = np.zeros((T, 22, 3))
    J[:, 7, 2] = np.arange(T) / rate * v
    Gl = np.tile(np.eye(3), (T, 22, 1, 1))
    return J, Gl


def test_found_spurious_and_same_instant_truth():
    m = _mod()
    J, Gl = _walk()
    truth = [{"a": 10, "b": 110, "run_a": (0, 30), "run_b": (100, 130), "length_m": 1.2},
             {"a": 110, "b": 210, "run_a": (100, 130), "run_b": (200, 230), "length_m": 1.2}]
    st = pd.DataFrame({"foot": ["L", "L", "L"], "t0": [0.02, 1.0, 2.6], "t1": [1.0, 2.0, 3.5],
                       "length_m": [1.1, 1.2, 0.9]})
    rows, c = m.score_model_foot(st, truth, J, Gl, knot0=0, rate=100.0, tol_s=0.10, turn_deg=20.0)
    assert c == {"true_strides": 2, "found": 2, "detected": 3, "spurious": 1}
    assert [r["matched"] for r in rows] == [True, True, False]
    assert abs(rows[0]["same_instant_true_m"] - 1.2 * 0.98) < 1e-9        # the true ankle chord between the ICs
    assert abs(rows[0]["error_cm"] - 100.0 * (1.1 - 1.176)) < 0.01
    assert rows[0]["ic_error_ms"] == 20.0 and rows[1]["ic_error_ms"] == 0.0
    assert not any(r["turning"] for r in rows)


def test_a_true_stride_is_matched_once_and_the_tolerance_holds():
    m = _mod()
    J, Gl = _walk()
    truth = [{"a": 10, "b": 110, "run_a": (0, 30), "run_b": (100, 130), "length_m": 1.2}]
    st = pd.DataFrame({"foot": ["L", "L", "L"], "t0": [0.05, 0.10, 0.45], "t1": [1.05, 1.10, 1.10],
                       "length_m": [1.2, 1.2, 1.2]})
    rows, c = m.score_model_foot(st, truth, J, Gl, knot0=0, rate=100.0, tol_s=0.10, turn_deg=20.0)
    assert c["found"] == 1 and c["spurious"] == 2
    assert [r["matched"] for r in rows] == [True, False, False]      # the third starts 0.15 s after its run


def test_leg_length_and_counts_pool_walks_once():
    m = _mod()
    rest = np.zeros((22, 3))
    rest[0, 1], rest[7, 1], rest[8, 1] = 1.0, 0.1, 0.2
    assert abs(m.leg_length_m(rest) - 0.85) < 1e-12
    cr = [{"clip_id": "a", "true_strides": 4, "found": 3, "detected": 3, "spurious": 0, "leg_ratio": 0.9,
           "speed_ratio_median": 0.8, "pose_err_mm_median": 50.0},
          {"clip_id": "a", "true_strides": 4, "found": 4, "detected": 5, "spurious": 1, "leg_ratio": 0.9,
           "speed_ratio_median": 0.8, "pose_err_mm_median": 50.0},
          {"clip_id": "b", "true_strides": 2, "found": 0, "detected": 0, "spurious": 0, "leg_ratio": 1.0,
           "speed_ratio_median": 1.0, "pose_err_mm_median": 30.0}]
    c = m.counts(cr)
    assert (c["true_strides"], c["found"], c["spurious"]) == (10, 7, 1)
    assert c["leg_ratio_median"] == 0.95 and c["pose_err_mm_median"] == 40.0


def test_seed_tag():
    m = _mod()
    assert m.seed_tag("stage1_open_s20261001_ckpt_B_032044") == "s20261001"
    assert m.seed_tag("stage1_open_20261116_s20260928_ckpt_B_032044") == "s20260928"
    assert m.seed_tag("other") == "other"

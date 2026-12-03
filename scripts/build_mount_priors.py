"""Mounting and device priors of the IMU nuisance (spec docs/MFM_MODEL_CODE_SPEC_2026-09-28.md, 2.3,
task B4.7), read by mdfm.kernels.nuisance.MountPriors.

Families. xsens13: the 13 Xsens sites of weargait_pd, measured here. generic: every site of the
14-site taxonomy, centred on the anatomical default (identity mount) with 10 degrees of tilt and yaw
spread [cfg], and the Device defaults of mdfm.factory.imu_render; the pocket site of xsens13 (no
Xsens sensor) takes the generic row.

Prior persons: the weargait_pd controls of the "fit" set of reports/weargait_frames (outside lockbox
v1.2; that probe was rerun with lockbox v1.2 on 2026-09-28) that have Walk samples in their SelfPace
or HurriedPace IMU records, minus the 14 G3 dev controls of mdfm.data.sources.folds(). Asserted: no
lockbox person (reports/lockbox/lockbox_persons.csv, its SHA-256 checked against
reports/lockbox/lockbox.sha256 and recorded) and no dev person enters, every dev control is present
in the walking records (so the removal acts), the persons lie in the fit set, and the
weargait_frames lockbox flags agree with that lockbox.

xsens13 centre R0 (sensor to segment): the population mounting fit of scripts/g2_renderer_realism.py
(fit_mounting) on the Walk samples of the prior persons' canonical IMU records against the rendered
AMASS walks without mounting (reports/amass_walks/takes.csv, KIT and BMLrub, train archives only,
asserted; the cached renders of G2 version 4). Wahba's problem on two vectors per site, the mean
specific force and the first principal axis of the angular rate. That axis has no sign; where it
lies near the horizontal plane both signs fit the two vectors about equally (the vector residuals
of mounting_sign.csv), so the sign is the one whose rotated rendered signals match the pooled real
signals best in distribution (version 3 of the G2 script). The summary counts the sites where the
two residuals differ by less than SIGN_TIE_DEG and the sites where the residual alone would have
picked the other sign.

Spread per site, around R0, split as in MountPriors: tilt (off the vertical) and yaw (about it).
Tilt: the static up vectors of the prior persons in quiet standing (reports/weargait_frames/
site_gravity.csv, static_ok), angles to their mean; sigma_tilt = median / sqrt(2 ln 2), the median
of a 2D Gaussian's radius. Yaw: on the sites whose walking angular rate has one dominant axis
(median energy share of the first principal axis over the prior persons' rows of
reports/weargait_frames/site_gyro_axis.csv at least the weak_axis_energy threshold of
weargait_frames), one Wahba fit per person on that person's own two vectors (axis sign toward the
population's), the rotation vector of R0^T M_person projected on up_sensor; sigma_yaw =
median |yaw| / 0.6745, the median of a half-normal. On the other sites (head, trunk, lower_back) the
walking axis does not fix the yaw, and sigma_yaw = sigma_tilt. Every statistic that enters the
priors comes from the prior persons (or the ALIGN half, for the device); the fit-set rows of
site_summary.csv, which hold the dev controls, serve only as the comparison target.

Vertical axes: up_sensor = R0^T u_seg, with u_seg the segment's up in the renderer's standing
posture: the mean of R_seg^T e_y over the frames of the KIT walks of reports/amass_walks/takes.csv
where every one of the 22 joints moves below 0.1 m/s for at least 0.5 s [cfg] (the SMPL rest pose
is a T-pose, so its wrist frames do not stand for a standing body). Compared per site with the
fit-set mean up of reports/weargait_frames/site_summary.csv: the dominant axis and the angle
against that site's reported spread (median and p90).

Device: xsens13 white noise per sample and gyroscope bias spread per site and axis from
reports/g2_renderer/device_noise.json (quiet standing of the ALIGN half of G2; asserted: the half
that scripts/g2_device_noise.py draws from the walkers equals mdfm.data.sources.g2_halves(), and it
is disjoint from the dev controls and the lockbox); the accelerometer bias spread is not measured
and keeps the Device default.

Wrote reports/mount_priors/: priors.json, sites.csv, mounting_sign.csv, persons.csv, summary.md,
_provenance.json (committed, measured history). The build itself (main, standing_up and write_summary: the AMASS
walks and the SMPL+H body) left with the AMASS and SMPL+H modules (plan decision P10, 2026-11-25; git history keeps
it). What stays are the helpers that scripts/build_open_mount_priors.py imports (persons, lockbox, frames sets,
rotations, angles) and the person guard that tests/test_nuisance.py checks.
"""
import csv
import json
import math
import os
import sys

import numpy as np

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TREE, "scripts"))
sys.path.insert(0, TREE)

GENERIC_SPREAD_DEG = 10.0      # [cfg] spec 2.3
SIGN_TIE_DEG = 5.0             # [cfg] reporting only: two signs whose vector residuals differ less are a tie
STILL_SPEED_M_S = 0.1          # [cfg] standing frames of the renderer's posture
STILL_MIN_FRAMES = 50          # [cfg] 0.5 s at 100 Hz
RAYLEIGH_MEDIAN = math.sqrt(2.0 * math.log(2.0))
HALF_NORMAL_MEDIAN = 0.6744897501960817
FRAMES = os.path.join(TREE, "reports", "weargait_frames")
PREFIX = "weargait:"


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def json_of(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def align_half(walkers, seed):
    """The ALIGN half as scripts/g2_device_noise.py draws it: the sorted walkers of
    g2_renderer_realism.real_records(), permuted with the G2 seed, first half."""
    persons = sorted(walkers)
    perm = np.random.default_rng(seed).permutation(len(persons))
    return {persons[i] for i in perm[: len(persons) // 2]}


def energy_median(gyro_rows, persons, site):
    """Median energy share of the first principal axis of the walking angular rate over the rows of
    reports/weargait_frames/site_gyro_axis.csv of persons at site (rows without a share skipped)."""
    persons = set(persons)
    x = [float(r["pc1_energy_frac"]) for r in gyro_rows
         if r["site"] == site and PREFIX + r["participant"] in persons and r["pc1_energy_frac"]]
    if not x:
        raise ValueError(f"no walking-axis energy share of a prior person at {site}")
    return float(np.median(x)), len(x)


def lockbox_persons():
    """(person ids, SHA-256) of reports/lockbox/lockbox_persons.csv, the hash checked against
    reports/lockbox/lockbox.sha256."""
    import hashlib
    path = os.path.join(TREE, "reports", "lockbox", "lockbox_persons.csv")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(TREE, "reports", "lockbox", "lockbox.sha256"), encoding="utf-8") as f:
        expected = {ln.split()[1]: ln.split()[0] for ln in f if ln.strip()}["lockbox_persons.csv"]
    if digest != expected:
        raise ValueError(f"lockbox_persons.csv SHA-256 {digest} differs from lockbox.sha256 {expected}")
    return {r["person_id"] for r in rows_of(path)}, digest


def frames_sets():
    """(fit, locked): person ids of the controls of reports/weargait_frames outside and inside the
    lockbox, over its gravity and gyroscope tables."""
    fit, locked = set(), set()
    for name in ("site_gravity.csv", "site_gyro_axis.csv"):
        for r in rows_of(os.path.join(FRAMES, name)):
            (locked if r["in_lockbox"] == "1" else fit).add(PREFIX + r["participant"])
    return fit, locked


def check_persons(persons, fit, lockbox, dev):
    """Refuse a prior person set that holds a lockbox or dev person or leaves the fit set."""
    persons = set(persons)
    bad = sorted(persons & set(lockbox))
    if bad:
        raise ValueError(f"lockbox persons in the mount prior: {bad}")
    bad = sorted(persons & set(dev))
    if bad:
        raise ValueError(f"G3 dev persons in the mount prior: {bad}")
    bad = sorted(persons - set(fit))
    if bad:
        raise ValueError(f"persons outside the weargait_frames fit set: {bad}")
    return sorted(persons)


def angle_deg(a, b):
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def axis_name(u):
    k = int(np.argmax(np.abs(u)))
    return ("+" if u[k] > 0 else "-") + "XYZ"[k]


def to_so3(R):
    """The nearest rotation in float64 (the fit runs on float32 signals: orthonormal to about 1e-7)."""
    U, _, Vt = np.linalg.svd(np.asarray(R, np.float64))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def angle_deg_rot(A, B):
    c = (np.trace(A.T @ B) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

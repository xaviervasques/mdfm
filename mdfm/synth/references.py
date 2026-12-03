"""The three normal reference bodies of the blind panel kit (study R1, docs/proposals/BLIND_RATING_PROTOCOL_DRAFT.md
sections 5 and 10.1, decision (a)): a seated, a standing and a walking body rendered apart from the catalogue, so
that the reference tab of the rater's page never shows the body an item is built on.

Each reference is its own series: its clip id is the root of its level-0 chain, so the physiological background
(physio.wrap_specs, the layer of every catalogue series) is drawn from its own series seed (physio.series_seed of the
id), a seed that no catalogue series uses. The standing body is the catalogue's procedural standing posture
(base.static_body 'stand') under that layer; the seated body is another normal seated posture (SIT_REFERENCE) under
it; the walk is the healthy walk of the gait generator (gait.course on gait.NORMAL, the course of gait_E8_level0)
with its own generator seed REF_WALK_SEED, so that its stride-to-stride variability is not the level 0's of the
walking items.

The kit (scripts/blind_rating_kit.py --reference-folder, --references) reads them from their own skeleton folder
(scripts/render_skeleton_catalogue.py --set references, default <store>/synth_viewer/references_open) and checks
that no eligible clip shares more than REF_SHARE_MAX of a reference's frame-points. They are not catalogue clips: they
appear on no catalogue page, in no gallery and in no coverage report.
"""
from .exam import ClipSpec

SINCE = "catalogue_v1"          # read as catalogue clips by the skeleton page's export (the same data format)
REF_WALK_SEED = 30000001        # [module] the walk's generator seed, far from every module seed (gait.SEED 20261102
#                                 plus at most 100, GAP_SEED 20261202 plus about 20, exam.SEED 20261005; the first choice,
#                                 20261202, was GAP_SEED itself, caught by tests/test_synth_references.py)
CLIP_S = 30.0                   # [module] the stationary references last as the catalogue's 30 s level 0s
SEATED_ID, STANDING_ID, WALKING_ID = "ref_R1_seated", "ref_R2_standing", "ref_R3_walking"
REFERENCE_IDS = (SEATED_ID, STANDING_ID, WALKING_ID)


# The seated reference's posture: the catalogue's 'sit' (base.POSTURES) with the pelvis 4 deg more upright and the
# lower spine 4 deg less flexed to match (the trunk as upright as on 'sit'), the hips 2 deg and the knees 6 deg less
# flexed (the feet a little forward), the ankles 4 deg back so that the soles stay flat. The supported parts of a seated body (pelvis on the seat, thighs, feet on the
# floor, hands over the thighs) take no background motion, so on the shared 'sit' they lay on every seated item's
# points (0.65 of the reference's frame-points on the first render, decisions.md 2026-12-02): another normal seated
# posture is what makes the seated reference a body that no item is built on.
SIT_REFERENCE = {0: [("x", -16.0)], 3: [("x", 16.0)], 1: [("x", -72.0)], 2: [("x", -72.0)], 4: [("x", 84.0)],
                 5: [("x", 84.0)], 7: [("x", 4.0)], 8: [("x", 4.0)], 16: [("z", -80.0)], 17: [("z", 80.0)], 18: [("x", 40.0), ("y", -90.0)],
                 19: [("x", 40.0), ("y", 90.0)], 20: [("x", 40.0)], 21: [("x", 40.0)]}


def reference_static_body(posture, duration_s):
    """base.static_body on SIT_REFERENCE for 'sit', on the catalogue's own posture otherwise."""
    from dataclasses import replace

    import torch

    from ..body.joints import N_BODY
    from ..body.rotations import matrix_to_rot6d
    from .base import rotation, static_body
    from .body import F64, NEUTRAL, RATE, Body, contact_labels, floor_to_zero, rest_joints
    if posture != "sit":
        return static_body(posture, duration_s)
    T = int(round(duration_s * RATE)) + 1
    R = torch.eye(3, dtype=F64).repeat(N_BODY, 1, 1)
    for j, spec in SIT_REFERENCE.items():
        R[j] = rotation(spec)
    r6 = matrix_to_rot6d(R)[None].expand(T, N_BODY, 6).clone()
    rest = rest_joints(None, NEUTRAL)
    tr = torch.zeros(T, 3, dtype=F64)
    tr[:, [0, 2]] = -rest[0, [0, 2]]
    b = floor_to_zero(Body(r6, tr, torch.zeros(T, 2, dtype=torch.bool), torch.zeros(16, dtype=F64), NEUTRAL, RATE))
    return replace(b, contact=contact_labels(b))


def _static_spec(cid, segment, posture, scene):
    from .common import truth_record

    def build():
        b = reference_static_body(posture, CLIP_S)
        return b, truth_record("none", None, 0, "level 0", {"base": f"procedural {posture}", "clip_s": CLIP_S,
                                                            "use": "blind kit reference"}, (), None)
    return ClipSpec(cid, "reference", segment, "level 0", f"none (procedural {posture})", 0, "level 0",
                    f"a neutral body, {posture}, {CLIP_S:g} s, its own background seed", ("front", "left"), None,
                    scene, build, since=SINCE, segment_title="")


def _walk_spec():
    from . import gait as G
    course = G._course_build(lambda: (G.NORMAL, {}), "gait_generator", 0, "level 0 (healthy adult walk)",
                             ("perry2010", "bohannon2011", "pirker2017", "knee_norm", "po_norm", "elbow2023", "module"),
                             REF_WALK_SEED)

    def build():
        # defined here, not in gait.py, so that the export's code digest of this clip reads this module (its seed):
        # gait's own closure made a change of REF_WALK_SEED invisible to the stale check
        return course()
    return ClipSpec(WALKING_ID, "reference", "E8", "level 0", "healthy walk (parametric gait generator)", 0, "level 0",
                    f"10 m, turn 180 deg, 10 m back; generator seed {REF_WALK_SEED}", tuple(G.VIEWS), None, None,
                    build, since=SINCE, segment_title="")


def specs(background=True):
    """[ClipSpec] of the three references, each its own series; background: each build wrapped with its series'
    physiological layer (physio.wrap_specs), as catalogue.catalogue_set wraps the catalogue."""
    out = [_static_spec(SEATED_ID, "E1", "sit", "chair"), _static_spec(STANDING_ID, "E7", "stand", None), _walk_spec()]
    if background:
        from .physio import wrap_specs
        out = wrap_specs(out)
    return out

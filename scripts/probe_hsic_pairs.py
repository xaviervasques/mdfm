"""S2.8 review: where the stratified HSIC term can act in S2a (spec docs/MFM_STAGE2_CODE_SPEC_DRAFT.md, section 4.7 and
section 9 item 10).

losses.hsic is active in a (task, HSIC stratum) pair of a micro-step only when the pair holds windows of at least two
source codes (synthetic windows carry the code 'synthetic'; the replay's sources keep their names, so the replay's
weargait_pd controls and the weargait_pd unit share one code). This probe lists, over the windows phase C can draw,
the source codes each pair can ever hold, and the stage-2 training persons none of whose recordings sits in a pair of
two codes or more: the persons on whose windows the term never acts, whatever the draw. It does so under the strata
table (task, stratum) and under the stage-1 stratification (task only), so that the cost of the strata reads apart
from the cost of the tasks. An upper bound of where the term acts: a micro-step holds a draw of these windows.

Inputs: the strata table (cache/hsic_strata/strata.csv under the SHA-256 of reports/hsic_strata/strata.sha256); the
records.csv tables of the stage-2 store (train fold, the units) and of the stage-1 store (train fold, the replay,
stratum 0); the takes.csv tables of the AMASS body store's train split (the synthetic windows, stratum 0, their task
from windows.task_id('amass', take_id): the tasks a synthetic window can carry). No record is opened; no lockbox,
CODY or care_pd row is read (the stores and the body store hold none).
Wrote reports/hsic_strata/pairs.md and pairs.json (committed, measured history).

Plan decision P10 (2026-11-25): the run (main, and synthetic_tasks over the takes of the AMASS body store's train
split, the synthetic windows of the v1 stage 2) left with that store; git history keeps it. The pieces stay
(pair_sources, never_active, train_records), read by tests/test_hsic_strata.py.
"""
import collections
import csv
import hashlib
import os
import sys

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SYNTHETIC = "synthetic"         # losses.SYNTHETIC, the source code of the synthetic windows
OUT = os.path.join(TREE, "reports", "hsic_strata")


def pair_sources(records, strata):
    """{(task, stratum): set of source codes} of records [(source, person_id, task)]; a person absent from strata
    (the replay, the synthetic windows) is in stratum 0."""
    out = collections.defaultdict(set)
    for src, pid, task in records:
        out[(int(task), int(strata.get(pid, 0)))].add(src)
    return dict(out)


def never_active(records, strata, persons):
    """Sorted persons of `persons` none of whose records sits in a (task, stratum) pair of two source codes or more
    (pair_sources over every record)."""
    pairs = pair_sources(records, strata)
    act = {p: False for p in persons}
    for src, pid, task in records:
        if pid in act and len(pairs[(int(task), int(strata.get(pid, 0)))]) >= 2:
            act[pid] = True
    return sorted(p for p, a in act.items() if not a)


def train_records(root):
    """[(source, person_id, task)] of the train fold of a window store's records.csv tables, and their SHA-256."""
    out, shas = [], {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "records.csv")
        if name.startswith("._") or not os.path.isfile(path):
            continue
        with open(path, "rb") as f:
            shas[name] = hashlib.sha256(f.read()).hexdigest()
        with open(path, encoding="utf-8", newline="") as f:
            out += [(r["source"], r["person_id"], int(r["task"])) for r in csv.DictReader(f) if r["fold"] == "train"]
    return out, shas

"""The section 8 comparison of docs/rules/G12_RULE.md (DRAFT) on the G3 dev lines (task G12R; revision
docs/rules/G12_RULE_REVISION_2026-10-08.md, hashed): the body against the better baseline arm on stride_mae_cm,
speed_mae_m_s and ic_median_ms, on the 14 and the 12 dev controls. The method is mdfm/baselines/comparison.py; this
script finds the per-row predictions, checks them against the points their own reports state, and writes the result.
Reads files only (CPU, no model, no record, no lockbox).

Sources:
- body seeds (BODY_REPORTS, rule section 4: pilot v1 seed 20260928, seed 2 seed 20261001; the third seed is OPEN,
  revision item 5): the dev rows of the G3 harness (scripts/eval_g3_dev.py) for each seed's phase B end, the reports the
  gate table cites (reports/gates/gate_table.md, MoveAtlas ecf7bbf): per_person.csv, rows 'dev' of predictor 'model'
  (one entering row per person; stride_mae_cm, speed_mae_m_s, ic_median_ms_walkway), checked against g3_dev.json's
  points on the 14; the 12 are the same persons' values (the harness fits the IC offset on the 14 for both sets);
- baseline seeds: reports/bench/g12/readouts/*/results.json of kind 'baseline' (scripts/g12_readout.py), read only
  when final_verified (the run FINISHED and the checkpoint read is its verified final one, rule sections 5 and 6) and
  not partial; per_row.csv of the chosen variants, its SHA-256 checked against results.json and its lines against
  results.json's points; two readouts of one arm and seed are refused (listed as missing);
- the representation row (readouts of kind 'body'): its points are reported, without verdict (rule section 6).

Preconditions (comparison.preconditions): the owner's registration of docs/rules/G12_RULE.md (mdfm.gates.common.
registered, gate G12, the file's SHA-256 now), three seeds with rows for the body and for each usable arm, every
baseline seed a body seed of the same value (rule section 4 and section 11 item 5); and (comparison.source_checks) one
MoveAtlas commit stated by every compared source and each source's dev sets equal to the comparison's (a
representation row that differs gets a note). While one is missing the status is NOT EVALUATED with the list, and
only the points of the sources found are reported (MFR seeds alone are rows without a verdict, revision item 1).
--unusable ARM=REASON marks an arm unusable (a collapse, or an arm taken out by a dated revision); nothing marks one
by default. G8, G10 and G7: NOT EVALUATED with their reasons.

Writes, with --write, <out> (default reports/bench/g12/compare_g3_dev): g12.json, g12.md, per_person.csv (model, seed,
set, line, person_id, value of every source read), the file names of rule section 13 in a dev folder (the gate
harness's reports/gates/g12/ is for the registered rule). Prints the JSON.

With --declaration PATH (docs/rules/G12_RULE_2026-11-12.md, the dated version, registered 2026-11-12; the
declaration written by scripts/g12_declare.py before the comparison): the arms are the declaration's, and
- the rule is the dated version: its registration (common.registered, gate G12, the file's SHA-256 now, equal to the
  one the declaration names), the draft and revision it adopts at their named SHA-256, and the registration of the
  rules it reads through (docs/rules/G3_RULE_2026-11-12.md, docs/rules/G8_RULE_2026-11-12.md); the declaration's
  .sha256 file, when present, must match it; the output carries the declaration's SHA-256;
- body rows: the G3 dev report the declaration names per seed (its files unchanged since the declaration), else the
  single G3 dev report under DECL_G3_GLOBS that reads the declared checkpoint (SHA-256); the report's checkpoint and
  training-person SHA-256 must be the declared ones;
- baseline readouts: results.json under DECL_READOUT_GLOBS whose checkpoint SHA-256 is the declared one (a readout of
  the declared run folder and checkpoint name with another SHA-256 is noted, not read), final_verified and not
  partial as above, with the declared arm, seed, configuration SHA-256 and training persons; two readouts of one
  checkpoint are refused; the representation rows: the body seeds' readouts matched the same way;
- the G3 lines: the method above (comparison.evaluate), the primary set the 12 dev controls (dated version section
  5), the 14 reported; the third seed is 20261013 (section 2), no note;
- the G8 weargait_pd line (section 4): a primary G8 line, higher is better, from the per-row predictions of the G8 dev
  reports (scripts/eval_g8_dev.py per_row.csv, rows pd_dev, readout round, the variant chosen on pd_train), one per
  arm and seed: the body's row is its frozen-token probe. The method is comparison.py's (separation, comparator,
  reading with higher_is_better) with interval (ii) recomputing the statistic on the drawn persons' rows, by
  mdfm/gates/g8.bootstrap_difference (the statistic recomputed per resample from the drawn rows, G8's 2,000 resamples
  and seed 20261015). Each report's point is recomputed from its rows (mdfm/gates/g8.mean_qwk) and must equal its
  g8_dev.json; the token pass must be the GPU's (the device its feature file records, G8 dated rule item 9). A
  report not named by the declaration is the single GPU G8 dev report under DECL_G8_GLOBS that reads the declared
  checkpoint. NOT EVALUATED with the list while a seed lacks its report, the persons differ between sources, the
  sources state different MoveAtlas commits (or another than the G3 sources), or a device is not the GPU; the
  per-seed points of every source read are reported in every case. The classical rows (majority, speed, part2,
  others of reports/gates/g8/dev_baselines) are reported beside, deciding nothing. The line's absolute verdict is
  reported as unattainable on the evidence (G8 dated rule section 4);
- the modys_video DIS and hubu_fis_fingertap lines: NOT EVALUATED until their rule files are registered (section 4),
  which blocks "premium shown" and cannot demote; G10: no rule, NOT EVALUATED; G7: NOT EVALUATED (no readout);
- equal compute (section 1): each baseline seed's budget logs are compared with the declared body seeds' run logs
  (by SHA-256), reported, deciding nothing;
- --out defaults to reports/bench/g12/compare_<declaration name>; the default folder of the run without
  --declaration is refused as an output.
Without --declaration the behaviour is the one above, unchanged.

Usage (mdfm or base environment, from the tree root):
  python scripts/g12_compare.py [--write] [--unusable jepa=collapsed]
  python scripts/g12_compare.py --declaration reports/bench/g12/declarations/<name>/declaration.json [--write]
      [--out DIR] [--unusable jepa=collapsed]
"""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import math
import os
import re
import sys

TREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TREE not in sys.path:
    sys.path.insert(0, TREE)

OUT = os.path.join(TREE, "reports", "bench", "g12", "compare_g3_dev")
READOUTS = os.path.join(TREE, "reports", "bench", "g12", "readouts")
RULE = os.path.join(TREE, "docs", "rules", "G12_RULE.md")
RULE_HASH = os.path.join(TREE, "reports", "bench", "g12", "rule.sha256")
BODY_REPORTS = {20260928: "reports/gates/g3/dev_phaseA_root_full_ckpt_B_032044_bw32_now",
                20261001: "reports/gates/g3/dev_pilot_v1_s2_ckpt_B_032044_bw32"}
BODY_LINES = {"stride_mae_cm": "stride_mae_cm", "speed_mae_m_s": "speed_mae_m_s", "ic_median_ms_walkway": "ic_median_ms"}
SEED_NOTES = {"body": "the third seed is OPEN (revision 2026-10-08 item 5)"}
BODY_DEV12_NOTE = (
    "The body's points are its decoded dev rows of the G3 dev harness (scripts/eval_g3_dev.py, per_person.csv rows "
    "'dev' of predictor 'model', the reports under Sources). Its dev12 points are the 14's per-person values of that "
    "harness restricted to the 12, the IC offset fitted on the 14 (the harness fits it on the 14 for both sets). They "
    "are not the dev12 rows that reports/gates/gate_table.md lists for the same checkpoints, which come from another "
    "harness (scripts/eval_g3_diag.py, diag.json reports), nor the decoded dev12 numbers of rule section 10 (T25's "
    "attainability, read from eval_g3_diag reports measured against MoveAtlas f2e6f99).")
LABEL = "G12 section 8 comparison on the G3 dev lines, dev only"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path, tree=TREE):
    return os.path.relpath(os.path.abspath(path), tree).replace(os.sep, "/")


def _same(a, b, tol=1e-9):
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _float(x):
    if x is None:
        return float("nan")
    return float(x)


# ---------------------------------------------------------------- sources
def body_rows(report_dir, tree=TREE, dev14=None):
    """(rows DataFrame, source dict) of one body seed's G3 dev report (module docstring); SystemExit when its rows do
    not give the points of its g3_dev.json on the 14."""
    import pandas as pd

    from mdfm.baselines import comparison as CMP
    d = os.path.join(tree, report_dir)
    pp, gj = os.path.join(d, "per_person.csv"), os.path.join(d, "g3_dev.json")
    t = pd.read_csv(pp, encoding="utf-8", dtype={"person_id": str})
    t = t[(t["row"] == "dev") & (t["predictor"] == "model") & t["line"].isin(set(BODY_LINES))]
    n = len(t)
    rows = pd.DataFrame({"line": t["line"].map(BODY_LINES).to_numpy(), "variant": "decoded", "chosen": True,
                         "person_id": t["person_id"].astype(str).to_numpy(), "trial_id": "", "task": "", "pass_id": "",
                         "foot": "", "t0": [float("nan")] * n, "t1": [float("nan")] * n, "t_s": [float("nan")] * n,
                         "target": [float("nan")] * n, "prediction": [float("nan")] * n, "matched": True,
                         "enters": True, "value": pd.to_numeric(t["value"], errors="coerce").to_numpy()})
    with open(gj, encoding="utf-8") as f:
        g = json.load(f)
    model = g["lines"]["dev"]["model"]
    persons = dev14 or sorted(set(g["sets"]["dev"]))
    check = {}
    for src, ln in BODY_LINES.items():
        want = _float((model.get(src) or {}).get("point"))
        got = CMP.line_point(rows[rows["line"] == ln], CMP.LINES[ln]["how"], persons)
        check[ln] = {"report": want, "rows": got, "same": _same(want, got)}
        if not check[ln]["same"]:
            raise SystemExit(f"{rel(pp, tree)}: {ln} from the rows {got}, g3_dev.json {want}")
    ck = g.get("checkpoint") or {}
    from mdfm.data import sources as SRC
    stated = {"dev14": sorted(map(str, g["sets"]["dev"]))}
    src = {"kind": "body", "report": rel(d, tree), "per_person_csv": {"path": rel(pp, tree), "sha256": sha256_file(pp)},
           "g3_dev_json": {"path": rel(gj, tree), "sha256": sha256_file(gj)}, "checkpoint": ck.get("path"),
           "checkpoint_sha256": ck.get("sha256"), "train_persons_sha256": (ck.get("persons_sha256") or {}).get("all"),
           "moveatlas_head": g.get("moveatlas_head"), "sets": stated,
           "sets_sha256": {s: SRC.person_hash(p) for s, p in stated.items()}, "points_check": check}
    return rows, src


def readout_rows(results_path, tree=TREE):
    """(rows DataFrame of the chosen variants, source dict) of one readout's results.json (module docstring);
    SystemExit when its per_row.csv changed or does not give its points."""
    import pandas as pd

    from mdfm.baselines import comparison as CMP
    with open(results_path, encoding="utf-8") as f:
        r = json.load(f)
    rp = os.path.join(tree, r["rows"]["path"])
    if sha256_file(rp) != r["rows"]["sha256"]:
        raise SystemExit(f"{rel(rp, tree)} changed since {rel(results_path, tree)} was written")
    t = pd.read_csv(rp, encoding="utf-8", dtype={"person_id": str, "trial_id": str, "pass_id": str, "task": str,
                                                 "foot": str})
    for c in ("chosen", "enters", "matched"):
        t[c] = t[c].map(lambda x: str(x).strip().lower() in ("true", "1"))
    rows = t[t["chosen"]].reset_index(drop=True)
    check = {}
    for s in ("dev14", "dev12"):
        for ln, spec in CMP.LINES.items():
            want = (r["lines"][s][ln] or {}).get("point")
            want = float(want) if want is not None else float("nan")
            got = CMP.line_point(rows[rows["line"] == ln], spec["how"], r["sets"][s])
            check[f"{s} {ln}"] = {"report": want, "rows": got, "same": _same(want, got)}
            if not check[f"{s} {ln}"]["same"]:
                raise SystemExit(f"{rel(rp, tree)}: {s} {ln} from the rows {got}, results.json {want}")
    ck = r.get("checkpoint") or {}
    tr = r.get("training") or {}
    from mdfm.data import sources as SRC
    stated = {s: sorted(map(str, r["sets"][s])) for s in ("dev14", "dev12")}
    src = {"kind": r.get("kind"), "arm": r.get("arm"), "seed": r.get("seed"), "results": rel(results_path, tree),
           "sets": stated, "sets_sha256": {s: SRC.person_hash(p) for s, p in stated.items()},
           "results_sha256": sha256_file(results_path), "per_row_csv": {"path": r["rows"]["path"],
                                                                         "sha256": r["rows"]["sha256"]},
           "checkpoint": ck.get("path"), "checkpoint_sha256": ck.get("sha256"),
           "train_persons_sha256": (ck.get("persons_sha256") or {}).get("all"), "config_sha256": ck.get("config_sha256"),
           "final_verified": r.get("final_verified"), "partial": r.get("partial"), "chosen": r.get("chosen"),
           "compute": tr.get("compute"), "training_verdict": tr.get("verdict"), "moveatlas_head": r.get("moveatlas_head"),
           "points_check": check}
    return rows, src


def find_readouts(root=READOUTS, tree=TREE):
    """({arm: {seed: (rows, source)}}, [representation sources], [notes]) of the readouts under root."""
    arms, reps, notes, seen = {}, [], [], {}
    for p in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
        except (OSError, ValueError):
            notes.append(f"{rel(p, tree)}: unreadable")
            continue
        if r.get("task") != "G12R":
            continue
        if r.get("partial"):
            notes.append(f"{rel(p, tree)}: a partial (smoke) readout, not read")
            continue
        if r.get("kind") == "body":
            rows, src = readout_rows(p, tree)
            reps.append((rows, src))
            continue
        if r.get("kind") != "baseline":
            continue
        if not r.get("final_verified"):
            notes.append(f"{rel(p, tree)}: not the verified final checkpoint of a FINISHED run, not read (rule "
                         "sections 5 and 6)")
            continue
        key = (r.get("arm"), int(r.get("seed")))
        seen.setdefault(key, []).append(p)
    for (arm, seed), ps in sorted(seen.items()):
        if len(ps) > 1:
            notes.append(f"{arm} seed {seed}: {len(ps)} readouts ({', '.join(rel(x, tree) for x in ps)}); none read")
            continue
        arms.setdefault(arm, {})[seed] = readout_rows(ps[0], tree)
    return arms, reps, notes


def rule_state(tree=TREE):
    """The draft's SHA-256 and registration (mdfm.gates.common.registered), and the hashed revision's MATCH."""
    from mdfm.gates import common
    path = os.path.join(tree, "docs", "rules", "G12_RULE.md")
    sha = sha256_file(path)
    out = {"draft": rel(path, tree), "draft_sha256": sha, "registered": bool(common.registered("G12", sha))}
    hp = os.path.join(tree, "reports", "bench", "g12", "rule.sha256")
    if os.path.exists(hp):
        with open(hp, encoding="utf-8") as f:
            parts = f.read().split()
        target = os.path.join(tree, *parts[1].lstrip("*").split("/"))
        now = sha256_file(target) if os.path.exists(target) else None
        out["revision"] = {"file": parts[1].lstrip("*"), "sha256": parts[0],
                           "verdict": "MATCH" if now == parts[0] else "MISMATCH"}
    return out


# ---------------------------------------------------------------- main reading
def per_person_table(sources, sets):
    """[(model, seed, set, line, person_id, value)] of every source (model: body, an arm, or representation)."""
    from mdfm.baselines import comparison as CMP
    out = []
    for model, seed, rows in sources:
        for s, persons in sets.items():
            for ln, spec in CMP.LINES.items():
                ids, v = CMP.person_values(rows[rows["line"] == ln], spec["how"], persons)
                out += [(model, seed, s, ln, i, float(x)) for i, x in zip(ids.tolist(), v.tolist())]
    return out


def compare(tree=TREE, readouts=None, body_reports=None, unusable=None, sets=None, registered=None):
    """The comparison dict (module docstring). sets: {set: persons} (default the G3 harness's dev14 and dev12)."""
    from mdfm.baselines import comparison as CMP
    if sets is None:
        from mdfm.gates import g3
        d14 = sorted(g3.controls("dev"))
        sets = {name: sorted(set(d14) - set(out)) for name, out in g3.DEV_SETS.items()}
    rule = rule_state(tree)
    if registered is None:
        registered = rule["registered"]
    body, bsrc = {}, {}
    for seed, d in sorted((body_reports or BODY_REPORTS).items()):
        if os.path.exists(os.path.join(tree, d, "per_person.csv")):
            body[seed], bsrc[seed] = body_rows(d, tree, sets["dev14"])
    found, reps, notes = find_readouts(readouts or READOUTS, tree)
    arms = {a: {s: rs[0] for s, rs in found.get(a, {}).items()} for a in CMP.ARMS}
    asrc = {a: {s: rs[1] for s, rs in found.get(a, {}).items()} for a in CMP.ARMS}
    prov = {m: {s: {"moveatlas_head": src.get("moveatlas_head"), "sets": src.get("sets")} for s, src in by.items()}
            for m, by in (("body", bsrc),) + tuple(asrc.items())}
    res = CMP.evaluate(body, arms, sets, registered=registered, unusable=unusable, notes=SEED_NOTES, provenance=prov)
    heads = {p["moveatlas_head"] for by in prov.values() for p in by.values()}
    rep_points = []
    for rows, src in reps:
        if src.get("moveatlas_head") not in heads or len(heads) != 1:
            notes.append(f"representation seed {src['seed']} ({src['results']}): MoveAtlas "
                         f"{(src.get('moveatlas_head') or 'none')[:7]}, the compared sources "
                         f"{', '.join(sorted(str(h)[:7] for h in heads)) or 'none'}")
        for s, p in sets.items():
            if src["sets"].get(s) is not None and src["sets"][s] != sorted(map(str, p)):
                notes.append(f"representation seed {src['seed']} ({src['results']}): its {s} persons are not the "
                             f"comparison's")
        rep_points.append({**{k: src[k] for k in ("seed", "results", "checkpoint", "checkpoint_sha256", "chosen")},
                           "points": {s: {ln: CMP.line_point(rows[rows["line"] == ln], sp["how"], p)
                                          for ln, sp in CMP.LINES.items()} for s, p in sets.items()}})
    srcs = [("body", s, r) for s, r in sorted(body.items())] + \
           [(a, s, r) for a in CMP.ARMS for s, r in sorted(arms[a].items())] + \
           [("representation", src["seed"], rows) for rows, src in reps]
    out = {"what": LABEL, "task": "G12R", "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script_sha256": sha256_file(os.path.abspath(__file__)), "rule": rule, "sets": sets, **res,
           "sources": {"body": bsrc, "arms": asrc, "representation": [src for _, src in reps]},
           "representation_rows": rep_points, "notes": notes}
    return out, per_person_table(srcs, sets)


def _f(x, nd):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(v):
        return "n/a"
    return str(v) if math.isinf(v) else f"{v:.{nd}f}"


def markdown(res):
    if res.get("declaration"):
        return markdown_declared(res)
    from mdfm.baselines import comparison as CMP
    nd ={"stride_mae_cm": 2, "speed_mae_m_s": 3, "ic_median_ms": 1}
    r = res["rule"]
    L = [f"# G12 comparison on the G3 dev lines ({res['what']})", "",
         f"Written {res['time']} by scripts/g12_compare.py (SHA-256 {res['script_sha256']}; method "
         "mdfm/baselines/comparison.py; docs/rules/G12_RULE.md section 8, revision 2026-10-08). Every number below is read "
         "from the files listed under Sources.", "",
         f"Rule: {r['draft']} SHA-256 {r['draft_sha256']}, registered by the owner: {r['registered']}; revision "
         f"{(r.get('revision') or {}).get('file')} {(r.get('revision') or {}).get('verdict')}.", "",
         f"## Status: {res['status']}", ""]
    for m in res["missing"]:
        L.append(f"- missing: {m}")
    for n in res.get("notes") or []:
        L.append(f"- note: {n}")
    L += ["", "## Points per model and seed (rows, no verdict)", "", "| set | line | model | seed | point |",
          "|---|---|---|---|---|"]
    for s, by_line in res["points"].items():
        for ln, by_model in by_line.items():
            for m, by_seed in by_model.items():
                for seed, p in by_seed.items():
                    L.append(f"| {s} | {ln} | {m} | {seed} | {_f(p, nd[ln])} |")
    if res["sources"]["body"]:
        L += ["", BODY_DEV12_NOTE]
    if res.get("representation_rows"):
        L += ["", "## Representation row (the body's own frozen tokens probed; reported without verdict)", "",
              "| seed | set | " + " | ".join(CMP.LINES) + " |", "|---|---|" + "---|" * len(CMP.LINES)]
        for rp in res["representation_rows"]:
            for s, pts in rp["points"].items():
                L.append(f"| {rp['seed']} | {s} | " + " | ".join(_f(pts[ln], nd[ln]) for ln in CMP.LINES) + " |")
    if res["status"] == CMP.EVALUATED:
        L += ["", "## Section 8 per line", "", "| set | line | comparator | body mean | comparator mean | separation | "
              "difference | 95 % interval | reading |", "|---|---|---|---|---|---|---|---|---|"]
        for s, d in res["lines"].items():
            for ln, c in d.items():
                iv = c.get("interval")
                L.append(f"| {s} | {ln} | {c['comparator']} | {_f(c['body_mean'], nd[ln])} | "
                         f"{_f((c.get('arm_means') or {}).get(c['comparator']), nd[ln])} | {c.get('separation')} | "
                         f"{_f(c.get('difference'), nd[ln])} | "
                         f"{'n/a' if not iv else '[' + _f(iv[0], nd[ln]) + ', ' + _f(iv[1], nd[ln]) + ']'} | "
                         f"{c['reading']} |")
    L += ["", f"Verdict: {res['verdict']}", "", "## Other lines", ""]
    for k, v in res["other_lines"].items():
        L.append(f"- {k}: {v['status']}: {v['reason']}")
    L += ["", "## Sources", ""]
    for seed, s in sorted(res["sources"]["body"].items()):
        L.append(f"- body seed {seed}: {s['per_person_csv']['path']} (SHA-256 {s['per_person_csv']['sha256']}), "
                 f"{s['g3_dev_json']['path']} (SHA-256 {s['g3_dev_json']['sha256']}); checkpoint {s['checkpoint']} "
                 f"(SHA-256 {s['checkpoint_sha256']}); MoveAtlas {s['moveatlas_head']}; dev14 persons SHA-256 "
                 f"{(s.get('sets_sha256') or {}).get('dev14')}")
    for a, by in res["sources"]["arms"].items():
        for seed, s in sorted(by.items()):
            c = s.get("compute") or {}
            L.append(f"- {a} seed {seed}: {s['results']} (SHA-256 {s['results_sha256']}), {s['per_row_csv']['path']}; "
                     f"checkpoint {s['checkpoint']} (SHA-256 {s['checkpoint_sha256']}); clock {_f(c.get('wall_s'), 0)} s, "
                     f"ratio to the budget {_f(c.get('ratio'), 4)}, steps {c.get('steps')}, tokens {c.get('tokens')}; "
                     f"MoveAtlas {s.get('moveatlas_head')}; dev14 persons SHA-256 "
                     f"{(s.get('sets_sha256') or {}).get('dev14')}")
    for s in res["sources"]["representation"]:
        L.append(f"- representation seed {s['seed']}: {s['results']} (SHA-256 {s['results_sha256']})")
    if not any(res["sources"]["arms"].values()):
        L.append("- no baseline readout found under reports/bench/g12/readouts")
    return "\n".join(L) + "\n"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else ("inf" if o > 0 else "-inf" if o < 0 else None)
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        return _clean(o.item())
    if hasattr(o, "tolist"):
        return _clean(o.tolist())
    return o


def write(res, table, out=OUT):
    """g12.json, g12.md and per_person.csv under out; returns out."""
    import io

    from mdfm.gates import common
    os.makedirs(out, exist_ok=True)
    common.write_text(os.path.join(out, "g12.json"), json.dumps(_clean(res), indent=1, ensure_ascii=False) + "\n")
    common.write_text(os.path.join(out, "g12.md"), markdown(res))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["model", "seed", "set", "line", "person_id", "value"])
    for row in table:
        w.writerow(row)
    common.write_text(os.path.join(out, "per_person.csv"), buf.getvalue())
    return out


# ---------------------------------------------------------------- the declared comparison (dated version)
RULE_DATED = "docs/rules/G12_RULE_2026-11-12.md"
DATED_ADOPTS = {"docs/rules/G12_RULE.md": "fe32ff6dd9852b75ded19d0b5a35d313f2a239178fb29a84fa9f790d19b92d20",
                "docs/rules/G12_RULE_REVISION_2026-10-08.md":
                    "589073d6bff1ac2ea2cc80140a50da2bfeefac8331070e40af9c274d9d2cb951"}
READS_THROUGH = {"G3": "docs/rules/G3_RULE_2026-11-12.md", "G8": "docs/rules/G8_RULE_2026-11-12.md"}
DECL_FORMAT = "mdfm-g12-declaration/1"
DECL_SEEDS = (20260928, 20261001, 20261013)        # dated version section 2
DECL_READOUT_GLOBS = ("reports/bench/g12/readouts/*/results.json",
                      "reports/open_port_comparison/seed*/open/g12/results.json")
DECL_G3_GLOBS = ("reports/gates/g3/*/g3_dev.json", "reports/open_port_comparison/seed*/*/g3/g3_dev.json")
DECL_G8_GLOBS = ("reports/gates/g8/*/g8_dev.json", "reports/open_port_comparison/seed*/*/g8/g8_dev.json")
G8_CLASSICAL = "reports/gates/g8/dev_baselines"
G8_CLASSICAL_ROWS = ("majority", "speed", "part2", "others")
G8_LINE = "weargait_pd"
G8_LINE_TEXT = ("weargait_pd items 3.10 to 3.13, mean QWK over the items, pd_dev (fitted on pd_train), readout round, "
                "the variant chosen on the fitting set (docs/rules/G8_RULE_2026-11-12.md)")
G3_PRIMARY = "dev12"                               # dated version section 5 (revision item 10, G3 rule item 5)
DECL_LABEL = "G12 section 8 comparison of a declaration under the dated version of 2026-11-12, dev only"
OTHER_LINES_DATED = {
    "G8 modys_video DIS": ("named as a deciding G8 line by the dated version section 4; it binds once "
                           "docs/rules/G8_MODYS_DIS_RULE_DRAFT.md is registered with its attainability; until then NOT "
                           "EVALUATED, which blocks 'premium shown' and cannot demote"),
    "G8 hubu_fis_fingertap": ("named as a deciding G8 line by the dated version section 4; it binds once "
                              "docs/rules/G8_HUBU_FINGERTAP_RULE_DRAFT.md is registered with its attainability; until "
                              "then NOT EVALUATED, which blocks 'premium shown' and cannot demote"),
    "G10": ("no G10 rule is registered (dated version section 4, revision item 3): 'premium shown' cannot be read "
            "until one is"),
    "G7": ("read under docs/rules/CODY_CONSENSUS_RULE_DRAFT.md (a DRAFT; revision 2026-10-08 item 4 adopts section 8 "
           "for G7 on the G12 side); no G7 readout of the arms exists"),
}


def _abs(path, tree=TREE):
    return path if os.path.isabs(str(path)) else os.path.join(tree, *str(path).split("/"))


def _globs(patterns, tree=TREE):
    out = []
    for g in patterns:
        out += glob.glob(os.path.join(tree, *g.split("/")))
    return sorted({os.path.abspath(p) for p in out})


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_declaration(path, tree=TREE):
    """(declaration dict, its SHA-256, {'path', 'sha256', 'name', 'format', 'sidecar'}, [missing])."""
    p = os.path.abspath(_abs(path, tree))
    sha = sha256_file(p)
    decl = _read_json(p)
    miss = []
    side = os.path.join(os.path.dirname(p), "declaration.sha256") if os.path.basename(p) == "declaration.json" \
        else p + ".sha256"
    state = "absent"
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            parts = f.read().split()
        state = "MATCH" if parts and parts[0] == sha else "MISMATCH"
        if state == "MISMATCH":
            miss.append(f"declaration: {os.path.basename(side)} states {(parts or ['none'])[0][:12]}, the file hashes to "
                        f"{sha[:12]} (edited after it was written)")
    if decl.get("format") != DECL_FORMAT:
        miss.append(f"declaration: format {decl.get('format')!r}, not {DECL_FORMAT}")
    try:
        shown = rel(p, tree)
    except ValueError:                 # another drive than the tree's
        shown = p.replace(os.sep, "/")
    info = {"path": shown, "sha256": sha, "name": decl.get("name"), "format": decl.get("format"), "sidecar": state,
            "written_at": decl.get("written_at"), "writer": decl.get("writer")}
    return decl, sha, info, miss


def dated_rule_state(decl, tree=TREE, registry_path=None):
    """(state dict, [missing]) of the dated version (module docstring)."""
    from mdfm.gates import common
    reg = (lambda g, s: common.registered(g, s)) if registry_path is None else \
        (lambda g, s: common.registered(g, s, registry_path))
    p = os.path.join(tree, *RULE_DATED.split("/"))
    miss = []
    if not os.path.exists(p):
        return {"path": RULE_DATED, "sha256": None, "registered": False}, [f"rule: {RULE_DATED} is absent"]
    sha = sha256_file(p)
    out = {"path": RULE_DATED, "sha256": sha, "registered": bool(reg("G12", sha)), "adopts": {}, "reads_through": {}}
    if not out["registered"]:
        miss.append(f"rule: {RULE_DATED} (SHA-256 {sha[:12]}) is not registered for G12 (its header: no G12 comparison "
                    "is computed under it before its registration)")
    named = (decl.get("rule") or {}).get("sha256")
    out["declaration_names"] = named
    if named != sha:
        miss.append(f"rule: the declaration was written under {RULE_DATED} SHA-256 {str(named)[:12]}, the file now "
                    f"hashes to {sha[:12]}")
    for f, want in DATED_ADOPTS.items():
        q = os.path.join(tree, *f.split("/"))
        now = sha256_file(q) if os.path.exists(q) else None
        out["adopts"][f] = {"sha256": want, "now": now, "verdict": "MATCH" if now == want else "MISMATCH"}
        if now != want:
            miss.append(f"rule: {f} hashes to {str(now)[:12]}, the dated version adopts {want[:12]}")
    for gate, f in READS_THROUGH.items():
        q = os.path.join(tree, *f.split("/"))
        now = sha256_file(q) if os.path.exists(q) else None
        ok = bool(now) and bool(reg(gate, now))
        out["reads_through"][gate] = {"path": f, "sha256": now, "registered": ok}
        if not ok:
            miss.append(f"rule: {f}, which G12 reads through, is not registered for {gate}")
    return out, miss


def _declared(decl):
    """{role: {seed (int): entry}} of the declaration's body and arms."""
    out = {"body": {int(s): e for s, e in ((decl.get("body") or {}).get("seeds") or {}).items()}}
    for a in ("mfr", "jepa"):
        out[a] = {int(s): e for s, e in (((decl.get("arms") or {}).get(a) or {}).get("seeds") or {}).items()}
    return out


def _ck(entry):
    return ((entry or {}).get("checkpoint") or {}).get("sha256")


def _persons_all(entry):
    return (((entry or {}).get("train_persons") or {}).get("sha256") or {}).get("all")


def _match_reports(globs, sha, tree=TREE):
    """[(path of the report json, its dict)] of the reports under globs that read checkpoint `sha`."""
    out = []
    for p in _globs(globs, tree):
        try:
            g = _read_json(p)
        except (OSError, ValueError):
            continue
        if ((g.get("checkpoint") or {}).get("sha256")) == sha:
            out.append((p, g))
    return out


def declared_body_rows(decl, sets, tree=TREE):
    """({seed: rows}, {seed: source}, [missing], [notes]) of the body's G3 dev rows (module docstring)."""
    dec = _declared(decl)["body"]
    named = ((decl.get("rows") or {}).get("body") or {}).get("g3_dev") or {}
    body, src, miss, notes = {}, {}, [], []
    for seed, e in sorted(dec.items()):
        who = f"body seed {seed}"
        n = named.get(str(seed))
        if n:
            d = _abs(n["report"], tree)
            for f, k in (("g3_dev.json", "g3_dev_json_sha256"), ("per_person.csv", "per_person_csv_sha256")):
                q = os.path.join(d, f)
                if not os.path.exists(q) or (n.get(k) and sha256_file(q) != n[k]):
                    miss.append(f"{who}: {rel(q, tree)} is absent or changed since the declaration")
                    d = None
                    break
            if d is None:
                continue
        else:
            hits = _match_reports(DECL_G3_GLOBS, _ck(e), tree)
            if len(hits) != 1:
                miss.append(f"{who}: {len(hits)} G3 dev reports read checkpoint {str(_ck(e))[:12]} and the "
                            "declaration names none" + (f" ({', '.join(rel(p, tree) for p, _ in hits)})" if hits else ""))
                continue
            d = os.path.dirname(hits[0][0])
        rows, s = body_rows(rel(d, tree), tree, sets["dev14"])
        bad = []
        if s.get("checkpoint_sha256") != _ck(e):
            bad.append(f"its checkpoint {str(s.get('checkpoint_sha256'))[:12]} is not the declared {str(_ck(e))[:12]}")
        if s.get("train_persons_sha256") != _persons_all(e):
            bad.append(f"its training persons {str(s.get('train_persons_sha256'))[:12]} are not the declared "
                       f"{str(_persons_all(e))[:12]}")
        if bad:
            miss.append(f"{who}: {s['report']}: " + "; ".join(bad))
            continue
        s["named_by_declaration"] = bool(n)
        body[seed], src[seed] = rows, s
    return body, src, miss, notes


def declared_readouts(decl, tree=TREE, globs=DECL_READOUT_GLOBS):
    """({arm: {seed: (rows, source)}}, [(rows, source)] representation, [notes]) (module docstring)."""
    dec = _declared(decl)
    want = {}
    for role, by in dec.items():
        for seed, e in by.items():
            want[_ck(e)] = (role, seed, e)
    hits, notes = {}, []
    for p in _globs(globs, tree):
        try:
            r = _read_json(p)
        except (OSError, ValueError):
            notes.append(f"{rel(p, tree)}: unreadable")
            continue
        if r.get("task") != "G12R":
            continue
        ck = r.get("checkpoint") or {}
        if ck.get("sha256") not in want:
            tail = str(ck.get("path") or "").replace("\\", "/").split("/")[-2:]
            for role, by in dec.items():
                for seed, e in by.items():
                    if tail == str((e.get("checkpoint") or {}).get("path") or "").split("/")[-2:]:
                        notes.append(f"{rel(p, tree)}: {role} seed {seed}'s run folder and checkpoint name with "
                                     f"SHA-256 {str(ck.get('sha256'))[:12]}, the declared {str(_ck(e))[:12]}; not "
                                     "read")
            continue
        role, seed, e = want[ck["sha256"]]
        if r.get("partial"):
            notes.append(f"{rel(p, tree)}: a partial (smoke) readout, not read")
            continue
        kind = "body" if role == "body" else "baseline"
        if r.get("kind") != kind:
            notes.append(f"{rel(p, tree)}: kind {r.get('kind')!r} for the declared {role} checkpoint; not read")
            continue
        if kind == "baseline":
            if not r.get("final_verified"):
                notes.append(f"{rel(p, tree)}: not the verified final checkpoint of a FINISHED run, not read (rule "
                             "sections 5 and 6)")
                continue
            bad = []
            if r.get("arm") != role or int(r.get("seed", -1)) != seed:
                bad.append(f"arm {r.get('arm')} seed {r.get('seed')}")
            if ck.get("config_sha256") and e.get("config_sha256") and ck["config_sha256"] != e["config_sha256"]:
                bad.append(f"configuration {ck['config_sha256'][:12]}, declared {e['config_sha256'][:12]}")
            pa = (ck.get("persons_sha256") or {}).get("all")
            if pa and _persons_all(e) and pa != _persons_all(e):
                bad.append(f"training persons {pa[:12]}, declared {_persons_all(e)[:12]}")
            if bad:
                notes.append(f"{rel(p, tree)}: {'; '.join(bad)}; not read")
                continue
        hits.setdefault((role, seed), []).append(p)
    arms, reps = {}, []
    for (role, seed), ps in sorted(hits.items()):
        if len(ps) > 1:
            notes.append(f"{role} seed {seed}: {len(ps)} readouts of the declared checkpoint "
                         f"({', '.join(rel(x, tree) for x in ps)}); none read")
            continue
        rows, src = readout_rows(ps[0], tree)
        if role == "body":
            reps.append((rows, src))
        else:
            arms.setdefault(role, {})[seed] = (rows, src)
    return arms, reps, notes


# ---------------------------------------------------------------- the G8 weargait_pd line
def g8_device(g, tree=TREE):
    """(device or None, how it is known) of a G8 dev report's token pass: its feature file's meta, when the file
    exists and hashes to the SHA-256 the report states."""
    import numpy as np
    f = (g.get("features") or {})
    p = f.get("path")
    if not p:
        return None, "no feature file named"
    q = _abs(p, tree)
    if not os.path.exists(q):
        return None, f"{p} absent"
    if f.get("sha256") and sha256_file(q) != f["sha256"]:
        return None, f"{p} changed since the report"
    try:
        with np.load(q, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    except Exception as e:  # noqa: BLE001
        return None, f"{p}: no readable meta ({type(e).__name__})"
    return meta.get("device"), f"{p} meta"


def g8_source(report_dir, tree=TREE):
    """(rows of the line, source dict) of one G8 dev report (module docstring); SystemExit when its per_row.csv
    changed or its rows do not give its point."""
    import pandas as pd

    from mdfm.gates import g8
    d = _abs(report_dir, tree)
    jp = os.path.join(d, "g8_dev.json")
    g = _read_json(jp)
    rp = _abs(g["rows"]["path"], tree)
    if sha256_file(rp) != g["rows"]["sha256"]:
        raise SystemExit(f"{rel(rp, tree)} changed since {rel(jp, tree)} was written")
    t = pd.read_csv(rp, encoding="utf-8", dtype={"person_id": str, "model": str, "set": str, "readout": str,
                                                 "variant": str, "item": str})
    chosen = ((g.get("choice") or {}).get("pd_dev") or {}).get("chosen")
    t["chosen"] = t["chosen"].map(lambda x: str(x).strip().lower() in ("true", "1"))
    rows = t[(t["set"] == "pd_dev") & (t["readout"] == "round") & (t["variant"] == chosen)].reset_index(drop=True)
    if not len(rows) or not rows["chosen"].all():
        raise SystemExit(f"{rel(rp, tree)}: no pd_dev round rows of the chosen variant {chosen!r}, or rows of it not "
                         "flagged chosen")
    key = f"{g.get('model_name')}|pd_dev|round|{chosen}"
    line = (g.get("lines") or {}).get(key) or {}
    got = g8.mean_qwk(rows)[0]
    if not _same(_float(line.get("point")), got):
        raise SystemExit(f"{rel(rp, tree)}: {key} from the rows {got}, g8_dev.json {line.get('point')}")
    dev, how = g8_device(g, tree)
    ck = g.get("checkpoint") or {}
    src = {"report": rel(d, tree), "g8_dev_json": {"path": rel(jp, tree), "sha256": sha256_file(jp)},
           "per_row_csv": {"path": rel(rp, tree), "sha256": g["rows"]["sha256"]}, "model_name": g.get("model_name"),
           "kind": g.get("kind"), "checkpoint": ck.get("path"), "checkpoint_sha256": ck.get("sha256"),
           "train_persons_sha256": (ck.get("persons_sha256") or {}).get("all"), "moveatlas_head": g.get("moveatlas_head"),
           "chosen": chosen, "point": got, "report_interval": line.get("interval"), "n_persons": line.get("n_persons"),
           "persons": sorted(set(rows["person_id"].astype(str))), "device": dev, "device_source": how,
           "bootstrap": line.get("bootstrap")}
    return rows, src


def g8_classical(tree=TREE):
    """The classical rows of G8 on pd_dev, round (dated version section 3), deciding nothing; None when absent."""
    p = os.path.join(tree, *G8_CLASSICAL.split("/"), "g8_dev.json")
    if not os.path.exists(p):
        return None
    g = _read_json(p)
    lines = g.get("lines") or {}
    return {"report": rel(os.path.dirname(p), tree), "g8_dev_json_sha256": sha256_file(p),
            "moveatlas_head": g.get("moveatlas_head"),
            "rows": {k: {"point": (lines.get(f"{k}|pd_dev|round|") or {}).get("point"),
                         "interval": (lines.get(f"{k}|pd_dev|round|") or {}).get("interval")}
                     for k in G8_CLASSICAL_ROWS}}


def g8_line(decl, tree=TREE, unusable=None, blocked=None, g3_heads=None):
    """The G8 weargait_pd line of a declaration (module docstring)."""
    import numpy as np

    from mdfm.baselines import comparison as CMP
    from mdfm.gates import g8
    unusable = unusable or {}
    dec = _declared(decl)
    named = {role: ((decl.get("rows") or {}).get(role) or {}).get("g8_dev") or {} for role in dec}
    frames, srcs, miss, notes = {}, {}, list(blocked or []), []
    for role, by in dec.items():
        frames[role], srcs[role] = {}, {}
        for seed, e in sorted(by.items()):
            who = f"{role} seed {seed}"
            n = named[role].get(str(seed))
            if n:
                d = _abs(n["report"], tree)
                q = os.path.join(d, "g8_dev.json")
                if not os.path.exists(q) or (n.get("g8_dev_json_sha256") and sha256_file(q) != n["g8_dev_json_sha256"]):
                    notes.append(f"{who}: {rel(q, tree)} is absent or changed since the declaration; not read")
                    continue
            else:
                hits = _match_reports(DECL_G8_GLOBS, _ck(e), tree)
                gpu = [(p, g) for p, g in hits if str(g8_device(g, tree)[0] or "").startswith("cuda")]
                if len(gpu) != 1:
                    if hits:
                        notes.append(f"{who}: {len(hits)} G8 dev reports read its checkpoint, {len(gpu)} of them "
                                     f"on the GPU ({', '.join(rel(os.path.dirname(p), tree) for p, _ in hits)}); "
                                     + ("none read" if gpu else "none on the GPU"))
                    continue
                d = os.path.dirname(gpu[0][0])
            rows, s = g8_source(d, tree)
            bad = []
            if s["checkpoint_sha256"] != _ck(e):
                bad.append(f"checkpoint {str(s['checkpoint_sha256'])[:12]}, declared {str(_ck(e))[:12]}")
            if s["train_persons_sha256"] and _persons_all(e) and s["train_persons_sha256"] != _persons_all(e):
                bad.append(f"training persons {s['train_persons_sha256'][:12]}, declared {_persons_all(e)[:12]}")
            if bad:
                notes.append(f"{who}: {s['report']}: {'; '.join(bad)}; not read")
                continue
            s["named_by_declaration"] = bool(n)
            frames[role][seed], srcs[role][seed] = rows, s
    pts = {role: {seed: s["point"] for seed, s in sorted(by.items())} for role, by in srcs.items() if by}
    body = frames["body"]
    arms = {a: frames[a] for a in CMP.ARMS}
    for role in ("body",) + CMP.ARMS:
        if role in unusable:
            continue
        n = len(frames[role])
        if n < CMP.SEEDS_REQUIRED:
            miss.append(f"{role}: {n} of {CMP.SEEDS_REQUIRED} seeds with a GPU G8 dev report "
                        f"({CMP._seeds_text(frames[role])})")
        if role != "body":
            extra = sorted(set(frames[role]) - set(body))
            if extra:
                miss.append(f"{role}: seeds {CMP._seeds_text(extra)} have no body seed of the same value with a G8 row")
    if not [a for a in CMP.ARMS if a not in unusable]:
        miss.append("no usable baseline arm (every arm marked unusable)")
    used = [(role, seed, s) for role, by in srcs.items() if role not in unusable for seed, s in by.items()]
    persons = sorted({p for _, _, s in used for p in s["persons"]})
    for role, seed, s in used:
        if s["persons"] != persons:
            miss.append(f"{role} seed {seed}: its pd_dev persons ({len(s['persons'])}) are not the line's "
                        f"({len(persons)})")
        if not str(s["device"] or "").startswith("cuda"):
            miss.append(f"{role} seed {seed}: token pass device {s['device']!r} ({s['device_source']}), not the GPU "
                        "(G8 dated rule item 9)")
    heads = {s["moveatlas_head"] for _, _, s in used}
    if None in heads:
        miss.append("MoveAtlas: a G8 source states no commit")
    if len(heads - {None}) > 1:
        miss.append("MoveAtlas: the G8 sources were scored against different commits ("
                    + ", ".join(f"{r} seed {sd} {str(s['moveatlas_head'])[:7]}" for r, sd, s in used) + ")")
    elif g3_heads and len(g3_heads) == 1 and heads - {None} and heads - {None} != set(g3_heads):
        miss.append(f"MoveAtlas: the G8 sources state {', '.join(str(h)[:7] for h in heads - {None})}, the G3 sources "
                    f"{', '.join(str(h)[:7] for h in g3_heads)}; one comparison reads one commit")
    out = {"line": G8_LINE, "text": G8_LINE_TEXT, "higher_is_better": True, "status": CMP.NOT_EVALUATED,
           "missing": miss, "notes": notes, "points": pts, "n_persons": len(persons), "persons_sha256":
           hashlib.sha256("\n".join(persons).encode("utf-8")).hexdigest() if persons else None,
           "report_intervals": {role: {seed: s["report_interval"] for seed, s in by.items()} for role, by in srcs.items()
                                if by},
           "sources": {role: by for role, by in srcs.items()},
           "classical_rows": g8_classical(tree),
           "absolute": "unattainable on the evidence (G8 dated rule section 4): reported, deciding nothing; under G12 a "
                       "kill of this line does not by itself demote the body",
           "constants": {"n_boot": g8.BOOT_N, "seed": g8.SEED, "level": g8.LEVEL}}
    if miss:
        out["reading"] = CMP.NOT_EVALUATED
        out["beats"] = out["loses"] = False
        return out
    usable = {a: arms[a] for a in CMP.ARMS if a not in unusable}
    comp, means = CMP.pick_comparator({a: list(pts[a].values()) for a in usable}, True, unusable)
    out.update(arm_means=means, body_mean=CMP.seed_mean(pts["body"].values()), comparator=comp)
    if comp is None:
        out.update(reading=CMP.NOT_EVALUATED, beats=False, loses=False, note="no usable comparator arm")
        return out
    sep = CMP.separation(pts["body"].values(), pts[comp].values(), True)
    boot = g8.bootstrap_difference([body[s] for s in sorted(body)], [usable[comp][s] for s in sorted(usable[comp])],
                                   persons)
    rd, beats, loses = CMP.reading(sep, boot["interval"], True)
    with np.errstate(invalid="ignore"):
        diff = out["body_mean"] - means[comp]
    out.update(status=CMP.EVALUATED, separation=sep, difference=diff, interval=boot["interval"], n_boot=boot["n_boot"],
               seed=boot["seed"], undefined_resamples=boot["undefined"], reading=rd, beats=beats, loses=loses)
    return out


def compute_check(decl):
    """Equal compute (dated version section 1): each baseline seed's budget logs against the declared body seeds'
    run logs, by SHA-256; reported, deciding nothing."""
    dec = _declared(decl)
    body_logs = {seed: (e.get("log") or {}) for seed, e in dec["body"].items()}
    by_sha = {lg.get("sha256"): seed for seed, lg in body_logs.items() if lg.get("sha256")}
    out = {"rule": "dated version section 1: equal compute is computed from the declared body seeds' own logged "
                   "clocks; reported here, deciding nothing", "body_logs": body_logs, "arms": {}}
    for a in ("mfr", "jepa"):
        out["arms"][a] = {}
        for seed, e in sorted(dec[a].items()):
            b = e.get("budget") or {}
            logs = [{**lg, "declared_body_seed": by_sha.get(lg.get("sha256"))} for lg in b.get("logs") or []]
            c = e.get("compute") or {}
            ratio = (c.get("wall_s") / b["wall_s"]) if c.get("wall_s") and b.get("wall_s") else None
            out["arms"][a][seed] = {"mode": b.get("mode"), "budget_wall_s": b.get("wall_s"), "wall_s": c.get("wall_s"),
                                    "ratio": ratio, "budget_logs": logs,
                                    "budget_logs_all_declared": bool(logs) and all(lg["declared_body_seed"] is not None
                                                                                  for lg in logs),
                                    "declared_body_logs_in_budget": sorted({lg["declared_body_seed"] for lg in logs
                                                                           if lg["declared_body_seed"] is not None})}
    return out


def dated_verdict(res):
    """The verdict of draft section 8 under the dated version (section 4)."""
    from mdfm.baselines import comparison as CMP
    g8r = res["g8_weargait_pd"]
    why = []
    if res["status"] != CMP.EVALUATED:
        why.append("the G3 lines are NOT EVALUATED")
    else:
        lost = [ln for ln, c in res["lines"][G3_PRIMARY].items() if not c["beats"]]
        if lost:
            why.append(f"the body does not beat the comparator on G3 {G3_PRIMARY} {', '.join(lost)}")
    if g8r["status"] != CMP.EVALUATED:
        why.append("the G8 weargait_pd line is NOT EVALUATED")
    elif not g8r["beats"]:
        why.append("the body does not beat the comparator on the G8 weargait_pd line")
    why += ["the G8 modys_video DIS and hubu_fis_fingertap lines are NOT EVALUATED (rules not registered)",
            "no G10 rule is registered"]
    premium = "premium NOT SHOWN: " + "; ".join(why)
    if g8r["status"] == CMP.EVALUATED and g8r["loses"]:
        demotion = ("demotion SHOWN: the body loses the G8 weargait_pd line, a G8 line with a kill line (draft section "
                    "8): the body is demoted to a readout layer on the baseline")
    elif g8r["status"] == CMP.EVALUATED:
        demotion = ("demotion not shown on the G8 weargait_pd line; G7 NOT EVALUATED (no readout), the modys_video DIS "
                    "and hubu_fis_fingertap lines cannot demote while NOT EVALUATED")
    else:
        demotion = "demotion NOT EVALUATED (the G8 weargait_pd line NOT EVALUATED; G7 no readout)"
    g3 = (f"G3 primary rows: the {G3_PRIMARY} set (dated version section 5), the dev14 rows reported"
          if res["status"] == CMP.EVALUATED else "")
    return "; ".join(x for x in (premium, demotion, g3) if x)


def compare_declared(declaration, tree=TREE, unusable=None, sets=None, registered=None, registry_path=None,
                     readout_globs=DECL_READOUT_GLOBS):
    """The comparison dict of a declaration (module docstring) and the per-person table. registered: overrides the
    dated version's registration (tests); registry_path: the rule-hash registry read (default common's)."""
    from mdfm.baselines import comparison as CMP
    if sets is None:
        from mdfm.gates import g3
        d14 = sorted(g3.controls("dev"))
        sets = {name: sorted(set(d14) - set(out)) for name, out in g3.DEV_SETS.items()}
    decl, dsha, dinfo, dmiss = load_declaration(declaration, tree)
    rule, rmiss = dated_rule_state(decl, tree, registry_path)
    if registered is not None:
        rule["registered"] = bool(registered)
        rmiss = [m for m in rmiss if "is not registered for G12" not in m] + \
            ([] if registered else [f"rule: {RULE_DATED} is not registered for G12"])
    seeds = [int(s) for s in decl.get("seeds") or []]
    if seeds != list(DECL_SEEDS):
        dmiss.append(f"declaration: seeds {seeds}, the dated version's {list(DECL_SEEDS)} (section 2)")
    blocked = rmiss + dmiss
    body, bsrc, bmiss, notes = declared_body_rows(decl, sets, tree)
    found, reps, rnotes = declared_readouts(decl, tree, readout_globs)
    notes += rnotes
    arms = {a: {s: rs[0] for s, rs in found.get(a, {}).items()} for a in CMP.ARMS}
    asrc = {a: {s: rs[1] for s, rs in found.get(a, {}).items()} for a in CMP.ARMS}
    prov = {m: {s: {"moveatlas_head": src.get("moveatlas_head"), "sets": src.get("sets")} for s, src in by.items()}
            for m, by in (("body", bsrc),) + tuple(asrc.items())}
    res = CMP.evaluate(body, arms, sets, registered=True, unusable=unusable, provenance=prov)
    extra = blocked + bmiss
    if extra:
        res["missing"] = extra + res["missing"]
        res["status"] = CMP.NOT_EVALUATED
        res.pop("lines", None)
        res.pop("g3", None)
    heads = {p["moveatlas_head"] for by in prov.values() for p in by.values()}
    rep_points = []
    for rows, src in reps:
        if src.get("moveatlas_head") not in heads or len(heads) != 1:
            notes.append(f"representation seed {src['seed']} ({src['results']}): MoveAtlas "
                         f"{(src.get('moveatlas_head') or 'none')[:7]}, the compared sources "
                         f"{', '.join(sorted(str(h)[:7] for h in heads)) or 'none'}")
        for s, p in sets.items():
            if src["sets"].get(s) is not None and src["sets"][s] != sorted(map(str, p)):
                notes.append(f"representation seed {src['seed']} ({src['results']}): its {s} persons are not the "
                             f"comparison's")
        rep_points.append({**{k: src[k] for k in ("seed", "results", "checkpoint", "checkpoint_sha256", "chosen")},
                           "points": {s: {ln: CMP.line_point(rows[rows["line"] == ln], sp["how"], p)
                                          for ln, sp in CMP.LINES.items()} for s, p in sets.items()}})
    res["g8_weargait_pd"] = g8_line(decl, tree, unusable, blocked, heads - {None})
    res["other_lines"] = {"G8 weargait_pd": {"status": res["g8_weargait_pd"]["status"],
                                             "reason": "a primary G8 line deciding the relative comparison (dated "
                                                       "version section 4): g8_weargait_pd"}}
    res["other_lines"].update({k: {"status": CMP.NOT_EVALUATED, "reason": v} for k, v in OTHER_LINES_DATED.items()})
    res["g3_primary_set"] = G3_PRIMARY
    res["verdict"] = dated_verdict(res)
    notes.append("the classical G3 rows of dated version section 3 (zupt_ff, zupt_seg and their gain rows, the "
                 "shank-gyroscope IC detector, the population and supervised IMU baselines) are not read by this "
                 "script: reports/gates/g3/zupt_dev and the body's G3 dev reports hold them")
    srcs = [("body", s, r) for s, r in sorted(body.items())] + \
           [(a, s, r) for a in CMP.ARMS for s, r in sorted(arms[a].items())] + \
           [("representation", src["seed"], rows) for rows, src in reps]
    out = {"what": DECL_LABEL, "task": "G12R", "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script_sha256": sha256_file(os.path.abspath(__file__)), "declaration": dinfo, "rule": rule, "sets": sets,
           **res, "compute": compute_check(decl),
           "sources": {"body": bsrc, "arms": asrc, "representation": [src for _, src in reps]},
           "representation_rows": rep_points, "notes": notes}
    return out, per_person_table(srcs, sets)


def markdown_declared(res):
    from mdfm.baselines import comparison as CMP
    nd = {"stride_mae_cm": 2, "speed_mae_m_s": 3, "ic_median_ms": 1}
    r, d = res["rule"], res["declaration"]
    L = [f"# G12 comparison of the declaration {d['name']} ({res['what']})", "",
         f"Written {res['time']} by scripts/g12_compare.py --declaration (SHA-256 {res['script_sha256']}; method "
         "mdfm/baselines/comparison.py, the G8 interval by mdfm/gates/g8.bootstrap_difference; "
         f"{RULE_DATED}). Every number below is read from the files listed under Sources.", "",
         f"Declaration: {d['path']} SHA-256 {d['sha256']} (its .sha256 file: {d['sidecar']}; written {d.get('written_at')})."
         , "",
         f"Rule: {r['path']} SHA-256 {r['sha256']}, registered: {r['registered']}; adopts "
         + ", ".join(f"{f} {v['verdict']}" for f, v in (r.get("adopts") or {}).items()) + "; reads through "
         + ", ".join(f"{v['path']} registered {v['registered']}" for v in (r.get("reads_through") or {}).values())
         + ".", "", f"## Status of the G3 lines: {res['status']}", ""]
    for m in res["missing"]:
        L.append(f"- missing: {m}")
    for n in res.get("notes") or []:
        L.append(f"- note: {n}")
    L += ["", "## G3 points per model and seed (rows, no verdict)", "", "| set | line | model | seed | point |",
          "|---|---|---|---|---|"]
    for s, by_line in res["points"].items():
        for ln, by_model in by_line.items():
            for m, by_seed in by_model.items():
                for seed, p in by_seed.items():
                    L.append(f"| {s} | {ln} | {m} | {seed} | {_f(p, nd[ln])} |")
    if res["sources"]["body"]:
        L += ["", BODY_DEV12_NOTE]
    if res.get("representation_rows"):
        L += ["", "## Representation row (the body's own frozen tokens probed; reported without verdict)", "",
              "| seed | set | " + " | ".join(CMP.LINES) + " |", "|---|---|" + "---|" * len(CMP.LINES)]
        for rp in res["representation_rows"]:
            for s, pts in rp["points"].items():
                L.append(f"| {rp['seed']} | {s} | " + " | ".join(_f(pts[ln], nd[ln]) for ln in CMP.LINES) + " |")
    if res["status"] == CMP.EVALUATED:
        L += ["", f"## Section 8 per G3 line (primary set {res['g3_primary_set']})", "",
              "| set | line | comparator | body mean | comparator mean | separation | difference | 95 % interval | "
              "reading |", "|---|---|---|---|---|---|---|---|---|"]
        for s, dd in res["lines"].items():
            for ln, c in dd.items():
                iv = c.get("interval")
                L.append(f"| {s} | {ln} | {c['comparator']} | {_f(c['body_mean'], nd[ln])} | "
                         f"{_f((c.get('arm_means') or {}).get(c['comparator']), nd[ln])} | {c.get('separation')} | "
                         f"{_f(c.get('difference'), nd[ln])} | "
                         f"{'n/a' if not iv else '[' + _f(iv[0], nd[ln]) + ', ' + _f(iv[1], nd[ln]) + ']'} | "
                         f"{c['reading']} |")
    g = res["g8_weargait_pd"]
    L += ["", f"## G8 weargait_pd line: {g['status']}", "", g["text"] + "; higher is better; the body's row is its "
          "frozen-token probe (dated version section 4).", ""]
    for m in g["missing"]:
        L.append(f"- missing: {m}")
    for n in g["notes"]:
        L.append(f"- note: {n}")
    L += ["", "| model | seed | point | report interval | device | report |", "|---|---|---|---|---|---|"]
    for role, by in g["sources"].items():
        for seed, s in sorted(by.items()):
            iv = s.get("report_interval")
            L.append(f"| {role} | {seed} | {_f(s['point'], 3)} | "
                     f"{'n/a' if not iv else '[' + _f(iv[0], 3) + ', ' + _f(iv[1], 3) + ']'} | {s['device']} | "
                     f"{s['report']} |")
    if g["status"] == CMP.EVALUATED:
        iv = g.get("interval")
        L += ["", f"Comparator {g['comparator']}: body mean {_f(g['body_mean'], 3)}, comparator mean "
                  f"{_f(g['arm_means'][g['comparator']], 3)}, separation {g['separation']}, difference "
                  f"{_f(g['difference'], 3)}, 95 % interval "
                  f"{'n/a' if not iv else '[' + _f(iv[0], 3) + ', ' + _f(iv[1], 3) + ']'} ({g['n_boot']} resamples, "
                  f"seed {g['seed']}, {g['n_persons']} persons): {g['reading']}."]
    c = g.get("classical_rows")
    if c:
        L += ["", f"Classical rows beside, deciding nothing ({c['report']}, MoveAtlas {str(c['moveatlas_head'])[:7]}): "
              + ", ".join(f"{k} {_f(v['point'], 3)}" for k, v in c["rows"].items()) + "."]
    L += ["", f"Absolute verdict: {g['absolute']}.", "", f"Verdict: {res['verdict']}", "", "## Other lines", ""]
    for k, v in res["other_lines"].items():
        L.append(f"- {k}: {v['status']}: {v['reason']}")
    L += ["", "## Equal compute (reported, deciding nothing)", ""]
    for a, by in res["compute"]["arms"].items():
        for seed, x in sorted(by.items()):
            L.append(f"- {a} seed {seed}: clock {_f(x['wall_s'], 0)} s, budget {_f(x['budget_wall_s'], 0)} s, ratio "
                     f"{_f(x['ratio'], 4)}; budget logs of the declared body seeds "
                     f"{', '.join(map(str, x['declared_body_logs_in_budget'])) or 'none'} (all budget logs declared: "
                     f"{x['budget_logs_all_declared']})")
    L += ["", "## Sources", ""]
    for seed, s in sorted(res["sources"]["body"].items()):
        L.append(f"- body seed {seed}: {s['per_person_csv']['path']} (SHA-256 {s['per_person_csv']['sha256']}), "
                 f"{s['g3_dev_json']['path']} (SHA-256 {s['g3_dev_json']['sha256']}); checkpoint {s['checkpoint']} "
                 f"(SHA-256 {s['checkpoint_sha256']}); MoveAtlas {s['moveatlas_head']}")
    for a, by in res["sources"]["arms"].items():
        for seed, s in sorted(by.items()):
            L.append(f"- {a} seed {seed}: {s['results']} (SHA-256 {s['results_sha256']}); checkpoint {s['checkpoint']} "
                     f"(SHA-256 {s['checkpoint_sha256']}); MoveAtlas {s.get('moveatlas_head')}")
    for s in res["sources"]["representation"]:
        L.append(f"- representation seed {s['seed']}: {s['results']} (SHA-256 {s['results_sha256']})")
    for role, by in g["sources"].items():
        for seed, s in sorted(by.items()):
            L.append(f"- G8 {role} seed {seed}: {s['per_row_csv']['path']} (SHA-256 {s['per_row_csv']['sha256']}); "
                     f"checkpoint SHA-256 {s['checkpoint_sha256']}; MoveAtlas {s['moveatlas_head']}")
    return "\n".join(L) + "\n"


def default_out(res):
    """reports/bench/g12/compare_<declaration name> (never the folder of the run without --declaration)."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(res["declaration"].get("name") or "declaration"))
    return os.path.join(TREE, "reports", "bench", "g12", f"compare_{name}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--unusable", action="append", default=[], metavar="ARM=REASON")
    ap.add_argument("--declaration", default=None, metavar="PATH")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    unusable = {}
    for x in a.unusable:
        arm, _, why = x.partition("=")
        unusable[arm.strip()] = why.strip() or "marked unusable"
    if a.declaration:
        res, table = compare_declared(a.declaration, unusable=unusable)
        out = os.path.abspath(a.out) if a.out else default_out(res)
        if os.path.normcase(out) == os.path.normcase(os.path.abspath(OUT)):
            raise SystemExit(f"--declaration never writes into {rel(OUT)} (the comparison without a declaration)")
    else:
        res, table = compare(unusable=unusable)
        out = os.path.abspath(a.out or OUT)
    if a.write:
        write(res, table, out)
    print(json.dumps(_clean(res), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""MoveAtlas headline totals recounted at one MoveAtlas commit, from its tracked files only (git show), beside the
figures frozen on 2026-09-15 (paper/freeze_numbers.json at the same commit): the recount the resource paper needs
before submission (docs/notes/PUBLICATION_STRATEGY_2026-11-29.md section 5: the README, the charter and the paper
draft disagree).

Read-only: every input is `git show <commit>:<path>` of the MoveAtlas tree (MOVEATLAS_ROOT or --moveatlas); no file
of that tree is opened, no script of it run, nothing written there. The rules are MoveAtlas's own, restated here:
- catalogued datasets: the registry rows (docs/datasets_index.csv) less the software rows (moveatlas/registry.py
  TOOLS: visionmd); human and animal by family 'animal' (paper/freeze_numbers.py);
- access cases: moveatlas/registry.py access_case (tool; local_only for a 'private' licence; a redistributable row
  hosted when moveatlas/data/zenodo_records.json holds it, recipe otherwise; a documented barrier, written off or
  human queue status: barrier; recipe otherwise);
- harmonized datasets, records, subjects and hours: the six canonical manifests (datasets/_canonical_manifest.csv,
  _canonical_imu_manifest.csv, _canonical_emg_manifest.csv, _canonical_eeg_manifest.csv,
  _canonical_force_manifest.csv, _canonical_silhouette_manifest.csv; the per-dataset side manifests repeat their rows
  and are not read), their 'source' mapped to registry ids by mask_statistics.py SOURCE_ALIAS: datasets the distinct
  ids, records the rows, subjects the distinct non-empty subject_ns over all six (a subject in two families counted
  once, freeze_numbers.py), hours the sum of n_frames / fps / 3600 over rows with both above 0
  (paper/build_figure2.py), the rows without a rate counted apart;
- the same figures on the frozen set (the ids of docs/mask_statistics.csv, the freeze's 46), so that a change of the
  frozen datasets' own records (rates corrected since) and the datasets added since (the open motion-capture lot of
  2026-11-12) read apart;
- Zenodo dataset records: moveatlas/data/zenodo_records.json; licence rows: docs/license_matrix.csv.
Outputs reports/moveatlas_recount/<commit>/: recount.json and recount.md.

    PYTHONDONTWRITEBYTECODE=1 <conda>/python scripts/moveatlas_recount.py [--commit HEAD]
"""
import argparse
import csv
import datetime
import io
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "moveatlas_recount")
TOOLS = ("visionmd",)                       # moveatlas/registry.py TOOLS
SOURCE_ALIAS = {"semg_walking": "physionet_semg_walking", "cervical_motion": "cervical_motion_multiplanar",
                "modys": "modys_video", "ntu": "ntu_rgbd", "cody": "cody_1", "cody_external": "cody_3",
                "cap_sleep_chin": "cap_sleep", "seizeit2_emg": "seizeit2", "weargait": "weargait_pd"}
MANIFESTS = {"pose": "datasets/_canonical_manifest.csv", "imu": "datasets/_canonical_imu_manifest.csv",
             "emg": "datasets/_canonical_emg_manifest.csv", "eeg": "datasets/_canonical_eeg_manifest.csv",
             "force": "datasets/_canonical_force_manifest.csv",
             "silhouette": "datasets/_canonical_silhouette_manifest.csv"}
FROZEN_KEYS = ("registry_rows", "catalogued_datasets", "catalogued_human", "registry_animal", "harmonized_datasets",
               "harmonized_records", "subjects_distinct", "harmonized_hours", "records_fps_unknown",
               "published_records", "subjects_in_2plus_families")


def git(repo, *args):
    r = subprocess.run(["git", "-c", f"safe.directory={repo}", "-C", repo, *args], capture_output=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(args)}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


def show(repo, commit, path):
    return git(repo, "show", f"{commit}:{path}").decode("utf-8")


def rows(repo, commit, path):
    return list(csv.DictReader(io.StringIO(show(repo, commit, path))))


def access_case(row, hosted_ids):
    if row.get("id") in TOOLS:
        return "tool"
    redist = (row.get("redistribution") or "").strip().lower()
    status = (row.get("status") or "").upper()
    if (row.get("license") or "").lower().startswith("private"):
        return "local_only"
    if redist.startswith("yes"):
        return "hosted" if row.get("id") in hosted_ids else "recipe"
    if "DOCUMENTED BARRIER" in status or "WRITTEN OFF" in status or "HUMAN QUEUE" in status:
        return "barrier"
    return "recipe"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def harmonized(man, keep=None):
    """{'datasets', 'records', 'subjects_distinct', 'hours', 'records_fps_unknown', 'subjects_in_2plus_families',
    'by_family'} of the manifest rows whose id is in keep (all when None)."""
    ids, subj, fam_subj, by = set(), set(), {}, {}
    rec = unknown = 0
    hours = 0.0
    for fam, rs in man.items():
        b = by.setdefault(fam, {"datasets": set(), "records": 0, "hours": 0.0, "fps_unknown": 0, "subjects": set()})
        for r in rs:
            i = SOURCE_ALIAS.get(r["source"], r["source"])
            if keep is not None and i not in keep:
                continue
            ids.add(i)
            b["datasets"].add(i)
            rec += 1
            b["records"] += 1
            s = (r.get("subject_ns") or "").strip()
            if s:
                subj.add(s)
                b["subjects"].add(s)
                fam_subj.setdefault(s, set()).add(fam)
            fps, n = _num(r.get("fps")), _num(r.get("n_frames"))
            if fps > 0 and n > 0:
                hours += n / fps / 3600.0
                b["hours"] += n / fps / 3600.0
            else:
                unknown += 1
                b["fps_unknown"] += 1
    return {"datasets": len(ids), "records": rec, "subjects_distinct": len(subj), "hours": round(hours, 1),
            "records_fps_unknown": unknown,
            "subjects_in_2plus_families": sum(len(v) >= 2 for v in fam_subj.values()),
            "by_family": {f: {"datasets": len(b["datasets"]), "records": b["records"], "hours": round(b["hours"], 1),
                              "records_fps_unknown": b["fps_unknown"], "subjects_distinct": len(b["subjects"])}
                          for f, b in by.items()},
            "ids": sorted(ids)}


def recount(repo, commit):
    full = git(repo, "rev-parse", commit).decode().strip()
    reg = rows(repo, full, "docs/datasets_index.csv")
    zen = json.loads(show(repo, full, "moveatlas/data/zenodo_records.json"))
    lic = rows(repo, full, "docs/license_matrix.csv")
    mask = rows(repo, full, "docs/mask_statistics.csv")
    try:
        frozen = json.loads(show(repo, full, "paper/freeze_numbers.json"))
    except SystemExit:
        frozen = {}
    man = {f: rows(repo, full, p) for f, p in MANIFESTS.items()}
    reg_ids = {r["id"] for r in reg}
    cat = [r for r in reg if r["id"] not in TOOLS]
    fams = {}
    for r in cat:
        fams[r["family"]] = fams.get(r["family"], 0) + 1
    cases = {}
    for r in reg:
        c = access_case(r, set(zen))
        cases[c] = cases.get(c, 0) + 1
    frozen_set = {SOURCE_ALIAS.get(r["source"], r["source"]) for r in mask}
    h_all, h_frozen = harmonized(man), harmonized(man, frozen_set)
    added = sorted(set(h_all["ids"]) - frozen_set)
    h_added = harmonized(man, set(added))
    unregistered = sorted(set(h_all["ids"]) - reg_ids)
    out = {"label": "MoveAtlas totals recounted from tracked files (read-only)",
           "moveatlas_commit": full[:7], "moveatlas_commit_full": full,
           "commit_date": git(repo, "show", "-s", "--format=%cI", full).decode().strip(),
           "registry_rows": len(reg), "catalogued_datasets": len(cat),
           "catalogued_human": sum(r["family"] != "animal" for r in cat),
           "catalogued_animal": sum(r["family"] == "animal" for r in cat), "catalogued_by_family": fams,
           "access_cases": cases, "zenodo_dataset_records": len(zen), "licence_rows": len(lic),
           "registry_ids_with_licence_row": len(reg_ids & {r["id"] for r in lic}),
           "harmonized_all": {k: v for k, v in h_all.items() if k != "ids"},
           "harmonized_frozen_set": {k: v for k, v in h_frozen.items() if k != "ids"},
           "harmonized_added_since_freeze": {**{k: v for k, v in h_added.items() if k != "ids"}, "ids": added},
           "manifest_ids_not_in_registry": unregistered,
           "frozen": {k: frozen.get(k) for k in FROZEN_KEYS},
           "frozen_at": frozen.get("frozen_at"),
           "rules": "registry.py TOOLS and access_case; freeze_numbers.py (catalogue, subjects); build_figure2.py "
                    "(hours); mask_statistics.py SOURCE_ALIAS; the six main canonical manifests",
           "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return out


def md(r):
    fz, ha, hf, hd = r["frozen"], r["harmonized_all"], r["harmonized_frozen_set"], r["harmonized_added_since_freeze"]
    L = [f"# MoveAtlas totals at {r['moveatlas_commit']} ({r['commit_date'][:10]})", "",
         "Recounted by scripts/moveatlas_recount.py from the commit's tracked files (git show, read-only), with "
         f"MoveAtlas's own rules; beside the figures frozen on {r['frozen_at']} (paper/freeze_numbers.json).", "",
         "| figure | frozen | now, the frozen datasets | now, all |", "|---|---|---|---|",
         f"| registry rows | {fz['registry_rows']} | | {r['registry_rows']} |",
         f"| catalogued datasets (less software) | {fz['catalogued_datasets']} | | {r['catalogued_datasets']} |",
         f"| of which human | {fz['catalogued_human']} | | {r['catalogued_human']} |",
         f"| of which animal | {fz['registry_animal']} | | {r['catalogued_animal']} |",
         f"| harmonized datasets | {fz['harmonized_datasets']} | {hf['datasets']} | {ha['datasets']} |",
         f"| canonical records | {fz['harmonized_records']} | {hf['records']} | {ha['records']} |",
         f"| distinct subjects | {fz['subjects_distinct']} | {hf['subjects_distinct']} | {ha['subjects_distinct']} |",
         f"| subjects in two families or more | {fz['subjects_in_2plus_families']} | "
         f"{hf['subjects_in_2plus_families']} | {ha['subjects_in_2plus_families']} |",
         f"| hours | {fz['harmonized_hours']} | {hf['hours']} | {ha['hours']} |",
         f"| records without a rate (no hours) | {fz['records_fps_unknown']} | {hf['records_fps_unknown']} | "
         f"{ha['records_fps_unknown']} |",
         f"| Zenodo dataset records | {fz['published_records']} | | {r['zenodo_dataset_records']} |", "",
         f"Access cases now: {r['access_cases']}. Licence rows: {r['licence_rows']} ({r['registry_ids_with_licence_row']} "
         "of them registry ids).", "",
         f"Harmonized since the freeze: {len(hd['ids'])} datasets, {hd['records']} records, {hd['subjects_distinct']} "
         f"subjects, {hd['hours']} h ({', '.join(hd['ids'])}).", "",
         "## Hours and records by family (all)", "", "| family | datasets | records | subjects | hours | no rate |",
         "|---|---|---|---|---|---|"]
    for f, b in ha["by_family"].items():
        L.append(f"| {f} | {b['datasets']} | {b['records']} | {b['subjects_distinct']} | {b['hours']} | "
                 f"{b['records_fps_unknown']} |")
    if r["manifest_ids_not_in_registry"]:
        L += ["", f"Manifest ids without a registry row: {', '.join(r['manifest_ids_not_in_registry'])}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--moveatlas", default=os.environ.get("MOVEATLAS_ROOT", "<moveatlas>"))
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    r = recount(a.moveatlas.replace("\\", "/"), a.commit)
    d = os.path.join(a.out, r["moveatlas_commit"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "recount.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(d, "recount.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(md(r))
    print(md(r))


if __name__ == "__main__":
    main()

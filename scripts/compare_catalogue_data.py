"""Compare the skeleton positions of two folders of catalogue data files (render_skeleton_catalogue.py's
SYNTHETIC_<clip>_skeleton.json.gz), clip by clip: the positions array equal value for value, or not. A light check of
a rebuild against a copy of the files taken before it (scripts/openbody_identity.py compares two full builds' arrays).

    PYTHONDONTWRITEBYTECODE=1 <conda>/python scripts/compare_catalogue_data.py BEFORE AFTER
        --out reports/openbody/<name>.json [--label TEXT]
"""
import argparse
import datetime
import glob
import gzip
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def positions(path):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))["skeleton"]["positions_mm_delta"]


def compare(before, after):
    names = lambda d: {os.path.basename(p) for p in glob.glob(os.path.join(d, "SYNTHETIC_*_skeleton.json.gz"))
                       if not os.path.basename(p).startswith("._")}
    a, b = names(before), names(after)
    same, diff = [], []
    for n in sorted(a & b):
        (same if positions(os.path.join(before, n)) == positions(os.path.join(after, n)) else diff).append(n)
    clip = lambda n: n[len("SYNTHETIC_"):-len("_skeleton.json.gz")]
    return {"compared": len(a & b), "identical": len(same), "differing": [clip(n) for n in diff],
            "only_before": sorted(clip(n) for n in a - b), "only_after": sorted(clip(n) for n in b - a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    r = compare(a.before, a.after)
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout
    r = {"label": a.label, "before": a.before, "after": a.after, "mdfm_head": head.strip() or None,
         "script": "scripts/compare_catalogue_data.py",
         "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **r}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f, indent=1)
    print(f"compared {r['compared']}, identical {r['identical']}, differing {r['differing']}, "
          f"only before {r['only_before']}, only after {r['only_after']}")


if __name__ == "__main__":
    main()

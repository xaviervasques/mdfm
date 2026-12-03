"""Store roots (spec docs/MFM_STAGE2_CODE_SPEC_DRAFT.md, section 4.4 and the S2.5 row of section 7).

- mdfm.paths.window_store_root: three roots, stage1 (MDFM_WINDOW_STORE, else cache/window_store), s2
  (MDFM_WINDOW_STORE_S2, else cache/window_store_s2) and internal (MDFM_WINDOW_STORE_INTERNAL, else
  cache/window_store_internal); window_store.store_root keeps its stage-1 default.
- A build into the S2 root leaves the stage-1 root's files (SHA-256, size and modification time of every file) and
  its data SHA-256 (the sampler's data_sha256, the value a stage-1 checkpoint's sampler state holds) unchanged,
  hashed before and after; a stage-2 build into the stage-1 root, into overlapping roots or into an unmarked root
  holding sources is refused, and a build without tier and names is refused in a marked root.
- An INTERNAL row is refused in a RELEASE root and the reverse, before any folder of the source is written; the
  check() of an INTERNAL store refuses a RELEASE person; a root of one tier is refused by a reader of the other, by
  its marker and by its path, and a source whose source.json names the other tier is refused by the reader and by
  store.json (a source folder copied across roots, a marker removed); the marker lands before the source folder.
- The stage-1 root (no names record, version-1 vocabulary) opens under names.STAGE1 only: the stage-1 replay of a
  stage-2 run reads it under names.STAGE1, not under the run's tables.
- The manifest (store.json) holds the tier, the vocabulary SHA-256 and the name-table SHA-256; source.json the tier
  and the tables; a reader under other name tables or another vocabulary is refused.
Fake records only (tests/sampler_fixture.py), with fake index frames; the real-store test reads the stage-1 root's
tables (records.csv and source.json), no record."""
import hashlib
import json
import os
import shutil
from dataclasses import replace

import pandas as pd
import pytest

from mdfm import paths
from mdfm.data import canonical as C
from mdfm.data import sampler as SM
from mdfm.data import sources as S
from mdfm.data import window_store as WS
from mdfm.train import config as CF
from mdfm.train import names as N

import sampler_fixture as SF

V2 = replace(N.STAGE1, vocabulary_path=N.VOCABULARY_V2)
GROWN = replace(N.STAGE1, sources=N.STAGE1.sources + ("pads",), layouts=N.STAGE1.layouts + ("pads_wrists",))
REAL_ROOT = os.path.join(paths.CACHE, "window_store")
HAVE_REAL = os.path.isfile(os.path.join(REAL_ROOT, "store.json"))


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """The three roots under tmp_path, through their variables."""
    r = {k: str(tmp_path / k).replace("\\", "/") for k in paths.WINDOW_STORE_KINDS}
    for k, v in r.items():
        monkeypatch.setenv(paths.WINDOW_STORE_ENV[k], v)
    monkeypatch.setattr(S, "demographic", lambda source, subject_ns: {})
    return r


def _records(source, persons, n_rec=1, seconds=12.0):
    prs, folds = [], {}
    for i, pid in enumerate(persons):
        folds[pid] = "train"
        for r in range(n_rec):
            prs.append(SF._paired(source, pid, f"trial{r:02d}", seconds, 7000 + 10 * i + r))
    return prs, folds


def _index(**tiers):
    """A fake canonical.index() frame: person_id -> tier, or a list of tiers (one row each)."""
    rows = []
    for pid, t in tiers.items():
        for x in ([t] if isinstance(t, str) else t):
            rows.append({"person_id": pid, "tier": x, "lockbox": False, "cody": False})
    return pd.DataFrame(rows)


def _pid(source, i):
    return SF.person(source, i)


def _files(root):
    """{relative path: (size, mtime_ns, SHA-256)} of every file under root."""
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                h = hashlib.sha256(fh.read()).hexdigest()
            st = os.stat(p)
            out[os.path.relpath(p, root).replace(os.sep, "/")] = (st.st_size, st.st_mtime_ns, h)
    return out


def _mixture():
    return replace(CF.MixtureSection(), tokens_per_micro=4000, win_s=2.0, layouts=SF.IMU_ONLY,
                   sources=tuple(SF.PLAN))


def _data_sha256(root):
    ws = WS.WindowStore(root)
    try:
        return SM.MixtureSampler(SF.FakeBodyStore(), ws, None, "B", 21, _mixture()).data_sha256()
    finally:
        ws.close()


def _s2_build(source, persons, tier="RELEASE", names=N.STAGE1, index=None, **kw):
    prs, folds = _records(source, persons)
    index = _index(**{p: tier for p in persons}) if index is None else index
    return WS.build_source(source, paired=prs, folds=folds, tier=tier, names=names, index=index, **kw)


# ---------------------------------------------------------------- roots
def test_three_roots_from_their_variables_or_cache(tmp_path):
    for k, d in paths.WINDOW_STORE_DEFAULT.items():
        assert paths.window_store_root(k, {}) == os.path.join(paths.CACHE, d).replace("\\", "/")
        assert paths.window_store_root(k, {paths.WINDOW_STORE_ENV[k]: str(tmp_path) + "\\"}) == \
            str(tmp_path).replace("\\", "/")
    assert paths.WINDOW_STORE_ENV["stage1"] == WS.ENV
    assert {paths.WINDOW_STORE_TIER[WS.TIER_KIND[t]] for t in WS.TIERS} == set(WS.TIERS)
    with pytest.raises(ValueError):
        paths.window_store_root("stage2", {})
    # the stage-1 default is unchanged; the stage-2 roots are resolved without being created
    assert WS.store_root({}) == os.path.join(paths.CACHE, "window_store").replace("\\", "/")
    for kind in ("s2", "internal"):
        before = os.path.isdir(paths.window_store_root(kind, {}))
        assert WS.store_root({}, kind=kind) == paths.window_store_root(kind, {})
        assert os.path.isdir(paths.window_store_root(kind, {})) == before


def test_overlapping_roots_are_refused(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "a" / "b")
    env = {paths.WINDOW_STORE_ENV["stage1"]: a, paths.WINDOW_STORE_ENV["s2"]: str(tmp_path / "s2"),
           paths.WINDOW_STORE_ENV["internal"]: str(tmp_path / "int")}
    assert set(WS.assert_roots_apart(env)) == set(paths.WINDOW_STORE_KINDS)
    for k, bad in (("s2", a), ("s2", b), ("internal", b), ("internal", str(tmp_path / "s2"))):
        with pytest.raises(C.Refused, match="overlap"):
            WS.assert_roots_apart(dict(env, **{paths.WINDOW_STORE_ENV[k]: bad}))


# ---------------------------------------------------------------- done-when 1: the stage-1 root unchanged
def test_a_build_into_the_s2_root_leaves_the_stage1_root_unchanged(roots, monkeypatch):
    SF.build_fake_store(roots["stage1"]).close()
    WS.write_store_json(roots["stage1"])
    files, data = _files(roots["stage1"]), _data_sha256(roots["stage1"])
    assert "store.json" in files and len(files) > 10 and WS.read_marker(roots["stage1"]) is None
    persons = [_pid("weargait_pd", 0), _pid("weargait_pd", 1)]
    idx = _index(**{p: "RELEASE" for p in persons + [_pid("sixmwt_lifespan", 0)]})
    out = _s2_build("weargait_pd", persons, index=idx)                   # out=None: the s2 root of the variables
    _s2_build("sixmwt_lifespan", [_pid("sixmwt_lifespan", 0)], index=idx)
    WS.write_store_json(roots["s2"])
    assert out["tier"] == "RELEASE" and os.path.isdir(os.path.join(roots["s2"], "weargait_pd"))
    assert WS.read_marker(roots["s2"]) == {"format": WS.MARKER_FORMAT, "tier": "RELEASE"}
    # refused: a stage-2 build into the stage-1 root, whether named by out or by a variable that points there
    with pytest.raises(C.Refused, match="stage-1"):
        _s2_build("weargait_pd", persons, index=idx, out=roots["stage1"])
    with pytest.raises(C.Refused, match="stage-1"):
        _s2_build("weargait_pd", persons, index=idx, out=roots["stage1"] + "/s2")
    with pytest.raises(C.Refused, match="stage-1"):
        WS.assert_stage2_root(os.path.join(paths.CACHE, "window_store"), "RELEASE")
    # build() checks its root itself: with no source to build, it would otherwise write store.json there
    monkeypatch.setattr(S, "folds", lambda **kw: pd.DataFrame({"source": [], "person_id": [], "fold": []}))
    with pytest.raises(C.Refused, match="stage-1"):
        WS.build(sources=[], out=roots["stage1"], tier="RELEASE", names=N.STAGE1, index=idx)
    os.environ[paths.WINDOW_STORE_ENV["s2"]] = roots["stage1"]
    try:
        with pytest.raises(C.Refused, match="overlap"):
            _s2_build("weargait_pd", persons, index=idx)
        with pytest.raises(C.Refused, match="overlap"):
            WS.build(sources=["weargait_pd"], tier="RELEASE", names=N.STAGE1, index=idx)
    finally:
        os.environ[paths.WINDOW_STORE_ENV["s2"]] = roots["s2"]
    assert _files(roots["stage1"]) == files                              # hashed before and after
    assert _data_sha256(roots["stage1"]) == data
    ws = WS.WindowStore(roots["stage1"], names=N.STAGE1)                 # an unmarked root reads as STAGE1, RELEASE
    assert ws.tier == "RELEASE" and ws.names_sha256 == N.STAGE1.sha256() and ws.marker is None
    ws.close()


def test_marked_and_unmarked_roots_take_builds_of_their_kind_only(roots, tmp_path, monkeypatch):
    p = [_pid("weargait_pd", 0)]
    _s2_build("weargait_pd", p)
    # a stage-1 kind of build (no tier, no names) into a marked root
    prs, folds = _records("weargait_pd", p)
    before = _files(roots["s2"])
    with pytest.raises(C.Refused, match="stage-2 root"):
        WS.build_source("weargait_pd", out=roots["s2"], paired=prs, folds=folds)
    monkeypatch.setenv(WS.ENV, roots["s2"])                              # the stage-1 variable pointed at it
    with pytest.raises(C.Refused, match="stage-2 root"):
        WS.build_source("weargait_pd", paired=prs, folds=folds)
    monkeypatch.setenv(WS.ENV, roots["stage1"])
    assert _files(roots["s2"]) == before
    # a stage-2 build into an unmarked root that holds a source
    plain = str(tmp_path / "plain")
    WS.build_source("weargait_pd", out=plain, paired=prs, folds=folds)
    with pytest.raises(C.Refused, match="no store_tier.json"):
        _s2_build("weargait_pd", p, out=plain)
    assert WS.read_marker(plain) is None
    # tier and names go together; a tier outside TIERS; a source outside the name tables
    with pytest.raises(ValueError, match="together"):
        WS.build_source("weargait_pd", paired=prs, folds=folds, tier="RELEASE", out=str(tmp_path / "x"))
    with pytest.raises(ValueError, match="together"):
        WS.build(sources=["weargait_pd"], names=N.STAGE1, out=str(tmp_path / "x"))
    with pytest.raises(ValueError, match="tier"):
        _s2_build("weargait_pd", p, tier="PUBLIC", out=str(tmp_path / "x"))
    with pytest.raises(KeyError, match="name tables"):
        _s2_build("weargait_pd", p, names=replace(N.STAGE1, sources=("synthetic", "gait120")),
                  out=str(tmp_path / "x"))
    assert not os.path.exists(tmp_path / "x")
    # a marker of another format is not read as a tier
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / WS.MARKER).write_text(json.dumps({"format": "other", "tier": "RELEASE"}), encoding="utf-8")
    with pytest.raises(ValueError, match="marker"):
        WS.root_tier(str(bad))


# ---------------------------------------------------------------- done-when 2: tiers of rows and roots
def _no_source_written(root, source):
    return (not os.path.exists(os.path.join(root, source))
            and not os.path.exists(os.path.join(root, f".{source}.building")))


def test_an_internal_row_is_refused_in_a_release_root_and_the_reverse(roots, tmp_path):
    rel, internal, both, absent = (_pid("weargait_pd", i) for i in range(4))
    idx = _index(**{rel: "RELEASE", internal: "INTERNAL", both: ["RELEASE", "EVAL"]})
    # the other tier's root is refused by its path, before any marker exists there
    for tier, root, person in (("RELEASE", roots["internal"], rel), ("INTERNAL", roots["s2"], internal)):
        with pytest.raises(C.Refused, match="build into the"):
            _s2_build("weargait_pd", [person], tier=tier, index=idx, out=root)
        assert not os.path.exists(root)
    for tier, root, person, why in (("RELEASE", roots["s2"], internal, "INTERNAL"),
                                    ("INTERNAL", roots["internal"], rel, "RELEASE"),
                                    ("RELEASE", roots["s2"], both, "EVAL"),
                                    ("RELEASE", roots["s2"], absent, "not in the record index"),
                                    ("INTERNAL", roots["internal"], absent, "not in the record index")):
        # the refused person comes second: the first recording was already band-copied into the building folder
        persons = [rel if tier == "RELEASE" else internal, person]
        with pytest.raises(C.Refused, match=why):
            _s2_build("weargait_pd", persons, tier=tier, index=idx)
        assert _no_source_written(root, "weargait_pd"), (tier, person)
        assert WS.read_marker(root) is None
    # each tier admits its own rows, and its root is marked with it
    _s2_build("weargait_pd", [rel], index=idx)
    _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx)
    WS.write_store_json(roots["internal"])
    assert WS.root_tier(roots["s2"]) == "RELEASE" and WS.root_tier(roots["internal"]) == "INTERNAL"
    # a RELEASE build into the INTERNAL root (by its variable, or a root marked INTERNAL elsewhere) and the reverse
    with pytest.raises(C.Refused, match="INTERNAL"):
        _s2_build("weargait_pd", [rel], index=idx, out=roots["internal"])
    with pytest.raises(C.Refused, match="RELEASE"):
        _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx, out=roots["s2"])
    other = str(tmp_path / "other")
    _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx, out=other)
    with pytest.raises(C.Refused, match="store root of tier INTERNAL, refused for a build of tier RELEASE"):
        _s2_build("weargait_pd", [rel], index=idx, out=other)
    # readers: a root is refused by a run of the other tier; the unmarked stage-1 kind of root reads RELEASE
    for root, tier in ((roots["s2"], "RELEASE"), (roots["internal"], "INTERNAL"), (other, "INTERNAL")):
        o = [t for t in WS.TIERS if t != tier][0]
        with pytest.raises(C.Refused, match=f"store root of tier {tier}, refused by a run of tier {o}"):
            WS.WindowStore(root, tier=o, names=N.STAGE1)
        ws = WS.WindowStore(root, tier=tier, names=N.STAGE1)
        assert ws.tier == tier and len(ws) > 0
        ws.close()
    SF.build_fake_store(roots["stage1"]).close()
    with pytest.raises(C.Refused, match="store root of tier RELEASE, refused by a run of tier INTERNAL"):
        WS.WindowStore(roots["stage1"], tier="INTERNAL")


def _edit_source_json(root, name, change):
    """Rewrite <root>/<name>/source.json with the keys of `change` set (a value None removes the key); returns the
    original content."""
    path = os.path.join(root, name, "source.json")
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    doc = {k: v for k, v in dict(s, **change).items() if v is not None}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f)
    return s


def _open(root, **kw):
    ws = WS.WindowStore(root, **kw)
    n = len(ws)
    ws.close()
    return n


def test_a_reader_refuses_a_source_or_a_root_of_the_other_tier(roots, tmp_path, monkeypatch):
    """Defence in depth past the marker: a source folder copied across roots, a marker removed, a marker written by
    hand; store.json refuses a source of another tier and a stage-2 source without its records."""
    internal, r6 = _pid("weargait_pd", 0), _pid("sixmwt_lifespan", 0)
    idx = _index(**{internal: "INTERNAL", r6: "RELEASE"})
    _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx)
    _s2_build("sixmwt_lifespan", [r6], index=idx)
    WS.write_store_json(roots["internal"])
    WS.write_store_json(roots["s2"])
    assert _open(roots["s2"], names=N.STAGE1) > 0 and _open(roots["internal"], tier="INTERNAL", names=N.STAGE1) > 0
    src = os.path.join(roots["internal"], "weargait_pd")
    # an INTERNAL source folder copied into the RELEASE-marked root: the reader and store.json refuse it
    shutil.copytree(src, os.path.join(roots["s2"], "weargait_pd"))
    with pytest.raises(C.Refused, match=r"a source of tier INTERNAL \(source.json\), refused by a run of tier RELEASE"):
        WS.WindowStore(roots["s2"], names=N.STAGE1)
    with pytest.raises(C.Refused, match="a source of tier INTERNAL in a store root of tier RELEASE"):
        WS.write_store_json(roots["s2"])
    shutil.rmtree(os.path.join(roots["s2"], "weargait_pd"))
    # the same folder in an unmarked folder (which reads RELEASE): refused with or without names, and by store.json
    plain = str(tmp_path / "plain")
    shutil.copytree(src, os.path.join(plain, "weargait_pd"))
    for kw in ({"names": N.STAGE1}, {}):
        with pytest.raises(C.Refused, match="a source of tier INTERNAL"):
            WS.WindowStore(plain, **kw)
    with pytest.raises(C.Refused, match="a source of tier INTERNAL in a store root of tier RELEASE"):
        WS.write_store_json(plain)
    # store.json of a marked root: a source whose tier was edited away from the marker's, or that lacks its tier or
    # its vocabulary record
    for change, err, why in (({"tier": "INTERNAL"}, C.Refused, "a source of tier INTERNAL in a store root"),
                             ({"tier": None}, ValueError, "without its tier"),
                             ({"task_vocabulary": None}, ValueError, "vocabulary record")):
        s = _edit_source_json(roots["s2"], "sixmwt_lifespan", change)
        with pytest.raises(err, match=why):
            WS.write_store_json(roots["s2"])
        _edit_source_json(roots["s2"], "sixmwt_lifespan", s)
    WS.write_store_json(roots["s2"])
    # a root of the other tier by path, whatever its marker says: an INTERNAL-marked copy at the s2 root's path or
    # inside the stage-1 root is refused by an INTERNAL reader
    s2b = str(tmp_path / "s2b")
    shutil.copytree(roots["internal"], s2b)
    assert _open(s2b, tier="INTERNAL", names=N.STAGE1) > 0
    monkeypatch.setenv(paths.WINDOW_STORE_ENV["s2"], s2b)
    with pytest.raises(C.Refused, match="lies in the s2 window store root"):
        WS.WindowStore(s2b, tier="INTERNAL", names=N.STAGE1)
    monkeypatch.setenv(paths.WINDOW_STORE_ENV["s2"], roots["s2"])
    shutil.copytree(roots["internal"], os.path.join(roots["stage1"], "copy"))
    with pytest.raises(C.Refused, match="lies in the stage1 window store root"):
        WS.WindowStore(os.path.join(roots["stage1"], "copy"), tier="INTERNAL", names=N.STAGE1)
    # the INTERNAL root with its marker removed: refused by a RELEASE reader by its path
    os.remove(os.path.join(roots["internal"], WS.MARKER))
    assert WS.root_tier(roots["internal"]) == "RELEASE"
    for kw in ({"names": N.STAGE1}, {}):
        with pytest.raises(C.Refused, match="lies in the internal window store root .* by a run of tier RELEASE"):
            WS.WindowStore(roots["internal"], **kw)
    assert set(WS.other_tier_roots("RELEASE")) == {"internal"}
    assert set(WS.other_tier_roots("INTERNAL")) == {"stage1", "s2"}


def test_the_marker_lands_before_the_source(roots, monkeypatch):
    """os.replace moves the building folder into place: the root carries its marker by then, at both tiers."""
    real, seen = os.replace, []

    def checked(src, dst):
        if os.path.basename(dst) == "weargait_pd":
            seen.append(WS.read_marker(os.path.dirname(dst)))
        return real(src, dst)

    monkeypatch.setattr(WS.os, "replace", checked)
    rel, internal = _pid("weargait_pd", 0), _pid("weargait_pd", 1)
    idx = _index(**{rel: "RELEASE", internal: "INTERNAL"})
    _s2_build("weargait_pd", [rel], index=idx)
    _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx)
    assert seen == [{"format": WS.MARKER_FORMAT, "tier": t} for t in WS.TIERS]


def test_a_stage1_root_reads_under_the_stage1_tables_only(roots):
    """A source without a names record (a stage-1 build) reads as names.STAGE1: refused under grown tables (same
    version-1 vocabulary) and under the version-2 vocabulary, so the stage-1 replay of a stage-2 run opens the stage-1
    root under names.STAGE1 (RELEASE), not under the run's config tables."""
    SF.build_fake_store(roots["stage1"]).close()
    assert GROWN.vocabulary_sha256() == N.STAGE1.vocabulary_sha256() and GROWN.sha256() != N.STAGE1.sha256()
    with pytest.raises(ValueError, match="name tables"):
        WS.WindowStore(roots["stage1"], names=GROWN)
    with pytest.raises(ValueError, match="vocabulary"):
        WS.WindowStore(roots["stage1"], names=V2)
    assert _open(roots["stage1"], names=N.STAGE1) > 0 and _open(roots["stage1"]) > 0


def test_the_check_of_an_internal_store_refuses_a_release_person(roots, monkeypatch):
    rel, internal = _pid("weargait_pd", 0), _pid("weargait_pd", 1)
    idx = _index(**{rel: "RELEASE", internal: "INTERNAL"})
    monkeypatch.setattr(WS, "lockbox_persons", lambda: frozenset())
    monkeypatch.setattr(C, "cody_namespaces", lambda: frozenset())
    _s2_build("weargait_pd", [internal], tier="INTERNAL", index=idx)
    ws = WS.WindowStore(roots["internal"], tier="INTERNAL", names=N.STAGE1)
    try:
        assert ws.check(index=idx)["persons"] == {"weargait_pd": 1}
        # the same store under an index that calls its person RELEASE
        with pytest.raises(C.Refused, match="RELEASE"):
            ws.check(index=_index(**{internal: "RELEASE"}))
    finally:
        ws.close()


# ---------------------------------------------------------------- done-when 3: the manifest
def test_the_manifest_holds_the_vocabulary_and_name_table_sha256(roots, tmp_path):
    persons = [_pid("weargait_pd", 0)]
    idx = _index(**{p: "RELEASE" for p in persons + [_pid("sixmwt_lifespan", 0)]})
    a = _s2_build("weargait_pd", persons, names=V2, index=idx)
    b = _s2_build("sixmwt_lifespan", [_pid("sixmwt_lifespan", 0)], names=V2, index=idx)
    doc = WS.write_store_json(roots["s2"])
    with open(os.path.join(roots["s2"], "store.json"), encoding="utf-8") as f:
        assert json.load(f) == doc
    with open(N.resolve(N.VOCABULARY_V2), "rb") as f:
        v2_bytes = hashlib.sha256(f.read()).hexdigest()
    assert doc["tier"] == "RELEASE"
    assert doc["names_sha256"] == V2.sha256() != N.STAGE1.sha256()
    assert doc["task_vocabulary_sha256"] == V2.vocabulary_sha256() == v2_bytes
    for name, s in (("weargait_pd", a), ("sixmwt_lifespan", b)):
        assert doc["sources"][name]["names_sha256"] == V2.sha256()
        assert doc["sources"][name]["task_vocabulary_sha256"] == v2_bytes
        assert s["tier"] == "RELEASE" and s["names"] == {"sha256": V2.sha256(), "tables": V2.to_dict()}
        assert s["task_vocabulary"]["sha256"] == v2_bytes and s["task_vocabulary"]["tasks"] == len(V2.tasks())
    # a run compares them with its config: the same tables open; other tables or another vocabulary are refused
    ws = WS.WindowStore(roots["s2"], names=V2)
    assert ws.names_sha256 == V2.sha256() and ws.vocabulary_sha256 == v2_bytes
    ws.close()
    with pytest.raises(ValueError, match="vocabulary"):
        WS.WindowStore(roots["s2"], names=N.STAGE1)
    with pytest.raises(ValueError, match="name tables"):
        WS.WindowStore(roots["s2"], names=replace(V2, layouts=V2.layouts + ("pads_wrists",)))
    with pytest.raises(ValueError, match="names"):
        WS.WindowStore(roots["s2"])                                      # a stage-2 root needs the run's tables
    with pytest.raises(ValueError, match="differs"):
        WS.WindowStore(roots["s2"], names=V2, vocabulary_sha256=N.STAGE1.vocabulary_sha256())
    # one root holds one set of name tables; a given vocabulary must be the tables'
    with pytest.raises(C.Refused, match="one set of name tables"):
        _s2_build("gait120", [_pid("gait120", 0)], names=N.STAGE1, index=_index(**{_pid("gait120", 0): "RELEASE"}))
    assert _no_source_written(roots["s2"], "gait120")
    with pytest.raises(ValueError, match="differs from the name tables"):
        _s2_build("weargait_pd", persons, names=V2, index=idx, vocabulary=N.VOCABULARY_V1)
    # the same source rebuilt under the same tables is replaced in place
    _s2_build("weargait_pd", persons, names=V2, index=idx, vocabulary=N.VOCABULARY_V2)
    assert WS.write_store_json(roots["s2"]) == doc
    # grown name tables (a source and a layout more) hash apart and build their own root
    g = _s2_build("weargait_pd", persons, names=GROWN, index=idx, out=str(tmp_path / "grown"))
    assert g["names"]["sha256"] == GROWN.sha256() != N.STAGE1.sha256()
    # store.json of a marked root refuses sources that disagree, and a source without its records
    with open(os.path.join(roots["s2"], "sixmwt_lifespan", "source.json"), encoding="utf-8") as f:
        s = json.load(f)
    path = os.path.join(roots["s2"], "sixmwt_lifespan", "source.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(s, names={"sha256": "0" * 64, "tables": {}}), f)
    with pytest.raises(ValueError, match="disagree on names_sha256"):
        WS.write_store_json(roots["s2"])
    s.pop("names")
    with open(os.path.join(roots["s2"], "sixmwt_lifespan", "source.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(s, f)
    with pytest.raises(ValueError, match="name"):
        WS.write_store_json(roots["s2"])


def test_build_writes_a_stage2_root_and_its_manifest(roots, monkeypatch):
    """build() with tier and names: the root of the tier's variable, every source under the tables, store.json."""
    persons = {src: [_pid(src, 0)] for src in ("weargait_pd", "sixmwt_lifespan")}
    idx = _index(**{p[0]: "RELEASE" for p in persons.values()})
    monkeypatch.setattr(S, "folds", lambda **kw: pd.DataFrame(
        {"source": list(persons), "person_id": [p[0] for p in persons.values()], "fold": ["train"] * 2}))
    monkeypatch.setattr(S, "paired", lambda source, **kw: _records(source, persons[source])[0])
    monkeypatch.setattr(WS, "attach_raw_root", lambda pr: pr)
    out = WS.build(sources=list(persons), tier="RELEASE", names=N.STAGE1, index=idx)
    assert set(out) == set(persons)
    with open(os.path.join(roots["s2"], "store.json"), encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["tier"] == "RELEASE" and doc["names_sha256"] == N.STAGE1.sha256()
    assert doc["task_vocabulary_sha256"] == N.STAGE1.vocabulary_sha256() == N.VOCABULARY_V1_SHA256
    assert not os.path.exists(roots["stage1"]) and not os.path.exists(roots["internal"])


# ---------------------------------------------------------------- the real stage-1 root
@pytest.mark.skipif(not HAVE_REAL, reason="the stage-1 window store is not built")
def test_the_real_stage1_root_reads_release_and_takes_no_stage2_build():
    before = _files_listing(REAL_ROOT)
    assert WS.read_marker(REAL_ROOT) is None and WS.root_tier(REAL_ROOT) == "RELEASE"
    with pytest.raises(C.Refused, match="stage-1"):
        WS.assert_stage2_root(REAL_ROOT, "RELEASE")
    with pytest.raises(C.Refused):
        WS.assert_stage2_root(REAL_ROOT, "INTERNAL")
    with pytest.raises(C.Refused, match="refused by a run of tier INTERNAL"):
        WS.WindowStore(REAL_ROOT, tier="INTERNAL")
    ws = WS.WindowStore(REAL_ROOT, names=N.STAGE1)
    assert ws.tier == "RELEASE" and len(ws) > 0 and ws.names_sha256 == N.STAGE1.sha256()
    ws.close()
    # the stage-1 replay of a stage-2 run opens it under names.STAGE1, never under the run's grown tables or vocabulary
    with pytest.raises(ValueError, match="vocabulary"):
        WS.WindowStore(REAL_ROOT, names=V2)
    with pytest.raises(ValueError, match="name tables"):
        WS.WindowStore(REAL_ROOT, names=GROWN)
    with open(os.path.join(REAL_ROOT, "store.json"), encoding="utf-8") as f:
        doc = json.load(f)
    assert not {"tier", "names_sha256", "task_vocabulary_sha256"} & set(doc)
    assert _files_listing(REAL_ROOT) == before


def _files_listing(root):
    """(path, size, mtime_ns) of every file under root, no content read."""
    out = []
    for d, _, fs in os.walk(root):
        for f in fs:
            st = os.stat(os.path.join(d, f))
            out.append((os.path.relpath(os.path.join(d, f), root), st.st_size, st.st_mtime_ns))
    return sorted(out)

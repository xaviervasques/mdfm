"""The open body layer of the model track (plan docs/MODEL_OPEN_PORT_PLAN.md, step M2): the body-neutral joint table,
the rest skeleton on the synthetic patient's adapter, the P3 basis, the phenotype space, its prior and head, the
selector (the SMPL+H body refuses since plan decision P10) and the open body's licence record."""
import os

import numpy as np
import pytest
import torch

from mdfm.body import backend as BK
from mdfm.body import joints as JT
from mdfm.body import openbody as BO

anny = pytest.importorskip("anny")
needs_basis = pytest.mark.skipif(not os.path.exists(BO.BASIS_JSON), reason="scripts/build_open_rest_basis.py not run")


def test_the_joint_table_is_body_neutral():
    from mdfm.synth import openbody as OB
    assert tuple(JT.BODY_JOINTS) == tuple(OB.BODY_JOINTS) and tuple(JT.PARENTS) == tuple(OB.PARENTS22)
    assert JT.N_BODY == OB.N_BODY == 22
    assert BO.check_joint_table()
    from mdfm.body import kinematics, trajectory
    assert kinematics.PARENTS is JT.PARENTS and trajectory.fk is JT.fk


def test_rest_joints22_is_the_adapters_rest():
    from mdfm.synth import openbody as OB
    phen = OB.Phenotype(gender=0.3, age=0.8, muscle=0.4, weight=0.6, height=0.7, proportions=0.2)
    r = BO.rest_joints22(phen)
    ref = OB.OpenBody(phen).rest_joints()
    assert r.shape == (22, 3) and torch.equal(r, ref)
    # dict, array and batch inputs give the same rest
    assert torch.equal(BO.rest_joints22(phen.as_dict()), r)
    b = BO.rest_joints22(np.stack([BO.phenotype_array(phen)] * 2))
    assert b.shape == (2, 22, 3) and torch.equal(b[1], r)
    # the program's fk on this rest gives the adapter's posed joints
    R = torch.eye(3, dtype=torch.float64).expand(1, 22, 3, 3).clone()
    R[0, 18] = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64)
    p, _ = JT.fk(R, torch.zeros(1, 3, dtype=torch.float64), r)
    ob = OB.OpenBody(phen)
    pj, _ = ob.pose(R, torch.zeros(1, 3, dtype=torch.float64), vertices=False)
    assert torch.allclose(p, pj[:, :22], atol=1e-12)


def test_the_phenotype_latent_round_trips_inside_the_domain():
    u = torch.randn(50, BO.N_PHENO, dtype=torch.float64)
    p = BO.to_phenotype(u)
    lo = torch.tensor([BO.DOMAIN[k][0] for k in BO.PHENOTYPE_KEYS], dtype=torch.float64)
    assert bool((p > lo).all() and (p < 1).all())
    assert torch.allclose(BO.to_latent(p), u, atol=1e-8)
    with pytest.raises(ValueError):
        BO.to_latent(torch.tensor([0.5, 0.2, 0.5, 0.5, 0.5, 0.5]))      # age below AGE_MIN


def test_the_basis_interpolates_its_nodes_and_is_differentiable():
    knots = {k: (BO.DOMAIN[k][0], BO.DOMAIN[k][1]) for k in BO.PHENOTYPE_KEYS}
    vals = torch.randn(*(2,) * BO.N_PHENO, 22, 3, dtype=torch.float64)
    b = BO.RestBasis(knots, vals, torch.float64)
    nodes = BO.grid_nodes(knots)
    assert torch.allclose(b.rest(torch.as_tensor(nodes)), vals.reshape(-1, 22, 3))
    p = torch.tensor([[0.3, 0.7, 0.2, 0.9, 0.5, 0.1]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: b.rest(x), (p,))


@needs_basis
def test_the_built_basis_and_its_p3_record():
    import json
    with open(BO.BASIS_JSON, encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["values_sha256"] == BO.file_sha256(BO.BASIS_VALUES) and rec["node_reproduction_max_abs_m"] < 1e-9
    assert rec["joint_map_sha256"] == BO.joint_map_sha256()
    assert rec["p3_decision"] == ("basis" if rec["held_out"]["max_joint_error_m"] < BO.BASIS_TOL_M else "anny_forward")
    if rec["p3_decision"] == "basis":
        bank = BO.OpenSkeletonBank(torch.float64)
        assert len(bank.state_dict()) == 0
        phen = np.array([0.4, 0.75, 0.3, 0.55, 0.6, 0.45])
        err = (bank.rest(torch.as_tensor(phen)[None])[0] - BO.rest_joints22(phen)).norm(dim=-1).max()
        assert float(err) < BO.BASIS_TOL_M
    else:
        with pytest.raises(BO.OpenBodyError):
            BO.load_basis()


def test_the_phenotype_prior_and_head():
    from mdfm.model.posterior import PhenotypeHead
    from mdfm.model.prior import PhenotypePrior
    pr = PhenotypePrior()
    assert tuple(pr.mean.shape) == (3, 6) and pr.k == 6
    gi = BO.PHENOTYPE_KEYS.index("gender")
    g = BO.to_phenotype(pr.mean.double())[:, gi]
    assert float(g[0]) > 0.8 and float(g[1]) < 0.2 and abs(float(g[2]) - 0.5) < 1e-9   # female, male, unknown
    u = pr.sample(torch.tensor([0, 1, 2]), n=4)
    assert tuple(u.shape) == (4, 3, 6)
    lp = pr.log_prob(u[0], torch.tensor([0, 1, 2]))
    assert lp.shape == (3,) and torch.isfinite(lp).all()
    assert torch.allclose(pr.kl(pr.mean, torch.log(torch.diagonal(pr.cov, dim1=-2, dim2=-1)), torch.arange(3)),
                          torch.zeros(3), atol=1e-5)
    fit = PhenotypePrior.fit(torch.randn(40, 6), torch.tensor([0] * 20 + [1] * 15 + [2] * 5))
    assert tuple(fit.cov.shape) == (3, 6, 6)
    head = PhenotypeHead(16, mu0=pr.mean[2], logvar0=pr.logvar0(2))
    mu, lv = head(torch.zeros(5, 16))
    assert tuple(mu.shape) == (5, 6) and torch.allclose(mu[0], pr.mean[2], atol=1e-6)


def test_smplh_refused_whatever_the_flag(monkeypatch):
    from mdfm.synth import openbody as OB
    assert BK.REFERENCE_ENV == OB.REFERENCE_ENV
    monkeypatch.delenv(BK.REFERENCE_ENV, raising=False)
    monkeypatch.delenv(BK.MODEL_BODY_ENV, raising=False)
    assert BK.model_body() == BK.OPEN and BK.shape_dim() == BO.N_PHENO
    with pytest.raises(BK.ReferenceRefused):
        BK.model_body(BK.SMPLH)
    with pytest.raises(BK.ReferenceRefused):
        BK.skeleton_bank(BK.SMPLH)
    monkeypatch.setenv(BK.MODEL_BODY_ENV, BK.SMPLH)
    with pytest.raises(BK.ReferenceRefused):
        BK.model_body()
    from mdfm.model import mfm as M
    assert not hasattr(M, "smplh_arrays")
    monkeypatch.setenv(BK.REFERENCE_ENV, "1")              # the former reference flag opens nothing (plan decision P10)
    with pytest.raises(BK.ReferenceRefused):
        BK.model_body()
    with pytest.raises(BK.ReferenceRefused):
        BK.shape_dim(BK.SMPLH)
    with pytest.raises(ValueError):
        BK.model_body("smplx")


def test_the_licence_record_matches_the_audit():
    rec = BO.licence_record()
    assert rec["backend"] == "anny" and rec["topology"] == rec["rig"] == "anny" and rec["data_version"] == 14
    assert len(rec["licences_sha256"]) == 3 and BO.check_licence(rec) == []
    assert BO.check_licence(dict(rec, anny_version="0.7.0"))
    assert BO.check_licence(dict(rec, joint_map_sha256="0" * 64))

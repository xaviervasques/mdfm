"""The model track's body selector (plan docs/MODEL_OPEN_PORT_PLAN.md step M2; the synthetic patient's design D12).

The open body (mdfm/body/openbody.py, Anny) is the only body. The SMPL+H body of v1 (mdfm/body/smplh.py) left the
working tree with plan decision P10 (2026-11-25): v1 stays reproducible from git history and its checkpoints. Its name
SMPLH stays, the body that the v1 configurations and checkpoints name (model.overrides.body absent, MFMConfig.body
'smplh'), so that a request for it refuses with that reason (ReferenceRefused) rather than as an unknown name.
MDFM_MODEL_BODY names the body ('open', the default). MDFM_SMPLH_REFERENCE (REFERENCE_ENV), the former reference
flag of both tracks, opens nothing any more.
"""
import os

OPEN = "open"
SMPLH = "smplh"                            # the v1 body's name (module docstring): refused
BODIES = (OPEN,)
MODEL_BODY_ENV = "MDFM_MODEL_BODY"
REFERENCE_ENV = "MDFM_SMPLH_REFERENCE"     # equal to mdfm.synth.openbody.REFERENCE_ENV (tests/test_body_open.py)
REMOVED = "left the working tree with plan decision P10 (v1 stays reproducible from git history and its checkpoints)"


class ReferenceRefused(RuntimeError):
    """The SMPL+H body asked: its code left the working tree (plan decision P10)."""


def refuse_smplh(what):
    """Raise ReferenceRefused for `what`, which needs the SMPL+H body (module docstring)."""
    raise ReferenceRefused(f"{what} needs the SMPL+H body of v1, whose code {REMOVED}")


def model_body(name=None):
    """'open' (the default); name None reads MDFM_MODEL_BODY. 'smplh' raises ReferenceRefused, another name
    ValueError."""
    name = name or os.environ.get(MODEL_BODY_ENV) or OPEN
    if name == SMPLH:
        refuse_smplh("the SMPL+H body")
    if name not in BODIES:
        raise ValueError(f"body {name!r}, expected one of {BODIES}")
    return name


def shape_dim(name=None):
    """Size of the shape vector of the body: 6 phenotype values."""
    model_body(name)
    from .openbody import N_PHENO
    return N_PHENO


def skeleton_bank(name=None, dtype=None):
    """The rest skeleton bank of the body: openbody.OpenSkeletonBank (rest(phenotype (B, 6)))."""
    import torch
    dtype = torch.float32 if dtype is None else dtype
    model_body(name)
    from .openbody import OpenSkeletonBank
    return OpenSkeletonBank(dtype)

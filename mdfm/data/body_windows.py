"""BodyWindows: the windows of bodies a body store serves to the synthetic factory and the mixture sampler.

Moved here on 2026-11-25 from mdfm/data/body_store.py (the v1 AMASS body store), which left the working tree with
plan decision P10 (docs/MODEL_OPEN_PORT_PLAN.md); the open body store (mdfm/data/open_body_store.OpenTrainStore) and
the synthetic patient (mdfm/synth/body.to_windows) build it. The fields, their order and their dtypes are those of
the v1 class.
"""
from typing import NamedTuple

import numpy as np
import torch


class BodyWindows(NamedTuple):
    """n windows of K knots in the window frame: rot6d (n, K, 22, 6) and transl (n, K, 3) m float32,
    contact (n, K, 2) bool [left, right], valid (n, K) bool (a take shorter than the window is masked
    after its last knot, which is held, never padded with motion), lengths (n,) int64 valid knots,
    betas (n, S) float32 (the shape vector of the store's body: the open store's phenotype latent, S = 6),
    gender (n,) int64 (the sex code), person (n,) numpy str, task (n,) int64, take (n,) int64 row of the
    store's takes, start (n,) int64 first knot in the take."""
    rot6d: torch.Tensor
    transl: torch.Tensor
    contact: torch.Tensor
    valid: torch.Tensor
    lengths: torch.Tensor
    betas: torch.Tensor
    gender: torch.Tensor
    person: np.ndarray
    task: torch.Tensor
    take: torch.Tensor
    start: torch.Tensor

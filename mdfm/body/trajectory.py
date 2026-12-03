"""A body trajectory q(t) on the 100 Hz clock, with exact time derivatives at any timestamp.

q(t) holds the root translation and the 22 joint rotations in 6D form (design section 1).
Rotations are interpolated in 6D and projected back by Gram-Schmidt, translations by cubic
Hermite. Joint and sensor-point positions, velocities and accelerations, global rotations,
angular velocities and angular accelerations come from forward-mode differentiation of the
forward kinematics with respect to time (torch.func.jvp), so every kernel sees the
derivatives of the same interpolant. The subject's rest joints are given once and shared by every
timestamp and every kernel. (The betas path, rest joints computed from the 16 betas of an SMPL+H body's
joint-space basis, left with mdfm/body/smplh.py: plan decision P10.)
"""
import torch
from torch.func import jvp

from .hermite import hermite
from .rotations import rot6d_to_matrix, vee
from .joints import N_BODY, fk


def second_order(f, t):
    """Values, first and second time derivatives of f(t) (a tensor or a tuple of tensors) at
    times t (N,), from one evaluation of f under two nested forward-mode jvp."""
    ones = torch.ones_like(t)

    def df(tt):
        return jvp(f, (tt,), (ones,))

    (y, dy), (_, d2y) = jvp(df, (t,), (ones,))
    return y, dy, d2y


class BodyTrajectory:
    def __init__(self, body, rot6d, transl, betas, rate=100.0, t0=0.0, rest=None):
        """body: kept as given (not read); rot6d (T, 22, 6); transl (T, 3) m; betas: kept as given (not read);
        rest (22, 3) m, the subject's rest joints (the skeleton bank's rest; cast to the dtype of rot6d), required.
        Other shapes raise ValueError."""
        self.body, self.rot6d, self.transl, self.betas = body, rot6d, transl, betas
        self.rate, self.t0 = rate, t0
        # one subject: a (1, 22, 3) bank row would broadcast through fk and break the per-subject site table
        if rest is None:
            raise ValueError("rest joints (22, 3) are required (the betas path of the SMPL+H body left with plan "
                             "decision P10)")
        if tuple(rest.shape) != (N_BODY, 3):
            raise ValueError(f"rest joints must be (22, 3) for one subject, got {tuple(rest.shape)}")
        self._rest = rest.to(rot6d.dtype)

    @property
    def rest(self):
        """Rest joints (22, 3) m of the subject in the dtype of rot6d, as given."""
        return self._rest

    def pose_at(self, t):
        """t (N,) -> joint positions (N, 22, 3), global rotations (N, 22, 3, 3)."""
        r6 = hermite(self.rot6d, t, self.rate, self.t0)
        tr = hermite(self.transl, t, self.rate, self.t0)
        return fk(rot6d_to_matrix(r6), tr, self.rest)

    def point_at(self, t, joint, offset):
        """Position (N, 3) and rotation (N, 3, 3) of a point rigidly attached to a joint's
        segment, at offset (3,) in that segment's frame."""
        pos, rot = self.pose_at(t)
        return pos[:, joint] + (rot[:, joint] @ offset[:, None])[..., 0], rot[:, joint]

    def point_kinematics(self, t, joint, offset):
        """Position, velocity, acceleration (N, 3), rotation (N, 3, 3), world angular velocity
        and world angular acceleration (N, 3) of the attached point, at times t (N,)."""
        (p, R), (v, Rdot), (a, Rddot) = second_order(lambda tt: self.point_at(tt, joint, offset), t)
        # world angular velocity: skew(w) = Rdot R^T; angular acceleration from its derivative
        w = vee(Rdot @ R.transpose(-1, -2))
        wdot = vee(Rddot @ R.transpose(-1, -2) + Rdot @ Rdot.transpose(-1, -2))
        return p, v, a, R, w, wdot

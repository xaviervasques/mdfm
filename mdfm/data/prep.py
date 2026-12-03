"""From native motion to the 100 Hz body clock (design section 1).

Differentiating mocap fits twice amplifies their frame-to-frame jitter (at 120 Hz, 1 mm of
jitter becomes tens of m/s^2), so virtual sensors are rendered from a low-passed body:
rotations in 6D form and the root translation are filtered with a zero-phase Butterworth
filter (default 12 Hz, the usual cutoff for gait kinematics, D. A. Winter, Biomechanics and
Motor Control of Human Movement), then resampled onto the 100 Hz clock by cubic Hermite.
The cutoff is a nuisance parameter of the synthetic factory, recorded with every render.

lowpass is the filter; the AMASS path that used it on native AMASS sequences (amass_to_body_clock, the SMPL+H body's
rest pelvis for the y-up translation) left with the AMASS modules (plan decision P10, 2026-11-25).
"""
from scipy.signal import butter, filtfilt


def lowpass(x, fps, cutoff, order=4):
    """Zero-phase Butterworth low-pass along axis 0; returned unchanged if too short."""
    if cutoff is None or cutoff >= fps / 2 or x.shape[0] < 3 * (order + 1) * 3:
        return x
    b, a = butter(order, cutoff / (fps / 2))
    return filtfilt(b, a, x, axis=0)


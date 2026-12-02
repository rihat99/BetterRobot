"""SO(3) group operations on `(..., 4)` unit quaternions.

A quaternion is `[qx, qy, qz, qw]`, scalar last. Tangents are `(..., 3)` rotation
vectors `[wx, wy, wz]` (axis times angle, radians). `compose(a, b)` equals the matrix
product `R_a @ R_b`, and `inverse(q)` is the conjugate. `exp` maps a rotation vector to
a quaternion and `log` returns the rotation vector with angle in `[0, pi]`. `q` and
`-q` give the same `log`. Euler helpers use `Rz(yaw) @ Ry(pitch) @ Rx(roll)` with input
`[roll, pitch, yaw]`. Leading batch axes broadcast, and dtype and device are preserved.
"""

from __future__ import annotations

import math

import torch

from .checks import check_tensor, check_tensors


# Below these cutoffs on theta squared, exp uses two-term series whose first dropped
# term stays below the dtype's rounding. Above them the closed forms are exact in
# value; their second derivatives lose about eps / theta.
_TAYLOR_THETA2_FP32 = 1e-5
_TAYLOR_THETA2_FP64 = 1e-8
# log uses its series below these cutoffs on tan²(theta / 2), about s² with
# s = sin(theta / 2), where the series' first dropped term in the second derivative
# (about 3.6 s³) meets the closed form's rounding there (about eps / s).
_LOG_SERIES_FP32 = 2e-4
_LOG_SERIES_FP64 = 1e-8


def _taylor_theta2(dtype: torch.dtype) -> float:
    """Return the small-angle `theta²` cutoff for `dtype`.

    The dtype branch is static under `torch.compile`. Lower-precision floating dtypes
    use the fp32 cutoff rather than the fp64 one.
    """
    return _TAYLOR_THETA2_FP64 if dtype == torch.float64 else _TAYLOR_THETA2_FP32


def compose_raw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute `compose` without input checks, for checked inputs.

    It is the Hamilton product.

    Args:
        a: (..., 4) left quaternion.
        b: (..., 4) right quaternion, applied first.

    Returns:
        (..., 4) product quaternion.
    """
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    qx = aw * bx + ax * bw + ay * bz - az * by
    qy = aw * by - ax * bz + ay * bw + az * bx
    qz = aw * bz + ax * by - ay * bx + az * bw
    qw = aw * bw - ax * bx - ay * by - az * bz
    return torch.stack([qx, qy, qz, qw], dim=-1)


def to_matrix_raw(q: torch.Tensor) -> torch.Tensor:
    """Compute `to_matrix` without input checks, for checked inputs.

    Args:
        q: (..., 4) unit quaternions.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    qx, qy, qz, qw = q.unbind(-1)
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return torch.stack(
        [
            torch.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], dim=-1),
            torch.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], dim=-1),
            torch.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


def from_matrix_raw(R: torch.Tensor) -> torch.Tensor:
    """Compute `from_matrix` without input checks, for checked inputs.

    Shepperd 1978: every row of `4 q qᵀ` is linear in `R`, and row `k` is `4 q_k q`.
    The row of `qw` when `trace > 0`, else of the component of the largest diagonal
    entry (the last of equal ones), divided by its norm (at least 1) is `q` with that
    component positive, free of cancellation as `qw → 0`. It takes one gather and is
    differentiable.

    Args:
        R: (..., 3, 3) rotation matrices.

    Returns:
        (..., 4) unit quaternions.
    """
    diagonal = R.diagonal(dim1=-2, dim2=-1)  # (..., 3)
    trace = diagonal.sum(-1, keepdim=True)
    eye = torch.eye(3, dtype=R.dtype, device=R.device)

    # 4 q_xyz q_xyzᵀ = R + Rᵀ + (1 - trace) I, 4 qw q_xyz = vee(R - Rᵀ) and
    # 4 qw² = 1 + trace.
    transpose = R.mT
    block = R + transpose + (1.0 - trace).unsqueeze(-1) * eye
    # The (..., 9) skew part, whose entries (2, 1), (0, 2), (1, 0) are 7, 2, 3.
    skew = (R - transpose).flatten(-2)
    axial = torch.stack([skew[..., 7], skew[..., 2], skew[..., 3]], dim=-1)
    # The (..., 4, 4) rows 4 q qᵀ. Kept as one statement, so the (..., 3, 4) and
    # (..., 1, 4) partial rows are freed once concatenated.
    rows = torch.cat(
        [
            torch.cat([block, axial.unsqueeze(-1)], dim=-1),
            torch.cat([axial, 1.0 + trace], dim=-1).unsqueeze(-2),
        ],
        dim=-2,
    )

    # argmax returns the first of equal entries; flipped, the last, which the sign rule
    # above asks for. The (..., 1) index is one statement, so the trace test and the
    # argmax are freed once it is built.
    index = torch.where(trace > 0, 3, 2 - diagonal.flip(-1).argmax(-1, keepdim=True))
    row_index = index.unsqueeze(-1).expand(*index.shape, 4)
    row = rows.gather(-2, row_index).squeeze(-2)
    return row / row.norm(dim=-1, keepdim=True)


def identity(
    *,
    batch_shape: tuple[int, ...] = (),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the SO3 identity quaternion.

    Args:
        batch_shape: Leading axes of the result.
        device: Device of the result.
        dtype: Dtype of the result.

    Returns:
        (*batch_shape, 4) identity quaternions.
    """
    out = torch.zeros((*batch_shape, 4), device=device, dtype=dtype)
    # A stored Python number would be read back with .item() on CUDA.
    out[..., 3].fill_(1.0)
    return out


def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose two SO3 rotations, `R_a @ R_b`.

    Args:
        a: (..., 4) left quaternion.
        b: (..., 4) right quaternion, applied first.

    Returns:
        (..., 4) product quaternion.
    """
    check_tensors(a=(a, (4,)), b=(b, (4,)))
    return compose_raw(a, b)


def inverse(q: torch.Tensor) -> torch.Tensor:
    """Invert an SO3 rotation, the conjugate of a unit quaternion.

    Args:
        q: (..., 4) unit quaternions.

    Returns:
        (..., 4) inverse quaternions.
    """
    check_tensor("q", q, shape=(4,))
    return inverse_raw(q)


def inverse_raw(q: torch.Tensor) -> torch.Tensor:
    """Compute `inverse` without input checks, for checked inputs.

    Args:
        q: (..., 4) unit quaternions.

    Returns:
        (..., 4) inverse quaternions.
    """
    return torch.cat([-q[..., :3], q[..., 3:]], dim=-1)


def log(q: torch.Tensor) -> torch.Tensor:
    """Map an SO3 rotation to its so3 tangent.

    A `q` of norm `r >= 1e-6` gives the log of `q / r` to rounding: the switch to the
    series depends on the angle only. The zero quaternion gives zero.

    Args:
        q: (..., 4) quaternions.

    Returns:
        (..., 3) rotation vectors.
    """
    check_tensor("q", q, shape=(4,))
    return log_raw(q)


def log_raw(q: torch.Tensor) -> torch.Tensor:
    """Compute `log` without input checks, for checked inputs.

    Args:
        q: (..., 4) quaternions.

    Returns:
        (..., 3) rotation vectors.
    """
    q = torch.where(q[..., 3:4] < 0, -q, q)
    qxyz = q[..., :3]
    qw = q[..., 3:4]
    sin_half2 = (qxyz * qxyz).sum(dim=-1, keepdim=True)

    # The series below tan²(theta / 2) = sin_half2 / qw² of the cutoff, whatever the
    # norm of q; the zero quaternion (0 <= 0) takes it. The full branch sees
    # sin_half2 = 1 there, a Python 1.0 in place of ones_like: one operator less.
    cutoff = _LOG_SERIES_FP64 if q.dtype == torch.float64 else _LOG_SERIES_FP32
    use_taylor = torch.addcmul(sin_half2, qw, qw, value=-cutoff) <= 0
    sin_half = torch.where(use_taylor, 1.0, sin_half2).sqrt()

    theta = 2.0 * torch.atan2(sin_half, qw)
    factor_full = theta / sin_half

    # The full branch is 2 atan(s / qw) / s with s = |qxyz|; its series in s / qw is
    # 2 / (qw + s² / (3 qw)) up to O((s / qw)⁴). Both formulas are unchanged when q is
    # scaled, so the branches agree in value and in each partial derivative at the
    # cutoff, also for a q of norm not exactly 1. The clamp keeps the zero quaternion
    # (padding, a zeroed buffer) at a zero log with a finite gradient; it changes no q
    # of squared norm above 1e-30.
    factor_taylor = (
        6.0 * qw / torch.addcmul(sin_half2, qw, qw, value=3.0).clamp(min=1e-30)
    )
    factor = torch.where(use_taylor, factor_taylor, factor_full)
    return factor * qxyz


def exp(w: torch.Tensor) -> torch.Tensor:
    """Map an so3 tangent to its SO3 rotation.

    Args:
        w: (..., 3) rotation vectors.

    Returns:
        (..., 4) unit quaternions.
    """
    check_tensor("w", w, shape=(3,))
    return exp_raw(w)


def exp_raw(w: torch.Tensor) -> torch.Tensor:
    """Compute `exp` without input checks, for checked inputs.

    Args:
        w: (..., 3) rotation vectors.

    Returns:
        (..., 4) unit quaternions.
    """
    # The full branch sees theta² = 1 inside the Taylor region, so its gradient stays
    # finite at w = 0.
    theta2 = (w * w).sum(dim=-1, keepdim=True)
    use_taylor = theta2 < _taylor_theta2(w.dtype)
    theta2_safe = torch.where(use_taylor, torch.ones_like(theta2), theta2)
    theta = theta2_safe.sqrt()
    half = theta / 2.0

    sin_half_over_theta_full = torch.sin(half) / theta.clamp(min=1e-30)
    sin_half_over_theta_taylor = 0.5 - theta2 / 48.0
    sin_half_over_theta = torch.where(
        use_taylor, sin_half_over_theta_taylor, sin_half_over_theta_full
    )
    qxyz = sin_half_over_theta * w
    qw = torch.where(use_taylor, 1.0 - theta2 / 8.0, torch.cos(half))
    return torch.cat([qxyz, qw], dim=-1)


def act(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Rotate a point by a quaternion.

    Args:
        q: (..., 4) unit quaternions.
        p: (..., 3) points.

    Returns:
        (..., 3) rotated points.
    """
    check_tensors(q=(q, (4,)), p=(p, (3,)))
    return act_raw(q, p)


def act_raw(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Compute `act` without input checks, for checked inputs.

    Args:
        q: (..., 4) unit quaternions.
        p: (..., 3) points.

    Returns:
        (..., 3) rotated points.
    """
    qxyz = q[..., :3]
    qw = q[..., 3:4]
    qxyz_b, p_b = torch.broadcast_tensors(qxyz, p)
    qw_b = qw.expand(p_b.shape[:-1] + (1,))
    cross1 = torch.linalg.cross(qxyz_b, p_b, dim=-1) + qw_b * p_b
    return p_b + 2.0 * torch.linalg.cross(qxyz_b, cross1, dim=-1)


def from_matrix(R: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix to a unit quaternion.

    Args:
        R: (..., 3, 3) rotation matrices.

    Returns:
        (..., 4) unit quaternions.
    """
    check_tensor("R", R, shape=(3, 3))
    return from_matrix_raw(R)


def to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert a unit quaternion to a rotation matrix.

    Args:
        q: (..., 4) unit quaternions.

    Returns:
        (..., 3, 3) rotation matrices.
    """
    check_tensor("q", q, shape=(4,))
    return to_matrix_raw(q)


def from_euler(euler: torch.Tensor) -> torch.Tensor:
    """Convert extrinsic XYZ Euler angles to a unit quaternion.

    The rotations are active and extrinsic XYZ (equivalently intrinsic ZYX), so the
    resulting matrix is `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. This is the fixed library
    convention, and the function deliberately does not accept other axis orders. See
    `to_euler` for the inverse and its gimbal-lock behaviour.

    Args:
        euler: (..., 3) angles `[roll, pitch, yaw]` in radians.

    Returns:
        (..., 4) scalar-last quaternions `[qx, qy, qz, qw]`.
    """
    check_tensor("euler", euler, shape=(3,))

    half = euler * torch.full_like(euler, 0.5)
    roll, pitch, yaw = half.unbind(dim=-1)
    sr, cr = torch.sin(roll), torch.cos(roll)
    sp, cp = torch.sin(pitch), torch.cos(pitch)
    sy, cy = torch.sin(yaw), torch.cos(yaw)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return torch.stack((qx, qy, qz, qw), dim=-1)


def to_euler(q: torch.Tensor) -> torch.Tensor:
    """Convert a unit quaternion to extrinsic XYZ Euler angles.

    The convention is the active one of `from_euler`: `Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
    The principal branch has roll and yaw in `[-pi, pi]` and pitch in `[-pi/2, pi/2]`.
    At pitch `+/- pi/2` (gimbal lock) roll and yaw are not individually identifiable.
    There the result has yaw `0`, pitch exactly `+/- pi/2` and the combined angle in
    roll, so the round trip through `from_euler` is exact.

    Args:
        q: (..., 4) unit quaternions.

    Returns:
        (..., 3) angles `(roll, pitch, yaw)` in radians.
    """
    check_tensor("q", q, shape=(4,))

    q = normalize_raw(q)
    qx, qy, qz, qw = q.unbind(dim=-1)
    sin_pitch = 2.0 * (qw * qy - qz * qx)
    roll_sin = 2.0 * (qw * qx + qy * qz)
    roll_cos = 1.0 - 2.0 * (qx.square() + qy.square())

    # The regular formulas read atan2(~0, ~0) when cos(pitch) = hypot(roll_sin,
    # roll_cos) is rounding-sized; the band is set in angle (sqrt(eps) rad) because a
    # sine band of a few ulps is ~1e-3 rad in float32. Masked inputs keep both branches'
    # gradients finite (C-DIFF-3) and leave every other input bit-identical.
    lock = torch.hypot(roll_sin, roll_cos) < math.sqrt(torch.finfo(q.dtype).eps)
    zero, one = torch.zeros_like(qx), torch.ones_like(qx)

    roll = torch.atan2(
        torch.where(lock, zero, roll_sin), torch.where(lock, one, roll_cos)
    )
    pitch = torch.asin(torch.where(lock, zero, sin_pitch).clamp(-1.0, 1.0))
    yaw = torch.atan2(
        torch.where(lock, zero, 2.0 * (qw * qz + qx * qy)),
        torch.where(lock, one, 1.0 - 2.0 * (qy.square() + qz.square())),
    )

    # At the lock q = +/-(qy(+/-pi/2) * qx(roll - +/-yaw)), so tan(combined / 2) =
    # qx / qw for both signs.
    lock_qx, lock_qw = torch.where(lock, qx, zero), torch.where(lock, qw, one)
    lock_roll = torch.atan2(
        2.0 * lock_qx * lock_qw, lock_qw.square() - lock_qx.square()
    )
    roll = torch.where(lock, lock_roll, roll)
    # Kept as one statement, so the (...,) locked pitch is freed once selected.
    pitch = torch.where(
        lock, torch.copysign(torch.full_like(pitch, math.pi / 2), sin_pitch), pitch
    )
    return torch.stack((roll, pitch, yaw), dim=-1)


def from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Build a unit quaternion from an axis and an angle.

    Args:
        axis: (..., 3) unit axes.
        angle: (...) angles.

    Returns:
        (..., 4) unit quaternions.
    """
    check_tensors(axis=(axis, (3,)), angle=(angle, ()))
    return from_axis_angle_raw(axis, angle)


def from_axis_angle_raw(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Compute `from_axis_angle` without input checks, for checked inputs.

    Args:
        axis: (..., 3) unit axes.
        angle: (...) angles.

    Returns:
        (..., 4) unit quaternions.
    """
    # Python `2.0` promotes a forward-mode fp32 tangent to fp64 on Torch 2.13,
    # producing mixed dual tensors in FK under `jacfwd`.
    half = angle * torch.full_like(angle, 0.5)
    sin_h = torch.sin(half)
    cos_h = torch.cos(half)
    qxyz = sin_h.unsqueeze(-1) * axis
    # The batch of axis and angle together.
    qw = cos_h.unsqueeze(-1).expand(*qxyz.shape[:-1], 1)
    return torch.cat([qxyz, qw], dim=-1)


def normalize(q: torch.Tensor) -> torch.Tensor:
    """Re-normalize a quaternion to unit length.

    Args:
        q: (..., 4) quaternions.

    Returns:
        (..., 4) unit quaternions.
    """
    check_tensor("q", q, shape=(4,))
    return normalize_raw(q)


def normalize_raw(q: torch.Tensor) -> torch.Tensor:
    """Compute `normalize` without input checks, for checked inputs.

    Args:
        q: (..., 4) quaternions.

    Returns:
        (..., 4) unit quaternions.
    """
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def slerp(
    q1: torch.Tensor,
    q2: torch.Tensor,
    t: torch.Tensor | float,
) -> torch.Tensor:
    """Interpolate two SO3 rotations by spherical linear interpolation.

    This is classical quaternion SLERP along the shortest arc. It falls back to
    normalized LERP when the two quaternions are nearly parallel, to avoid a
    `0/sin(0)` division. A `t` outside `[0, 1]` extrapolates along the geodesic.

    Args:
        q1: (..., 4) start quaternion.
        q2: (..., 4) end quaternion.
        t: (...) interpolation parameter, a scalar or a tensor, broadcast against the
            leading batch of `q1` and `q2`.

    Returns:
        (..., 4) interpolated unit quaternions.
    """
    tensors: dict[str, tuple[object, tuple[int, ...]]] = {
        "q1": (q1, (4,)),
        "q2": (q2, (4,)),
    }
    if isinstance(t, torch.Tensor):
        tensors["t"] = (t, ())
    check_tensors(**tensors)

    # t has no event axis: give it one, (..., 1).
    t = torch.as_tensor(t, dtype=q1.dtype, device=q1.device).unsqueeze(-1)

    dot = (q1 * q2).sum(dim=-1, keepdim=True)
    q2 = torch.where(dot < 0, -q2, q2)
    dot = dot.abs()

    # Clamp before acos so the backward through the unselected branch stays finite.
    dot_safe = dot.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(dot_safe)
    sin_theta = torch.sin(theta).clamp(min=1e-10)

    w1_slerp = torch.sin((1.0 - t) * theta) / sin_theta
    w2_slerp = torch.sin(t * theta) / sin_theta
    w1_lerp = 1.0 - t
    w2_lerp = t

    near_parallel = dot > 1.0 - 1e-6
    w1 = torch.where(near_parallel, w1_lerp, w1_slerp)
    w2 = torch.where(near_parallel, w2_lerp, w2_slerp)

    out = w1 * q1 + w2 * q2
    return normalize_raw(out)


__all__ = [
    "act",
    "compose",
    "exp",
    "from_axis_angle",
    "from_euler",
    "from_matrix",
    "identity",
    "inverse",
    "log",
    "normalize",
    "slerp",
    "to_euler",
    "to_matrix",
]

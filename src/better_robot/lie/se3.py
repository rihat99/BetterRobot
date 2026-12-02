"""SE(3) group operations on `(..., 7)` pose tensors.

A pose is `[tx, ty, tz, qx, qy, qz, qw]`, with the quaternion scalar last. Tangents are
`(..., 6)` twists `[vx, vy, vz, wx, wy, wz]`, linear first. `compose(a, b)` equals the
homogeneous product `a @ b`, `inverse(t)` is the rigid inverse, and `act(t, p)` maps a
point `p (..., 3)` by `R p + t`. `exp` is the full SE(3) exponential (translation
`V(w) v`) and `log` is its inverse, so `log(exp(xi)) == xi` for `|w| < pi`.
`adjoint(t) (..., 6, 6)` satisfies `adjoint(T) @ xi == log(T * exp(xi) * T^-1)`.
Leading batch axes broadcast, and dtype and device are preserved.
"""

from __future__ import annotations

import torch

from . import so3
from .checks import check_tensor, check_tensors
from .tangents import _so3_jac_inverse_coefficient, hat_so3_raw, right_jacobian_so3_raw


def identity(
    *,
    batch_shape: tuple[int, ...] = (),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the SE3 identity pose.

    Args:
        batch_shape: Leading axes of the result.
        device: Device of the result.
        dtype: Dtype of the result.

    Returns:
        (*batch_shape, 7) identity poses.
    """
    out = torch.zeros((*batch_shape, 7), device=device, dtype=dtype)
    # A stored Python number would be read back with .item() on CUDA.
    out[..., 6].fill_(1.0)
    return out


def compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose two SE3 poses, `a @ b`.

    Args:
        a: (..., 7) left pose.
        b: (..., 7) right pose, applied first.

    Returns:
        (..., 7) composed pose.
    """
    check_tensors(a=(a, (7,)), b=(b, (7,)))
    return compose_raw(a, b)


def compose_raw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose two poses without input checks, for checked inputs.

    Args:
        a: (..., 7) left pose.
        b: (..., 7) right pose, applied first.

    Returns:
        (..., 7) composed pose.
    """
    a_t = a[..., :3]
    a_q = a[..., 3:7]
    b_t = b[..., :3]
    b_q = b[..., 3:7]
    c_t = a_t + so3.act_raw(a_q, b_t)
    c_q = so3.compose_raw(a_q, b_q)
    return torch.cat([c_t, c_q], dim=-1)


def inverse(t: torch.Tensor) -> torch.Tensor:
    """Invert an SE3 pose.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 7) inverse poses.
    """
    check_tensor("t", t, shape=(7,))
    return inverse_raw(t)


def inverse_raw(t: torch.Tensor) -> torch.Tensor:
    """Invert a pose without input checks, for checked inputs.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 7) inverse poses.
    """
    q = t[..., 3:7]
    q_inv = so3.inverse_raw(q)
    t_inv = -so3.act_raw(q_inv, t[..., :3])
    return torch.cat([t_inv, q_inv], dim=-1)


def log(t: torch.Tensor) -> torch.Tensor:
    """Map an SE3 pose to its se3 tangent.

    The quaternion is read as in `so3.log`: a norm `r >= 1e-6` as `q / r`, the zero
    quaternion as no rotation.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 6) twists.
    """
    check_tensor("t", t, shape=(7,))
    return log_raw(t)


def log_raw(t: torch.Tensor) -> torch.Tensor:
    """Compute `log` without input checks, for checked inputs.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 6) twists.
    """
    # V(w)^-1 = Jr^-1(-w) = I - W / 2 + c W², with the coefficient c of
    # tangents.right_jacobian_inverse_so3_raw.
    t_lin = t[..., :3]
    omega = so3.log_raw(t[..., 3:7])
    coeff = _so3_jac_inverse_coefficient((omega * omega).sum(dim=-1, keepdim=True))
    W = hat_so3_raw(omega)
    W2 = W @ W
    eye3 = torch.eye(3, dtype=t.dtype, device=t.device).expand_as(W)
    V_inv = eye3 - 0.5 * W + coeff.unsqueeze(-1) * W2

    v = (V_inv @ t_lin.unsqueeze(-1)).squeeze(-1)
    return torch.cat([v, omega], dim=-1)


def exp(v: torch.Tensor) -> torch.Tensor:
    """Map an se3 tangent to its SE3 pose.

    Args:
        v: (..., 6) twists.

    Returns:
        (..., 7) poses.
    """
    check_tensor("v", v, shape=(6,))
    return exp_raw(v)


def exp_raw(v: torch.Tensor) -> torch.Tensor:
    """Compute `exp` without input checks, for checked inputs.

    Args:
        v: (..., 6) twists.

    Returns:
        (..., 7) poses.
    """
    omega = v[..., 3:6]
    # The translation is V(w) v with V(w) = Jl(w) = Jr(-w), the left Jacobian of the
    # SO(3) exponential. Kept as one statement, so the (..., 3, 3) Jacobian is freed
    # before the exponential allocates.
    translation = (right_jacobian_so3_raw(-omega) @ v[..., :3].unsqueeze(-1)).squeeze(
        -1
    )
    return torch.cat([translation, so3.exp_raw(omega)], dim=-1)


def act(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Apply an SE3 pose to a point.

    Args:
        t: (..., 7) poses.
        p: (..., 3) points.

    Returns:
        (..., 3) mapped points `R p + t`.
    """
    check_tensors(t=(t, (7,)), p=(p, (3,)))
    return so3.act_raw(t[..., 3:7], p) + t[..., :3]


def adjoint(t: torch.Tensor) -> torch.Tensor:
    """Compute the 6x6 adjoint matrix of a pose.

    `Ad(T) = [[R, hat(p) @ R], [0, R]]`, where `p` is the translation and `R` the
    rotation.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 6, 6) adjoint matrices.
    """
    check_tensor("t", t, shape=(7,))
    p = t[..., :3]
    R = so3.to_matrix_raw(t[..., 3:7])
    pR = hat_so3_raw(p) @ R

    *batch, _, _ = R.shape
    zeros33 = torch.zeros(*batch, 3, 3, dtype=t.dtype, device=t.device)
    top = torch.cat([R, pR], dim=-1)
    bottom = torch.cat([zeros33, R], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def adjoint_inverse(t: torch.Tensor) -> torch.Tensor:
    """Compute the inverse adjoint `Ad(T)^-1 = Ad(T^-1)`.

    It is built from the blocks `[[R^T, -R^T hat(p)], [0, R^T]]`, so no matrix is
    inverted.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 6, 6) inverse adjoint matrices.
    """
    check_tensor("t", t, shape=(7,))
    p = t[..., :3]
    R = so3.to_matrix_raw(t[..., 3:7])
    RT = R.transpose(-1, -2)
    neg_RT_skew = -(RT @ hat_so3_raw(p))

    *batch, _, _ = R.shape
    zeros33 = torch.zeros(*batch, 3, 3, dtype=t.dtype, device=t.device)
    top = torch.cat([RT, neg_RT_skew], dim=-1)
    bottom = torch.cat([zeros33, RT], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def from_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Convert a homogeneous matrix to the library's 7-vector SE3 layout.

    Args:
        matrix: (..., 4, 4) homogeneous matrices, with the rotation in the upper-left
            block and the translation in the last column.

    Returns:
        (..., 7) poses `[tx, ty, tz, qx, qy, qz, qw]`.
    """
    check_tensor("matrix", matrix, shape=(4, 4))
    translation = matrix[..., :3, 3]
    quaternion = so3.from_matrix_raw(matrix[..., :3, :3])
    return torch.cat((translation, quaternion), dim=-1)


def to_matrix(t: torch.Tensor) -> torch.Tensor:
    """Convert a 7-vector SE3 pose to a homogeneous matrix.

    Args:
        t: (..., 7) poses `[tx, ty, tz, qx, qy, qz, qw]`.

    Returns:
        (..., 4, 4) homogeneous matrices with the bottom row `[0, 0, 0, 1]`.
    """
    check_tensor("t", t, shape=(7,))
    return to_matrix_raw(t)


def to_matrix_raw(t: torch.Tensor) -> torch.Tensor:
    """Compute `to_matrix` without input checks, for checked inputs.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 4, 4) homogeneous matrices.
    """
    rotation = so3.to_matrix_raw(t[..., 3:7])
    upper = torch.cat((rotation, t[..., :3].unsqueeze(-1)), dim=-1)
    bottom = t.new_zeros((*t.shape[:-1], 1, 4))
    # A stored Python number would be read back with .item() on CUDA.
    bottom[..., 0, 3].fill_(1.0)
    return torch.cat((upper, bottom), dim=-2)


def from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Build a pure-rotation pose from an axis and an angle.

    Args:
        axis: (..., 3) unit axes.
        angle: (...) angles.

    Returns:
        (..., 7) poses.
    """
    check_tensors(axis=(axis, (3,)), angle=(angle, ()))
    return from_axis_angle_raw(axis, angle)


def from_axis_angle_raw(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Compute `from_axis_angle` without input checks, for checked inputs.

    Args:
        axis: (..., 3) unit axes.
        angle: (...) angles.

    Returns:
        (..., 7) poses.
    """
    q = so3.from_axis_angle_raw(axis, angle)
    return torch.cat([q.new_zeros(*q.shape[:-1], 3), q], dim=-1)


def from_translation(translation: torch.Tensor) -> torch.Tensor:
    """Build a pure-translation pose with the identity rotation.

    Args:
        translation: (..., 3) translations.

    Returns:
        (..., 7) poses.
    """
    check_tensor("translation", translation, shape=(3,))
    return from_translation_raw(translation)


def from_translation_raw(translation: torch.Tensor) -> torch.Tensor:
    """Compute `from_translation` without input checks, for checked inputs.

    Args:
        translation: (..., 3) translations.

    Returns:
        (..., 7) poses.
    """
    batch = translation.shape[:-1]
    return torch.cat(
        (
            translation,
            translation.new_zeros(*batch, 3),
            translation.new_ones(*batch, 1),
        ),
        dim=-1,
    )


def normalize(t: torch.Tensor) -> torch.Tensor:
    """Re-normalize the quaternion of a pose to unit length.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 7) poses with unit quaternions.
    """
    check_tensor("t", t, shape=(7,))
    return normalize_raw(t)


def normalize_raw(t: torch.Tensor) -> torch.Tensor:
    """Compute `normalize` without input checks, for checked inputs.

    Args:
        t: (..., 7) poses.

    Returns:
        (..., 7) poses with unit quaternions.
    """
    q = t[..., 3:7]
    q_normed = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return torch.cat([t[..., :3], q_normed], dim=-1)


def sclerp(
    T1: torch.Tensor,
    T2: torch.Tensor,
    t: torch.Tensor | float,
) -> torch.Tensor:
    """Interpolate two SE3 poses along their screw motion.

    The geodesic on SE3 is `T1 · exp(t · log(T1⁻¹ · T2))`, equivalent to the
    screw-axis (Chasles) motion between the two poses. A `t` outside `[0, 1]`
    extrapolates along the screw axis.

    Args:
        T1: (..., 7) start pose.
        T2: (..., 7) end pose.
        t: (...) interpolation parameter, or a number, broadcast against the leading
            batch of the poses.

    Returns:
        (..., 7) interpolated poses.
    """
    tensors: dict[str, tuple[object, tuple[int, ...]]] = {
        "T1": (T1, (7,)),
        "T2": (T2, (7,)),
    }
    if isinstance(t, torch.Tensor):
        tensors["t"] = (t, ())
    check_tensors(**tensors)

    # t has no event axis: give it one, (..., 1).
    t = torch.as_tensor(t, dtype=T1.dtype, device=T1.device).unsqueeze(-1)

    # Kept as one statement, so the (..., 7) inverse and relative pose are freed
    # before the step allocates.
    xi = log_raw(compose_raw(inverse_raw(T1), T2))
    return compose_raw(T1, exp_raw(t * xi))


__all__ = [
    "act",
    "adjoint",
    "adjoint_inverse",
    "compose",
    "exp",
    "from_axis_angle",
    "from_matrix",
    "from_translation",
    "identity",
    "inverse",
    "log",
    "normalize",
    "sclerp",
    "to_matrix",
]

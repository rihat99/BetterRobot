"""Hat and vee maps, and the Jacobians of the SO(3) and SE(3) exponentials.

Tangent layouts: SO(3) `(..., 3)` = `[wx, wy, wz]`, SE(3) `(..., 6)` =
`[vx, vy, vz, wx, wy, wz]`, linear first. The Jacobians follow the perturbation
conventions below, with `*` the group product (`compose`):

- right: `exp(xi + d) ~= exp(xi) * exp(Jr(xi) @ d)` (perturbation in the body or
  `LOCAL` frame);
- left: `exp(xi + d) ~= exp(Jl(xi) @ d) * exp(xi)` (perturbation in the `WORLD`
  frame), with `Jl(xi) = Jr(-xi)`.

All are small-angle safe (Taylor branches near zero) and return `(..., 3, 3)` or
`(..., 6, 6)`.
"""

from __future__ import annotations

import torch

from .checks import check_tensor

# The closed forms of the Jacobian coefficients cancel at small theta, and their
# derivatives more so: in float32 at theta = 3e-3, (1 - cos(theta)) / theta^2 gives
# 0.4982 for 0.5 and its derivative 1.1 for -2.6e-4. Taylor series replace them below
# these cutoffs on theta squared: theta = 0.2 in float64, and theta = 0.71 in float32,
# where at 0.2 to 0.3 the closed forms still lose 1.3e-6 in value and 1.9e-5 in the
# first derivative. At theta² = 0.5 each series' remainder stays below 1e-8 of its
# coefficient, under float32 rounding; at 1.0 the four-term series of the SE3 coupling
# would leave 1.6e-7.
_SERIES_THETA2_FP32 = 0.5
_SERIES_THETA2_FP64 = 0.04


def _series_theta2(dtype: torch.dtype) -> float:
    """Return the `theta²` cutoff of the Jacobian coefficient series.

    Below it, for `dtype`, the coefficients take their series. The dtype branch is
    static under `torch.compile`. Lower-precision floating dtypes take the float32
    cutoff.
    """
    return _SERIES_THETA2_FP64 if dtype == torch.float64 else _SERIES_THETA2_FP32


# ────────────────────────── hat / vee ──────────────────────────────────────


def hat_so3(w: torch.Tensor) -> torch.Tensor:
    """Build the skew-symmetric matrix of a 3-vector.

        hat([wx, wy, wz]) = [[ 0,  -wz,  wy],
                             [ wz,  0,  -wx],
                             [-wy,  wx,   0]]

    Args:
        w: (..., 3) vectors.

    Returns:
        (..., 3, 3) skew-symmetric matrices.
    """
    check_tensor("w", w, shape=(3,))
    return hat_so3_raw(w)


def hat_so3_raw(w: torch.Tensor) -> torch.Tensor:
    """Compute `hat_so3` without input checks, for checked inputs.

    Args:
        w: (..., 3) vectors.

    Returns:
        (..., 3, 3) skew-symmetric matrices.
    """
    z = torch.zeros_like(w[..., 0])
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]

    return torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )


def vee_so3(W: torch.Tensor) -> torch.Tensor:
    """Extract the 3-vector of a skew-symmetric matrix.

    Args:
        W: (..., 3, 3) skew-symmetric matrices.

    Returns:
        (..., 3) vectors.
    """
    check_tensor("W", W, shape=(3, 3))
    return vee_so3_raw(W)


def vee_so3_raw(W: torch.Tensor) -> torch.Tensor:
    """Compute `vee_so3` without input checks, for checked inputs.

    Args:
        W: (..., 3, 3) skew-symmetric matrices.

    Returns:
        (..., 3) vectors.
    """
    return torch.stack([W[..., 2, 1], W[..., 0, 2], W[..., 1, 0]], dim=-1)


def hat_se3(xi: torch.Tensor) -> torch.Tensor:
    """Map an se3 tangent to its 4×4 homogeneous matrix.

        hat([vx, vy, vz, wx, wy, wz]) = [[hat_so3(w), v],
                                         [0,          0]]

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 4, 4) matrices.
    """
    check_tensor("xi", xi, shape=(6,))
    v = xi[..., :3]
    w = xi[..., 3:]
    W = hat_so3_raw(w)  # (..., 3, 3)
    *batch, _, _ = W.shape
    zero_row = torch.zeros(*batch, 1, 3, dtype=xi.dtype, device=xi.device)

    # Build 4×4: [[W, v.unsqueeze(-1)], [0, 0]]
    top = torch.cat([W, v.unsqueeze(-1)], dim=-1)  # (..., 3, 4)
    # The (..., 1, 4) bottom row. Kept as one statement, so the (..., 1, 1) zero
    # corner is freed once concatenated.
    bot = torch.cat(
        [zero_row, torch.zeros(*batch, 1, 1, dtype=xi.dtype, device=xi.device)], dim=-1
    )
    mat = torch.cat([top, bot], dim=-2)  # (..., 4, 4)
    return mat


def vee_se3(X: torch.Tensor) -> torch.Tensor:
    """Map a 4×4 homogeneous matrix to its se3 tangent.

    Args:
        X: (..., 4, 4) matrices.

    Returns:
        (..., 6) twists.
    """
    check_tensor("X", X, shape=(4, 4))
    v = X[..., :3, 3]  # (..., 3)  translation column
    w = vee_so3_raw(X[..., :3, :3])  # (..., 3)  rotation part
    return torch.cat([v, w], dim=-1)


# ──────────────────────── SO3 Jacobians ───────────────────────────────────


def _so3_jac_coefficients(theta2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (A, B) for the SO3 right Jacobian formula.

    Jr(phi) = I - A * hat(phi) + B * hat(phi)^2

    A = (1 - cos(theta)) / theta^2
    B = (theta - sin(theta)) / theta^3

    Taylor series below `theta² = _series_theta2(dtype)`, six terms for A and five for
    B; the first term each drops is below 2e-17 at `theta² = 0.04` and 5e-12 at 0.5.
    """
    use_taylor = theta2 < _series_theta2(theta2.dtype)
    theta2_safe = torch.where(use_taylor, torch.ones_like(theta2), theta2)
    theta = theta2_safe.sqrt()

    # Full expressions
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    A_full = (1.0 - cos_t) / theta2_safe.clamp(min=1e-30)
    B_full = (theta - sin_t) / (theta * theta2_safe).clamp(min=1e-30)

    # Taylor: A = sum_k (-theta^2)^k / (2k + 2)!, B = sum_k (-theta^2)^k / (2k + 3)!
    A_taylor = 0.5 - theta2 * (
        1.0 / 24.0
        - theta2
        * (
            1.0 / 720.0
            - theta2
            * (1.0 / 40320.0 - theta2 * (1.0 / 3628800.0 - theta2 / 479001600.0))
        )
    )

    B_taylor = 1.0 / 6.0 - theta2 * (
        1.0 / 120.0
        - theta2 * (1.0 / 5040.0 - theta2 * (1.0 / 362880.0 - theta2 / 39916800.0))
    )

    A = torch.where(use_taylor, A_taylor, A_full)
    B = torch.where(use_taylor, B_taylor, B_full)
    return A, B


def _so3_jac_inverse_coefficient(theta2: torch.Tensor) -> torch.Tensor:
    """Return C of the inverse right Jacobian, `(...) → (...)`.

    `Jr^{-1}(phi) = I + hat(phi) / 2 + C * hat(phi)^2`, with
    C = 1 / theta^2 - cot(theta / 2) / (2 theta); a five-term Taylor series below
    `theta² = _series_theta2(dtype)`, whose first dropped term is below 6e-17 at
    `theta² = 0.04` and 2e-11 at 0.5.
    """
    use_taylor = theta2 < _series_theta2(theta2.dtype)
    theta2_safe = torch.where(use_taylor, torch.ones_like(theta2), theta2)
    half = 0.5 * theta2_safe.sqrt()

    # theta^2 C = 1 - (theta / 2) cot(theta / 2): finite and sign-correct for every
    # theta below 2 pi.
    C_full = (1.0 - half / torch.tan(half)) / theta2_safe

    # The Taylor series 1/12 + theta^2/720 + theta^4/30240 + theta^6/1209600 +
    # theta^8/47900160 comes from the Bernoulli numbers.
    C_taylor = 1.0 / 12.0 + theta2 * (
        1.0 / 720.0
        + theta2 * (1.0 / 30240.0 + theta2 * (1.0 / 1209600.0 + theta2 / 47900160.0))
    )
    return torch.where(use_taylor, C_taylor, C_full)


def right_jacobian_so3(omega: torch.Tensor) -> torch.Tensor:
    """Compute the right Jacobian `Jr(ω)` of the SO3 exponential.

    Jr(phi) = I - A * hat(phi) + B * hat(phi)^2
    where A = (1-cosθ)/θ², B = (θ-sinθ)/θ³, θ = ‖phi‖.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) Jacobians.
    """
    check_tensor("omega", omega, shape=(3,))
    return right_jacobian_so3_raw(omega)


def right_jacobian_so3_raw(omega: torch.Tensor) -> torch.Tensor:
    """Compute `right_jacobian_so3` without input checks, for checked inputs.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) Jacobians.
    """
    # keepdim: under torch.func.jacfwd the tangent of a 0-dim theta2 of an unbatched
    # float32 omega comes out float64.
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)  # (..., 1)
    A, B = _so3_jac_coefficients(theta2)

    H = hat_so3_raw(omega)  # (..., 3, 3)
    H2 = H @ H  # (..., 3, 3)
    *batch, _, _ = H.shape
    I3 = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(*batch, 3, 3)
    A = A[..., None]
    B = B[..., None]
    return I3 - A * H + B * H2


def right_jacobian_inverse_so3(omega: torch.Tensor) -> torch.Tensor:
    """Compute the inverse `Jr^{-1}(ω)` of the right Jacobian of SO3.

    Jr_inv(phi) = I + (1/2) * hat(phi) + C * hat(phi)^2
    where C = 1/θ² - (1+cosθ)/(2θ sinθ)  →  1/12 for θ→0.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) inverse Jacobians.
    """
    check_tensor("omega", omega, shape=(3,))
    return right_jacobian_inverse_so3_raw(omega)


def right_jacobian_inverse_so3_raw(omega: torch.Tensor) -> torch.Tensor:
    """Compute `right_jacobian_inverse_so3` of checked inputs.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) inverse Jacobians.
    """
    C = _so3_jac_inverse_coefficient((omega * omega).sum(dim=-1, keepdim=True))
    H = hat_so3_raw(omega)
    H2 = H @ H
    *batch, _, _ = H.shape
    I3 = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(*batch, 3, 3)
    C = C[..., None]
    return I3 + 0.5 * H + C * H2


def left_jacobian_so3(omega: torch.Tensor) -> torch.Tensor:
    """Compute the left Jacobian `Jl(ω) = Jr(-ω)` of the SO3 exponential.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) Jacobians.
    """
    check_tensor("omega", omega, shape=(3,))
    return right_jacobian_so3_raw(-omega)


def left_jacobian_inverse_so3(omega: torch.Tensor) -> torch.Tensor:
    """Compute the inverse left Jacobian `Jl^{-1}(ω) = Jr^{-1}(-ω)` of SO3.

    Args:
        omega: (..., 3) rotation vectors.

    Returns:
        (..., 3, 3) inverse Jacobians.
    """
    check_tensor("omega", omega, shape=(3,))
    return right_jacobian_inverse_so3_raw(-omega)


# ──────────────────────── SE3 Jacobians ──────────────────────────────────


def _se3_coupling_block(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute the translation-rotation block of the left SE3 Jacobian.

    `(..., 3), (..., 3) → (..., 3, 3)`. Closed form (Barfoot, State Estimation for
    Robotics, eq. 7.86), exact for every rotation angle; a four-term Taylor series
    replaces the coefficients below `theta² = _series_theta2(dtype)` where the closed
    forms cancel.
    """
    theta2 = (w * w).sum(dim=-1, keepdim=True)  # keepdim: see right_jacobian_so3_raw
    use_taylor = theta2 < _series_theta2(theta2.dtype)
    theta2_safe = torch.where(use_taylor, torch.ones_like(theta2), theta2)
    theta = theta2_safe.sqrt()
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    theta4 = theta2_safe * theta2_safe

    c1_full = (theta - sin_t) / (theta * theta2_safe)
    c2_full = (theta2_safe + 2.0 * cos_t - 2.0) / (2.0 * theta4)
    c3_full = (2.0 * theta - 3.0 * sin_t + theta * cos_t) / (2.0 * theta4 * theta)

    c1_taylor = 1.0 / 6.0 - theta2 * (
        1.0 / 120.0 - theta2 * (1.0 / 5040.0 - theta2 / 362880.0)
    )
    c2_taylor = 1.0 / 24.0 - theta2 * (
        1.0 / 720.0 - theta2 * (1.0 / 40320.0 - theta2 / 3628800.0)
    )
    c3_taylor = 1.0 / 120.0 - theta2 * (
        1.0 / 2520.0 - theta2 * (1.0 / 120960.0 - theta2 / 9979200.0)
    )

    c1 = torch.where(use_taylor, c1_taylor, c1_full)[..., None]
    c2 = torch.where(use_taylor, c2_taylor, c2_full)[..., None]
    c3 = torch.where(use_taylor, c3_taylor, c3_full)[..., None]

    V = hat_so3_raw(v)
    W = hat_so3_raw(w)
    WV = W @ V
    VW = V @ W
    WVW = WV @ W
    return (
        0.5 * V
        + c1 * (WV + VW + WVW)
        + c2 * (W @ WV + VW @ W - 3.0 * WVW)
        + c3 * (WVW @ W + W @ WVW)
    )


def _block_upper_triangular(
    diagonal: torch.Tensor, coupling: torch.Tensor
) -> torch.Tensor:
    """Build `[[D, C], [0, D]]` from two `(..., 3, 3)` blocks, `(..., 6, 6)`."""
    top = torch.cat([diagonal, coupling], dim=-1)
    bottom = torch.cat([torch.zeros_like(diagonal), diagonal], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def right_jacobian_se3(xi: torch.Tensor) -> torch.Tensor:
    """Compute the right Jacobian `Jr(ξ)` of the SE3 exponential.

        Jr = [[Jr_so3(w), Q(-v, -w)],
              [0,         Jr_so3(w)]]

    `Q` is the closed-form coupling block, exact for every rotation angle.

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) Jacobians.
    """
    check_tensor("xi", xi, shape=(6,))
    return right_jacobian_se3_raw(xi)


def right_jacobian_se3_raw(xi: torch.Tensor) -> torch.Tensor:
    """Compute `right_jacobian_se3` without input checks, for checked inputs.

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) Jacobians.
    """
    v = xi[..., :3]
    w = xi[..., 3:]
    rotation = right_jacobian_so3_raw(w)
    coupling = _se3_coupling_block(-v, -w)
    return _block_upper_triangular(rotation, coupling)


def right_jacobian_inverse_se3(xi: torch.Tensor) -> torch.Tensor:
    """Compute the inverse `Jr^{-1}(ξ)` of the right Jacobian of SE3.

        Jr^{-1} = [[Jr_so3^{-1}, -Jr_so3^{-1} Q Jr_so3^{-1}],
                   [0,           Jr_so3^{-1}]]

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) inverse Jacobians.
    """
    check_tensor("xi", xi, shape=(6,))
    return right_jacobian_inverse_se3_raw(xi)


def right_jacobian_inverse_se3_raw(xi: torch.Tensor) -> torch.Tensor:
    """Compute `right_jacobian_inverse_se3` of checked inputs.

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) inverse Jacobians.
    """
    v = xi[..., :3]
    w = xi[..., 3:]
    rotation_inv = right_jacobian_inverse_so3_raw(w)
    coupling = _se3_coupling_block(-v, -w)
    coupling_inv = -rotation_inv @ coupling @ rotation_inv
    return _block_upper_triangular(rotation_inv, coupling_inv)


def left_jacobian_se3(xi: torch.Tensor) -> torch.Tensor:
    """Compute the left Jacobian `Jl(ξ) = Jr(-ξ)` of the SE3 exponential.

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) Jacobians.
    """
    check_tensor("xi", xi, shape=(6,))
    return right_jacobian_se3_raw(-xi)


def left_jacobian_inverse_se3(xi: torch.Tensor) -> torch.Tensor:
    """Compute the inverse left Jacobian `Jl^{-1}(ξ) = Jr^{-1}(-ξ)` of SE3.

    Args:
        xi: (..., 6) twists.

    Returns:
        (..., 6, 6) inverse Jacobians.
    """
    check_tensor("xi", xi, shape=(6,))
    return right_jacobian_inverse_se3_raw(-xi)


__all__ = [
    "hat_se3",
    "hat_so3",
    "left_jacobian_inverse_se3",
    "left_jacobian_inverse_so3",
    "left_jacobian_se3",
    "left_jacobian_so3",
    "right_jacobian_inverse_se3",
    "right_jacobian_inverse_so3",
    "right_jacobian_se3",
    "right_jacobian_so3",
    "vee_se3",
    "vee_so3",
]

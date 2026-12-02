"""Kinematic terms and the configuration manifold of a robot model.

Each factory returns a `better_robot.optim.TermFn`. Kinematic terms read a cached
`better_robot.kinematics.KinematicState` (register it with `kinematic_state`), so one
forward-kinematics pass serves every term.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import final, override

import torch

from ..exceptions import ArgumentError, ShapeError
from ..kinematics import (
    KinematicState,
    difference,
    euclidean_columns,
    forward_kinematics,
    frame_jacobian,
    integrate,
    support,
)
from ..lie import se3, so3, tangents
from ..model import JointFreeFlyer, Model
from ..optim import Manifold, TermFn


@final
@dataclass(frozen=True)
class RobotManifold(Manifold):
    """Configuration manifold of a robot model, for `q` (B, nq) or (B, T, nq).

    Each configuration has a tangent of size nv. `retract` is `kinematics.integrate`,
    and `project` integrates a zero step, which renormalizes quaternion joints. Pass
    it as `Problem(..., manifolds={"q": RobotManifold(model)})`. It is a frozen value,
    so its model cannot be swapped.

    Attributes:
        model: The robot model whose configurations the manifold holds.
    """

    model: Model

    @override
    def tangent_dim(self, x: torch.Tensor) -> int:
        return x.shape[1:].numel() // self.model.nq * self.model.nv

    @override
    def retract(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return integrate(self.model, x, delta.reshape(*x.shape[:-1], self.model.nv))

    @override
    def project(self, x: torch.Tensor) -> torch.Tensor:
        return integrate(self.model, x, x.new_zeros(*x.shape[:-1], self.model.nv))

    def tangent_bounds(
        self, x: torch.Tensor, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the step range at `x` for position bounds.

        Only the coordinates on the `EUCLIDEAN` manifold are bounded, and every other
        coordinate is unbounded.

        Args:
            x: (B, nq) configuration.
            lower: (nq,) or (B, nq) lower position bounds.
            upper: (nq,) or (B, nq) upper position bounds.

        Returns:
            (B, nv) lower and (B, nv) upper step bounds.
        """
        q_columns, v_columns = euclidean_columns(self.model)
        low = x.new_full((*x.shape[:-1], self.model.nv), -float("inf"))
        high = x.new_full((*x.shape[:-1], self.model.nv), float("inf"))
        low[..., v_columns] = (lower - x)[..., q_columns]
        high[..., v_columns] = (upper - x)[..., q_columns]
        return low.flatten(1), high.flatten(1)


def kinematic_state(model: Model, *, q: str = "q") -> TermFn:
    """Build the cached value: forward kinematics of the variable `q`.

    Register it with `problem.cached(..., name="state")`.

    Args:
        q: Name of the configuration variable.
    """
    return TermFn(fn=lambda value: forward_kinematics(model, value), reads=(q,))


def frame_pose(
    model: Model, *, frame: int | str, target: str, state: str = "state", q: str = "q"
) -> TermFn:
    """Build the pose error of `frame` against the data `target`.

    At a rotation error of exactly pi, the log's axis sign is a cut: either sign is a
    valid error, and which one comes out depends on rounding.

    Args:
        frame: Frame name or id.
        target: Name of the data entry that holds the (B, 7) target pose.
        state: Name of the cached kinematic state.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B, 6), `[linear, angular]`: the `se3.log` of
        `target⁻¹ ∘ pose`.
    """
    frame_id = model.frame_id(frame)

    # The solver calls these on every iteration with inputs that ik_problem (or the
    # caller) checked once, so they use raw kernels (principle 2.8).
    def relative(
        kinematics: KinematicState, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose `goal⁻¹ ∘ pose` from the state's `[R | p]`.

        Returns:
            (B, 3) translation and (B, 4) quaternion of `goal⁻¹ ∘ pose`.
        """
        transform = kinematics.frame_transforms[..., frame_id, :, :]
        inverse = so3.to_matrix_raw(goal[..., 3:]).mT
        # Kept as one statement, so the (B, 3) offset is freed once rotated.
        translation = (
            inverse @ (transform[..., 3] - goal[..., :3]).unsqueeze(-1)
        ).squeeze(-1)
        rotation = so3.from_matrix_raw(inverse @ transform[..., :3])
        return translation, rotation

    def error(kinematics: KinematicState, goal: torch.Tensor) -> torch.Tensor:
        return se3.log_raw(torch.cat(relative(kinematics, goal), dim=-1))

    def jacobian(
        kinematics: KinematicState, goal: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        # A body twist ξ of the frame moves the error [ρ, ω] = [V⁻¹(ω) p, ω] by
        # dω = A ξ_ω, A = Jr⁻¹(ω), and dρ = A ξ_v + M A ξ_ω (V⁻¹ R = Jr⁻¹), with
        # V⁻¹(ω) = I - Ω/2 + c Ω² and M = ∂(V⁻¹(ω) p)/∂ω at fixed p.
        p, quaternion = relative(kinematics, goal)
        w = so3.log_raw(quaternion)
        theta2 = (w * w).sum(-1, keepdim=True)

        # The closed forms cancel below θ = 0.2, and in float32 up to θ = 1: there dc
        # is off by 5e-2 of its value at 0.22 and 1.4e-5 at 1. The series' first
        # dropped terms stay below 6e-15 of their value at 0.2 and 6e-8 at 1.
        small = theta2 < (0.04 if w.dtype == torch.float64 else 1.0)
        s = torch.where(small, torch.ones_like(theta2), theta2)
        theta = s.sqrt()
        cot = 1.0 / torch.tan(0.5 * theta)
        quarter = cot / (4.0 * theta)
        inverse = 1.0 / s

        # c, the coefficient of Ω² in V⁻¹(ω).
        series = 1 / 12 + theta2 * (
            1 / 720 + theta2 * (1 / 30240 + theta2 * (1 / 1209600 + theta2 / 47900160))
        )
        c = torch.where(small, series, inverse - 2.0 * quarter)

        # dc, the derivative of c with respect to θ².
        series = 1 / 720 + theta2 * (
            1 / 15120
            + theta2
            * (1 / 403200 + theta2 * (1 / 11975040 + theta2 * (691 / 261534873600)))
        )
        dc = torch.where(
            small, series, (quarter + (1.0 + cot * cot) / 8.0 - inverse) / s
        )

        skew = tangents.hat_so3_raw(w)
        eye = torch.eye(3, dtype=w.dtype, device=w.device)
        a = eye + 0.5 * skew + c.unsqueeze(-1) * (skew @ skew)  # A
        wp = (w * p).sum(-1, keepdim=True)

        # M = ½ P̂ + c ((ω·p) I + ω pᵀ - 2 p ωᵀ) + 2 c' (Ω² p) ωᵀ, Ω² p = ω (ω·p) - θ² p
        u = 2.0 * (dc * (w * wp - p * theta2) - c * p)
        m = (
            0.5 * tangents.hat_so3_raw(p)
            + (c * wp).unsqueeze(-1) * eye
            + (c * w).unsqueeze(-1) * p.unsqueeze(-2)
        )
        m = m + u.unsqueeze(-1) * w.unsqueeze(-2)  # M

        # The frame's local Jacobian, (B, 6, nv), [linear, angular].
        local = frame_jacobian(model, kinematics, frame=frame_id, reference="local")
        angular = a @ local[..., 3:, :]
        return {q: torch.cat([a @ local[..., :3, :] + m @ angular, angular], dim=-2)}

    return TermFn(fn=error, reads=(state, target), jacobian=jacobian)


def frame_position(
    model: Model, *, frame: int | str, target: str, state: str = "state", q: str = "q"
) -> TermFn:
    """Build the position error of `frame` against the data `target`.

    Args:
        frame: Frame name or id.
        target: Name of the data entry that holds the (B, 3) target position.
        state: Name of the cached kinematic state.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B, 3).
    """
    frame_id = model.frame_id(frame)

    def error(kinematics: KinematicState, goal: torch.Tensor) -> torch.Tensor:
        return kinematics.frame_translations[..., frame_id, :] - goal

    def jacobian(
        kinematics: KinematicState, goal: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {q: frame_jacobian(model, kinematics, frame=frame_id)[..., :3, :]}

    return TermFn(fn=error, reads=(state, target), jacobian=jacobian)


def _all_euclidean(model: Model) -> bool:
    """Return whether every public coordinate is on the `EUCLIDEAN` manifold.

    Then a tangent step adds to `q` itself.
    """
    return euclidean_columns(model)[0].numel() == model.nq


def _identity_jacobian(
    model: Model, q: str, sign_fn: Callable[[torch.Tensor], torch.Tensor]
):
    """Return the diagonal Jacobian when every coordinate is Euclidean.

    Otherwise return None, so that autodiff, right on any manifold, takes over.
    """
    if not _all_euclidean(model):
        return None
    return lambda value: {q: torch.diag_embed(sign_fn(value))}


def hinge_band(width: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the constants of `smooth_hinge` for a band of width `width >= 0`.

    A zero width is a plain hinge.

    Args:
        width: Band width of any shape.

    Returns:
        `(1 / width, width / 2)`.
    """
    return 1.0 / width.clamp_min(torch.finfo(width.dtype).tiny), width / 2


def smooth_hinge_slope(
    gap: torch.Tensor, band: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Return the slope of `smooth_hinge`.

    The slope is 0 for `gap <= 0`, rises linearly to 1 across the band, and is 1
    after it.

    Args:
        gap: Gap of any shape.
        band: The constants of `hinge_band`.

    Returns:
        The slope, in the shape of `gap`.
    """
    return (gap.clamp_min(0.0) * band[0]).clamp_max(1.0)


def smooth_hinge(
    gap: torch.Tensor, band: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Compute the C1 hinge of `gap` over a band of width w (`hinge_band`).

    The value is 0 for `gap <= 0`, `gap² / (2 w)` up to w, then `gap - w / 2`. The
    plain hinge `max(gap, 0)` (w = 0) has a step in its slope, so the Gauss-Newton
    model of a term jumps when it starts to act. This slope ramps across the band.
    With `s` the slope, the value is `s (gap - s w / 2)`.

    Args:
        gap: Gap of any shape.
        band: The constants of `hinge_band`.

    Returns:
        The hinge value of each gap.
    """
    rise = gap.clamp_min(0.0)
    slope = (rise * band[0]).clamp_max(1.0)
    return slope * (rise - band[1] * slope)


def joint_limits(
    model: Model, *, margin: float | torch.Tensor = 0.0, q: str = "q"
) -> TermFn:
    """Build the term that pushes `q` away from its position limits.

    The push starts `margin` inside the limits. `margin` applies to the Euclidean
    coordinates only (`kinematics.euclidean_columns`): a quaternion or `(cos, sin)`
    coordinate keeps its plain limits. A coordinate whose range is narrower than twice
    `margin` gets half its range, so its residual is zero at mid-range only. The
    residual is zero while a coordinate stays `margin` inside its limits. Past that
    point, by `gap`, it is `gap² / (2 margin)`, the C1 hinge of `sphere_clearance`, so
    it is `margin / 2` at the limit and `gap - margin / 2` beyond it. With the
    default 0 it is the violation of the limits.

    Args:
        margin: (nq,) margin of each coordinate in its unit (radians or metres), or
            one number for every coordinate.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B, nq), signed like `q`.

    Raises:
        ShapeError: A `margin` that is neither a number nor (nq,).
    """
    band = torch.as_tensor(margin, dtype=model.dtype, device=model.device)
    if band.shape not in ((), (model.nq,)):
        raise ShapeError(
            f"margin must be a number or have shape ({model.nq},), "
            f"got {tuple(band.shape)}"
        )

    # The margin of each Euclidean coordinate, at most half its range.
    half_range = (model.upper_position_limit - model.lower_position_limit) / 2
    width = torch.zeros_like(half_range)
    euclidean = euclidean_columns(model)[0]
    width[euclidean] = torch.minimum(band, half_range)[euclidean]
    lower = model.lower_position_limit + width
    upper = model.upper_position_limit - width
    band = hinge_band(width.clamp_min(0.0))

    def violation(value: torch.Tensor) -> torch.Tensor:
        return smooth_hinge(value - upper, band) - smooth_hinge(lower - value, band)

    def slope(value: torch.Tensor) -> torch.Tensor:
        upper_slope = smooth_hinge_slope(value - upper, band)
        lower_slope = smooth_hinge_slope(lower - value, band)
        return upper_slope + lower_slope

    jacobian = _identity_jacobian(model, q, slope)
    return TermFn(fn=violation, reads=(q,), jacobian=jacobian)


def _yoshikawa(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Yoshikawa's manipulability of J and its gradient.

    The manipulability is `w = sqrt(det(J Jᵀ))`, and `w = |det(J Q)|` for an
    orthonormal basis Q (n, 3) of the rows of J (Householder QR of Jᵀ), since
    `J Jᵀ = (J Q)(J Q)ᵀ`. The 3x3 determinant is a triple product of columns. Its
    error grows with the condition number of J, as the sum of all C(n, 3) squared 3x3
    minors (Cauchy-Binet) does at a cost that scales with n. Forming `J Jᵀ` squares
    the condition number: float32 lost every digit of a `w` of 2e-4.

    Q is held constant. To first order, `w` moves with the part of dJ inside the rows
    of J only, so `sign(det) cof(J Q) Qᵀ` is its gradient, with no division, and 0
    where the determinant rounds to 0. The part `K = dJ (I - Q Qᵀ)` outside the rows
    adds `|M⁻¹ K|² w / 2`, with `M = J Q`, at second order. A term whose value and
    gradient are exactly 0 carries it, so that autodiff gives the Hessian of `w` away
    from singular configurations.

    Args:
        rows: (B..., 3, n) matrix J, with n >= 3.

    Returns:
        (B...) manipulability `w`, and (B..., 3, n) gradient dw/dJ.
    """
    basis = torch.linalg.qr(rows.detach().mT).Q  # (B..., n, 3)
    first, second, third = (rows @ basis).unbind(-1)
    cofactors = torch.stack(
        (
            torch.linalg.cross(second, third),
            torch.linalg.cross(third, first),
            torch.linalg.cross(first, second),
        ),
        -1,
    )
    det = (first * cofactors[..., 0]).sum(-1)

    # K, the part of dJ outside the rows of J.
    outside = rows - rows.detach()  # exactly 0, with the derivative of rows
    outside = outside - (outside @ basis) @ basis.mT

    # M⁻¹ = cof(M)ᵀ / det(M). Autodiff divides the upstream gradient by the divisor: a
    # floor of tiny overflows to inf for an upstream of 8, and inf times the exact 0 of
    # the square is NaN. So below sqrt(tiny) the divisor is inf, which gives 0 for any
    # finite upstream. Above it, an upstream up to max * sqrt(tiny) (3.7e19 in
    # float32) is finite. Kept as one statement, so the square and the divisor are
    # freed once divided.
    scale = det.detach().abs()
    curvature = (cofactors.detach().mT @ outside).square().sum((-2, -1)) / torch.where(
        scale > torch.finfo(det.dtype).tiny ** 0.5, scale, torch.inf
    )

    size = det.abs() + curvature / 2
    gradient = det.sign()[..., None, None] * (cofactors @ basis.mT)
    return size, gradient


def manipulability(
    model: Model,
    *,
    frame: int | str,
    threshold: float,
    hinge: bool = True,
    state: str = "state",
    q: str = "q",
) -> TermFn:
    """Build the term that pushes `frame` away from singular configurations.

    The term acts once the frame's manipulability falls below `threshold`. The
    manipulability is Yoshikawa's `w = sqrt(det(J Jᵀ))` of the position rows J (3, nv)
    of the frame's Jacobian, without the columns of free-flyer joints, which move the
    frame in every direction. The residual is the C1 hinge of `threshold - w` with
    band `threshold` (`joint_limits`), zero while `w >= threshold`. With
    `hinge=False` it is the plain `threshold - w`, the row of
    `problem.inequality(..., upper=0.0)`. The Jacobian is analytic (each column of the
    world Jacobian moves by its Lie bracket with the columns above it), or autodiff
    when a mimic joint drives the frame. At `w = 0` it is zero, the smallest
    subgradient: a row there cannot hold and gives way (`optim.solve_qp`).

    Args:
        frame: Frame name or id.
        threshold: Manipulability below which the term acts, positive.
        hinge: Whether to hinge the residual at zero.
        state: Name of the cached kinematic state.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B, 1).

    Raises:
        ArgumentError: A `threshold` that is not positive.
    """
    if threshold <= 0:
        raise ArgumentError(f"threshold must be positive, got {threshold}")
    frame_id = model.frame_id(frame)
    width = torch.tensor(threshold, dtype=model.dtype, device=model.device)
    band = hinge_band(width)

    owner = [0] * model.nv  # the joint of each tangent column
    for joint in range(model.njoints):
        for column in range(model.nvs[joint]):
            owner[model.idx_vs[joint] + column] = joint
    chain = support(model, joint=model.frame_parent_joint_ids[frame_id])

    # The columns that move the frame: those of its chain's joints and of the joints
    # that drive a mimic among them.
    sources = {model.mimic_source_ids[joint] for joint in chain}
    moving = [
        i
        for i, joint in enumerate(owner)
        if joint in sources and not isinstance(model.joints[joint], JointFreeFlyer)
    ]

    # rows @ select.mT picks the moving columns. A zero row of select adds a zero
    # column, so that J has at least 3.
    eye = torch.eye(model.nv, dtype=model.dtype, device=model.device)
    moving_rows = eye[moving]
    padding = eye.new_zeros(max(0, 3 - len(moving)), model.nv)
    select = torch.cat((moving_rows, padding))

    def residual(kinematics: KinematicState) -> torch.Tensor:
        # Kept as one statement, so the (B, 6, nv) frame Jacobian is freed once its
        # rows are selected.
        size, _ = _yoshikawa(
            frame_jacobian(model, kinematics, frame=frame_id)[..., :3, :] @ select.mT
        )
        return (smooth_hinge(width - size, band) if hinge else width - size)[..., None]

    if any(model.mimic_source_ids[joint] != joint for joint in chain):
        return TermFn(fn=residual, reads=(state,))

    # above[i, k]: column i belongs to joint k's support, so moving it carries column
    # k (pairs within one joint too).
    chains = {joint: support(model, joint=joint) for joint in set(owner)}
    above = torch.tensor(
        [
            [owner[i] in chains[owner[k]] for k in range(model.nv)]
            for i in range(model.nv)
        ],
        dtype=model.dtype,
        device=model.device,
    )

    def jacobian(kinematics: KinematicState) -> dict[str, torch.Tensor]:
        # The world Jacobian (B..., 6, nv), and rows, the velocity of the frame origin.
        world = frame_jacobian(model, kinematics, frame=frame_id, reference="world")
        linear = world[..., :3, :]
        angular = world[..., 3:, :]
        frame_origin = kinematics.frame_translations[..., frame_id, :, None]
        origin = frame_origin.expand_as(angular)
        rows = linear + torch.linalg.cross(angular, origin, dim=-2)
        size, weights = _yoshikawa(rows @ select.mT)

        # dw = <P, dJ>, P = weights. At w = 0, the tip of a cone, P is 0: the smallest
        # subgradient, which autodiff of `_yoshikawa` gives.
        weights = weights @ select

        # dJ_k/dq_i = above[i, k] [J_i, J_k] (world columns) plus the moving origin.
        # Triple products fold the sum over k. `first` is one statement, so its two
        # inner cross products are freed once summed.
        first = torch.linalg.cross(linear, weights, dim=-2) + torch.linalg.cross(
            angular, torch.linalg.cross(origin, weights, dim=-2), dim=-2
        )
        second = torch.linalg.cross(angular, weights, dim=-2)
        third = torch.linalg.cross(weights, angular, dim=-2).sum(-1, keepdim=True)

        gradient = (
            (angular * (first @ above.mT)).sum(-2)
            + (linear * (second @ above.mT)).sum(-2)
            + (rows * third).sum(-2)
        )
        if hinge:
            gradient = smooth_hinge_slope(width - size, band)[..., None] * gradient
        return {q: -gradient[..., None, :]}

    return TermFn(fn=residual, reads=(state,), jacobian=jacobian)


def rest(model: Model, q_rest: torch.Tensor, *, q: str = "q") -> TermFn:
    """Build the tangent difference to a rest configuration.

    Args:
        q_rest: (nq,) or (B, nq) rest configuration.
        q: Name of the configuration variable.

    Returns:
        The term, with residual (B, nv).
    """

    def offset(value: torch.Tensor) -> torch.Tensor:
        return difference(model, q_rest.expand_as(value), value)

    jacobian = _identity_jacobian(model, q, torch.ones_like)
    return TermFn(fn=offset, reads=(q,), jacobian=jacobian)


def finite_difference(
    model: Model,
    *,
    order: int,
    dt: float,
    q: str = "q",
    world_translation: bool = False,
) -> TermFn:
    """Build the finite-difference time derivative of a trajectory `q`.

    The derivative is taken in tangent space. The steps
    `difference(model, q[t], q[t + 1]) / dt` are differenced `order - 1` more times
    (the binomial stencil), each time divided by `dt`: velocity (1), acceleration
    (2), jerk (3), snap (4). `world_translation=True` steps each free flyer's
    position in its parent frame (the world for a floating base) instead of taking the
    translation of the SE3 log, which is expressed in the turning base frame. Its
    rotation step stays the body-frame log.

    Args:
        order: Order of the derivative, at least 1.
        dt: Time step.
        q: Name of the (B, T, nq) trajectory variable.
        world_translation: Whether free-flyer positions step in the parent frame.

    Returns:
        The term, with residual (B, T - order, nv), time-local with
        `window = order + 1`.

    Raises:
        ArgumentError: `order` below 1.
    """
    if order < 1:
        raise ArgumentError(f"order must be at least 1, got {order}")

    free_flyers = [
        joint
        for joint, kind in enumerate(model.joints)
        if isinstance(kind, JointFreeFlyer)
    ]

    # A free flyer's q and v both start with its position [tx, ty, tz].
    position_q = torch.tensor(
        [model.idx_qs[j] + k for j in free_flyers for k in range(3)],
        dtype=torch.long,
        device=model.device,
    )
    position_v = torch.tensor(
        [model.idx_vs[j] + k for j in free_flyers for k in range(3)],
        dtype=torch.long,
        device=model.device,
    )

    def derivative(value: torch.Tensor) -> torch.Tensor:
        out = difference(model, value[:, :-1], value[:, 1:])
        # Kept as one statement, so the position step is freed once copied in.
        if world_translation:
            out = out.index_copy(
                -1, position_v, value[:, 1:, position_q] - value[:, :-1, position_q]
            )
        out = out / dt
        for _ in range(order - 1):
            out = (out[:, 1:] - out[:, :-1]) / dt
        return out

    jacobian: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None
    if _all_euclidean(model):
        # Built in float64 and rounded once to the working dtype by `.to(value)`. A
        # float32 stencil was off by ~1e-7 (relative) in a float64 problem.
        coefficients = [
            (-1.0) ** (order - i) * math.comb(order, i) for i in range(order + 1)
        ]
        stencil = torch.tensor(coefficients, dtype=torch.float64) / dt**order

        def stencil_jacobian(value: torch.Tensor) -> dict[str, torch.Tensor]:
            eye = torch.eye(model.nv, dtype=value.dtype, device=value.device)
            block = stencil.to(value)[:, None, None] * eye  # (window, nv, nv)
            blocks = block.permute(1, 0, 2).expand(
                value.shape[0], value.shape[1] - order, -1, -1, -1
            )
            return {q: blocks}

        jacobian = stencil_jacobian

    return TermFn(fn=derivative, reads=(q,), jacobian=jacobian, window=order + 1)


def velocity_limit(
    model: Model, *, dt: float, fraction: float = 1.0, q: str = "q"
) -> TermFn:
    """Build the excess of the step velocity of `q` over its limit.

    The limit is `fraction` of `model.velocity_limit`, and the residual is zero inside
    it. Velocities are `finite_difference(order=1)`, signed like them. A stored limit
    of 0 means unspecified (MJCF, URDF without `velocity`, continuous / planar /
    translation joints) and does not bind, like an infinite one.

    Args:
        dt: Time step.
        fraction: Fraction of the limit that binds.
        q: Name of the (B, T, nq) trajectory variable.

    Returns:
        The term, with residual (B, T - 1, nv) and `window = 2`.
    """
    velocity = finite_difference(model, order=1, dt=dt, q=q).fn
    limit = torch.where(
        model.velocity_limit > 0, fraction * model.velocity_limit, torch.inf
    )

    def excess(value: torch.Tensor) -> torch.Tensor:
        speed = velocity(value)
        return (speed - limit).clamp_min(0.0) - (-limit - speed).clamp_min(0.0)

    return TermFn(fn=excess, reads=(q,), window=2)


__all__ = [
    "RobotManifold",
    "finite_difference",
    "frame_pose",
    "frame_position",
    "joint_limits",
    "kinematic_state",
    "manipulability",
    "rest",
    "velocity_limit",
]

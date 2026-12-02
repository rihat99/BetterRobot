"""Tests of the robot terms.

Their analytic Jacobians equal autodiff, and IK reaches reachable targets inside the
limits.
"""

import re
import warnings
from dataclasses import dataclass
from typing import ClassVar, final

import pytest
import torch
from torch._dynamo.utils import counters

import better_robot as br
from better_robot import optim, terms
from better_robot.io import ModelBuilder, build_model
from better_robot.kinematics import forward_kinematics, frame_jacobian
from better_robot.lie import so3, tangents
from better_robot.model import JointManifold, JointModel, JointRevolute
from tests.support.robots import g1_urdf, panda_urdf

FRAME = "panda_hand"


@pytest.fixture(scope="module")
def panda():
    return br.load(panda_urdf(), dtype=torch.float64)


def _random_q(model, batch, seed):
    return terms.random_start(
        model,
        model.q_neutral.expand(batch, -1),
        generator=torch.Generator().manual_seed(seed),
    )


def test_analytic_jacobians_match_autodiff(panda):
    q = _random_q(panda, 6, 0)
    q_goal = _random_q(panda, 6, 1)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
    problem = terms.ik_problem(
        panda, {FRAME: goal}, q0=q + 4.0, limit_weight=2.0, rest_weight=0.5
    )

    problem.cached(lambda pose: pose[:, :3], name="point", reads=(f"target/{FRAME}",))
    problem.residual(
        "position",
        terms.frame_position(panda, frame=FRAME, target="point"),
        kernel=optim.Huber(delta=0.1),
    )

    errors = optim.check_jacobian(problem, {"q": q + 4.0})
    assert set(errors) == {f"pose/{FRAME}", "limits", "rest", "position"}
    # 1e-5: URDF values are float32-rounded, which limits analytic-vs-autodiff
    # agreement of H.
    assert max(errors.values()) < 1e-5, errors


@pytest.mark.parametrize("angle", [0.0, 1e-3, 0.19, 0.21, 2.0, 3.14])
def test_pose_jacobian_matches_autodiff_at_every_rotation_error(panda, angle):
    """The pose Jacobian matches autodiff at every rotation error.

    The closed-form pose Jacobian switches to series below a 0.2 rad error and has
    `cot(θ/2)` near π.
    """
    q = _random_q(panda, 8, 8)
    pose = forward_kinematics(panda, q).frame_poses[:, panda.frame_id(FRAME)]
    generator = torch.Generator().manual_seed(9)
    axis = torch.nn.functional.normalize(
        torch.randn(8, 3, generator=generator, dtype=q.dtype)
    )
    offset = torch.cat(
        [torch.full((8, 3), 0.1, dtype=q.dtype), so3.exp(angle * axis)], dim=-1
    )
    goal = br.lie.se3.compose(pose, offset)

    problem = terms.ik_problem(panda, {FRAME: goal}, q0=q)
    errors = optim.check_jacobian(problem, {"q": q})
    assert errors[f"pose/{FRAME}"] < 1e-12, errors


def test_pose_jacobian_keeps_float32_digits_from_0_2_to_1_rad():
    """In float32 the pose Jacobian keeps its digits from 0.2 to 1 rad.

    In float32 the closed-form coefficients of the pose Jacobian cancel up to a 1 rad
    error: at 0.22 rad `c` was 3.2e-5 off and `dc/dθ²` 5.5e-2. On a free base, whose
    local frame Jacobian is the identity, the Jacobian is `Jr⁻¹(error)`. Oracle:
    Barfoot's closed form, `tangents.right_jacobian_inverse_se3`, in float64 at the
    float32 error, for targets 1 m and 0.2 to 1 rad away.
    """
    model = br.load(
        panda_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float32
    )
    generator = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(
        torch.randn(241, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    shift = torch.nn.functional.normalize(
        torch.randn(241, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    angles = torch.linspace(0.2, 1.0, 241, dtype=torch.float64).unsqueeze(-1)
    goal = torch.cat([shift, so3.exp(angles * axis)], dim=-1).float()

    state = forward_kinematics(model, model.q_neutral.expand(241, -1))
    term = terms.frame_pose(model, frame="panda_link0", target="goal")
    found = term.jacobian(state, goal)["q"][..., :6].double()
    expected = tangents.right_jacobian_inverse_se3(term.fn(state, goal).double())
    error = (found - expected).abs().amax((-2, -1)) / expected.abs().amax((-2, -1))
    # 8.5e-8 measured; 6.2e-7 with the closed forms from 0.2 rad.
    assert float(error.max()) < 2e-7


def test_ik_with_seeds_reaches_every_target_inside_limits(panda):
    q_goal = _random_q(panda, 32, 2)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
    q0 = _random_q(panda, 32, 3)
    generator = torch.Generator().manual_seed(4)
    result = terms.solve_ik(panda, {FRAME: goal}, q0=q0, seeds=17, generator=generator)

    q = result.x["q"]
    reached = forward_kinematics(panda, q).frame_poses[:, panda.frame_id(FRAME)]
    assert float((reached[:, :3] - goal[:, :3]).norm(dim=-1).max()) < 1e-6
    assert bool(
        ((q >= panda.lower_position_limit) & (q <= panda.upper_position_limit)).all()
    )


def test_ik_seeds_keep_the_best_start_of_each_target_and_the_first_is_q0(panda):
    """Seeds keep the best start of each target, and seed 0 is `q0`.

    Seed 0 is `q0` itself, solved in the same batch as the others: no target ends
    worse than from `q0` alone, and the kept start's loss is the one `result.loss`
    reports.
    """
    q_goal = _random_q(panda, 16, 5)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
    q0 = _random_q(panda, 16, 6)

    alone = terms.solve_ik(panda, {FRAME: goal}, q0=q0, iterations=8)
    generator = torch.Generator().manual_seed(7)
    seeded = terms.solve_ik(
        panda,
        {FRAME: goal},
        q0=q0,
        iterations=8,
        seeds=4,
        generator=generator,
    )

    assert bool((seeded.loss <= alone.loss * (1 + 1e-9)).all())
    assert bool((seeded.loss < alone.loss).any())
    assert torch.allclose(
        seeded.loss,
        terms.ik_problem(panda, {FRAME: goal}, q0=seeded.x["q"]).loss(),
        rtol=1e-12,
    )
    assert seeded.history["phase"].shape == (8, 16) and seeded.state is None


def test_ik_seeds_never_keep_a_start_whose_loss_is_nan(panda):
    """Seeds never keep a start whose loss is NaN.

    `torch.argmin` takes a NaN for the least value, so a target whose first start was
    NaN kept it over three finite random starts that reached its pose.
    """
    q_goal = _random_q(panda, 2, 8)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
    q0 = panda.q_neutral.expand(2, -1).clone()
    q0[0, 0] = float("nan")

    generator = torch.Generator().manual_seed(1)
    result = terms.solve_ik(panda, {FRAME: goal}, q0=q0, seeds=4, generator=generator)
    assert bool(torch.isfinite(result.x["q"]).all()) and bool(
        torch.isfinite(result.loss).all()
    ), result.loss


def test_a_compiled_step_serves_every_solve_without_a_graph_per_step(panda):
    """A compiled step serves every solve with one graph and matches eager.

    The step is `solve_ik(step=kinematics.compiled(solver.step))`. The driver hands
    the step `iteration=0` and a state whose normal equations ride in `extra`, with
    the same keys from `init` as from a step. Three solves of new strided targets and
    a seeds solve of the same batch compile one graph and match eager.
    """
    solver = optim.LevenbergMarquardt()
    step = br.kinematics.compiled(solver.step)
    counters.clear()

    for seed, batch, seeds in ((10, 8, 1), (11, 8, 1), (12, 8, 1), (13, 4, 2)):
        q_goal = _random_q(panda, batch, seed)
        goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
        q0 = _random_q(panda, batch, 3)

        compiled, eager = (
            terms.solve_ik(
                panda,
                {FRAME: goal},
                q0=q0,
                solver=solver,
                iterations=4,
                seeds=seeds,
                generator=torch.Generator().manual_seed(1),
                step=hook,
            )
            for hook in (step, None)
        )
        torch.testing.assert_close(compiled.x["q"], eager.x["q"], rtol=0.0, atol=1e-9)
    assert counters["stats"]["unique_graphs"] == 1


@pytest.mark.cuda
@pytest.mark.parametrize("seeds", [1, 3])
@pytest.mark.parametrize(
    "solver",
    [
        optim.LevenbergMarquardt(),
        optim.GaussNewton(damping=1e-3),
        optim.LBFGS(stop_search=False),
    ],
    ids=["lm", "gn", "lbfgs"],
)
def test_solve_ik_on_cuda_makes_no_synchronizing_call(solver, seeds):
    """A fixed-budget `solve_ik` on CUDA makes no synchronizing call.

    The fixed budget never waits for the device. Under `set_sync_debug_mode("error")`
    any synchronizing call raises, a value read back or a number copied to the device
    (Gauss-Newton's float damping once was).
    """
    model = br.load(panda_urdf(), device=torch.device("cuda"))
    q0, q_goal = (
        terms.random_start(
            model,
            model.q_neutral.expand(8, -1),
            generator=torch.Generator("cuda").manual_seed(seed),
        )
        for seed in (3, 2)
    )
    goal = forward_kinematics(model, q_goal).frame_poses[:, model.frame_id(FRAME)]

    def solve():
        generator = torch.Generator("cuda").manual_seed(1) if seeds > 1 else None

        return terms.solve_ik(
            model,
            {FRAME: goal},
            q0=q0,
            solver=solver,
            iterations=3,
            seeds=seeds,
            generator=generator,
        )

    # The model's plans and memo are built on the first call.
    solve()
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Synchronization debug mode")
        torch.cuda.set_sync_debug_mode("error")
    try:
        result = solve()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert result.x["q"].shape == q0.shape


def test_ik_seeds_take_one_pose_per_start_or_raise_shape_error(panda):
    """The seeds take one pose per start, or raise ShapeError.

    The seeds' fold pairs each row of `q0` with one pose: `(1, 1, 7)` for one row
    solves, and five poses for one row raise `ShapeError` as from a single start,
    never a raw torch error.
    """
    q0 = panda.q_neutral[None]
    q_goal = _random_q(panda, 5, 8)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]

    generator = torch.Generator().manual_seed(9)
    result = terms.solve_ik(
        panda, {FRAME: goal[:1, None]}, q0=q0, seeds=3, generator=generator
    )
    assert result.x["q"].shape == q0.shape and float(result.loss) < 1e-12
    with pytest.raises(br.exceptions.ShapeError, match="one pose"):
        terms.solve_ik(panda, {FRAME: goal}, q0=q0, seeds=3, generator=generator)


def test_ik_seeds_need_a_generator(panda):
    q0 = panda.q_neutral[None]
    goal = forward_kinematics(panda, q0).frame_poses[:, panda.frame_id(FRAME)]
    with pytest.raises(br.exceptions.ArgumentError, match="generator"):
        terms.solve_ik(panda, {FRAME: goal}, q0=q0, seeds=2)


def test_random_start_and_solve_ik_check_their_arguments(panda):
    q0 = panda.q_neutral.expand(2, -1)
    generator = torch.Generator().manual_seed(0)
    for wrong in (panda.q_neutral, q0[:, :3]):
        with pytest.raises(
            br.exceptions.ShapeError, match=f"q0 must be \\(B, {panda.nq}\\)"
        ):
            terms.random_start(panda, wrong, generator=generator)
    with pytest.raises(br.exceptions.ArgumentError, match="generator"):
        terms.random_start(panda, q0, generator=None)

    goal = forward_kinematics(panda, q0).frame_poses[:, panda.frame_id(FRAME)]
    with pytest.raises(br.exceptions.ArgumentError, match="seeds must be at least 1"):
        terms.solve_ik(panda, {FRAME: goal}, q0=q0, seeds=0)


@pytest.mark.parametrize("entry", [terms.ik_problem, terms.solve_ik])
def test_ik_entries_check_q0_and_targets_with_their_own_names(panda, entry):
    """A wrong target or `q0` fails at the entry, naming that argument.

    The error names `targets[frame]` or `q0`, not se3's names from inside the solve.
    """
    q0 = panda.q_neutral.expand(4, -1)
    goal = forward_kinematics(panda, q0).frame_poses[:, panda.frame_id(FRAME)]
    name = re.escape(f"targets[{FRAME!r}]")

    bad_calls = [
        (
            {FRAME: goal[:3]},
            q0,
            br.exceptions.ShapeError,
            rf"q0 has batch axes \(4,\) and {name} \(3,\)",
        ),
        (
            {FRAME: goal.float()},
            q0,
            br.exceptions.DtypeMismatchError,
            rf"{name}\.dtype=torch\.float32 != model\.dtype",
        ),
        (
            {FRAME: goal[:, :6]},
            q0,
            br.exceptions.ShapeError,
            rf"{name} must have shape \(\.\.\., 7\)",
        ),
        (
            {FRAME: goal},
            q0.float(),
            br.exceptions.DtypeMismatchError,
            r"q0\.dtype=torch\.float32 != model\.dtype",
        ),
        (
            {FRAME: goal},
            q0[0],
            br.exceptions.ShapeError,
            rf"q0 must be \(B, {panda.nq}\)",
        ),
    ]

    for targets, start, error, match in bad_calls:
        with pytest.raises(error, match=match):
            entry(panda, targets, q0=start)


def test_ik_problem_terms_read_the_state_by_name(panda):
    q_goal = _random_q(panda, 4, 2)
    goal = forward_kinematics(panda, q_goal).frame_poses[:, panda.frame_id(FRAME)]
    problem = terms.ik_problem(panda, {FRAME: goal}, q0=_random_q(panda, 4, 3))
    assert problem.terms[f"pose/{FRAME}"].reads[0] == "state"


def test_robot_manifold_is_a_frozen_value(panda):
    manifold = terms.RobotManifold(panda)
    with pytest.raises(AttributeError):
        manifold.model = None
    assert manifold == terms.RobotManifold(panda)


def test_robot_manifold_accepts_an_empty_batch(panda):
    # tangent_dim must not index x[0], which raises IndexError for B == 0.
    problem = optim.Problem(
        {"q": torch.zeros(0, panda.nq, dtype=torch.float64)},
        manifolds={"q": terms.RobotManifold(panda)},
    )
    problem.residual(
        "rest", terms.rest(panda, torch.zeros(panda.nq, dtype=torch.float64))
    )

    result = optim.solve(problem, optim.LevenbergMarquardt(), iterations=2)
    assert result.x["q"].shape == (0, panda.nq) and result.loss.shape == (0,)


@pytest.fixture(scope="module")
def g1():
    return br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64)


def test_limit_margin_and_manipulability_jacobians_match_autodiff(panda, g1):
    """The limit margin and manipulability Jacobians match autodiff.

    `joint_limits(margin=)` starts `margin` inside the limits and reaches
    `margin / 2` at them. The manipulability Jacobian (Lie brackets of the world
    columns) equals autodiff on an arm and on a floating base, and the row form
    (`hinge=False`) is `threshold - w`, whose hinge is the cost form.
    """
    upper = panda.upper_position_limit
    # Under half of every range, the gripper's 0.04 m included.
    limits = terms.joint_limits(panda, margin=0.01)
    torch.testing.assert_close(
        limits.fn(torch.stack((upper - 0.01, upper))),
        torch.stack((0 * upper, 0.005 + 0 * upper)),
    )

    for model, frame in ((panda, FRAME), (g1, "left_rubber_hand")):
        q = _random_q(model, 8, 5)
        problem = optim.Problem({"q": q}, manifolds={"q": terms.RobotManifold(model)})
        problem.cached(terms.kinematic_state(model), name="state")
        problem.residual(
            "manipulability", terms.manipulability(model, frame=frame, threshold=0.05)
        )
        problem.residual(
            "row", terms.manipulability(model, frame=frame, threshold=0.05, hinge=False)
        )
        if model is panda:
            problem.residual(
                "limits",
                terms.joint_limits(panda, margin=torch.linspace(0.0, 0.3, panda.nq)),
            )

        residuals = problem.residuals()
        assert all(bool((value > 0).any()) for value in residuals.values()) and len(
            residuals
        ) == 2 + (model is panda)

        gap = residuals["row"]
        hinged = torch.where(gap < 0.05, gap.clamp_min(0.0).square() / 0.1, gap - 0.025)
        torch.testing.assert_close(residuals["manipulability"], hinged)

        errors = optim.check_jacobian(problem)
        assert max(errors.values()) < 1e-12, errors


def test_limit_margin_spares_non_euclidean_coordinates_and_stops_at_mid_range(panda):
    """The margin spares non-Euclidean coordinates and stops at mid-range.

    The margin shifts Euclidean coordinates only: a spherical or planar root at its
    neutral value costs nothing. A range under twice the margin, the gripper's 0.04 m
    against 0.1, gets half its range: zero at mid-range, a quarter of the range at
    the limits.
    """
    for root in (br.model.JointSpherical(), br.model.JointPlanar()):
        model = br.load(panda_urdf(), dtype=torch.float64, root_joint=root)
        residual = terms.joint_limits(model, margin=0.1).fn(model.q_neutral[None])
        assert bool((residual[0, : model.nq - panda.nq] == 0).all()), residual

    limits = terms.joint_limits(panda, margin=0.1)
    lower = panda.lower_position_limit
    upper = panda.upper_position_limit
    torch.testing.assert_close(
        limits.fn((lower + upper)[None] / 2),
        torch.zeros(1, panda.nq, dtype=torch.float64),
    )
    torch.testing.assert_close(
        limits.fn(upper[None])[0, -1], torch.tensor(0.01, dtype=torch.float64)
    )


def test_manipulability_jacobian_is_zero_where_the_frame_is_exactly_singular(panda):
    """The manipulability Jacobian is zero where the frame is exactly singular.

    Only two joints move the origin of `panda_link3`, so its manipulability is 0 at
    every configuration, and most of these round to exactly 0. The Jacobian is the
    zero subgradient, not rounding noise divided by 0 (1e289), and the autodiff route
    of a mimic-driven frame is 0 too, not NaN.
    """
    q = _random_q(panda, 64, 6)
    state = forward_kinematics(panda, q)
    term = terms.manipulability(panda, frame="panda_link3", threshold=0.05)
    torch.testing.assert_close(
        term.fn(state),
        torch.full((64, 1), 0.025, dtype=torch.float64),
        rtol=0,
        atol=1e-9,
    )
    assert float(term.jacobian(state)["q"].abs().max()) < 1e-8

    problem = optim.Problem({"q": q}, manifolds={"q": terms.RobotManifold(panda)})
    problem.cached(terms.kinematic_state(panda), name="state")
    problem.residual("autodiff", optim.TermFn(fn=term.fn, reads=term.reads))
    assert float(problem.linearize()[0].g.abs().max()) < 1e-8


def test_manipulability_hessian_through_autodiff_is_that_of_w(panda):
    """The autodiff Hessian of manipulability is that of `w`.

    Holding the QR basis of the Jacobian rows constant dropped a second-order term:
    the autodiff Hessian of `w` was off by up to 1.4 times its largest entry. Oracle:
    autodiff of the plain float64 `sqrt(det(J Jᵀ))`.
    """
    term = terms.manipulability(panda, frame=FRAME, threshold=1.0, hinge=False)
    frame = panda.frame_id(FRAME)

    def size(q):
        return 1.0 - term.fn(forward_kinematics(panda, q[None]))[0, 0]

    def plain(q):
        state = forward_kinematics(panda, q[None])
        rows = frame_jacobian(panda, state, frame=frame)[0, :3]
        return torch.linalg.det(rows @ rows.mT).sqrt()

    for q in _random_q(panda, 4, 7):
        expected = torch.autograd.functional.hessian(plain, q)
        torch.testing.assert_close(
            torch.autograd.functional.hessian(size, q), expected, rtol=0.0, atol=1e-12
        )


def _elbow_arm():
    """Build a float32 arm of a yaw, then two pitch joints with 1 m links.

    The frame `tip` sits at its end.
    """
    builder = ModelBuilder("elbow_arm")
    for body in ("base", "upper", "fore", "hand"):
        builder.add_body(body, mass=1.0, inertia=0.01 * torch.eye(3))

    place = [torch.tensor([x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) for x in (0.0, 1.0)]
    for name, axis, parent, child, origin in (
        ("yaw", (0.0, 0.0, 1.0), "base", "upper", place[0]),
        ("shoulder", (0.0, 1.0, 0.0), "upper", "fore", place[0]),
        ("elbow", (0.0, 1.0, 0.0), "fore", "hand", place[1]),
    ):
        builder.add_joint(
            name,
            kind=JointRevolute(axis=axis),
            parent=parent,
            child=child,
            origin=origin,
        )

    builder.add_frame("tip", parent="hand", placement=place[1])
    return build_model(builder.finalize())


def test_manipulability_keeps_float32_digits_near_a_singularity():
    """In float32, manipulability keeps its digits near a singularity.

    `det(J Jᵀ)` squared the condition number: in float32, an elbow 1e-4 rad from
    straight read `w` 3.5 times too large and its gradient 100 % off. Oracle: the
    arm's closed form `w = (cos q2 + cos(q2 + q3)) |sin q3|` (a yaw, then two pitch
    joints with 1 m links) and its derivatives, in float64.
    """
    arm = _elbow_arm()
    q = torch.tensor(
        [[0.3, 0.2, 1e-4], [0.3, 0.2, 1e-3], [0.5, 1.0, 3e-3]], dtype=torch.float64
    )

    _, q2, q3 = q.unbind(-1)
    reach = q2.cos() + (q2 + q3).cos()
    size = reach * q3.sin()
    slope = torch.stack(
        [
            0 * q2,
            -(q2.sin() + (q2 + q3).sin()) * q3.sin(),
            reach * q3.cos() - (q2 + q3).sin() * q3.sin(),
        ],
        -1,
    )

    term = terms.manipulability(arm, frame="tip", threshold=1.0, hinge=False)
    state = forward_kinematics(arm, q.float())
    torch.testing.assert_close(
        1.0 - term.fn(state)[:, 0].double(), size, rtol=1e-3, atol=0.0
    )
    torch.testing.assert_close(
        -term.jacobian(state)["q"][:, 0].double(), slope, rtol=0.0, atol=1e-5
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_manipulability_autodiff_gradient_is_finite_at_singular_configurations_under_any_weight(  # noqa: E501
    dtype,
):
    """The autodiff gradient of manipulability is finite at singular poses.

    Where the determinant rounds to 0, autodiff divided the upstream gradient by a
    floor of `tiny`. From an upstream of 8 it overflowed, inf times the exact 0 of the
    curvature term gave NaN, and Adam at weight 100 drove `q` to NaN. Oracles: the
    gradient is linear in the scale of the residual (1 against 100 and 1e6), and Adam
    is invariant to a constant scale of the gradient (weight 1 against 100).
    """
    panda = br.load(panda_urdf(), dtype=dtype)
    arm = _elbow_arm().to(dtype=dtype)
    straight = torch.tensor(
        [[0.3, 0.2, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.0], [0.3, 0.2, 1e-30]],
        dtype=dtype,
    )
    tolerance = 1e-6 if dtype == torch.float32 else 1e-12

    # The gradient is linear in the scale of the residual.
    for model, frame, start in (
        (panda, "panda_link3", _random_q(panda, 8, 6)),
        (arm, "tip", straight),
    ):
        term = terms.manipulability(model, frame=frame, threshold=0.05)
        q = start.clone().requires_grad_(True)

        scaled = [
            torch.autograd.grad(
                (scale * term.fn(forward_kinematics(model, q))).sum(), q
            )[0]
            / scale
            for scale in (1.0, 100.0, 1e6)
        ]
        for gradient in scaled[1:]:
            torch.testing.assert_close(gradient, scaled[0], rtol=0.0, atol=tolerance)

    # Adam ends at the same point under weights 1 and 100.
    start = torch.tensor([[0.3, 0.2, 0.0], [0.3, 0.2, 0.4]], dtype=dtype)
    solutions = []
    for weight in (1.0, 100.0):
        problem = optim.Problem({"q": start}, manifolds={"q": terms.RobotManifold(arm)})
        problem.cached(terms.kinematic_state(arm), name="state")
        problem.residual(
            "manipulability",
            terms.manipulability(arm, frame="tip", threshold=0.5),
            weight=weight,
        )
        solver = optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=1e-2))
        solutions.append(optim.solve(problem, solver, iterations=5).x["q"])
    torch.testing.assert_close(solutions[1], solutions[0], rtol=0.0, atol=1e-6)


def test_finite_difference_any_order_in_world_translation_and_velocity_limit(g1):
    generator = torch.Generator().manual_seed(0)
    q = br.kinematics.integrate(
        g1,
        g1.q_neutral.expand(1, 8, -1),
        0.3 * torch.randn(1, 8, g1.nv, generator=generator, dtype=torch.float64),
    )
    dt = 1 / 30

    # World-frame root step, body-frame root rotation step and joint steps. The jerk
    # is the second difference of the steps.
    relative = so3.compose(so3.inverse(q[:, :-1, 3:7]), q[:, 1:, 3:7])
    rotation = so3.log(relative)
    step = torch.cat(
        [q[:, 1:, :3] - q[:, :-1, :3], rotation, q[:, 1:, 7:] - q[:, :-1, 7:]], dim=-1
    )
    jerk = step[:, 2:] - 2 * step[:, 1:-1] + step[:, :-2]
    term = terms.finite_difference(g1, order=3, dt=dt, world_translation=True)
    torch.testing.assert_close(term.fn(q), jerk / dt**3, rtol=1e-9, atol=1e-6)

    limit = terms.velocity_limit(g1, dt=dt, fraction=0.1)
    speed = terms.finite_difference(g1, order=1, dt=dt).fn(q)
    excess = (speed.abs() - 0.1 * g1.velocity_limit).clamp_min(0.0)
    torch.testing.assert_close(limit.fn(q), speed.sign() * excess)
    # The root has no limit.
    assert bool((excess[..., 6:] > 0).any()) and bool((limit.fn(q)[..., :6] == 0).all())
    # MJCF stores 0, and a stored 0 is no limit, not a zero one.
    unset = g1.with_values(velocity_limit=torch.zeros_like(g1.velocity_limit))
    assert bool((terms.velocity_limit(unset, dt=dt).fn(q) == 0).all())

    problem = optim.Problem(
        {"q": q}, manifolds={"q": terms.RobotManifold(g1)}, time=("q",)
    )
    problem.residual("jerk", term)
    problem.residual("velocity_limit", limit)
    assert max(optim.check_jacobian(problem).values()) < 1e-9


# A joint kind that stores a rotation vector: nq == nv == 3, but on its own manifold.
# The library's ball joint does not store this, singular at pi, but a user kind may
# still choose it.
ROTATION_VECTOR = JointManifold(
    name="rotation_vector",
    nq=3,
    nv=3,
    integrate=lambda q, v: so3.log(so3.compose(so3.exp(q), so3.exp(v))),
    difference=lambda q0, q1: so3.log(
        so3.compose(so3.inverse(so3.exp(q0)), so3.exp(q1))
    ),
)


@final
@dataclass(frozen=True)
class JointRotationVector(JointModel):
    """Ball joint in exponential coordinates.

    `q` is a rotation vector, and `v` is the body angular velocity.
    """

    nq: ClassVar[int] = 3
    nv: ClassVar[int] = 3
    manifold: ClassVar[JointManifold] = ROTATION_VECTOR
    axis: ClassVar[None] = None

    def placement(self, q: torch.Tensor) -> torch.Tensor:
        """Return the joint placement, a pure rotation.

        Args:
            q: (..., 3) rotation vectors.

        Returns:
            (..., 7) placements.
        """
        return torch.cat((torch.zeros_like(q), so3.exp(q)), -1)

    def motion_subspace(self, q: torch.Tensor) -> torch.Tensor:
        """Return the motion subspace, the identity on the angular rows.

        Args:
            q: (..., 3) rotation vectors.

        Returns:
            (..., 6, 3) motion subspaces.
        """
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        return torch.cat((torch.zeros_like(eye), eye)).expand(*q.shape[:-1], 6, 3)

    def neutral(self) -> torch.Tensor:
        return torch.zeros(3)

    def random(
        self, generator: torch.Generator, *, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """Draw a uniform rotation vector inside the bounds.

        Args:
            generator: The generator of the draw.
            lower: (3,) lower bound.
            upper: (3,) upper bound.

        Returns:
            (3,) rotation vector.
        """
        return lower + (upper - lower) * torch.rand(
            3, generator=generator, dtype=lower.dtype
        )


def test_terms_follow_the_declared_manifold_not_nq_equal_nv():
    """Terms follow the declared manifold of a joint, not `nq == nv`.

    A rotation-vector joint has `nq == nv` but is not a vector space: it gets no
    bound, sample or identity Jacobian.
    """
    builder = ModelBuilder("rotation_vector_arm")
    base = builder.add_body("base")
    link = builder.add_body("link")
    tip = builder.add_body("tip")
    builder.add_joint(
        "ball",
        kind=JointRotationVector(),
        parent=base,
        child=link,
        lower=-1.0,
        upper=1.0,
    )

    origin = torch.tensor([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0])
    elbow = JointRevolute(axis=(0.0, 1.0, 0.0))
    builder.add_joint(
        "elbow",
        kind=elbow,
        parent=link,
        child=tip,
        origin=origin,
        lower=-2.0,
        upper=2.0,
    )

    model = build_model(builder.finalize()).to(dtype=torch.float64)
    q_columns, v_columns = br.kinematics.euclidean_columns(model)
    assert q_columns.tolist() == [3] and v_columns.tolist() == [3]

    manifold = terms.RobotManifold(model)
    x = torch.tensor([[0.0, 0.0, 0.9, 0.3]], dtype=torch.float64)
    low, high = manifold.tangent_bounds(
        x, lower=model.lower_position_limit, upper=model.upper_position_limit
    )
    # A rotation step is no box step.
    assert bool(torch.isinf(low[:, :3]).all() and torch.isinf(high[:, :3]).all())
    torch.testing.assert_close(high[:, 3:], model.upper_position_limit[3:] - x[:, 3:])

    q = torch.tensor([[0.8, -0.7, 1.3, 2.5]], dtype=torch.float64)
    for term in (terms.rest(model, model.q_neutral), terms.joint_limits(model)):
        # Autodiff through retract is right on any manifold.
        assert term.jacobian is None

    path = torch.stack([q[0] * (0.2 * t) for t in range(5)])[None]
    problem = optim.Problem({"q": path}, manifolds={"q": manifold}, time=("q",))
    problem.residual("rest", terms.rest(model, model.q_neutral), window=1)
    problem.residual("limits", terms.joint_limits(model), window=1)
    problem.residual("acceleration", terms.finite_difference(model, order=2, dt=0.1))
    errors = optim.check_jacobian(problem)
    assert (
        set(errors) == {"rest", "limits", "acceleration"}
        and max(errors.values()) < 1e-9
    ), errors

    neutral = model.q_neutral.expand(4, -1)
    generator = torch.Generator().manual_seed(0)
    start = terms.random_start(model, neutral, generator=generator)
    # Only the elbow is sampled.
    assert bool((start[:, :3] == 0).all()) and bool((start[:, 3] != 0).all())

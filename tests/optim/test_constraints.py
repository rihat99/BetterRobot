"""Tests of equality and inequality terms on `Problem`.

They also test `SequentialQP`, the solver that holds such terms.
"""

import pytest
import torch

from better_robot import exceptions, optim
from better_robot.optim.linearization import linearize

PLANE = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)


# Eight draws at two scales, each a seed, a number of problems, the spread of the
# targets and the spread of the starts.
DRAWS = tuple(
    (100 + seed, 256, *spread)
    for seed in range(8)
    for spread in ((2.0, 0.3), (5.0, 1.0))
)


def _square(x: torch.Tensor) -> torch.Tensor:
    return (x * x).sum(-1, keepdim=True)


def _fit(
    case: str = "",
    draws: tuple[tuple[int, int, float, float], ...] = ((0, 64, 2.0, 0.3),),
) -> tuple[optim.Problem, torch.Tensor]:
    """Build points of three variables, each pulled to its target.

    There are 64 points unless `draws` says otherwise. The constraint is that of
    `case`: a box, a plane, the unit ball or the unit sphere.

    Returns:
        The problem and its closed-form optimum.
    """
    targets = []
    starts = []
    for seed, count, far, near in draws:
        generator = torch.Generator().manual_seed(seed)
        targets.append(
            torch.randn(count, 3, dtype=torch.float64, generator=generator) * far
        )
        starts.append(
            torch.randn(count, 3, dtype=torch.float64, generator=generator) * near
        )

    target = torch.cat(targets)
    start = torch.cat(starts)
    norm = target.norm(dim=-1, keepdim=True)

    if case == "box":
        bounds = {
            "x": (
                torch.full((3,), -0.5, dtype=torch.float64),
                torch.full((3,), 0.7, dtype=torch.float64),
            )
        }
        problem = optim.Problem(
            {"x": start.clamp(-0.5, 0.7)}, data={"target": target}, bounds=bounds
        )
    else:
        problem = optim.Problem({"x": start}, data={"target": target})

    problem.residual("fit", lambda x, target: x - target)

    # Add the constraint of the case and return its closed-form optimum.
    if case == "box":
        return problem, target.clamp(-0.5, 0.7)

    if case == "plane":
        problem.equality("plane", lambda x: (x * PLANE).sum(-1, keepdim=True) - 0.5)
        plane_value = (target * PLANE).sum(-1, keepdim=True) - 0.5
        return problem, target - PLANE * (plane_value / (PLANE * PLANE).sum())

    if case == "ball":
        problem.inequality("ball", lambda x: (x * x).sum(-1, keepdim=True), upper=1.0)
        return problem, torch.where(norm > 1, target / norm, target)

    if case == "sphere":
        problem.equality("sphere", lambda x: (x * x).sum(-1, keepdim=True) - 1.0)
        return problem, target / norm

    return problem, target


def test_constraint_terms_are_rows_scaled_by_their_weight_and_no_part_of_the_loss() -> (
    None
):
    problem, _ = _fit()
    x = problem.variables["x"]

    # A weighted ball, a corner with its own Jacobian and a weight per row, and an
    # equality.
    problem.inequality(
        "ball", lambda x: (x * x).sum(-1, keepdim=True), upper=1.0, weight=2.0
    )

    low = torch.tensor([-0.5, -0.25], dtype=torch.float64)
    corner = optim.TermFn(
        fn=lambda x: x[:, :2],
        reads=("x",),
        jacobian=lambda x: {
            "x": torch.eye(3, dtype=x.dtype)[:2].expand(x.shape[0], 2, 3)
        },
    )
    problem.inequality(
        "corner",
        corner,
        lower=low,
        weight=torch.tensor([1.0, 3.0], dtype=torch.float64),
    )
    problem.equality("sum", lambda x: x.sum(-1, keepdim=True))

    assert [problem.terms[name].kind for name in ("ball", "corner", "sum")] == [
        "inequality",
        "inequality",
        "equality",
    ]

    # The loss holds the residual only. The rows hold each constraint times its
    # weight, with its bounds and its violation.
    _, loss, losses, rows = linearize(problem)
    torch.testing.assert_close(loss, 0.5 * ((x - problem.data["target"]) ** 2).sum(-1))
    assert set(losses) == {"fit"} and rows is not None
    weighted_rows = torch.cat(
        [
            2 * (x * x).sum(-1, keepdim=True),
            x[:, :1],
            3 * x[:, 1:2],
            x.sum(-1, keepdim=True),
        ],
        dim=1,
    )
    torch.testing.assert_close(rows.value, weighted_rows)

    torch.testing.assert_close(rows.jacobian[:, 0], 4 * x)  # autodiff, weighted
    torch.testing.assert_close(
        rows.jacobian[:, 2], torch.tensor([0.0, 3.0, 0.0], dtype=x.dtype).expand(64, 3)
    )

    torch.testing.assert_close(
        rows.lower[:, 1:], torch.tensor([-0.5, -0.75, 0.0], dtype=x.dtype).expand(64, 3)
    )
    torch.testing.assert_close(
        rows.upper[:, [0, 3]], torch.tensor([2.0, 0.0], dtype=x.dtype).expand(64, 2)
    )
    assert bool((rows.lower[:, 0] == -torch.inf).all()) and bool(
        (rows.upper[:, 1:3] == torch.inf).all()
    )

    violations = torch.stack(
        [(x * x).sum(-1) - 1, -0.5 - x[:, 0], -0.25 - x[:, 1], x.sum(-1).abs()]
    )
    unweighted = violations.amax(0)
    torch.testing.assert_close(rows.violation, unweighted.clamp_min(0.0))
    assert max(optim.check_jacobian(problem).values()) < 1e-6

    # A frozen coordinate gets a zero Jacobian column, and a zero weight drops the
    # ball's row.
    frozen = problem.with_(
        free={"x": torch.tensor([True, False, True])}, weights={"ball": 0.0}
    )
    held = linearize(frozen)[3]
    assert (
        held is not None
        and held.value.shape == (64, 3)
        and bool((held.jacobian[:, :, 1] == 0).all())
    )


@pytest.mark.parametrize(
    ("case", "steps"), [("box", 5), ("plane", 25), ("ball", 50), ("sphere", 70)]
)
def test_sequential_qp_reaches_the_closed_form_optimum(case: str, steps: int) -> None:
    """SequentialQP ends within 1e-6 of the optimum and of the constraint.

    This holds for every problem within `steps` steps. The ball and the sphere press
    on the solution with a curvature the rows do not carry (multipliers up to 3), and
    the damping finds it.
    """
    problem, optimum = _fit(case)
    phase = optim.Phase(optim.SequentialQP(), steps, stop_every=0)
    result = optim.run(problem, [phase])

    assert float((result.x["x"] - optimum).norm(dim=-1).max()) < 1e-6
    assert float(result.diagnostics["phase"]["violation"][-1].max()) < 1e-6


@pytest.mark.parametrize(
    ("case", "steps"), [("box", 5), ("plane", 25), ("ball", 50), ("sphere", 75)]
)
def test_the_step_budget_of_a_closed_form_holds_on_every_draw(
    case: str, steps: int
) -> None:
    """Every draw ends within 1e-6 of its closed-form optimum in `steps` steps.

    There are eight draws of 256 problems at two scales. The slowest draw is within
    1e-6 of its optimum after 2, 22, 44 and 65 steps.
    """
    problem, optimum = _fit(case, DRAWS)
    phase = optim.Phase(optim.SequentialQP(), steps, stop_every=0)
    result = optim.run(problem, [phase])
    assert float((result.x["x"] - optimum).norm(dim=-1).max()) < 1e-6


@pytest.mark.parametrize("weight", [1.0, 1e4])
def test_a_step_that_a_row_forces_is_shortened_until_it_is_taken(weight: float) -> None:
    """Starts near the sphere's centre reach the optimum and are done.

    From near the centre of the unit sphere, the linearized row asks for a step of
    50. No damping shortens it at a weight where the row does not give way, but the
    radius does.
    """
    start = torch.tensor(
        [[0.01, 0.0, 0.0], [0.05, 0.02, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    target = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64).expand(4, 3)
    problem = optim.Problem({"x": start}, data={"target": target})
    problem.residual("fit", lambda x, target: x - target)
    problem.equality("sphere", lambda x: _square(x) - 1.0, weight=weight)

    phase = optim.Phase(optim.SequentialQP(), 100, stop_every=0)
    result = optim.run(problem, [phase])
    assert (
        float(
            (result.x["x"] - target / target.norm(dim=-1, keepdim=True))
            .norm(dim=-1)
            .max()
        )
        < 1e-6
    )
    assert bool(result.done.all())


def test_no_problem_is_done_outside_a_constraint_it_can_meet() -> None:
    """Every problem ends on the unit circle and under the line `y <= 0.5`.

    The starts are as far from the origin as the targets.
    """
    generator = torch.Generator().manual_seed(1)
    target = torch.randn(256, 2, dtype=torch.float64, generator=generator) * 2
    start = torch.randn(256, 2, dtype=torch.float64, generator=generator) * 2
    problem = optim.Problem({"x": start}, data={"target": target})
    problem.residual("fit", lambda x, target: x - target)
    problem.equality("circle", lambda x: _square(x) - 1.0)
    problem.inequality("below", lambda x: x[:, 1:], upper=0.5)

    phase = optim.Phase(optim.SequentialQP(), 60, stop_every=0)
    x = optim.run(problem, [phase]).x["x"]
    assert (
        float((_square(x) - 1.0).abs().max()) < 1e-6
        and float(x[:, 1].max()) < 0.5 + 1e-6
    )


def test_rows_that_say_the_same_thing_twice_do_not_stall_the_steps() -> None:
    """A ball row beside the sphere row still lets the solve reach the optimum.

    The unit ball and the unit sphere hold the same surface, so their multipliers are
    not unique and drift apart (to hundreds). The merit's price does not follow them.
    """
    problem, optimum = _fit("sphere")
    problem.inequality("ball", _square, upper=1.0)
    phase = optim.Phase(optim.SequentialQP(), 150, stop_every=0)
    result = optim.run(problem, [phase])
    assert float((result.x["x"] - optimum).norm(dim=-1).max()) < 1e-6


def test_a_zero_weight_switches_a_row_off_and_a_negative_number_is_refused() -> None:
    """A zero weight switches a row off, and a negative weight is refused.

    Each problem holds one of `x0 <= 0.5` and `x1 <= 0.5` and has the other switched
    off by a zero entry of the weight. The row that is off holds nothing and adds no
    violation (it was 0 / 0, which froze `State.x`).
    """
    start = torch.full((2, 3), 0.1, dtype=torch.float64)
    problem = optim.Problem(
        {"x": start}, data={"target": torch.full((2, 3), 2.0, dtype=torch.float64)}
    )
    problem.residual("fit", lambda x, target: x - target)
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    problem.inequality("corner", lambda x: x[:, :2], upper=0.5, weight=weight)

    phase = optim.Phase(optim.SequentialQP(), 30, stop_every=0)
    result = optim.run(problem, [phase])
    expected = torch.tensor([[0.5, 2.0, 2.0], [2.0, 0.5, 2.0]], dtype=torch.float64)
    torch.testing.assert_close(result.x["x"], expected, atol=1e-6, rtol=0.0)
    assert float(result.diagnostics["phase"]["violation"].max()) < 1e-6

    with pytest.raises(exceptions.ArgumentError, match="at least 0"):
        problem.with_(weights={"corner": -1.0})
    with pytest.raises(exceptions.ArgumentError, match="at least 0"):
        _fit()[0].equality("sum", lambda x: x.sum(-1, keepdim=True), weight=-1.0)


def test_the_reported_point_never_leaves_the_tolerance_while_the_iterate_does() -> None:
    problem, _ = _fit("ball")
    worst, outside = [], []

    def record(_: optim.Problem, state: optim.State) -> None:
        excess = ((state.x["x"] ** 2).sum(-1) - 1.0).max()
        worst.append(excess)
        iterate_excess = ((state.extra["iterate"][0]["x"] ** 2).sum(-1) - 1.0).max()
        outside.append(iterate_excess)

    phase = optim.Phase(optim.SequentialQP(), 30, stop_every=0, on_step=record)
    optim.run(problem, [phase])
    assert float(torch.stack(worst).max()) <= 1e-4 < float(torch.stack(outside).max())


def test_a_problem_is_not_done_while_its_iterate_is_outside_the_tolerance() -> None:
    """Loose tolerances stop no problem whose iterate is outside the ball.

    With tolerances loose enough to stop at any step, a problem still runs until its
    iterate is within `tolerance` of the ball it had left.
    """
    problem, _ = _fit("ball")
    left = []
    solver = optim.SequentialQP(gradient_tolerance=1e3, step_tolerance=1e3)
    record = lambda _, state: left.append(  # noqa: E731
        state.extra["rows"].violation.max(),
    )
    result = optim.run(problem, [optim.Phase(solver, 30, stop_every=0, on_step=record)])

    assert result.state is not None and float(torch.stack(left).max()) > 1e-4
    assert (
        bool(result.done.all())
        and float(result.state.extra["rows"].violation.max()) <= 1e-4
    )


def test_a_coordinate_no_residual_reads_is_damped_as_in_levenberg_marquardt() -> None:
    """A coordinate that only a scalar term reads reaches the optimum (1, 1).

    `x1` is read by a scalar term only, whose curvature the normal equations leave
    out, so its diagonal is 0. A damping in units of the diagonal added nothing there.
    Its steps ran to the box and were refused until the damping reached 2.6e10, which
    held `x0` at 3e-7 after 30 steps. The optimum is (1, 1).
    """
    box = torch.full((2,), 10.0, dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(1, 2, dtype=torch.float64)}, bounds={"x": (-box, box)}
    )
    problem.residual("fit", lambda x: x[:, :1] - 1.0)
    problem.scalar("bowl", lambda x: (x[:, 1] - 1.0) ** 2)

    phase = optim.Phase(optim.SequentialQP(), 30, stop_every=0)
    result = optim.run(problem, [phase])
    torch.testing.assert_close(
        result.x["x"], torch.ones(1, 2, dtype=torch.float64), atol=1e-5, rtol=0
    )


def test_only_sequential_qp_takes_constraint_terms() -> None:
    problem, _ = _fit("ball")

    # A solver of costs only refuses a constraint term and takes it at zero weight.
    cost_only = [
        optim.LevenbergMarquardt(),
        optim.GaussNewton(),
        optim.LBFGS(),
        optim.TorchOptim(torch.optim.Adam),
    ]
    for solver in cost_only:
        with pytest.raises(exceptions.ArgumentError, match="SequentialQP"):
            optim.solve(problem, solver, iterations=1)
        optim.solve(problem.with_(weights={"ball": 0.0}), solver, iterations=1)

    # solve_constrained and solve_layer refuse an active constraint term and run once
    # it is switched off.
    problem.residual("wall", lambda x: x[:, :1] - 0.2)
    with pytest.raises(exceptions.ArgumentError, match="registered as inequality"):
        optim.solve_constrained(
            problem, optim.LevenbergMarquardt(), inequalities=["wall"]
        )
    with pytest.raises(exceptions.ArgumentError, match="residual terms only"):
        optim.solve_layer(problem, optim.SequentialQP())

    off = problem.with_(weights={"ball": 0.0})
    held = optim.solve_constrained(
        off, optim.LevenbergMarquardt(), inequalities=["wall"]
    )
    assert (
        float((held.x["x"][:, 0] - 0.2).max()) < 1e-4
        and float((held.x["x"] ** 2).sum(-1).max()) > 1.0
    )
    optim.solve_layer(off, optim.LevenbergMarquardt())

    # SequentialQP refuses a problem with neither constraint terms nor bounds, an
    # inequality needs a bound, and SequentialQP refuses bad options.
    with pytest.raises(exceptions.ArgumentError, match="neither"):
        optim.solve(_fit()[0], optim.SequentialQP(), iterations=1)
    with pytest.raises(exceptions.ArgumentError, match="lower"):
        _fit()[0].inequality("open", lambda x: x)
    with pytest.raises(exceptions.ArgumentError, match="gain"):
        optim.SequentialQP(gain=0.0)
    with pytest.raises(exceptions.ArgumentError, match="tolerance"):
        optim.SequentialQP(tolerance=0.0)

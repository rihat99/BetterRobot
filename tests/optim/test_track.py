"""Tests of `optim.track`, one step of differential inverse kinematics.

Each call solves one warm-started quadratic program.
"""

import pytest
import torch

from better_robot import exceptions, optim


def _chase() -> tuple[optim.Problem, torch.Tensor]:
    """Build 16 points in the plane that chase moving targets.

    The targets move from (0, 0) to (2, 1.5) over 40 calls and are then held. The
    problem has the row `x0 <= 0.5` and the box `x1` in [-1, 1].

    Returns:
        The problem and the (60, 16, 2) targets.
    """
    mean_end = torch.tensor([2.0, 1.5], dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(16, 2, generator=generator, dtype=torch.float64)
    end = mean_end + 0.1 * noise
    share = (torch.arange(1, 61, dtype=torch.float64) / 40).clamp(max=1.0)
    targets = share[:, None, None] * end

    bounds = {
        "x": (
            torch.tensor([-torch.inf, -1.0], dtype=torch.float64),
            torch.tensor([torch.inf, 1.0], dtype=torch.float64),
        )
    }
    problem = optim.Problem(
        {"x": torch.zeros(16, 2, dtype=torch.float64)},
        data={"target": targets[0]},
        bounds=bounds,
    )
    problem.residual("chase", lambda x, target: x - target)
    problem.inequality("wall", lambda x: x[:, :1], upper=0.5)
    return problem, targets


def test_a_linear_row_and_the_box_close_in_by_at_most_the_gain_per_call_and_hold() -> (
    None
):
    """Each call closes in on the row and box by at most the gain, then holds.

    For rows linear in `x` the barrier is exact. Each call keeps `1 - gain` of the
    distance to the row and to the box, no step exceeds `step`, and the points end
    at the feasible point nearest their targets.
    """
    problem, targets = _chase()
    x = dict(problem.variables)
    warm = None
    for target in targets:
        before = torch.stack((0.5 - x["x"][:, 0], 1.0 - x["x"][:, 1]))
        retargeted = problem.with_(data={"target": target})
        new, warm = optim.track(retargeted, x, warm=warm, gain=0.4, step=0.08)
        after = torch.stack((0.5 - new["x"][:, 0], 1.0 - new["x"][:, 1]))

        assert float(after.min()) >= -1e-9
        assert float((0.6 * before - after).max()) <= 1e-6
        assert float((new["x"] - x["x"]).abs().max()) <= 0.08 + 1e-12
        x = new

    final = x["x"]
    nearest = torch.tensor([0.5, 1.0], dtype=torch.float64).expand(16, 2)
    torch.testing.assert_close(final, nearest, rtol=0, atol=1e-6)


def test_track_refuses_what_it_cannot_step() -> None:
    """Track refuses bad options and banded problems, and steps a free problem.

    It refuses a gain outside (0, 1], a negative damping, a step limit that is not
    positive or has the wrong shape, and banded normal equations. A problem with
    nothing but a step limit is stepped.
    """
    problem, _ = _chase()
    x = dict(problem.variables)
    for options in (
        {"gain": 0.0},
        {"gain": 1.5},
        {"damping": -1.0},
        {"step": 0.0},
        {"step": -0.1},
    ):
        with pytest.raises(exceptions.ArgumentError):
            optim.track(problem, x, **{"step": 0.1} | options)
    with pytest.raises(exceptions.ShapeError):
        optim.track(problem, x, step=torch.ones(3, dtype=torch.float64))

    # A problem with nothing but a step limit.
    free = optim.Problem({"x": torch.zeros(4, 2)}, data={"target": torch.ones(4, 2)})
    free.residual("chase", lambda x, target: x - target)
    assert optim.track(free, dict(free.variables), step=0.1)[0]["x"].shape == (4, 2)

    # A time axis with a windowed residual gives banded normal equations.
    timed = optim.Problem(
        {"x": torch.zeros(2, 5, 2)},
        time=("x",),
        bounds={"x": (-torch.ones(2), torch.ones(2))},
    )
    timed.residual("smooth", lambda x: x[:, 1:] - x[:, :-1], window=2)
    with pytest.raises(exceptions.ArgumentError):
        optim.track(timed, dict(timed.variables), step=0.1)


def _walled() -> optim.Problem:
    """Build 64 points in six dimensions that chase far targets.

    24 random rows press on the points at once.
    """
    generator = torch.Generator().manual_seed(0)
    walls = torch.randn(24, 6, generator=generator, dtype=torch.float64)
    target = 3 * torch.randn(64, 6, generator=generator, dtype=torch.float64)

    problem = optim.Problem(
        {"x": torch.zeros(64, 6, dtype=torch.float64)}, data={"target": target}
    )
    problem.residual("chase", lambda x, target: x - target)
    problem.inequality("walls", lambda x: x @ walls.T, upper=1.0)
    return problem


def test_more_iterations_per_call_make_more_programs_exact() -> None:
    """More iterations per call make more of the 64 programs exact.

    `iterations` reaches `solve_qp`. One cold call is exact on 1 of the 64 points at
    the default 20 iterations and on 31 at 200, with a smaller primal residual.
    """
    problem = _walled()
    few = optim.track(problem, dict(problem.variables), step=10.0)[1]
    many = optim.track(problem, dict(problem.variables), step=10.0, iterations=200)[1]

    assert int(few.exact.sum()) <= 4
    assert int(many.exact.sum()) >= 16
    assert float(many.primal_residual.max()) < 0.5 * float(few.primal_residual.max())


def test_the_program_starts_from_the_last_solution() -> None:
    """A loop that passes each solution on ends with more exact programs.

    The design rests on the warm start. After 30 calls of 20 iterations, the programs
    of a loop that passes each solution on are exact on all 64 points, and those of a
    loop whose every call starts cold on 2.
    """
    problem = _walled()
    x = dict(problem.variables)
    warm = None
    cold = dict(problem.variables)
    for _ in range(30):
        x, warm = optim.track(problem, x, warm=warm, step=0.5)
        cold, alone = optim.track(problem, cold, step=0.5)

    assert int(warm.exact.sum()) >= 56
    assert int(alone.exact.sum()) <= 8


def test_the_damping_shortens_a_free_step() -> None:
    """A free step at `damping=1` is half the Gauss-Newton step.

    With no row or bound in the way, a step is the Gauss-Newton step over
    `1 + damping` (`H` is the identity here). It is half of it at `damping=1`, so the
    damping reaches the program.
    """
    target = torch.tensor([[2.0, -1.0], [0.5, 3.0]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(2, 2, dtype=torch.float64)}, data={"target": target}
    )
    problem.residual("chase", lambda x, target: x - target)

    new, _ = optim.track(problem, dict(problem.variables), step=10.0, damping=1.0)
    torch.testing.assert_close(new["x"], target / 2, rtol=0, atol=1e-6)


def test_a_step_limit_beyond_the_float32_range_clamps_nothing() -> None:
    """A float32 step limit of 1e300 leaves the free step unclamped.

    A float32 problem with `step=1e300` raised torch's overflow error at the clamp of
    the box. Such a limit clamps nothing, as `inf` does. Oracle: the free Gauss-Newton
    step over `1 + damping` (`H` is the identity).
    """
    target = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    problem = optim.Problem({"x": torch.zeros(2, 2)}, data={"target": target})
    problem.residual("chase", lambda x, target: x - target)

    new, _ = optim.track(problem, dict(problem.variables), step=1e300, damping=1.0)
    torch.testing.assert_close(new["x"], target / 2, rtol=0, atol=1e-5)

"""Tests of solver diagnostics, warm starts and the dense-fallback warning.

The diagnostics live in `State.extra`, and a warm start passes `Result.state`.
"""

import warnings

import pytest
import torch

from better_robot import exceptions, optim


def _rosenbrock(batch: int = 2, shift: float = 0.0) -> optim.Problem:
    x0 = torch.tensor([[-1.2, 1.0]], dtype=torch.float64).repeat(batch, 1)
    problem = optim.Problem(
        {"x": x0}, data={"shift": torch.full((batch, 1), shift, dtype=torch.float64)}
    )
    problem.residual("valley", lambda x: 10.0 * (x[:, 1:] - x[:, :1] ** 2))
    problem.residual("anchor", lambda x, shift: 1.0 - shift - x[:, :1])
    return problem


@pytest.mark.parametrize(
    "solver, keys",
    [
        (optim.LevenbergMarquardt(), {"grad_norm", "step_norm", "accepted", "damping"}),
        (optim.GaussNewton(damping=1e-3), {"grad_norm", "step_norm", "accepted"}),
        (optim.LBFGS(), {"grad_norm", "step_norm", "accepted"}),
    ],
    ids=["lm", "gn", "lbfgs"],
)
def test_solvers_write_diagnostics_and_run_stacks_them(solver, keys) -> None:
    result = optim.solve(_rosenbrock(), solver, iterations=5)
    diagnostics = result.diagnostics["phase"]

    assert set(diagnostics) == keys and keys <= set(result.state.extra)
    steps = result.history["phase"].shape[0]
    for key in keys:
        assert diagnostics[key].shape == (steps, 2)
    assert diagnostics["accepted"].dtype == torch.bool and bool(
        diagnostics["accepted"].any(0).all()
    )
    assert bool((diagnostics["step_norm"][~diagnostics["accepted"]] == 0).all())


def test_warm_started_lm_takes_fewer_iterations() -> None:
    first = optim.solve(
        _rosenbrock(), optim.LevenbergMarquardt(damping=1e3), iterations=200
    )
    assert bool(first.done.all())

    moved = _rosenbrock(shift=0.05)
    cold = optim.solve(
        moved, optim.LevenbergMarquardt(damping=1e3), iterations=200, x=first.x
    )
    warm = optim.solve(
        moved, optim.LevenbergMarquardt(damping=1e3), iterations=200, state=first.state
    )
    assert bool(cold.done.all()) and bool(warm.done.all())
    assert warm.iterations < cold.iterations
    torch.testing.assert_close(warm.x["x"], cold.x["x"], atol=1e-6, rtol=0)


def test_a_done_lm_problem_keeps_its_damping_while_the_others_step() -> None:
    """A done problem keeps its damping small, so a warm start reaches 0.1.

    Problem 0 starts at its solution and is done after one step, and problem 1 takes
    a few more. Over a fixed budget a done problem kept growing its damping, to the
    1e12 limit, so a warm start to the target 0.1 stopped at 1e-13 and reported done
    there.
    """

    def fit(target: float) -> optim.Problem:
        x0 = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        problem = optim.Problem(
            {"x": x0}, data={"t": torch.full((2, 1), target, dtype=torch.float64)}
        )
        # Its one root is x = t.
        problem.residual("fit", lambda x, t: x - t + 0.1 * (x - t) ** 3)
        return problem

    first_problem = fit(0.0)
    phase = optim.Phase(optim.LevenbergMarquardt(), 30, stop_every=0)
    first = optim.run(first_problem, [phase])
    assert bool(first.done.all()) and float(first.state.extra["damping"].max()) < 1.0
    assert float(first.state.extra["growth"].max()) <= 4.0

    warm = optim.solve(
        fit(0.1),
        optim.LevenbergMarquardt(),
        iterations=50,
        x=first.x,
        state=first.state,
    )
    torch.testing.assert_close(
        warm.x["x"], torch.full((2, 1), 0.1, dtype=torch.float64), atol=1e-9, rtol=0
    )


def test_warm_start_rejects_wrong_batch_and_non_state() -> None:
    first = optim.solve(_rosenbrock(batch=1), optim.LevenbergMarquardt(), iterations=5)
    wide = _rosenbrock(batch=4)

    with pytest.raises(exceptions.ShapeError, match="batch"):
        optim.solve(
            wide,
            optim.LevenbergMarquardt(),
            iterations=5,
            x=wide.variables,
            state=first.state,
        )
    with pytest.raises(exceptions.ArgumentError, match="State"):
        optim.solve(wide, optim.LevenbergMarquardt(), iterations=5, state=first)


def test_warm_start_from_another_solver_kind_names_both_kinds() -> None:
    """A warm start by another solver kind raises, naming both kinds.

    A state keeps the class of the solver that made it.
    """
    first = optim.solve(_rosenbrock(), optim.GaussNewton(), iterations=3)
    assert first.state.solver is optim.GaussNewton

    with pytest.raises(
        exceptions.ArgumentError,
        match="comes from GaussNewton, but phase 'phase' runs LBFGS",
    ):
        optim.solve(_rosenbrock(), optim.LBFGS(), iterations=3, state=first.state)


def test_warm_started_lbfgs_keeps_its_memory() -> None:
    first = optim.solve(_rosenbrock(), optim.LBFGS(), iterations=10)
    solver = optim.LBFGS()
    warm = solver.init(_rosenbrock(), first.x)
    assert bool((warm.extra["rho"] == 0).all())  # a cold init has no curvature pairs

    resumed = optim.solve(_rosenbrock(), solver, iterations=1, state=first.state)
    assert resumed.iterations == 1 and bool((resumed.state.extra["rho"] != 0).any())


def test_lbfgs_keeps_the_memory_of_a_done_problem_while_the_others_step() -> None:
    """Both problems end done, with every curvature pair kept.

    Problem 0 is done after 6 steps, the stiffer problem 1 after more. Over a fixed
    budget a done problem's curvature pairs were dropped as after a failed line
    search, so a warm start from it had no memory.
    """
    scale = torch.tensor([[1.0, 1.0], [1.0, 30.0]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.ones(2, 2, dtype=torch.float64)}, data={"s": scale}
    )
    problem.residual("fit", lambda x, s: s * x + 0.1 * x**3)

    phase = optim.Phase(optim.LBFGS(history=5), 40, stop_every=0)
    result = optim.run(problem, [phase])
    assert bool(result.done.all()) and bool((result.state.extra["rho"] > 0).all())


def test_time_problem_without_window_warns_on_dense_fallback() -> None:
    path = torch.zeros(1, 4, 2, dtype=torch.float64)
    problem = optim.Problem({"path": path}, time=("path",))
    problem.residual("local", lambda path: path - 1.0, window=1)
    problem.residual("global", lambda path: path.sum(1))
    with pytest.warns(UserWarning, match="global"):
        problem.linearize(problem.variables)

    # The same terms on a problem marked dense raise no warning.
    quiet = optim.Problem({"path": path}, time=("path",), dense=True)
    quiet.residual("local", lambda path: path - 1.0, window=1)
    quiet.residual("global", lambda path: path.sum(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet.linearize(quiet.variables)


def test_lbfgs_done_uses_gradient_at_new_point() -> None:
    problem = optim.Problem({"x": torch.full((1, 2), 3.0, dtype=torch.float64)})
    problem.residual("fit", lambda x: x - 1.0)
    result = optim.solve(problem, optim.LBFGS(), iterations=50)

    assert bool(result.done.all())
    assert float(result.diagnostics["phase"]["grad_norm"][-1].max()) < 1e-8


def test_solve_constrained_rejects_zero_outer_rounds() -> None:
    problem = _rosenbrock()
    with pytest.raises(ValueError, match="outer"):
        optim.solve_constrained(
            problem, optim.LevenbergMarquardt(), equalities=["anchor"], outer=0
        )


def _counted_problem(*, with_info: bool) -> tuple[optim.Problem, list[int]]:
    """Build the Rosenbrock problem with a scalar term that may return info.

    The scalar term returns `(value, info)` when `with_info` is set.

    Returns:
        The problem and `calls`, which counts forward passes.
    """
    problem = _rosenbrock()
    calls = []

    @problem.cached
    def square(x):
        calls.append(1)
        return x**2

    def small(x, square):
        value = 1e-2 * square.sum(-1)
        return (
            (value, {"largest": x.abs().amax(-1), "label": "x"}) if with_info else value
        )

    problem.scalar("small", small)
    return problem, calls


def test_term_info_and_per_term_losses_come_from_the_step_evaluation() -> None:
    problem, calls = _counted_problem(with_info=True)
    seen = []

    def log(view, state):
        seen.append((len(calls), state.extra["terms"], state.extra["info"], state.loss))

    adam = optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=1e-2))
    result = optim.run(
        problem, [optim.Phase(adam, iterations=3, stop_every=0, on_step=log)]
    )

    # One forward pass per step: logging re-evaluates nothing.
    assert [count for count, *_ in seen] == [1, 2, 3]
    _, terms, info, loss = seen[-1]
    assert set(terms) == {"valley", "anchor", "small"} and terms["small"].shape == (2,)
    torch.testing.assert_close(sum(terms.values()), loss)
    assert info["small"]["label"] == "x" and not info["small"]["largest"].requires_grad

    # Info never enters the loss: the same run without it ends at the same point.
    plain, _ = _counted_problem(with_info=False)
    plain_adam = optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=1e-2))
    plain_phase = optim.Phase(plain_adam, iterations=3, stop_every=0)
    reference = optim.run(plain, [plain_phase])
    torch.testing.assert_close(result.x["x"], reference.x["x"], atol=0, rtol=0)

    total, per_term, term_info = problem.evaluate(result.x)
    torch.testing.assert_close(total, problem.loss(result.x))
    assert set(per_term) == set(terms) and set(term_info) == {"small"}


@pytest.mark.parametrize(
    "solver",
    [optim.LevenbergMarquardt(), optim.GaussNewton(damping=1e-3), optim.LBFGS()],
)
def test_second_order_solvers_report_per_term_losses_at_the_accepted_point(
    solver,
) -> None:
    problem, _ = _counted_problem(with_info=True)
    result = optim.solve(problem, solver, iterations=4)
    terms = result.state.extra["terms"]

    _, expected, _ = problem.evaluate(result.state.x)
    assert set(terms) == set(expected)
    for name, value in expected.items():
        torch.testing.assert_close(terms[name], value.detach())


def test_lbfgs_with_bounds_reaches_the_nonnegative_least_squares_optimum() -> None:
    # KKT by construction: even entries sit on the bound with the gradient pushing
    # against it (multipliers mu > 0), odd entries are free. A line search that judged
    # a clipped step by the unclipped slope stalled on this.
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(2, 40, 20, generator=generator, dtype=torch.float64)
    odd = torch.arange(20) % 2
    x_star = (0.1 + torch.rand(2, 20, generator=generator, dtype=torch.float64)) * odd
    mu = (0.1 + torch.rand(2, 20, generator=generator, dtype=torch.float64)) * (1 - odd)
    r = a @ torch.linalg.solve(a.mT @ a, mu.unsqueeze(-1))  # a^T r = mu
    b = (a @ x_star.unsqueeze(-1) - r).squeeze(-1)

    zero = torch.zeros(2, 20, dtype=torch.float64)
    problem = optim.Problem(
        {"x": zero},
        bounds={"x": (zero, torch.full_like(zero, torch.inf))},
        data={"a": a, "b": b},
    )
    problem.residual("fit", lambda x, a, b: (a @ x.unsqueeze(-1)).squeeze(-1) - b)
    result = optim.solve(problem, optim.LBFGS(line_search=4), iterations=200)
    torch.testing.assert_close(result.x["x"], x_star, atol=1e-6, rtol=0)


def test_lbfgs_line_search_stops_once_every_problem_has_a_step() -> None:
    calls = []
    problem = optim.Problem({"x": torch.zeros(3, 4, dtype=torch.float64)})

    def fit(x):
        calls.append(1)
        return x - torch.arange(4.0, dtype=x.dtype)

    problem.residual("fit", fit)
    solver = optim.LBFGS(line_search=8)
    state = solver.init(problem, dict(problem.variables))
    for _ in range(3):
        before = len(calls)
        state = solver.step(problem, state)
        # The first trial is accepted: its evaluation also gives the gradient.
        assert len(calls) - before == 1


def _host_reads(call):
    """Count the host reads of a call and return them with its result.

    A host read is an operator that copies a tensor value to the host (`bool`,
    `item`, mask indexing), nested ones too. A dispatch mode sees only the outermost,
    not `torch.cholesky_solve`'s own check.

    Returns:
        The number of host reads and the result of `call()`.
    """
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        result = call()
    reads = sum(
        event.name in ("aten::_local_scalar_dense", "aten::nonzero")
        for event in profile.events()
    )
    return reads, result


@pytest.mark.parametrize(
    "solver",
    [
        optim.LevenbergMarquardt(),
        optim.GaussNewton(damping=1e-3),
        optim.LBFGS(line_search=4, stop_search=False),
    ],
    ids=["lm", "gn", "lbfgs"],
)
def test_a_fixed_budget_reads_nothing_back(solver) -> None:
    """A fixed budget reads no tensor value back to the host.

    `stop_every=0` with these solvers is the path a CUDA graph replays.
    """
    problem = _rosenbrock()
    reads, result = _host_reads(
        lambda: optim.run(problem, [optim.Phase(solver, 6, stop_every=0)])
    )
    assert reads == 0 and result.iterations == 6

    if isinstance(solver, optim.LBFGS):
        # The same steps as the search that stops once every problem has one.
        phase = optim.Phase(optim.LBFGS(line_search=4), 6, stop_every=0)
        stopping = optim.run(problem, [phase])
        assert torch.equal(result.x["x"], stopping.x["x"])


def test_a_solver_step_sees_the_count_and_a_step_hook_sees_zero() -> None:
    """A solver step sees the step count, and a step hook sees zero.

    `State.iteration` is the steps taken so far inside `solver.step` (a schedule may
    read it). A `Phase.step` hook is handed 0 so a compiled step does not specialise
    on it, and `run` keeps the count.
    """

    class Counting(optim.Solver):
        def __init__(self) -> None:
            self.seen: list[int] = []

        def init(self, problem, x):
            loss = problem.evaluate(x)[0]
            return optim.State(
                x=dict(x),
                loss=loss,
                done=torch.zeros_like(loss, dtype=torch.bool),
                solver=Counting,
            )

        def step(self, problem, state):
            self.seen.append(state.iteration)

            x = {
                name: value * (1 - 0.5 / (1 + state.iteration))
                for name, value in state.x.items()
            }

            loss = problem.evaluate(x)[0]
            return optim.State(
                x=x,
                loss=loss,
                done=state.done,
                solver=Counting,
                iteration=state.iteration + 1,
            )

    plain = Counting()
    hooked = Counting()
    result = optim.solve(_rosenbrock(), plain, iterations=5)
    hooked_result = optim.solve(_rosenbrock(), hooked, iterations=5, step=hooked.step)

    assert plain.seen == [0, 1, 2, 3, 4] and hooked.seen == [0] * 5
    assert (
        result.iterations
        == hooked_result.iterations
        == hooked_result.state.iteration
        == 5
    )


def test_lbfgs_rejects_a_line_search_without_trials() -> None:
    with pytest.raises(ValueError, match="line_search"):
        optim.LBFGS(line_search=0)


def test_lbfgs_is_done_when_a_plain_gradient_step_finds_no_decrease() -> None:
    # The single trial, a unit-length gradient step, overshoots (x: 1e-3 -> -0.999).
    # Every later step would repeat it.
    problem = optim.Problem({"x": torch.full((1, 1), 1e-3, dtype=torch.float64)})
    problem.residual("steep", lambda x: 1e3 * x)
    result = optim.solve(problem, optim.LBFGS(line_search=1), iterations=50)

    assert result.iterations == 1 and bool(result.done.all())
    assert float(result.x["x"][0, 0]) == 1e-3


def test_lbfgs_rejects_a_clipped_step_that_raises_the_loss() -> None:
    # The bound x0 >= 0 clips the unit trial along the descent direction (-10, 1) to
    # (-0.5, 1). Along it the linear model rises (g . step > 0), and so does the loss,
    # by 1.25e-5. An Armijo test with that positive slope took it. The direction is
    # forced: an L-BFGS direction with mixed-sign products g_i d_i is hard to set up
    # from history.
    class Forced(optim.LBFGS):
        def _direction(self, g, s, y, rho):
            return torch.tensor([[-10.0, 1.0]], dtype=g.dtype)

    x0 = torch.tensor([[0.5, 0.0]], dtype=torch.float64)
    lower = torch.tensor([[0.0, -torch.inf]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": x0}, bounds={"x": (lower, torch.full_like(x0, torch.inf))}
    )
    problem.residual(
        "u",
        lambda x: (1.0 + 0.5 * (x[:, 0] + x[:, 1]) - 0.24999 * x[:, 1] ** 2).unsqueeze(
            -1
        ),
    )

    solver = Forced(history=2)
    state = solver.init(problem, dict(problem.variables))
    # As if there were curvature history: the first trial is the unit step.
    state.extra["rho"][:, -1] = 1.0
    new = solver.step(problem, state)
    # The step taken is the half step, (-0.5, 0.5).
    assert bool(new.extra["accepted"].all()) and bool((new.loss < state.loss).all())


def test_lbfgs_gradient_step_backtracks_below_a_stiff_term_with_no_gradient() -> None:
    # At x = 0 the stiff term (x0 + x1)^2 adds no gradient but dominates the curvature
    # along the gradient (-2, 0). The plain gradient step (x0 += 1 / 2^k) first passes
    # the Armijo test at k = 12. Eight trials stopped short and left the problem done
    # at its start point.
    problem = optim.Problem({"x": torch.zeros(1, 2, dtype=torch.float64)})
    problem.residual("fit", lambda x: x - x.new_tensor([1.0, 0.0]))
    problem.residual("stiff", lambda x: 70.71 * x.sum(-1, keepdim=True))
    result = optim.solve(problem, optim.LBFGS(), iterations=50)

    x1 = -(70.71**2) / (1 + 2 * 70.71**2)  # stationary point: x0 = 1 + x1
    torch.testing.assert_close(
        result.x["x"],
        torch.tensor([[1 + x1, x1]], dtype=torch.float64),
        atol=1e-8,
        rtol=0,
    )


def test_sequential_qp_reads_nothing_back_and_warm_starts_from_its_last_program() -> (
    None
):
    """SequentialQP reads nothing back, and a resumed solve stays put.

    The fixed budget of `SequentialQP` is a path a CUDA graph replays too. A warm
    start keeps the damping and the quadratic program of a state, so a solve resumed
    at a solution stays there and is done after one step.
    """
    target = torch.tensor([[2.0, 1.0, -1.0], [0.3, 0.2, 0.1]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(2, 3, dtype=torch.float64)}, data={"target": target}
    )
    problem.residual("fit", lambda x, target: x - target)
    problem.inequality("ball", lambda x: (x * x).sum(-1, keepdim=True), upper=1.0)

    solver = optim.SequentialQP()
    reads, result = _host_reads(
        lambda: optim.run(problem, [optim.Phase(solver, 60, stop_every=0)])
    )
    assert reads == 0 and result.iterations == 60 and bool(result.done.all())
    # The damping is not run up once a problem is done.
    assert result.state is not None and float(result.state.extra["damping"].max()) < 1.0

    resumed = optim.solve(problem, solver, iterations=1, state=result.state)
    torch.testing.assert_close(resumed.x["x"], result.x["x"], rtol=0.0, atol=1e-9)
    assert bool(resumed.done.all())

"""Tests of `optim` problems and solvers.

They check the linearization against autograd and finite differences, the cache,
bounds, masks and solvers.
"""

import ast
import functools
import re
from pathlib import Path

import pytest
import torch

from better_robot import exceptions, optim


def _toy_problem(kernel=None, with_scalar=False):
    """Build two variables with one cached value shared by two residual terms.

    Returns:
        The problem and `calls`, which counts cache evaluations.
    """
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    b = torch.randn(4, 2, generator=generator, dtype=torch.float64)
    target = torch.randn(4, 5, generator=generator, dtype=torch.float64)
    problem = optim.Problem({"a": a, "b": b}, data={"target": target})
    calls = []

    @problem.cached
    def mixed(a, b):
        calls.append(1)
        return torch.cat([a.sin() * b[:, :1], a[:, :2] * b], dim=-1)  # (B, 5)

    problem.residual(
        "fit", lambda mixed, target: mixed - target, weight=2.0, kernel=kernel
    )
    problem.residual("small", lambda mixed, a: torch.cat([0.1 * mixed, a], dim=-1))
    if with_scalar:
        problem.scalar("bowl", lambda b: (b**4).sum(-1), weight=0.5)
    return problem, calls


@pytest.mark.parametrize("kernel", [None, optim.Huber(delta=0.5)])
@pytest.mark.parametrize("with_scalar", [False, True])
def test_linearize_gradient_matches_autograd_of_loss(kernel, with_scalar):
    problem, calls = _toy_problem(kernel, with_scalar)
    normal, loss = problem.linearize()
    assert len(calls) == 1, "the cached value must be computed once per linearization"

    x = {
        name: value.clone().requires_grad_(True)
        for name, value in problem.variables.items()
    }
    total = problem.loss(x)
    torch.testing.assert_close(loss, total.detach())
    grads = torch.autograd.grad(total.sum(), list(x.values()))
    gradient = torch.cat([g.flatten(1) for g in grads], dim=1)
    torch.testing.assert_close(normal.g, gradient, atol=1e-10, rtol=0.0)


def test_linearize_hessian_matches_finite_difference_jacobian():
    problem, _ = _toy_problem()
    normal, _ = problem.linearize()

    def stacked(x):
        out = problem.residuals(x)
        return torch.cat([out["fit"] * 2.0**0.5, out["small"]], dim=-1)

    eps = 1e-6
    columns = []
    for index in range(problem.tangent_dim):
        delta = torch.zeros(4, problem.tangent_dim, dtype=torch.float64)
        delta[:, index] = eps
        plus = stacked(problem.retract(problem.variables, delta))
        minus = stacked(problem.retract(problem.variables, -delta))
        columns.append((plus - minus) / (2 * eps))
    jacobian = torch.stack(columns, dim=-1)
    torch.testing.assert_close(normal.H, jacobian.mT @ jacobian, atol=1e-7, rtol=0.0)


def test_analytic_blocks_equal_autodiff_and_free_mask_freezes():
    matrix = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, -1.0]], dtype=torch.float64)
    x0 = torch.zeros(3, 3, dtype=torch.float64)
    goal = torch.tensor([[1.0, 2.0]], dtype=torch.float64).expand(3, 2)
    problem = optim.Problem({"x": x0}, data={"goal": goal})
    term = optim.TermFn(
        fn=lambda x, goal: x @ matrix.T - goal,
        reads=("x", "goal"),
        jacobian=lambda x, goal: {"x": matrix.expand(3, 2, 3)},
    )
    problem.residual("linear", term, weight=3.0)
    problem.residual("prior", lambda x: 0.1 * x)
    assert optim.check_jacobian(problem)["linear"] < 1e-12

    frozen = problem.with_(free={"x": torch.tensor([True, False, True])})
    result = optim.solve(frozen, optim.LevenbergMarquardt(), iterations=30)
    assert torch.all(result.x["x"][:, 1] == 0.0)
    assert float(result.loss.max()) < float(problem.loss().min())


def test_same_problem_under_adam_gauss_newton_and_lm_with_active_bound():
    generator = torch.Generator().manual_seed(1)
    matrix = torch.randn(6, 3, generator=generator, dtype=torch.float64)
    goal = torch.randn(5, 6, generator=generator, dtype=torch.float64)
    upper = torch.tensor([0.05, 10.0, 10.0], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(5, 3, dtype=torch.float64)},
        bounds={"x": (-upper.new_full((3,), 10.0), upper)},
    )
    problem.residual("fit", lambda x: x @ matrix.T - goal)

    lm = optim.solve(problem, optim.LevenbergMarquardt(), iterations=50)
    gn = optim.solve(problem, optim.GaussNewton(), iterations=50)
    adam_solver = optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=0.05))
    adam = optim.solve(problem, adam_solver, iterations=3000)

    assert bool(lm.done.all())
    assert float(lm.x["x"][:, 0].max()) <= 0.05
    torch.testing.assert_close(gn.x["x"], lm.x["x"], atol=1e-8, rtol=0.0)
    torch.testing.assert_close(adam.x["x"], lm.x["x"], atol=1e-4, rtol=0.0)


def test_a_step_box_with_one_side_clamps_that_side():
    """A step box with one side clamps the step on that side only.

    `Normal(..., upper=)` without `lower=` ignored its bound, and `lower=` alone raised
    a TypeError.
    """
    identity = torch.eye(2, dtype=torch.float64)[None]
    g = torch.tensor([[-4.0, 4.0]], dtype=torch.float64)
    one = torch.ones(1, 2, dtype=torch.float64)

    # Oracle: the step of an identity H is -g (to the 1e-9 damping floor), clamped on
    # the given side only.
    upper_only = optim.Normal(identity, g, upper=one).solve()
    lower_only = optim.Normal(identity, g, lower=-one).solve()
    torch.testing.assert_close(
        upper_only, torch.tensor([[1.0, -4.0]], dtype=torch.float64)
    )
    torch.testing.assert_close(
        lower_only, torch.tensor([[4.0, -1.0]], dtype=torch.float64)
    )


def test_unknown_read_fails_at_registration():
    problem = optim.Problem({"x": torch.zeros(2, 3)})
    with pytest.raises(KeyError, match="typo"):
        problem.residual("bad", lambda typo: typo)


def test_a_keyword_that_partial_binds_is_no_read():
    """A keyword that functools.partial binds is no read, and stays bound.

    A term's reads are passed by position. A keyword that `functools.partial` binds
    after them keeps its value. One it binds before them leaves keyword-only
    parameters no call can fill, which registration refuses.
    """

    def scaled(x, target, scale):
        return scale * (x - target)

    def scale_first(scale, x, target):
        return scale * (x - target)

    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"target": torch.ones(2, 3)})
    problem.residual("fit", functools.partial(scaled, scale=2.0))
    assert problem.terms["fit"].reads == ("x", "target")
    # Oracle: 2 · (0 - 1) by hand.
    torch.testing.assert_close(problem.residuals()["fit"], torch.full((2, 3), -2.0))

    with pytest.raises(
        exceptions.ArgumentError, match=r"keyword-only parameters \['x', 'target'\]"
    ):
        problem.residual("first", functools.partial(scale_first, scale=2.0))

    # A bound keyword stays bound when an entry has its name: 2 · (0 - 3) by hand.
    bound_target = functools.partial(scaled, target=torch.full((2, 3), 3.0), scale=2.0)
    problem.residual("bound", bound_target)
    assert problem.terms["bound"].reads == ("x",)
    torch.testing.assert_close(problem.residuals()["bound"], torch.full((2, 3), -6.0))


class _Scaled:
    def __call__(self, x, *, scale=1.0):
        return scale * (x - 1.0)

    def method(self, x, *, scale=1.0):
        return scale * (x - 1.0)


def _scaled(x, *, scale=1.0):
    return scale * (x - 1.0)


@functools.wraps(_scaled)
def _wrapped_scaled(*args, **kwargs):
    return _scaled(*args, **kwargs)


@pytest.mark.parametrize(
    "fn",
    [
        _scaled,
        _wrapped_scaled,
        _Scaled(),
        _Scaled().method,
        lambda x, *, scale=1.0: scale * (x - 1.0),
    ],
    ids=["function", "wraps", "callable", "method", "lambda"],
)
def test_a_keyword_only_default_named_like_an_entry_is_refused(fn):
    """A keyword-only default named like an entry is refused at registration.

    A term gets its reads by position, so `f(x, *, scale=1.0)` never reads an entry
    named `scale`. Registration refuses it while `scale` is a variable, data entry or
    cached value, and so do `cached` and `with_(data=)` when they add that name
    later. It silently computed with `scale=1.0` (`-1` here for `-5`).
    """
    data = {"target": torch.ones(2, 3), "scale": torch.full((2, 3), 5.0)}
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data=data)
    fix = "make the parameter positional to read it, or bind it with functools.partial"

    with pytest.raises(
        exceptions.ArgumentError, match=r"\['scale'\].*make them positional"
    ):
        problem.residual("term", fn)
    with pytest.raises(
        exceptions.ArgumentError, match=r"\['scale'\].*make them positional"
    ):
        problem.cached(fn, name="value")
    with pytest.raises(exceptions.ArgumentError, match=r"\['x'\]"):
        problem.residual("variable", lambda target, *, x=None: x - target)

    # A name the problem does not know keeps its default, and adding that name later is
    # refused.
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"target": torch.ones(2, 3)})
    problem.residual("term", fn)
    # 1 · (0 - 1) by hand.
    torch.testing.assert_close(problem.residuals()["term"], torch.full((2, 3), -1.0))
    with pytest.raises(
        exceptions.ArgumentError,
        match=f"'scale' would never be read by residual term 'term'.*{fix}",
    ):
        problem.with_(data={"scale": torch.full((2, 3), 5.0)})
    with pytest.raises(exceptions.ArgumentError, match="'scale' would never be read"):
        problem.cached(lambda x: 5.0 * x, name="scale")


def test_time_local_terms_match_row_by_row_autodiff():
    generator = torch.Generator().manual_seed(2)
    path = torch.randn(2, 7, 3, generator=generator, dtype=torch.float64)
    scale = torch.randn(2, 4, generator=generator, dtype=torch.float64)
    problem = optim.Problem({"path": path, "scale": scale}, time=("path",))
    problem.cached(lambda path: path.sin(), name="warped")

    # Time-local terms of windows 1, 3 and 2, one with its own Jacobian.
    problem.residual(
        "per_knot", lambda warped, path: warped * path.roll(1, -1), window=1
    )
    problem.residual(
        "accel",
        lambda path: (path[:, 2:] - 2 * path[:, 1:-1] + path[:, :-2]).tanh(),
        window=3,
        kernel=optim.Huber(delta=0.3),
        weight=4.0,
    )
    velocity = optim.TermFn(
        fn=lambda path: path[:, 1:] - path[:, :-1],
        reads=("path",),
        jacobian=lambda path: {
            "path": (
                torch.tensor([-1.0, 1.0], dtype=path.dtype)[:, None, None]
                * torch.eye(3, dtype=path.dtype)
            )
            .permute(1, 0, 2)
            .expand(2, 6, 3, 2, 3)
        },
        window=2,
    )
    problem.residual("velocity", velocity)

    # Terms that also read `scale`, a variable without a time axis.
    problem.residual(
        "coupled", lambda path, scale: path.sum(1) * scale[:, :3] + scale[:, 3:]
    )
    problem.residual(
        "scaled",
        lambda path, scale: (path[:, 1:] - path[:, :-1]) * scale[:, None, :3].exp(),
        window=2,
    )

    errors = optim.check_jacobian(problem)
    assert set(errors) == {"per_knot", "accel", "velocity", "scaled"}
    assert max(errors.values()) < 1e-10, errors


@pytest.mark.parametrize("knots", [9, 10])
def test_block_tridiagonal_path_equals_dense(knots):
    generator = torch.Generator().manual_seed(3)
    path = torch.randn(3, knots, 2, generator=generator, dtype=torch.float64)
    force = torch.randn(3, knots, 1, generator=generator, dtype=torch.float64)
    anchor = torch.randn(3, knots, 2, generator=generator, dtype=torch.float64)

    def build(dense):
        problem = optim.Problem(
            {"path": path, "force": force},
            data={"anchor": anchor},
            time=("path", "force"),
            dense=dense,
            bounds={
                "force": (
                    torch.tensor(-0.2, dtype=torch.float64),
                    torch.tensor(0.2, dtype=torch.float64),
                )
            },
        )

        problem.residual(
            "anchor", lambda path, anchor: (path - anchor).sin(), window=1, weight=0.3
        )
        problem.residual(
            "accel",
            lambda path: path[:, 2:] - 2 * path[:, 1:-1] + path[:, :-2],
            window=3,
        )
        problem.residual(
            "push",
            lambda path, force: (
                (path[:, 1:] - path[:, :-1]).sum(-1, keepdim=True) - force[:, :-1]
            ),
            window=2,
            kernel=optim.Huber(delta=0.5),
        )
        problem.residual("effort", lambda force: force, window=1, weight=0.1)
        return problem

    banded = build(False)
    dense = build(True)
    normal_b, loss_b = banded.linearize()
    normal_d, loss_d = dense.linearize()
    assert isinstance(normal_b, optim.BandedNormal) and isinstance(
        normal_d, optim.Normal
    )
    torch.testing.assert_close(loss_b, loss_d)
    torch.testing.assert_close(normal_b.dense(), normal_d.H, atol=1e-12, rtol=0.0)

    damping = torch.tensor([0.0, 1e-3, 1.0], dtype=torch.float64)
    delta = normal_d.solve(damping)
    torch.testing.assert_close(normal_b.solve(damping), delta, atol=1e-9, rtol=0.0)
    torch.testing.assert_close(
        normal_b.predicted_decrease(delta), normal_d.predicted_decrease(delta)
    )

    free = {"path": torch.arange(knots * 2) % 3 != 0}
    result_b = optim.solve(
        banded.with_(free=free), optim.LevenbergMarquardt(), iterations=40
    )
    result_d = optim.solve(
        dense.with_(free=free), optim.LevenbergMarquardt(), iterations=40
    )
    torch.testing.assert_close(
        result_b.x["path"], result_d.x["path"], atol=1e-7, rtol=0.0
    )
    torch.testing.assert_close(
        result_b.x["force"], result_d.x["force"], atol=1e-7, rtol=0.0
    )
    assert float(result_b.x["force"].abs().max()) <= 0.2


@pytest.mark.parametrize("knots", [9, 10])
def test_shared_variables_border_the_band_and_equal_dense(knots):
    generator = torch.Generator().manual_seed(4)
    path = torch.randn(3, knots, 2, generator=generator, dtype=torch.float64)
    shape = 0.3 * torch.randn(3, 3, generator=generator, dtype=torch.float64)
    anchor = torch.randn(3, knots, 2, generator=generator, dtype=torch.float64)

    def build(dense):
        # "shape" sits between the time variables on purpose: column order must not
        # matter.
        problem = optim.Problem(
            {"path": path, "shape": shape, "force": path[..., :1].clone()},
            data={"anchor": anchor},
            time=("path", "force"),
            dense=dense,
            bounds={
                "shape": (
                    torch.tensor(-0.4, dtype=torch.float64),
                    torch.tensor(0.4, dtype=torch.float64),
                )
            },
        )

        problem.cached(
            lambda path, shape: path * shape[:, None, :2].exp(), name="scaled"
        )
        problem.residual(
            "anchor",
            lambda scaled, anchor: (scaled - anchor).sin(),
            window=1,
            kernel=optim.Huber(delta=0.7),
        )
        problem.residual(
            "accel",
            lambda path: path[:, 2:] - 2 * path[:, 1:-1] + path[:, :-2],
            window=3,
        )

        # A term with its own Jacobian that reads the shared variable.
        push = optim.TermFn(
            fn=lambda path, force, shape: (
                (path[:, 1:] - path[:, :-1]).sum(-1, keepdim=True)
                - force[:, :-1] * shape[:, None, 2:]
            ),
            reads=("path", "force", "shape"),
            jacobian=lambda path, force, shape: {
                "path": torch.tensor([-1.0, 1.0], dtype=path.dtype)[:, None].expand(
                    *path[:, 1:, :1].shape, 2, 2
                ),
                "force": torch.stack(
                    [
                        -shape[:, None, 2:].expand_as(force[:, :-1]),
                        torch.zeros_like(force[:, :-1]),
                    ],
                    -2,
                ).unsqueeze(2),
                "shape": torch.cat(
                    [torch.zeros_like(path[:, 1:]), -force[:, :-1]], -1
                ).unsqueeze(2),
            },
            window=2,
        )
        problem.residual("push", push, weight=2.0)
        problem.residual("effort", lambda force: force, window=1, weight=0.1)
        problem.residual("shape_prior", lambda shape: shape, weight=0.05)
        return problem

    arrow = build(False)
    dense = build(True)
    assert max(optim.check_jacobian(arrow).values()) < 1e-10

    normal_a, loss_a = arrow.linearize()
    normal_d, loss_d = dense.linearize()
    assert isinstance(normal_a, optim.ArrowNormal) and isinstance(
        normal_d, optim.Normal
    )
    torch.testing.assert_close(loss_a, loss_d)
    torch.testing.assert_close(normal_a.g, normal_d.g, atol=1e-12, rtol=0.0)
    torch.testing.assert_close(normal_a.dense(), normal_d.H, atol=1e-12, rtol=0.0)

    damping = torch.tensor([0.0, 1e-3, 1.0], dtype=torch.float64)
    delta = normal_d.solve(damping)
    torch.testing.assert_close(normal_a.solve(damping), delta, atol=1e-9, rtol=0.0)
    torch.testing.assert_close(
        normal_a.predicted_decrease(delta), normal_d.predicted_decrease(delta)
    )

    free = {
        "path": torch.arange(knots * 2) % 3 != 0,
        "shape": torch.tensor([True, False, True]),
    }
    result_a = optim.solve(
        arrow.with_(free=free), optim.LevenbergMarquardt(), iterations=40
    )
    result_d = optim.solve(
        dense.with_(free=free), optim.LevenbergMarquardt(), iterations=40
    )
    for name in ("path", "shape", "force"):
        torch.testing.assert_close(
            result_a.x[name], result_d.x[name], atol=1e-7, rtol=0.0
        )
    torch.testing.assert_close(result_a.x["shape"][:, 1], shape[:, 1].clamp(-0.4, 0.4))
    assert float(result_a.x["shape"].abs().max()) <= 0.4


def _curve_problem(goal):
    """Build a problem that fits a smooth nonlinear map of `x` to `goal`.

    The upper bound is active for some rows.
    """
    problem = optim.Problem(
        {"x": torch.zeros(goal.shape[0], 3, dtype=goal.dtype)},
        data={"goal": goal},
        bounds={
            "x": (
                torch.full((3,), -5.0, dtype=goal.dtype),
                torch.tensor([5.0, 5.0, 0.3], dtype=goal.dtype),
            )
        },
    )

    problem.residual(
        "fit",
        lambda x, goal: (
            torch.cat([x + 0.2 * x.roll(1, -1) ** 2, x.sum(-1, keepdim=True)], -1)
            - goal
        ),
    )
    return problem


def test_batched_lbfgs_matches_lm():
    generator = torch.Generator().manual_seed(5)
    goal = torch.randn(6, 4, generator=generator, dtype=torch.float64)
    problem = _curve_problem(goal)
    lm = optim.solve(problem, optim.LevenbergMarquardt(), iterations=100)
    lbfgs = optim.solve(problem, optim.LBFGS(), iterations=300)

    torch.testing.assert_close(lbfgs.loss, lm.loss, atol=1e-9, rtol=0.0)
    torch.testing.assert_close(lbfgs.x["x"], lm.x["x"], atol=1e-4, rtol=0.0)


def test_solve_layer_gradient_matches_finite_differences():
    goal_generator = torch.Generator().manual_seed(6)
    goal = 0.5 * torch.randn(4, 3, generator=goal_generator, dtype=torch.float64)
    # Rows 1-3 stay clear of the upper bound of 0.3.
    goal[:, 2] = goal[:, 2].clamp(max=0.1)
    goal[0, 2] = 2.0  # pushes x[0, 2] onto that bound

    def solution(value):
        problem = optim.Problem(
            {"x": torch.zeros(4, 3, dtype=torch.float64)},
            data={"goal": value},
            bounds={
                "x": (
                    torch.full((3,), -5.0, dtype=torch.float64),
                    torch.tensor([5.0, 5.0, 0.3], dtype=torch.float64),
                )
            },
        )

        problem.residual("fit", lambda x, goal: x + 0.2 * x.roll(1, -1) ** 2 - goal)
        result = optim.solve_layer(problem, optim.LevenbergMarquardt(), iterations=200)
        return result.x["x"]

    weight_generator = torch.Generator().manual_seed(7)
    weights = torch.randn(4, 3, generator=weight_generator, dtype=torch.float64)
    attached = goal.clone().requires_grad_(True)
    out = solution(attached)
    assert out[0, 2].item() == pytest.approx(0.3)
    (analytic,) = torch.autograd.grad((out * weights).sum(), attached)

    # Central differences of the weighted solution, one goal entry at a time.
    numeric = torch.zeros_like(goal)
    for index in range(goal.numel()):
        step = torch.zeros(goal.numel(), dtype=torch.float64)
        step[index] = 1e-6
        step = step.view_as(goal)
        numeric.view(-1)[index] = (
            (solution(goal + step) - solution(goal - step)) * weights
        ).sum() / 2e-6

    # Rows 1-3 are solved exactly (zero residual), so the implicit gradient is exact
    # there.
    torch.testing.assert_close(analytic[1:], numeric[1:], atol=1e-5, rtol=0.0)
    # Row 0 sits on its bound: the clamped coordinate does not react to its own target.
    (bound_sensitivity,) = torch.autograd.grad(solution(attached)[0, 2], attached)
    assert float(bound_sensitivity.abs().max()) == 0.0


@pytest.mark.parametrize("through_with", [False, True])
def test_solve_layer_passes_gradcheck_wrt_data_given_at_construction_or_by_with(
    through_with,
):
    def solution(goal):
        problem = optim.Problem(
            {"x": torch.zeros(goal.shape, dtype=torch.float64)},
            data={"goal": torch.zeros_like(goal) if through_with else goal},
        )
        problem.residual("fit", lambda x, goal: x + 0.2 * x.roll(1, -1) ** 2 - goal)
        if through_with:
            problem = problem.with_(data={"goal": goal})
        result = optim.solve_layer(problem, optim.LevenbergMarquardt(), iterations=200)
        return result.x["x"]

    # Zero residual at the optimum and no bound active: the implicit derivative is
    # exact.
    generator = torch.Generator().manual_seed(6)
    goal = 0.3 * torch.randn(4, 3, generator=generator, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        solution, (goal.requires_grad_(True),), eps=1e-6, atol=1e-6, rtol=1e-4
    )


def test_problem_is_immutable():
    """Registration only adds names, a term is fixed, and `with_` seals a copy.

    Registration only adds names to the problem it is called on. Every field of a
    registered term is fixed. Changes go through `with_`, which returns a new, sealed
    problem and leaves its parent as it was.
    """
    target = torch.ones(2, 3)
    problem = optim.Problem(
        {"x": torch.zeros(2, 3)},
        data={"target": target},
        bounds={"x": (-target, target)},
    )
    problem.residual("fit", lambda x, target: x - target)

    for mapping in (
        problem.variables,
        problem.data,
        problem.manifolds,
        problem.bounds,
        problem.terms,
        problem.weights,
    ):
        with pytest.raises(TypeError):
            mapping["x"] = target
    for field in (
        "variables data manifolds bounds time dense terms weights free tangent_dim"
    ).split():
        with pytest.raises(AttributeError):
            setattr(problem, field, None)
    with pytest.raises(AttributeError):
        problem.terms["fit"].weight = 3.0
    with pytest.raises(AttributeError):
        # __slots__: no attribute beyond the fields.
        problem.foo = 1

    for kernel, field in (
        (optim.Huber(delta=0.1), "delta"),
        (optim.Cauchy(c=1.0), "c"),
        (optim.Tukey(c=4.0), "c"),
        (optim.GemanMcClure(c=1.0), "c"),
    ):
        with pytest.raises(AttributeError):
            # A kernel held by a term cannot change under it.
            setattr(kernel, field, 100.0)

    with pytest.raises(exceptions.ArgumentError, match="already exists"):
        problem.residual("fit", lambda x: x)  # registration only adds names
    with pytest.raises(exceptions.ArgumentError, match="already used"):
        problem.with_(data={"x": target})

    moved = problem.with_(
        data={"target": 2 * target, "offset": target},
        weights={"fit": 2.0},
        free={"x": target > 0},
    )
    for register in (
        lambda: moved.residual("offset", lambda x, offset: x - offset),
        lambda: moved.scalar("bowl", lambda x: x.square().sum(-1)),
        lambda: moved.cached(lambda x: 2 * x, name="doubled"),
    ):
        with pytest.raises(
            exceptions.ArgumentError,
            match="sealed; register every term on the problem before",
        ):
            register()

    assert moved is not problem and moved.data["target"] is not target
    assert (
        problem.data["target"] is target
        and dict(problem.weights) == {}
        and problem.free is None
    )
    assert list(problem.data) == ["target"] and list(problem.terms) == ["fit"]
    assert list(moved.terms) == ["fit"] and moved.weights["fit"] == 2.0

    # The parent still takes new names, and the derived problem does not see them.
    problem.residual("late", lambda x: x)
    assert list(problem.terms) == ["fit", "late"] and list(moved.terms) == ["fit"]


@pytest.mark.parametrize(
    "solver",
    [
        optim.LevenbergMarquardt(),
        optim.GaussNewton(),
        optim.LBFGS(),
        optim.TorchOptim(lambda params: torch.optim.SGD(params, lr=0.1)),
    ],
)
def test_callbacks_cannot_register_on_the_views_run_hands_them(solver):
    """A phase callback receives a sealed view, so it cannot change its solve."""
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"target": torch.ones(2, 3)})
    problem.residual("fit", lambda x, target: x - target)

    def on_step(view, state):
        view.residual("late", lambda x: 10 * (x - 7.0))

    def on_start(view, x):
        view.residual("sneak", lambda x: x - 5.0)
        return x, {}

    for phase in (
        optim.Phase(solver, 3, on_step=on_step),
        optim.Phase(solver, 3, on_start=on_start),
    ):
        with pytest.raises(
            exceptions.ArgumentError,
            match="register every term on the problem before solving",
        ):
            optim.run(problem, [phase])
    assert list(problem.terms) == ["fit"]


def test_a_weight_that_does_not_fit_its_residual_raises_naming_the_term():
    base = optim.Problem({"x": torch.zeros(2, 2, dtype=torch.float64)})
    base.residual(
        "bad_weight",
        lambda x: x.unsqueeze(1).expand(2, 3, 2),
        weight=torch.ones(2, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="weight of 'bad_weight'"):
        base.loss()


def test_a_negative_number_as_a_residual_weight_is_refused():
    """A residual weight below 0 is refused, and a scalar weight is not.

    `½ · weight · Σ r²` with `weight=-1` took the residual times `(-1) ** 0.5` and
    returned a complex loss.
    """
    problem = optim.Problem({"x": torch.ones(1, 1, dtype=torch.float64)})
    with pytest.raises(exceptions.ArgumentError, match="weight must be at least 0"):
        problem.residual("fit", lambda x: x, weight=-1.0)
    problem.residual("fit", lambda x: x)
    with pytest.raises(exceptions.ArgumentError, match="weight must be at least 0"):
        problem.with_(weights={"fit": -1.0})

    # A scalar term is any loss: its sign is the caller's.
    problem.scalar("reward", lambda x: x.sum(-1), weight=-1.0)
    assert problem.loss().dtype == torch.float64


def _scaled_targets(layout: str, t: torch.Tensor) -> tuple[optim.Problem, str]:
    """Build `t · x = 1` per entry of `t` on one normal-equation layout.

    The arrow layouts add an offset shared by the knots. "schur" puts `t` in the
    offset's own term, so only the shared block reads it.

    Args:
        t: (B, 2) targets.

    Returns:
        The problem and the name of the variable that holds `x`.
    """
    batch = t.shape[0]
    if layout == "dense":
        problem = optim.Problem(
            {"x": torch.ones(batch, 2, dtype=torch.float64)}, data={"t": t}
        )
        problem.residual("fit", lambda x, t: t * x - 1.0)
        return problem, "x"

    variables = {"path": torch.ones(batch, 3, 2, dtype=torch.float64)}
    if layout != "banded":
        variables["offset"] = torch.zeros(batch, 2, dtype=torch.float64)
    problem = optim.Problem(variables, data={"t": t}, time=("path",))

    if layout == "banded":
        problem.residual("fit", lambda path, t: t[:, None] * path - 1.0, window=1)
    elif layout == "arrow":
        problem.residual(
            "fit",
            lambda path, offset, t: t[:, None] * (path + offset[:, None]) - 1.0,
            window=1,
        )
        problem.residual("anchor", lambda offset: offset)
    else:
        problem.residual(
            "fit", lambda path, offset: path + offset[:, None] - 1.0, window=1
        )
        problem.residual("anchor", lambda offset, t: t * offset - 0.5)
    return problem, "path"


@pytest.mark.parametrize(
    ("layout", "factor"),
    [("dense", -1.0), ("banded", -3.0), ("arrow", -3.0), ("schur", 1.5)],
)
def test_solve_layer_gives_a_problem_whose_factorization_fails_no_nan_gradient(
    layout, factor
):
    """A problem whose factorization fails sends no NaN into the gradient.

    Problem 0 reads a NaN, so its normal equations cannot be factored, and the loss
    reads problem 1 only. The zero gradient of its rejected step went back through
    the NaN factor and came out NaN at every entry of its data (on the arrow layout
    the shared-column check raised first). The NaN entry itself stays NaN: the
    caller's term multiplies it by that zero.

    Oracle, by hand: dense `t x = 1` gives `x = 1/t` and the loss `Σ 1/t`. Banded
    and arrow hold three knots at `1/t` (the anchor keeps the offset at 0). Schur has
    `offset = 0.5/t` and three knots at `1 - 0.5/t`. So the gradient of problem 1 is
    `factor / t²`. `damping=0` leaves only the solve's floor (1e-9 of the unit
    diagonal), which the Schur complement amplifies to about 2e-7 of the gradient:
    rtol 1e-6, float64. Problem 0 leaks nothing into problem 1: its gradient equals
    that of problem 1 solved alone, atol 1e-12.
    """
    t = torch.tensor(
        [[float("nan"), 0.5], [0.3, -0.2]], dtype=torch.float64, requires_grad=True
    )
    problem, name = _scaled_targets(layout, t)
    layer = optim.solve_layer(
        problem, optim.LevenbergMarquardt(), iterations=50, damping=0.0
    )
    (grad,) = torch.autograd.grad(layer.x[name][1].sum(), t)
    assert grad[0, 1] == 0.0
    torch.testing.assert_close(
        grad[1], factor / t[1].detach() ** 2, rtol=1e-6, atol=0.0
    )

    # Problem 1 solved alone.
    alone = t[1:].detach().clone().requires_grad_(True)
    problem, _ = _scaled_targets(layout, alone)
    layer = optim.solve_layer(
        problem, optim.LevenbergMarquardt(), iterations=50, damping=0.0
    )
    (expected,) = torch.autograd.grad(layer.x[name].sum(), alone)
    torch.testing.assert_close(grad[1:], expected, rtol=0.0, atol=1e-12)


def test_solve_layer_refuses_a_scalar_term():
    scalar = optim.Problem(
        {"x": torch.zeros(2, 1, dtype=torch.float64)},
        data={"a": torch.ones(2, 1, dtype=torch.float64)},
    )
    scalar.scalar("bowl", lambda x, a: ((x - a) ** 2).sum(-1))
    with pytest.raises(ValueError, match="scalar"):
        optim.solve_layer(scalar, optim.LBFGS(), iterations=5)


def test_phase_hooks_scheduler_and_per_knot_free_mask():
    path = torch.zeros(2, 5, 3, dtype=torch.float64)
    problem = optim.Problem(
        {"path": path},
        data={"goal": torch.ones(2, 5, 3, dtype=torch.float64)},
        time=("path",),
    )
    problem.residual("fit", lambda path, goal: path - goal, window=1)
    rates = []
    seen = []

    def retarget(view, x):
        return x, {"goal": view.data["goal"] * 2.0}

    adam = optim.TorchOptim(
        lambda params: torch.optim.Adam(params, lr=0.1),
        scheduler=lambda o: torch.optim.lr_scheduler.MultiStepLR(
            o, milestones=[2], gamma=0.1
        ),
    )

    # Adam on coordinates 0 and 2 of each knot with a scheduled rate, then LM towards
    # a retargeted goal.
    free = {"path": torch.tensor([True, False, True])}
    phases = [
        optim.Phase(
            adam,
            iterations=4,
            free=free,
            stop_every=0,
            on_step=lambda view, state: rates.append(
                state.extra["optimizer"].param_groups[0]["lr"]
            ),
        ),
        optim.Phase(
            optim.LevenbergMarquardt(),
            iterations=10,
            free=free,
            on_start=retarget,
            on_step=lambda view, state: seen.append(view.evaluate(state.x)[1]["fit"]),
        ),
    ]
    result = optim.run(problem, phases)

    assert rates == pytest.approx([0.1, 0.01, 0.01, 0.01])
    assert seen and seen[-1].shape == (2,)
    torch.testing.assert_close(result.x["path"][..., 1], path[..., 1])
    torch.testing.assert_close(
        result.x["path"][..., 0], torch.full((2, 5), 2.0, dtype=torch.float64)
    )
    assert float(problem.data["goal"].max()) == 1.0


def test_augmented_lagrangian_reaches_the_constrained_optimum():
    a = torch.tensor([[0.9, 0.5, 0.2], [-0.4, 0.3, 0.5]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(2, 3, dtype=torch.float64)}, data={"a": a}
    )
    problem.residual("fit", lambda x, a: x - a)
    problem.residual("total", lambda x: x.sum(-1, keepdim=True) - 1.0)
    cap = optim.TermFn(fn=lambda x: x[:, :1] - 0.2, reads=("x",))
    problem.residual("cap", cap)

    result = optim.solve_constrained(
        problem,
        optim.LevenbergMarquardt(),
        equalities=("total",),
        inequalities=("cap",),
        outer=20,
        tolerance=1e-9,
    )

    # Row 0: the cap is active (x0 = 0.2, the rest shares 0.8). Row 1: only the sum
    # constraint acts.
    expected = torch.tensor([[0.2, 0.55, 0.25], [-0.2, 0.5, 0.7]], dtype=torch.float64)
    torch.testing.assert_close(result.x["x"], expected, atol=1e-7, rtol=0.0)
    assert bool(result.done.all()) and result.history["violation"].shape[1] == 2
    assert "total.shift" not in problem.data and problem.terms["cap"].fn is cap.fn
    torch.testing.assert_close(
        result.loss, 0.5 * (expected - a).square().sum(-1), atol=1e-7, rtol=0.0
    )


def test_augmented_lagrangian_holds_terms_that_return_value_and_info():
    """Constraint terms that return `(value, info)` reach the optimum.

    Any term may return such a pair. The shifted term added its shift to the tuple
    and raised `TypeError`.
    """
    a = torch.tensor([[0.9, 0.5, 0.2]], dtype=torch.float64)
    problem = optim.Problem(
        {"x": torch.zeros(1, 3, dtype=torch.float64)}, data={"a": a}
    )
    problem.residual("fit", lambda x, a: x - a)
    problem.residual("total", lambda x: (x.sum(-1, keepdim=True) - 1.0, {"rows": 1}))
    problem.residual("cap", lambda x: (x[:, :1] - 0.2, {"rows": 1}))

    result = optim.solve_constrained(
        problem,
        optim.LevenbergMarquardt(),
        equalities=("total",),
        inequalities=("cap",),
        outer=20,
        tolerance=1e-9,
    )

    # The cap is active (x0 = 0.2), and the other two share the remaining 0.8 equally
    # above their targets.
    torch.testing.assert_close(
        result.x["x"],
        torch.tensor([[0.2, 0.55, 0.25]], dtype=torch.float64),
        atol=1e-7,
        rtol=0,
    )


def test_shared_columns_through_a_backward_without_grad_fail_at_registration():
    """A backward without grad on a shared column is refused at registration.

    The columns of a variable without a time axis come from a derivative of a
    backward pass, from which a backward that autograd cannot differentiate drops out
    without an error. Here all of them drop out, so the whole camera block of `H`
    would be missing and LM would stop at the start. Registration refuses the term. A
    differentiable backward, or one only on the path from the time variable,
    registers and matches plain autodiff (`check_jacobian`).
    """

    class Once(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value.sin()

        @staticmethod
        def backward(ctx, grad):
            with torch.no_grad():
                return grad * ctx.saved_tensors[0].cos()

    class Marked(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value.sin()

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad):
            return grad * ctx.saved_tensors[0].cos()

    class Twice(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            ctx.save_for_backward(value)
            return value.sin()

        @staticmethod
        def backward(ctx, grad):
            return grad * ctx.saved_tensors[0].cos()

    def problem(on_cam, on_path=torch.cos):
        path = torch.linspace(0.1, 1.0, 12, dtype=torch.float64).reshape(1, 4, 3)
        problem = optim.Problem(
            {"path": path, "cam": torch.full((1, 3), 0.4, dtype=torch.float64)},
            time=("path",),
        )
        problem.residual(
            "view", lambda path, cam: on_path(path) * on_cam(cam)[:, None], window=1
        )
        return problem

    for broken, name in ((Once.apply, "Once"), (Marked.apply, "Marked")):
        with pytest.raises(
            exceptions.ArgumentError,
            match=rf"residual 'view': the backward of \['{name}'\] .*\['cam'\]",
        ):
            problem(broken)

    for valid in (
        problem(torch.sin),
        problem(Twice.apply),
        problem(torch.sin, on_path=Once.apply),
    ):
        assert optim.check_jacobian(valid)["view"] < 1e-12


def test_a_gradient_without_grad_for_an_input_off_the_variables_path_passes_registration():  # noqa: E501
    """An off-path input's gradient computed without grad passes registration.

    Autograd discards the gradient a backward returns for an input off the path from
    the variables (a constant, or data that requires grad). So one computed without
    grad drops nothing from the Jacobian, but registration refused the term. Oracle:
    row-by-row autodiff (`check_jacobian`).
    """

    class Scaled(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, factor):
            ctx.save_for_backward(value, factor)
            return value.sin() * factor

        @staticmethod
        def backward(ctx, grad):
            value, factor = ctx.saved_tensors
            with torch.no_grad():
                of_factor = (grad * value.sin()).sum()
            return grad * value.cos() * factor, of_factor

    def view(factor):
        return lambda path, cam: path.cos() * Scaled.apply(cam, factor)[:, None]

    path = torch.linspace(0.1, 1.0, 12, dtype=torch.float64).reshape(1, 4, 3)
    for requires_grad in (False, True):
        problem = optim.Problem(
            {"path": path, "cam": torch.full((1, 3), 0.4, dtype=torch.float64)},
            time=("path",),
        )
        multiplier = torch.tensor(2.0, dtype=torch.float64, requires_grad=requires_grad)
        problem.residual("view", view(multiplier), window=1)
        assert optim.check_jacobian(problem)["view"] < 1e-12


def test_a_partly_dropped_shared_column_fails_at_registration_whatever_the_values():
    """A partly dropped shared column is refused whatever the values.

    Half of the offset path runs through a backward that runs without grad, so the
    offset block of `H` would be a quarter of its size. Registration refuses the term
    at the start, at a converged optimum and with a NaN in one batch element (the
    check reads the graph, not values), and the valid term registers at all three.
    """

    class Once(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.clone()

        @staticmethod
        def backward(ctx, grad):
            with torch.no_grad():
                return grad.clone()

    generator = torch.Generator().manual_seed(0)
    goal = 0.3 * torch.randn(2, 6, 2, generator=generator, dtype=torch.float64)

    def arrow(shared, start=None):
        variables = start or {
            "path": torch.zeros(2, 6, 2, dtype=torch.float64),
            "offset": torch.zeros(2, 2, dtype=torch.float64),
        }
        problem = optim.Problem(variables, data={"goal": goal}, time=("path",))

        problem.residual(
            "fit",
            lambda path, offset, goal: path + shared(offset)[:, None] - goal,
            window=1,
        )
        problem.residual("anchor", lambda offset: offset)
        problem.residual(
            "smooth", lambda path: 0.5 * (path[:, 1:] - path[:, :-1]), window=2
        )
        return problem

    solver = optim.LevenbergMarquardt(
        gradient_tolerance=0.0, loss_tolerance=0.0, step_tolerance=0.0
    )
    optimum = optim.solve(arrow(lambda offset: offset), solver, iterations=400).x
    with_nan = {"path": optimum["path"], "offset": optimum["offset"].clone()}
    with_nan["offset"][0, 0] = torch.nan
    assert optim.check_jacobian(arrow(lambda offset: offset), optimum)["fit"] < 1e-12

    for start in (None, optimum, with_nan):
        arrow(lambda offset: offset, start)
        with pytest.raises(
            exceptions.ArgumentError,
            match=r"residual 'fit': the backward of \['Once'\] .*\['offset'\]",
        ):
            arrow(lambda offset: 0.5 * offset + 0.5 * Once.apply(offset), start)


def test_cached_returns_its_name_and_unknown_cached_read_fails_at_registration():
    problem = optim.Problem({"x": torch.zeros(2, 3)})
    name = problem.cached(lambda x: 2.0 * x, name="doubled")
    assert name == "doubled"
    problem.residual("fit", lambda doubled: doubled, reads=(name,))
    with pytest.raises(KeyError, match="tripled"):
        problem.residual("bad", lambda tripled: tripled, reads=("tripled",))


def test_a_cached_partial_needs_a_name():
    """A cached `functools.partial` needs a name, and the error asks for it.

    A `functools.partial` has no `__name__` to default the name to. `ArgumentError`
    asks for `name=`, where the builtin `AttributeError` of `partial.__name__`
    escaped.
    """

    def scaled(x, scale):
        return scale * x

    problem = optim.Problem({"x": torch.ones(2, 3)})
    with pytest.raises(exceptions.ArgumentError, match="needs name="):
        problem.cached(functools.partial(scaled, scale=2.0))
    assert (
        problem.cached(functools.partial(scaled, scale=2.0), name="doubled")
        == "doubled"
    )


@pytest.mark.parametrize(
    "solver",
    [
        optim.LevenbergMarquardt(),
        optim.GaussNewton(),
        optim.LBFGS(),
        optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=0.1)),
    ],
)
def test_solvers_accept_an_empty_batch(solver):
    problem = optim.Problem({"x": torch.zeros(0, 2)}, data={"goal": torch.zeros(0, 2)})
    problem.residual("fit", lambda x, goal: x - goal)
    result = optim.solve(problem, solver, iterations=2)
    assert result.x["x"].shape == (0, 2) and result.loss.shape == (0,)


@pytest.mark.parametrize("shared", [False, True])
def test_windowed_problem_accepts_an_empty_batch(shared):
    """A windowed problem with an empty batch solves to empty results.

    The time-local Jacobian left a size to infer from a batch of 0 and raised a raw
    RuntimeError at linearize.
    """
    variables = {"path": torch.zeros(0, 7, 3)} | (
        {"scale": torch.zeros(0, 4)} if shared else {}
    )
    problem = optim.Problem(variables, time=("path",))
    problem.residual(
        "accel", lambda path: path[:, 2:] - 2 * path[:, 1:-1] + path[:, :-2], window=3
    )
    if shared:
        # Columns every row reads: the arrow normal equations.
        problem.residual(
            "scaled",
            lambda path, scale: (path[:, 1:] - path[:, :-1]) * scale[:, None, :3],
            window=2,
        )

    result = optim.solve(problem, optim.LevenbergMarquardt(), iterations=2)
    assert result.x["path"].shape == (0, 7, 3) and result.loss.shape == (0,)


def test_scalar_term_that_reads_only_data_linearizes():
    # A constant scalar term adds to the loss but not to the gradient, and linearize
    # must not raise on it.
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"a": torch.ones(2, 3)})
    problem.residual("fit", lambda x: x - 1.0)
    problem.scalar("const", lambda a: (a**2).sum(-1))
    normal, loss = problem.linearize()
    expected_loss, expected_g, _ = problem.gradient()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(normal.g, expected_g)


def test_each_private_name_is_used_only_by_the_module_that_defines_it():
    """Each private name is used only by the module that defines it.

    The split modules (evaluation, linearization, phases, constrained) read a
    `Problem` through its public fields.
    """
    reach_ins = []
    for path in sorted(Path(optim.__file__).parent.rglob("*.py")):
        tree = ast.parse(path.read_text())

        # The names this module defines or assigns as attributes.
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        }
        defined |= {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
        }

        for node in ast.walk(tree):
            private = (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and not node.attr.startswith("__")
            )
            if private and node.attr not in defined:
                reach_ins.append(f"{path.name}:{node.lineno} {ast.unparse(node)}")
    assert reach_ins == []


def test_x_holds_one_batch_tensor_per_variable_and_never_overrides_data():
    """Every entry that takes `x` raises a library error for a malformed `x`.

    One structural check runs at every entry that takes `x`, and it raises library
    errors, not raw `KeyError`/`RuntimeError`.
    """
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"target": torch.ones(2, 3)})
    problem.residual("fit", lambda x, target: x - target)
    zeros = torch.zeros(2, 3)
    entries = (
        problem.loss,
        problem.evaluate,
        problem.residuals,
        problem.linearize,
        problem.gradient,
        lambda x: optim.check_jacobian(problem, x),
        lambda x: optim.solve(problem, optim.LevenbergMarquardt(), iterations=1, x=x),
        lambda x: optim.solve(
            problem,
            optim.TorchOptim(lambda params: torch.optim.SGD(params, lr=0.1)),
            x=x,
        ),
    )

    cases = (
        ({}, exceptions.ArgumentError, "no value for the variables"),
        (
            {"x": zeros, "target": zeros},
            exceptions.UnknownNameError,
            "unknown variable 'target'",
        ),
        ({"x": torch.zeros(5, 3)}, exceptions.ShapeError, "B = 2"),
        ({"x": torch.zeros(())}, exceptions.ShapeError, "B = 2"),
    )
    for x, error, message in cases:
        for entry in entries:
            with pytest.raises(error, match=message):
                entry(x)

    with pytest.raises(exceptions.ShapeError, match="0-d"):
        optim.Problem({"x": torch.zeros(())})


@pytest.mark.parametrize(
    "on_start", [lambda view, x: x, lambda view, x: None, lambda view, x: (x, {}, None)]
)
def test_on_start_must_return_x_and_data(on_start):
    problem = optim.Problem({"x": torch.zeros(2, 3)}, data={"target": torch.ones(2, 3)})
    problem.residual("fit", lambda x, target: x - target)
    with pytest.raises(
        exceptions.ArgumentError,
        match=r"on_start\(problem, x\) must return \(x, data\)",
    ):
        phase = optim.Phase(optim.LevenbergMarquardt(), 2, on_start=on_start)
        optim.run(problem, [phase])


def test_problem_checks_its_variables_and_solvers_their_settings():
    """A problem checks its variables, and solvers refuse negative settings.

    A variable's dtype and device are checked at construction. Iterations and damping
    are never negative.
    """
    x = torch.zeros(2, 3)
    bad_variables = [
        (
            {"x": x.long()},
            exceptions.DtypeMismatchError,
            "'x' has dtype torch.int64, not float32 or float64",
        ),
        ({"x": x.half()}, exceptions.DtypeMismatchError, "'x' has dtype torch.float16"),
        (
            {"x": x, "y": x.double()},
            exceptions.DtypeMismatchError,
            "variables must share one dtype",
        ),
        (
            {"x": x, "y": torch.zeros(2, 3, device="meta")},
            exceptions.DeviceMismatchError,
            "share one device",
        ),
    ]
    for variables, error, match in bad_variables:
        with pytest.raises(error, match=match):
            optim.Problem(variables)

    problem = optim.Problem({"x": x})
    problem.residual("fit", lambda x: x - 1.0)
    with pytest.raises(
        exceptions.ArgumentError, match="iterations must be at least 0, got -1"
    ):
        optim.solve(problem, optim.LevenbergMarquardt(), iterations=-1)

    for solver in (optim.LevenbergMarquardt, optim.GaussNewton):
        with pytest.raises(
            exceptions.ArgumentError, match="damping must be at least 0, got -1"
        ):
            solver(damping=-1)
    with pytest.raises(
        exceptions.ArgumentError, match="damping must be at least 0, got -1"
    ):
        optim.solve_layer(problem, optim.LevenbergMarquardt(), damping=-1)


@pytest.mark.parametrize(
    ("kind", "fn", "shape"),
    [
        ("residual", lambda x: x.sum(-1), "(2,)"),
        ("residual", lambda x: x[:1], "(1, 3)"),
        ("scalar", lambda x: x, "(2, 3)"),
        ("scalar", lambda x: x.sum(), "()"),
    ],
)
def test_a_term_of_the_wrong_shape_fails_at_its_first_evaluation(kind, fn, shape):
    """A term of the wrong shape fails at its first evaluation.

    A residual is (B, ...) with an axis after B, and a scalar is (B,). A 1-D
    variable's residual must add that axis.
    """
    problem = optim.Problem({"x": torch.zeros(2, 3)})
    getattr(problem, kind)("bad", fn)
    with pytest.raises(
        exceptions.ShapeError,
        match=rf"{kind} term 'bad' returned shape {re.escape(shape)}",
    ):
        optim.solve(problem, optim.LevenbergMarquardt(), iterations=1)

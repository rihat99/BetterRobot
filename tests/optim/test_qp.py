"""Tests of `solve_qp`.

They cover closed forms, the optimality conditions, rows that cannot hold, padding,
failures and tracing.
"""

from __future__ import annotations

import math

import pytest
import torch

from better_robot.exceptions import ArgumentError, ShapeError
from better_robot.optim import QPSolution, solve_qp

INF = float("inf")


def _problems(
    batch: int, size: int, count: int, *, seed: int
) -> tuple[torch.Tensor, ...]:
    """Draw feasible float64 problems with a few active rows.

    Returns:
        The problem `H, g, rows, lower, upper`.
    """
    generator = torch.Generator().manual_seed(seed)
    root = torch.randn(batch, size, size, generator=generator, dtype=torch.float64)
    H = root.mT @ root + 0.1 * torch.eye(size, dtype=torch.float64)
    g = torch.randn(batch, size, generator=generator, dtype=torch.float64)
    rows = torch.randn(batch, count, size, generator=generator, dtype=torch.float64)

    inside = 0.1 * torch.randn(batch, size, generator=generator, dtype=torch.float64)
    centre = (rows @ inside.unsqueeze(-1)).squeeze(-1)
    upper = centre + 0.5 * torch.rand(
        batch, count, generator=generator, dtype=torch.float64
    )
    lower = centre - 0.5 * torch.rand(
        batch, count, generator=generator, dtype=torch.float64
    )
    lower[:, count // 2 :] = -INF
    return H, g, rows, lower, upper


def _cap(H: torch.Tensor, g: torch.Tensor, weight: float = 100.0) -> torch.Tensor:
    """Return the (B, 1) cap where the multipliers stop.

    The cap is `weight` times the larger of `|g|` and the diagonal of `H`, each at
    its largest entry.
    """
    g_largest = g.abs().amax(-1)
    diagonal_largest = H.diagonal(dim1=-2, dim2=-1).amax(-1)
    largest = torch.maximum(g_largest, diagonal_largest)
    return weight * largest.unsqueeze(-1)


def _repeat(problem: tuple[torch.Tensor, ...], calls: int, **kwargs) -> QPSolution:
    H, g, rows, lower, upper = problem
    solution = None
    for _ in range(calls):
        solution = solve_qp(
            H, g, rows=rows, lower=lower, upper=upper, warm=solution, **kwargs
        )
    return solution


def test_box_and_equality_closed_forms() -> None:
    """Check the closed forms of a box and of one equality row.

    A box under the identity clamps the free minimiser, and one equality row
    projects onto its plane.
    """
    g = torch.tensor([[2.0, -0.05, -3.0]], dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64)[None]
    low = torch.full((1, 3), -0.5, dtype=torch.float64)
    high = torch.full((1, 3), 1.0, dtype=torch.float64)

    box = solve_qp(eye, g, rows=eye, lower=low, upper=high)
    torch.testing.assert_close(
        box.x, torch.tensor([[-0.5, 0.05, 1.0]], dtype=torch.float64), atol=1e-9, rtol=0
    )
    # The multiplier is positive on `upper`, negative on `lower`, and zero on a row
    # that does not press.
    torch.testing.assert_close(
        box.dual,
        torch.tensor([[-1.5, 0.0, 2.0]], dtype=torch.float64),
        atol=1e-8,
        rtol=0,
    )

    row = torch.tensor([[[1.0, 2.0, 2.0]]], dtype=torch.float64)
    bound = torch.tensor([[3.0]], dtype=torch.float64)
    plane = solve_qp(
        eye, torch.zeros(1, 3, dtype=torch.float64), rows=row, lower=bound, upper=bound
    )
    torch.testing.assert_close(plane.x, row[:, 0] / 3.0, atol=1e-9, rtol=0)
    assert plane.primal_residual.item() < 1e-9 and plane.dual_residual.item() < 1e-9


def test_equality_rows_alone_are_a_linear_solve() -> None:
    """Equality rows alone are solved exactly by one cold call.

    With four equalities on seven variables, every element is exact after one cold
    call, whatever its multiplier signs.
    """
    generator = torch.Generator().manual_seed(0)
    g = torch.randn(256, 7, generator=generator, dtype=torch.float64)
    rows = torch.randn(256, 4, 7, generator=generator, dtype=torch.float64)
    bound = torch.randn(256, 4, generator=generator, dtype=torch.float64)
    H = torch.eye(7, dtype=torch.float64).expand(256, 7, 7)

    for iterations in (1, 20):
        solution = solve_qp(
            H, g, rows=rows, lower=bound, upper=bound, iterations=iterations
        )
        assert (
            solution.primal_residual.max().item() < 1e-8
            and solution.dual_residual.max().item() < 1e-8
        )

        # The closed form: x = -g - rows' dual with
        # (rows rows') dual = -(rows g + bound).
        gram = rows @ rows.mT
        rows_g = (rows @ g.unsqueeze(-1)).squeeze(-1)
        dual = torch.linalg.solve(gram, -(rows_g + bound))
        torch.testing.assert_close(solution.dual, dual, atol=1e-8, rtol=1e-8)
        assert (dual > 0.1).any() and (dual < -0.1).any()


def test_rows_held_at_zero_are_exact_after_one_cold_call() -> None:
    """Two equality rows held at zero are exact after one cold call.

    The problem has two equalities `rows x = 0` on five variables. The row test of
    the active-set point was relative to the row values alone, which are rounding
    there, so 91 of 100 elements came back inexact, up to 0.06 from the minimiser.
    """
    generator = torch.Generator().manual_seed(0)
    root = torch.randn(100, 5, 5, generator=generator, dtype=torch.float64)
    H = root.mT @ root + torch.eye(5, dtype=torch.float64)
    g = torch.randn(100, 5, generator=generator, dtype=torch.float64)
    rows = torch.randn(100, 2, 5, generator=generator, dtype=torch.float64)
    zero = torch.zeros(100, 2, dtype=torch.float64)
    solution = solve_qp(H, g, rows=rows, lower=zero, upper=zero)

    # The closed form: the KKT system [[H, rows'], [rows, 0]] [x; dual] = [-g; 0].
    # The active-set step holds its rows by a stiff penalty, which leaves x within
    # 1e-8 of it and dual within 1e-7 (largest |dual| 5.6).
    zeros = torch.zeros(100, 2, 2, dtype=torch.float64)
    kkt = torch.cat([torch.cat([H, rows.mT], -1), torch.cat([rows, zeros], -1)], -2)
    expected = torch.linalg.solve(kkt, torch.cat([-g, zero], -1))
    assert solution.exact.all()
    torch.testing.assert_close(solution.x, expected[:, :5], atol=1e-8, rtol=0)
    torch.testing.assert_close(solution.dual, expected[:, 5:], atol=1e-7, rtol=0)


def test_warm_calls_reach_the_optimality_conditions() -> None:
    """Repeated warm calls land every element on its KKT point.

    The conditions checked are the rows, stationarity, signs and complementarity.
    """
    problem = _problems(64, 6, 14, seed=0)
    H, g, rows, lower, upper = problem
    first = solve_qp(H, g, rows=rows, lower=lower, upper=upper)
    solution = _repeat(problem, 12)
    assert solution.primal_residual.max().item() < 1e-8
    assert solution.dual_residual.max().item() < 1e-8

    # The active-set step makes one cold call exact on more than half of the
    # elements (39 of 64 when written).
    assert (
        (first.primal_residual < 1e-8) & (first.dual_residual < 1e-8)
    ).sum().item() >= 32
    assert solution.exact.all() and first.exact.sum().item() >= 32
    assert (first.primal_residual[first.exact] < 1e-8).all() and (
        first.dual_residual[first.exact] < 1e-8
    ).all()

    # Complementarity: a multiplier presses only on a bound its row sits on.
    value = (rows @ solution.x.unsqueeze(-1)).squeeze(-1)
    slack_upper = torch.where(
        torch.isfinite(upper), upper - value, torch.zeros_like(value)
    )
    slack_lower = torch.where(
        torch.isfinite(lower), value - lower, torch.zeros_like(value)
    )
    pressing_up = solution.dual.clamp_min(0.0)
    pressing_down = (-solution.dual).clamp_min(0.0)
    assert (pressing_up * slack_upper).abs().max().item() < 1e-8
    assert (pressing_down * slack_lower).abs().max().item() < 1e-8

    # The residuals are the ones the caller would compute, also on a step that is
    # not the solution: each row against the bound its multiplier presses on, or
    # against its bounds. The largest violation is never above it.
    for step in (solution, first):
        value = (rows @ step.x.unsqueeze(-1)).squeeze(-1)
        held = torch.where(
            step.dual > 0,
            upper,
            torch.where(step.dual < 0, lower, torch.clamp(value, lower, upper)),
        )
        excess = torch.maximum(value - upper, lower - value)
        violation = excess.clamp_min(0.0).amax(-1)

        gradient = (
            (H @ step.x.unsqueeze(-1)).squeeze(-1)
            + g
            + (rows.mT @ step.dual.unsqueeze(-1)).squeeze(-1)
        )

        held_residual = (value - held).abs().amax(-1)
        torch.testing.assert_close(
            step.primal_residual, held_residual, atol=1e-12, rtol=0
        )
        largest_gradient = gradient.abs().amax(-1)
        torch.testing.assert_close(
            step.dual_residual, largest_gradient, atol=1e-9, rtol=0
        )
        assert (step.primal_residual >= violation - 1e-12).all()
    assert (first.primal_residual > 1e-3).any()


def test_rows_in_conflict_give_the_elastic_minimiser_in_the_rows_units() -> None:
    """Rows in conflict give the elastic minimiser, in the rows' units.

    With `x0 <= -1` against `x0 >= 1`, any `x0` between costs the same, so the
    objective picks. `x1` is untouched.
    """
    H = torch.eye(2, dtype=torch.float64)
    g = torch.tensor([0.3, -0.5], dtype=torch.float64)
    rows = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    lower = torch.tensor([-INF, 1.0, -INF], dtype=torch.float64)
    upper = torch.tensor([-1.0, INF, 2.0], dtype=torch.float64)

    even = _repeat((H, g, rows, lower, upper), 30)
    torch.testing.assert_close(
        even.x, torch.tensor([-0.3, 0.5], dtype=torch.float64), atol=1e-8, rtol=0
    )

    # Both rows give way: their multipliers sit at the cap (the weight of 100 times
    # the unit diagonal of H) and cancel. The residual is the larger violation.
    torch.testing.assert_close(
        even.dual,
        torch.tensor([1e2, -1e2, 0.0], dtype=torch.float64),
        atol=1e-6,
        rtol=0,
    )
    assert even.primal_residual.item() == pytest.approx(1.3, abs=1e-8)
    assert even.dual_residual.item() < 1e-8

    # Scaling a row and its bound by 3 counts its violation three times: that row
    # holds, and the other gives way.
    scaled = _repeat(
        (H, g, rows * torch.tensor([[1.0], [3.0], [1.0]]), lower * 3, upper), 30
    )
    torch.testing.assert_close(
        scaled.x, torch.tensor([1.0, 0.5], dtype=torch.float64), atol=1e-8, rtol=0
    )
    expected = torch.tensor([1e2, -(1e2 + 1.3) / 3, 0.0], dtype=torch.float64)
    torch.testing.assert_close(scaled.dual, expected, atol=1e-6, rtol=0)
    assert scaled.primal_residual.item() == pytest.approx(2.0, abs=1e-8)


def test_a_row_gives_way_at_the_cap() -> None:
    """The multipliers of a box stop at the cap, and its rows give way.

    The multipliers would be -1.5 and 2. They stop at the cap 1, a weight of 1/3
    times the largest entry of g, 3.
    """
    g = torch.tensor([[2.0, -0.05, -3.0]], dtype=torch.float64)
    eye = torch.eye(3, dtype=torch.float64)[None]
    low = torch.full((1, 3), -0.5, dtype=torch.float64)
    high = torch.full((1, 3), 1.0, dtype=torch.float64)
    soft = _repeat((eye, g, eye, low, high), 10, weight=1.0 / 3.0)

    torch.testing.assert_close(
        soft.x,
        torch.tensor([[-1.0, 0.05, 2.0]], dtype=torch.float64),
        atol=1e-8,
        rtol=0,
    )

    torch.testing.assert_close(
        soft.dual,
        torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float64),
        atol=1e-8,
        rtol=0,
    )

    assert (
        soft.primal_residual.item() == pytest.approx(1.0, abs=1e-8)
        and soft.dual_residual.item() < 1e-8
    )


def _conflict(
    kind: str, call: int, *, conflict: bool, batch: int = 48, size: int = 7
) -> tuple[torch.Tensor, ...]:
    """Build two rows in conflict inside a 0.3 box, with a 1e-4 floor on `H`.

    Without `conflict` the two rows hold. The `kind` "drift" gives two different
    rows whose normals move about 1 % per call. "turn" gives one row asked both
    ways, turning slowly, with the gradient moving. "fixed" gives the same row,
    constant.

    Returns:
        The problem `H, g, rows, lower, upper` of call number `call`.
    """
    generator = torch.Generator().manual_seed(1)
    draw = lambda *shape: torch.randn(  # noqa: E731
        *shape,
        generator=generator,
        dtype=torch.float64,
    )
    root = draw(batch, size, size)
    H = root.mT @ root / size + 1e-4 * torch.eye(size, dtype=torch.float64)
    g = draw(batch, size)
    first = draw(batch, 1, size)
    other = draw(batch, 1, size)
    turn = draw(batch, 1, size)
    turn_other = draw(batch, 1, size)

    box = torch.eye(size, dtype=torch.float64).expand(batch, size, size)
    edge = torch.full((batch, size), 0.3, dtype=torch.float64)
    open_side = torch.full((batch, 1), INF, dtype=torch.float64)
    one = torch.ones(batch, 1, dtype=torch.float64)
    side = -one if conflict else one

    if kind == "drift":
        # The rows are first x <= -1 and second x <= -1, with second close to -first.
        second = -first + 0.3 * other
        pair = torch.cat(
            [
                first + 0.05 * math.sin(0.01 * call) * turn,
                second + 0.05 * math.cos(0.01 * call) * turn_other,
            ],
            1,
        )

        return (
            H,
            g,
            torch.cat([pair, box], 1),
            torch.cat([-open_side, -open_side, -edge], 1),
            torch.cat([side, side, edge], 1),
        )

    if kind == "turn":
        first = first + 0.02 * math.sin(0.1 * call) * turn
        g = g + 0.01 * math.sin(0.05 * call)
    pair = torch.cat([first, first], 1)  # first x <= -1 against first x >= 1
    return (
        H,
        g,
        torch.cat([pair, box], 1),
        torch.cat([-open_side, -side, -edge], 1),
        torch.cat([side, open_side, edge], 1),
    )


@pytest.mark.parametrize(
    ("kind", "stretch"), [("drift", 100), ("turn", 100), ("fixed", 50)]
)
def test_a_long_stretch_of_rows_in_conflict_stays_bounded_and_lets_go(
    kind: str, stretch: int
) -> None:
    """Warm calls through rows in conflict keep a bounded step, then let go.

    Ten calls after the rows can hold, every step is right. No step wrong by more
    than 1e-3 is flagged exact on the way. With hard rows the multipliers and the
    carried penalty grew through the stretch: steps of 47 against a box of 0.3, and
    afterwards wrong steps that reported both residuals under 1e-4.
    """
    solution = None
    for call in range(stretch):
        H, g, rows, lower, upper = _conflict(kind, call, conflict=True)
        solution = solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=solution)
        # An elastic minimiser may leave the box (by up to 1.76 here): one box row
        # gives way where both rows can then hold.
        assert solution.x.abs().max().item() < 2.0
        assert (solution.dual.abs() <= _cap(H, g) * (1 + 1e-12)).all()

    # Once the rows can hold, compare each warm step with a converged reference.
    for call in range(stretch, stretch + 10):
        problem = _conflict(kind, call, conflict=False)
        H, g, rows, lower, upper = problem
        solution = solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=solution)
        reference = _repeat(problem, 25, iterations=100)
        assert (
            reference.primal_residual.max().item() < 1e-8
            and reference.dual_residual.max().item() < 1e-7
        )

        wrong = (solution.x - reference.x).abs().amax(-1) > 1e-3
        assert not (wrong & solution.exact).any()
        assert not (
            wrong & (solution.primal_residual < 1e-4) & (solution.dual_residual < 1e-4)
        ).any()
    assert not wrong.any()


def test_a_warm_call_at_the_elastic_minimiser_of_rows_in_conflict_stays_there() -> None:
    """Twenty warm calls reach the elastic minimiser, and one more stays there.

    Every element lands on its elastic minimiser, certified here. A warm start that
    pulled the rows inside their bounds moved 78 of 512 such minimisers by up to
    0.27, so some elements never settled.
    """
    problem = _conflict("fixed", 0, conflict=True)
    H, g, rows, lower, upper = problem
    solution = _repeat(problem, 20)

    # The certificate: the gradient vanishes, and each multiplier is the slope of
    # `weight` times the violation at its row. The slope is zero inside the bounds,
    # of the side's sign on a bound, and `weight` beyond it.
    gradient = (
        (H @ solution.x.unsqueeze(-1)).squeeze(-1)
        + g
        + (rows.mT @ solution.dual.unsqueeze(-1)).squeeze(-1)
    )
    reach = (rows @ solution.x.unsqueeze(-1)).squeeze(-1) + solution.dual
    slope = torch.clamp(
        reach - torch.clamp(reach, lower, upper), -_cap(H, g), _cap(H, g)
    )

    assert (
        gradient.abs().max().item() < 1e-8
        and (slope - solution.dual).abs().max().item() < 1e-8
    )
    assert (solution.primal_residual > 0.5).all()  # the rows cannot all hold

    again = solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=solution)
    assert (again.x - solution.x).abs().max().item() < 1e-8


def test_an_exact_element_is_a_minimiser_where_the_curvature_is_weak() -> None:
    """Every element flagged exact meets the optimality conditions.

    The problems are shaped like damped inverse kinematics, with damping 1e-6.

    The active-set step used to cut a multiplier of the wrong sign to zero and keep
    its point where the gradient left was under 1e-6 of its largest term. In these
    52 calls, 8 kept points had a gradient up to 2.6e-6 and sat 3.7e-3 to 5.8e-2 from
    the minimiser, along a curvature of 5e-6. Such a point is now refused, and the
    gradient of a kept one is the floor of the solve, 1e-9 of the step.
    """
    generator = torch.Generator().manual_seed(3)
    draw = lambda *shape: torch.randn(  # noqa: E731
        *shape,
        generator=generator,
        dtype=torch.float64,
    )
    jacobian = draw(512, 6, 7)
    residual = draw(512, 6)
    turn = draw(512, 6, 7)
    shift = draw(512, 6)
    pair = draw(512, 1, 7)
    box = torch.eye(7, dtype=torch.float64).expand(512, 7, 7)
    rows = torch.cat([pair, pair, box], 1)
    edge = torch.full((512, 7), 0.3, dtype=torch.float64)
    open_side = torch.full((512, 1), INF, dtype=torch.float64)

    solution = None
    kept = 0
    for call in range(52):
        J = jacobian + 0.1 * math.sin(0.05 * call) * turn
        H = J.mT @ J
        H = H + 1e-6 * torch.diag_embed(H.diagonal(dim1=-2, dim2=-1))
        g = (
            J.mT @ (residual + 0.2 * math.sin(0.07 * call) * shift).unsqueeze(-1)
        ).squeeze(-1)
        # 40 calls in conflict.
        side = torch.full((512, 1), -0.05 if call < 40 else 0.05, dtype=torch.float64)
        lower = torch.cat([-open_side, -side, -edge], 1)
        upper = torch.cat([side, open_side, edge], 1)
        solution = solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=solution)

        # The certificate of each exact element, as in the test above.
        gradient = (
            (H @ solution.x.unsqueeze(-1)).squeeze(-1)
            + g
            + (rows.mT @ solution.dual.unsqueeze(-1)).squeeze(-1)
        )
        reach = (rows @ solution.x.unsqueeze(-1)).squeeze(-1) + solution.dual
        slope = torch.clamp(
            reach - torch.clamp(reach, lower, upper), -_cap(H, g), _cap(H, g)
        )

        assert (gradient.abs().amax(-1) * solution.exact).max().item() < 1e-7
        assert (
            (slope - solution.dual).abs().amax(-1) * solution.exact
        ).max().item() < 1e-9
        kept += solution.exact.sum().item()
    assert kept > 20000  # 21645 of 26624 when written


@pytest.mark.parametrize("factor", [1e-2, 1e3])
def test_the_weight_follows_the_scale_of_the_objective(factor: float) -> None:
    """Scaling `H` and `g` scales the multipliers and leaves `x` unchanged.

    This holds where rows give way and where they hold. Under one fixed cap of 1e3,
    rows in conflict let go slowly at a hundredth of the objective (498 of 512
    problems wrong ten calls later), and feasible rows gave way at a thousand times
    it.
    """
    H, g, rows, lower, upper = problem = _conflict("fixed", 0, conflict=True, batch=16)
    base = _repeat(problem, 20)
    scaled = _repeat((H * factor, g * factor, rows, lower, upper), 20)
    assert (
        base.exact.all() and scaled.exact.all() and (base.primal_residual > 0.5).all()
    )
    torch.testing.assert_close(scaled.x, base.x, atol=1e-7, rtol=0)
    torch.testing.assert_close(scaled.dual, base.dual * factor, atol=0, rtol=1e-6)

    # A row that asks for a motion holds although the gradient vanishes: the cap
    # follows the diagonal of H too.
    eye = factor * torch.eye(3, dtype=torch.float64)
    push = solve_qp(
        eye,
        torch.zeros(3, dtype=torch.float64),
        rows=torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64),
        lower=torch.tensor([0.1], dtype=torch.float64),
        upper=torch.tensor([INF], dtype=torch.float64),
    )

    torch.testing.assert_close(
        push.x, torch.tensor([0.1, 0.0, 0.0], dtype=torch.float64), atol=1e-9, rtol=0
    )
    torch.testing.assert_close(
        push.dual, torch.tensor([-0.1 * factor], dtype=torch.float64), atol=0, rtol=1e-6
    )


def test_padding_and_repeated_rows_do_not_move_the_solution() -> None:
    problem = _problems(16, 5, 8, seed=1)
    H, g, rows, lower, upper = problem
    plain = _repeat(problem, 12)

    # Zero rows with open bounds.
    pad = torch.zeros(16, 3, 5, dtype=torch.float64)
    open_bound = torch.full((16, 3), INF, dtype=torch.float64)
    padded = _repeat(
        (
            H,
            g,
            torch.cat([rows, pad], 1),
            torch.cat([lower, -open_bound], 1),
            torch.cat([upper, open_bound], 1),
        ),
        12,
    )

    torch.testing.assert_close(padded.x, plain.x, atol=1e-8, rtol=0)
    assert padded.dual[:, 8:].abs().max().item() == 0.0

    # Every row twice.
    doubled = _repeat(
        (H, g, rows.repeat(1, 2, 1), lower.repeat(1, 2), upper.repeat(1, 2)), 12
    )
    torch.testing.assert_close(doubled.x, plain.x, atol=1e-8, rtol=0)


def test_a_zero_row_that_cannot_hold_stays_bounded_and_crossed_bounds_are_an_equality() -> (  # noqa: E501
    None
):
    problem = _problems(16, 5, 8, seed=1)
    H, g, rows, lower, upper = problem
    plain = _repeat(problem, 12)

    # 0 <= -0.3 can never hold: the multiplier of that row stops at the weight, and
    # the others are solved as before.
    zero = torch.zeros(16, 1, 5, dtype=torch.float64)
    never = torch.full((16, 1), -0.3, dtype=torch.float64)
    stuck_problem = (
        H,
        g,
        torch.cat([rows, zero], 1),
        torch.cat([lower, torch.full_like(never, -INF)], 1),
        torch.cat([upper, never], 1),
    )

    stuck = _repeat(stuck_problem, 12)
    torch.testing.assert_close(stuck.x, plain.x, atol=1e-8, rtol=0)
    torch.testing.assert_close(
        stuck.dual[:, -1], _cap(H, g).squeeze(-1), atol=1e-9, rtol=0
    )
    torch.testing.assert_close(
        stuck.primal_residual,
        torch.full((16,), 0.3, dtype=torch.float64),
        atol=1e-9,
        rtol=0,
    )

    first = solve_qp(
        *stuck_problem[:2],
        rows=stuck_problem[2],
        lower=stuck_problem[3],
        upper=stuck_problem[4],
    )
    # Within 1e3 of the cold penalty, which one call moves by 10.
    assert (stuck.penalty <= 1e4 * first.penalty).all()

    # lower = 1 above upper = -1 on x0: the row is the equality x0 = -1.
    crossed = solve_qp(
        torch.eye(2, dtype=torch.float64),
        torch.tensor([0.3, -0.5], dtype=torch.float64),
        rows=torch.tensor([[1.0, 0.0]], dtype=torch.float64),
        lower=torch.tensor([1.0], dtype=torch.float64),
        upper=torch.tensor([-1.0], dtype=torch.float64),
    )
    torch.testing.assert_close(
        crossed.x, torch.tensor([-1.0, 0.5], dtype=torch.float64), atol=1e-9, rtol=0
    )
    torch.testing.assert_close(
        crossed.dual, torch.tensor([0.7], dtype=torch.float64), atol=1e-8, rtol=0
    )
    assert crossed.primal_residual.item() < 1e-9


def test_more_active_rows_than_variables() -> None:
    """Forty active rows on four variables are all held within 1e-6.

    The rows are forty half-spaces tangent to a ball around a vertex the objective
    pulls past, and the solution is the vertex.
    """
    generator = torch.Generator().manual_seed(2)
    normals = torch.nn.functional.normalize(
        torch.randn(40, 4, generator=generator, dtype=torch.float64), dim=-1
    )
    vertex = 0.2 * torch.randn(4, generator=generator, dtype=torch.float64)

    solution = solve_qp(
        torch.eye(4, dtype=torch.float64),
        -(vertex + 5.0 * normals.sum(0)),
        rows=normals,
        lower=torch.full((40,), -INF, dtype=torch.float64),
        upper=normals @ vertex,
        iterations=100,
    )
    assert solution.primal_residual.item() < 1e-6
    value = normals @ solution.x
    assert (value <= normals @ vertex + 1e-6).all()


def test_a_failed_element_is_flagged_and_leaves_the_others_alone() -> None:
    H, g, rows, lower, upper = _problems(3, 4, 6, seed=3)
    good = solve_qp(H, g, rows=rows, lower=lower, upper=upper)

    # Element 0 has a negative definite H and element 1 a NaN gradient.
    H = H.clone()
    g = g.clone()
    H[0] = -torch.eye(4, dtype=torch.float64)
    g[1, 0] = float("nan")
    solution = solve_qp(H, g, rows=rows, lower=lower, upper=upper)

    for bad in (0, 1):
        assert (
            solution.x[bad].abs().max().item() == 0.0
            and solution.dual[bad].abs().max().item() == 0.0
        )
        assert (
            solution.primal_residual[bad].item() == INF
            and solution.dual_residual[bad].item() == INF
        )
        assert solution.penalty[bad].item() == 1.0 and not solution.exact[bad].item()
    torch.testing.assert_close(solution.x[2], good.x[2])

    with pytest.raises(ShapeError, match="at least one row"):
        solve_qp(H, g, rows=rows[:, :0], lower=lower[:, :0], upper=upper[:, :0])
    with pytest.raises(ShapeError, match=r"hessian \(B\.\.\., N, N\)"):
        solve_qp(H, g, rows=rows, lower=lower, upper=upper[:, :-1])

    # A warm start of another layout is refused: one row fewer, and the same number
    # of entries in another shape.
    with pytest.raises(
        ShapeError, match=r"dual \(3, 5\).*got \(3, 4\), \(3, 6\), \(3,\)"
    ):
        solve_qp(
            H, g, rows=rows[:, :5], lower=lower[:, :5], upper=upper[:, :5], warm=good
        )
    reshaped = QPSolution(
        good.x.reshape(2, 6), good.dual.reshape(2, 9),
        primal_residual=good.primal_residual, dual_residual=good.dual_residual,
        penalty=good.penalty[:2], exact=good.exact[:2],
    )  # fmt: skip
    with pytest.raises(ShapeError, match="warm start of the same problem layout"):
        solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=reshaped)

    # The weight is a positive Python number: a tensor is refused by its type, with
    # no read of its value.
    for weight in (0.0, -1.0, float("nan"), True, "100", torch.tensor(100.0)):
        with pytest.raises(ArgumentError, match="positive Python number as weight"):
            solve_qp(H, g, rows=rows, lower=lower, upper=upper, weight=weight)


def test_batch_axes_dtype_and_gradient() -> None:
    H, g, rows, lower, upper = (t.float() for t in _problems(6, 4, 7, seed=4))
    flat = solve_qp(H, g, rows=rows, lower=lower, upper=upper)
    grid = solve_qp(
        H.reshape(2, 3, 4, 4), g.reshape(2, 3, 4).requires_grad_(),
        rows=rows.reshape(2, 3, 7, 4), lower=lower.reshape(2, 3, 7),
        upper=upper.reshape(2, 3, 7),
    )  # fmt: skip
    single = solve_qp(H[0], g[0], rows=rows[0], lower=lower[0], upper=upper[0])

    assert (
        grid.x.shape == (2, 3, 4)
        and grid.dual.shape == (2, 3, 7)
        and grid.penalty.shape == (2, 3)
    )
    assert grid.exact.shape == (2, 3) and grid.exact.dtype == torch.bool
    assert single.x.shape == (4,) and single.primal_residual.shape == ()
    assert grid.x.dtype == torch.float32 and not grid.x.requires_grad
    torch.testing.assert_close(grid.x.reshape(6, 4), flat.x)
    torch.testing.assert_close(single.x, flat.x[0])


def test_solve_traces_as_one_graph_with_no_host_read() -> None:
    """A cold and a warm solve compile whole and read no tensor back.

    Each equals the eager result.
    """
    problem = _problems(8, 5, 9, seed=5)

    def twice(H, g, rows, lower, upper):
        first = solve_qp(H, g, rows=rows, lower=lower, upper=upper)
        second = solve_qp(H, g, rows=rows, lower=lower, upper=upper, warm=first)

        return (
            second.x,
            second.dual,
            second.primal_residual,
            second.dual_residual,
            second.exact,
            second.penalty,
        )

    torch._dynamo.reset()
    expected = twice(*problem)
    actual = torch.compile(twice, fullgraph=True)(*problem)
    for ours, theirs in zip(actual[:-1], expected[:-1], strict=True):
        torch.testing.assert_close(ours, theirs, atol=1e-9, rtol=1e-9)
    # The penalty is a ratio of small residuals.
    torch.testing.assert_close(actual[-1], expected[-1], rtol=1e-3, atol=0)

    with torch.profiler.profile() as profile:
        twice(*problem)
    reads = {"aten::_local_scalar_dense", "aten::nonzero", "aten::item"}
    assert not [event.name for event in profile.events() if event.name in reads]

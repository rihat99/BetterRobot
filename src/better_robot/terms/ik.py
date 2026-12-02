"""Inverse kinematics as an open recipe.

Build the problem, add terms if needed, and solve.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from ..exceptions import ArgumentError, ShapeError
from ..kinematics import euclidean_columns
from ..lie.checks import check_broadcast, check_tensor
from ..model import Model
from ..optim import LevenbergMarquardt, Phase, Problem, Result, Solver, State, run
from .robot import RobotManifold, frame_pose, joint_limits, kinematic_state, rest


def ik_problem(
    model: Model,
    targets: Mapping[str, torch.Tensor],
    *,
    q0: torch.Tensor,
    limit_weight: float = 0.0,
    rest_weight: float = 0.0,
    q_rest: torch.Tensor | None = None,
) -> Problem:
    """Build the problem that moves frames to target poses.

    Position limits are hard bounds. `limit_weight` and `rest_weight` add soft terms.
    Both are off by default, so a reachable target is reached exactly. The terms are
    named `pose/<frame>`, `limits` and `rest`, and the returned problem accepts more
    terms.

    `q0` and each target are checked here, once, in the model's dtype on its device.
    The solver's iterations trust them.

    Args:
        targets: (B, 7) target pose of each frame, by frame name. A target batch
            broadcasts with B.
        q0: (B, nq) start configuration.
        limit_weight: Weight of the soft joint-limit term, 0 for none.
        rest_weight: Weight of the rest term, 0 for none.
        q_rest: (nq,) or (B, nq) configuration that the rest term pulls toward,
            `model.q_neutral` when omitted.

    Returns:
        The problem, ready to solve or to take more terms.

    Raises:
        ShapeError: A `q0` that is not (B, nq), or a target whose batch does not
            broadcast with B.
        DtypeMismatchError: An input that is not in the model's dtype.
        DeviceMismatchError: An input that is not on the model's device.
    """
    _check(model, targets, q0)
    return _problem(model, targets, q0, limit_weight, rest_weight, q_rest)


def _check(model: Model, targets: Mapping[str, torch.Tensor], q0: torch.Tensor) -> None:
    """Run the boundary checks of `ik_problem` and `solve_ik`.

    `q0` must be (B, nq) and each target (..., 7), broadcasting with B, all in the
    model's dtype on its device.
    """
    check_tensor("q0", q0, shape=(model.nq,), dtype=model.dtype, device=model.device)
    if q0.ndim != 2:
        raise ShapeError(f"q0 must be (B, {model.nq}), got {tuple(q0.shape)}")

    for frame, pose in targets.items():
        name = f"targets[{frame!r}]"
        check_tensor(name, pose, shape=(7,), dtype=model.dtype, device=model.device)
        check_broadcast(q0=tuple(q0.shape[:-1]), **{name: tuple(pose.shape[:-1])})


def _problem(
    model: Model,
    targets: Mapping[str, torch.Tensor],
    q0: torch.Tensor,
    limit_weight: float,
    rest_weight: float,
    q_rest: torch.Tensor | None,
) -> Problem:
    """Build `ik_problem` from checked inputs."""
    problem = Problem(
        {"q": q0},
        manifolds={"q": RobotManifold(model)},
        bounds={"q": (model.lower_position_limit, model.upper_position_limit)},
        data={f"target/{frame}": pose for frame, pose in targets.items()},
    )

    state = problem.cached(kinematic_state(model), name="state")
    for frame in targets:
        problem.residual(
            f"pose/{frame}",
            frame_pose(model, frame=frame, target=f"target/{frame}", state=state),
        )

    if limit_weight:
        problem.residual("limits", joint_limits(model), weight=limit_weight)
    if rest_weight:
        problem.residual(
            "rest",
            rest(model, q_rest if q_rest is not None else model.q_neutral),
            weight=rest_weight,
        )
    return problem


def random_start(
    model: Model, q0: torch.Tensor, *, generator: torch.Generator
) -> torch.Tensor:
    """Copy `q0` with its bounded Euclidean coordinates drawn at random.

    Every `EUCLIDEAN` coordinate that has finite limits is sampled uniformly between
    them. The draw happens on the device of `q0`, so `generator` must live there.

    Args:
        q0: (B, nq) configurations to copy.
        generator: The random generator, on the device of `q0`.

    Returns:
        (B, nq) copy of `q0` with the drawn coordinates.

    Raises:
        ArgumentError: No generator.
        ShapeError: A `q0` that is not (B, nq).
    """
    if generator is None:
        raise ArgumentError(
            "random_start draws with a generator; pass one on q0's device"
        )
    if q0.ndim != 2 or q0.shape[-1] != model.nq:
        raise ShapeError(f"q0 must be (B, {model.nq}), got {tuple(q0.shape)}")

    index, _ = euclidean_columns(model)
    lower = model.lower_position_limit[index]
    upper = model.upper_position_limit[index]
    sample = torch.rand(
        q0.shape[0],
        index.numel(),
        generator=generator,
        dtype=q0.dtype,
        device=q0.device,
    )
    sample = lower + (upper - lower) * sample

    # A coordinate with an infinite limit draws a non-finite sample and keeps its start.
    out = q0.clone()
    out[:, index] = torch.where(torch.isfinite(sample), sample, q0[:, index])
    return out


def solve_ik(
    model: Model,
    targets: Mapping[str, torch.Tensor],
    *,
    q0: torch.Tensor,
    solver: Solver | None = None,
    iterations: int = 50,
    seeds: int = 1,
    generator: torch.Generator | None = None,
    step: Callable[[Problem, State], State] | None = None,
) -> Result:
    """Solve `ik_problem` from `q0` with Levenberg-Marquardt or `solver`.

    The configuration is `result.x["q"]`. The solve runs exactly `iterations` steps
    and reads nothing back from the device on the way (`Phase` with `stop_every=0`).

    The `seeds` starts per target are solved as one batch of `seeds * B` problems.
    The first start is `q0`, and the others are random configurations
    (`random_start`) drawn with `generator`, which `seeds > 1` requires. Each target
    must then broadcast to one pose per row of `q0`. Each target keeps the start that
    reached the lowest loss, with a NaN loss counting as the highest. That is what
    gets past the local minima of a single start. With `seeds > 1` the result's
    `history` and `diagnostics` are those of the kept start, and `state` is None.

    `step` replaces `solver.step`, for a compiled one (`Phase`), and is the step of
    the `solver` passed here:
    `kinematics.compiled(lambda problem, state: solver.step(problem, state))` with
    `solver=solver`. With no `solver`, `step` is the step of a `LevenbergMarquardt()`.
    Every step here, the solver's own too, is handed `state.iteration == 0`, as a
    `Phase.step` hook is (`optim.solve` hands a solver's own step the count).

    Args:
        targets: (B, 7) target pose of each frame, by frame name. A target batch
            broadcasts with B.
        q0: (B, nq) start configuration.
        solver: The solver, a `LevenbergMarquardt()` when omitted.
        iterations: Number of solver steps.
        seeds: Number of starts per target.
        generator: The random generator of the extra starts, on the device of `q0`.
        step: A replacement for `solver.step`, such as a compiled one.

    Returns:
        The solver's result, with one start kept per target.

    Raises:
        ArgumentError: `seeds` below 1, or `seeds > 1` without a generator.
        ShapeError: With `seeds > 1`, a target that holds more than one pose per row
            of `q0`. Also the input errors of `ik_problem`.
    """
    if seeds < 1:
        raise ArgumentError(f"seeds must be at least 1, got {seeds}")
    if seeds > 1 and generator is None:
        raise ArgumentError(
            "seeds after the first start at random configurations; pass a generator "
            "on q0's device"
        )
    _check(model, targets, q0)
    batch = q0.shape[0]

    # Fold the extra starts into the batch, after the rows of q0.
    if seeds > 1:
        # The fold pairs each row of q0 with one pose of each target.
        for frame, pose in targets.items():
            axes = torch.broadcast_shapes(pose.shape[:-1], (batch,))
            if axes.numel() != batch:
                raise ShapeError(
                    "with seeds > 1, each row of q0 "
                    f"(batch ({batch},)) takes one pose of targets[{frame!r}], "
                    f"whose batch axes {tuple(pose.shape[:-1])} hold more"
                )

        # Each target repeats its pose for every start, seed-major.
        draws = random_start(model, q0.repeat(seeds - 1, 1), generator=generator)
        q0 = torch.cat([q0, draws])
        targets = {
            frame: pose.reshape(-1, 7).expand(batch, 7).repeat(seeds, 1)
            for frame, pose in targets.items()
        }

    # Contiguous, as the seeds' fold makes them: a compiled step then sees one stride
    # for every call of a shape.
    targets = {frame: pose.contiguous() for frame, pose in targets.items()}
    q0 = q0.contiguous()
    problem = _problem(model, targets, q0, 0.0, 0.0, None)
    solver = solver or LevenbergMarquardt()

    # The solver's own step goes as the hook too, so a torch.compile of the whole call
    # does not recompile it on the count.
    phases = [Phase(solver, iterations, stop_every=0, step=step or solver.step)]
    result = run(problem, phases)
    if seeds == 1:
        return result

    # The flat index of each target's best start, seed-major: start s of target b is
    # row s * B + b. argmin would take a NaN for the least loss, so a NaN becomes
    # infinity and a start that diverged is the worst. add with alpha forms b + B s in
    # one operator.
    losses = result.loss.view(seeds, batch).nan_to_num(nan=torch.inf)
    best = torch.arange(batch, device=q0.device).add(losses.argmin(0), alpha=batch)

    return Result(
        x={"q": result.x["q"][best]},
        loss=result.loss[best],
        done=result.done[best],
        iterations=result.iterations,
        history={phase: losses[:, best] for phase, losses in result.history.items()},
        diagnostics={
            phase: {key: value[:, best] for key, value in steps.items()}
            for phase, steps in result.diagnostics.items()
        },
    )


__all__ = ["ik_problem", "random_start", "solve_ik"]

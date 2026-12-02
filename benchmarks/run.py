"""The counter gate of BetterRobot's hot entry points and solver rows.

The runner measures the counters of BetterRobot's hot entry points and the accuracy of
its solver rows, with their wall time and the context to read them.

Usage (from the repository root):

    # The counter rows, checked against the thresholds:
    uv run python benchmarks/run.py --counters-only
    # The counter rows with wall time:
    uv run python benchmarks/run.py
    uv run python benchmarks/run.py --device cuda --counters-only

Wall time across functions, robots, compile modes and batch sizes, with Pinocchio and
other references, is `benchmarks/speed.py`.

Counter rows (principle 5.8) are fixed functions on the tracked Panda and G1
(`tests/fixtures/robots`):

- `fk_joints/{panda,g1}/B{1,1024}`: `forward_kinematics(model, q).joint_transforms`.
- `ik/panda/B64`: `solve_ik` to 64 `panda_hand` poses, 5 seeds, fixed generators. It
  also records `success_fraction`, the share of targets reached within 1 mm, and
  `worst_position_error_m`.
- `ik_constrained/panda/B64`: 20 steps of `SequentialQP` to the same poses, with an
  obstacle sphere and the arm's own sphere pairs as clearance rows. It also records
  `success_fraction` and `worst_violation_m`, over every pair.
- `track/panda/B64`: 20 calls of `optim.track` with the same rows and steps of at most
  5 mrad, each warm started from the last. 20 such steps move a joint 0.1 rad at most,
  and each target lies at least 0.78 rad from `q_neutral` in some joint. So the row
  records `mean_loss`, the pose terms' loss after the calls averaged over the targets,
  in place of a success. Its `worst_violation_m` is what is left of the start:
  `q_neutral` is up to 2 cm inside the margin between the fingers and link 5, which 20
  such steps do not clear.
- `{jacobian,rnea,crba,aba}/{panda,g1}/B1`.
- `qp/n7m30/B1` and `qp/n35m150/B1024`: one cold `optim.solve_qp` of seeded random
  programs with that many variables and rows.

Each row has four counters, deterministic for one torch version and device:

- `graph_breaks`, from `torch._dynamo.explain`.
- `recompiles`: frames compiled when `torch.compile(fn, backend="eager")`, first called
  at the row's batch, is called at each batch of `SWEEP`.
- `ops`: top-level `aten::` operators of one call.
- `host_syncs`: calls of the operators that make the host wait for a CUDA queue.

The last two come from `better_robot.testing.bench.profile_counts`, which BetterHuman's
runner shares. The first two need the compiler, which contract C-PERF-5 keeps out of
the library, so `compile_counts` stays here.

The run exits 1 when a counter row exceeds its threshold in
`benchmarks/thresholds/torch-<version>.json`, has none, or no such file exists for the
installed torch. A thresholds file is this runner's `--counters-only` output from a
clean commit, changed only in a commit of its own. The run also exits 1 when a solver
row's accuracy passes its bound in `benchmarks/thresholds/accuracy.json` (`min` a
floor, `max` a ceiling, on every device) or is not finite, or when a row with bounds
there was not measured (a row `--rows` leaves out excepted). That file changes only in
a commit of its own that says how each bound was measured.

Wall time is the median of up to `--repeats` calls (at least 3, and fewer once a row
has run 2 s) after one warm-up call, with the minor page faults per call. The counters
are taken after it. Wall time is recorded, never gated: the load average sits beside
every row.

Every number is float32, with `--threads` Torch threads (default 1) and
`BETTER_ROBOT_INTERNAL_CHECKS` off. The output is
`{"meta": {...}, "rows": [{"row": id, ...}, ...]}` in `--out` (default
`benchmarks/results/<commit>_<device>.json`, never tracked). `meta` records the
commit, dirty flag, command, torch, Python, device, CPU, threads, affinity, the
allocator variables and the load average at start and end.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch._dynamo
from torch._dynamo.utils import counters as dynamo_counters

import better_robot as br
from better_robot.testing import bench

REPO_ROOT = Path(__file__).resolve().parent.parent

# The tracked test robots: offline, one file each.
ROBOTS = REPO_ROOT / "tests" / "fixtures" / "robots"
URDFS = {
    "panda": ROBOTS / "panda" / "panda.urdf",
    "g1": ROBOTS / "g1" / "g1_29dof.urdf",
}
THRESHOLDS = (
    REPO_ROOT
    / "benchmarks"
    / "thresholds"
    / f"torch-{torch.__version__.split('+')[0]}.json"
)
ACCURACY = REPO_ROOT / "benchmarks" / "thresholds" / "accuracy.json"
DTYPE = torch.float32
SWEEP = (1, 2, 3, 64)
LARGE_BATCH = 1024
IK_FRAME = "panda_hand"
IK_SUCCESS_M = 1e-3


def jacobian(
    model: br.Model, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """Return the (B, 6, nv) Jacobian of the last frame."""
    return br.frame_jacobian(
        model, br.forward_kinematics(model, q), frame=model.nframes - 1
    )


def rnea(
    model: br.Model, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """Return the (B, nv) joint torques for velocity `v` and acceleration `u`."""
    return br.inverse_dynamics(model, br.forward_kinematics(model, q), v=v, a=u)


def crba(
    model: br.Model, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """Return the (B, nv, nv) joint-space mass matrix."""
    return br.mass_matrix(model, br.forward_kinematics(model, q))


def aba(
    model: br.Model, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    """Return the (B, nv) joint accelerations for velocity `v` and torque `u`."""
    return br.forward_dynamics(model, br.forward_kinematics(model, q), v=v, tau=u)


ALGORITHMS: dict[str, Callable[..., torch.Tensor]] = {
    "jacobian": jacobian,
    "rnea": rnea,
    "crba": crba,
    "aba": aba,
}


@dataclass(frozen=True)
class Case:
    """One row of the run.

    `call()` is timed and profiled. A counter row also compiles `fn` at `args` and at
    each of `sweep`. `report` turns the warm-up call's result into extra fields of the
    row (the IK row's accuracy).
    """

    row: str
    batch: int
    call: Callable[[], Any]
    fn: Callable[..., Any] | None = None
    args: tuple[torch.Tensor, ...] = ()
    sweep: tuple[tuple[torch.Tensor, ...], ...] = ()
    profiled: bool = True
    report: Callable[[Any], dict[str, Any]] | None = None


def load_model(name: str) -> br.Model:
    """Load the tracked `panda` or `g1` URDF, float32 on the CPU.

    The G1 gets a free-flyer root.
    """
    root_joint = br.JointFreeFlyer() if name == "g1" else None
    return br.load(URDFS[name], root_joint=root_joint, dtype=DTYPE)


def counter_cases(device: torch.device) -> list[Case]:
    """Build the counter rows of the module docstring.

    The inputs are seeded and on `device`.
    """
    cases = []
    for name in ("panda", "g1"):
        model = load_model(name)
        generator = torch.Generator().manual_seed(0)
        pool = torch.stack(
            [model.random_configuration(generator=generator) for _ in range(1024)]
        )
        v, u = (torch.randn(1024, model.nv, generator=generator) for _ in range(2))
        model, pool, v, u = (
            model.to(device=device),
            pool.to(device),
            v.to(device),
            u.to(device),
        )

        def fk_joints(q: torch.Tensor, model: br.Model = model) -> torch.Tensor:
            return br.forward_kinematics(model, q).joint_transforms

        for batch in (1, LARGE_BATCH):
            cases.append(
                counter_case(f"fk_joints/{name}/B{batch}", fk_joints, (pool,), batch)
            )
        for algo in ("jacobian", "rnea", "crba", "aba"):
            cases.append(
                counter_case(
                    f"{algo}/{name}/B1",
                    partial(ALGORITHMS[algo], model),
                    (pool, v, u),
                    1,
                )
            )

    # The solver rows.
    cases.append(ik_case(device))
    cases.append(constrained_ik_case(device))
    cases.append(constrained_ik_case(device, track=True))

    # The QP rows: seeded random programs, a small and a large one.
    for size, count, batch in ((7, 30, 1), (35, 150, LARGE_BATCH)):
        generator = torch.Generator().manual_seed(0)
        root = torch.randn(LARGE_BATCH, size, size, generator=generator)
        programs = (
            root.mT @ root + torch.eye(size),
            torch.randn(LARGE_BATCH, size, generator=generator),
            torch.randn(LARGE_BATCH, count, size, generator=generator),
        )
        programs = tuple(pool.to(device) for pool in programs)
        cases.append(
            counter_case(
                f"qp/n{size}m{count}/B{batch}", solve_qp_in_unit_bounds, programs, batch
            )
        )
    return cases


def solve_qp_in_unit_bounds(
    hessian: torch.Tensor, gradient: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Solve one cold QP with every row between -1 and 1.

    Args:
        hessian: (B, N, N) positive definite Hessian.
        gradient: (B, N) gradient.
        rows: (B, M, N) constraint rows.

    Returns:
        (B, N) solution `x` and (B, M) `dual`.
    """
    bound = torch.ones_like(rows[..., 0])
    solution = br.optim.solve_qp(
        hessian, gradient, rows=rows, lower=-bound, upper=bound
    )
    return solution.x, solution.dual


def counter_case(
    row: str, fn: Callable[..., Any], pools: tuple[torch.Tensor, ...], batch: int
) -> Case:
    """Build a counter row of `fn` on the first `batch` entries of each pool.

    The row is swept over `SWEEP`.
    """
    args = tuple(pool[:batch] for pool in pools)
    sweep = tuple(tuple(pool[:size] for pool in pools) for size in SWEEP)
    return Case(row, batch, lambda: fn(*args), fn, args, sweep)


def ik_case(device: torch.device) -> Case:
    """Build `ik/panda/B64`: `solve_ik` to 64 reachable `panda_hand` poses.

    The solve starts from the neutral configuration.
    """
    model = load_model("panda")
    generator = torch.Generator().manual_seed(0)
    q_target = torch.stack(
        [model.random_configuration(generator=generator) for _ in range(64)]
    )
    model, q_target = model.to(device=device), q_target.to(device)
    frame = model.frame_id(IK_FRAME)
    targets = br.forward_kinematics(model, q_target).frame_poses[:, frame]
    q0 = model.q_neutral.expand(64, model.nq).clone()

    def ik(q0: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        generator = torch.Generator(device=q0.device).manual_seed(1)
        return br.solve_ik(
            model, {IK_FRAME: targets}, q0=q0, seeds=5, generator=generator
        ).x["q"]

    def accuracy(q: torch.Tensor) -> dict[str, float]:
        error = (
            br.forward_kinematics(model, q).frame_poses[:, frame, :3] - targets[:, :3]
        ).norm(dim=-1)
        return {
            "success_fraction": (error < IK_SUCCESS_M).double().mean().item(),
            "worst_position_error_m": error.max().item(),
        }

    sweep = tuple((q0[:size], targets[:size]) for size in SWEEP)
    call = partial(ik, q0, targets)
    return Case("ik/panda/B64", 64, call, ik, (q0, targets), sweep, report=accuracy)


def constrained_ik_case(device: torch.device, *, track: bool = False) -> Case:
    """Build the constrained IK row, or with `track` the tracking row.

    `ik_constrained/panda/B64` runs `SequentialQP` for 20 steps to the poses of
    `ik/panda/B64`, clear by 2 cm of a sphere beside the arm and of itself (the 8
    closest sphere pairs as rows). `track/panda/B64` makes 20 warm calls of
    `optim.track` with steps of at most 5 mrad instead.
    """
    model = load_model("panda")
    generator = torch.Generator().manual_seed(0)
    q_target = torch.stack(
        [model.random_configuration(generator=generator) for _ in range(64)]
    )
    model, q_target = model.to(device=device), q_target.to(device)
    frame = model.frame_id(IK_FRAME)
    targets = br.forward_kinematics(model, q_target).frame_poses[:, frame]
    q0 = model.q_neutral.expand(64, model.nq).clone()

    # An obstacle sphere beside the arm, and the arm's own sphere pairs.
    spheres, ignore = br.collision.load_spheres(
        br.collision.SPHERE_SETS / "panda.json", model
    )
    pairs = br.collision.self_collision_pairs(model, spheres, ignore=ignore)
    centre = torch.tensor([0.45, 0.25, 0.45], dtype=DTYPE, device=device)

    def to_obstacle(centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        return (centers - centre).norm(dim=-1) - radii - 0.10

    # Built outside the measured call: a caller builds its terms once and evaluates them
    # at every step.
    avoid = br.terms.sphere_clearance(spheres, to_obstacle, margin=0.02, hinge=False)
    apart = br.terms.self_clearance(
        spheres, pairs=pairs, margin=0.02, hinge=False, closest=8
    )

    def ik(q0: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        problem = br.terms.ik_problem(model, {IK_FRAME: targets}, q0=q0)
        problem.inequality("obstacle", avoid, upper=0.0)
        problem.inequality("self", apart, upper=0.0)

        if not track:
            return br.optim.run(
                problem, [br.optim.Phase(br.optim.SequentialQP(), 20, stop_every=0)]
            ).x["q"]
        x, warm = {"q": q0}, None
        for _ in range(20):
            x, warm = br.optim.track(problem, x, warm=warm, step=0.005)
        return x["q"]

    def accuracy(q: torch.Tensor) -> dict[str, float]:
        state = br.forward_kinematics(model, q)
        distances = [to_obstacle(spheres.centers(state), spheres.radii)]
        distances.append(br.collision.self_distances(spheres, state, pairs=pairs))
        violation = (0.02 - torch.cat(distances, dim=-1)).amax().clamp_min(0.0).item()

        # 20 steps of 5 mrad reach no target, so the row records the loss the steps
        # lower.
        if track:
            loss = br.terms.ik_problem(model, {IK_FRAME: targets}, q0=q).loss()
            return {"mean_loss": loss.mean().item(), "worst_violation_m": violation}
        error = (state.frame_poses[:, frame, :3] - targets[:, :3]).norm(dim=-1)
        return {
            "success_fraction": (error < IK_SUCCESS_M).double().mean().item(),
            "worst_violation_m": violation,
        }

    sweep = tuple((q0[:size], targets[:size]) for size in SWEEP)
    row = "track/panda/B64" if track else "ik_constrained/panda/B64"
    return Case(
        row, 64, partial(ik, q0, targets), ik, (q0, targets), sweep, report=accuracy
    )


def compile_counts(
    fn: Callable[..., Any], args: tuple, sweep: tuple[tuple, ...]
) -> tuple[int, int]:
    """Count the graph breaks and recompiles of `fn` (module docstring).

    Dynamo state is reset before and after.

    Returns:
        `(graph_breaks, recompiles)`.
    """
    torch._dynamo.reset()
    graph_breaks = torch._dynamo.explain(fn)(*args).graph_break_count

    torch._dynamo.reset()
    dynamo_counters.clear()
    compiled = torch.compile(fn, backend="eager")

    # A collection inside a compiled call runs weakref callbacks
    # (WeakKeyDictionary.remove) that dynamo counts as frames. When one falls depends on
    # allocation history, so the count would vary between runs.
    gc.collect()
    gc.disable()
    try:
        compiled(*args)
        after_first = dynamo_counters["frames"]["ok"]
        for sweep_args in sweep:
            compiled(*sweep_args)
        recompiles = dynamo_counters["frames"]["ok"] - after_first
    finally:
        gc.enable()

    torch._dynamo.reset()
    return graph_breaks, recompiles


def accuracy_problems(
    rows: list[dict[str, Any]], *, selected: Collection[str] | None
) -> list[str]:
    """List each accuracy problem of the measured `rows`.

    A problem is an accuracy field that is not finite, below its `min` or above its
    `max` in `ACCURACY`, or a row with bounds there that was not measured (among
    `selected`, every row when `None`).
    """
    measured = {row["row"]: row for row in rows}
    problems = []
    for key, bounds in json.loads(ACCURACY.read_text()).items():
        if key not in measured:
            if selected is None or key in selected:
                problems.append(f"{key}: has accuracy bounds but was not measured")
            continue

        for field, bound in bounds.items():
            value = measured[key][field]
            if bound.keys() - {"min", "max"}:
                problems.append(
                    f"{key}: {field} has bounds {sorted(bound)}; a bound is min or max"
                )
            if not math.isfinite(value):
                problems.append(f"{key}: {field} {value} is not finite")
                continue
            if "min" in bound and value < bound["min"]:
                problems.append(f"{key}: {field} {value} < floor {bound['min']}")
            if "max" in bound and value > bound["max"]:
                problems.append(f"{key}: {field} {value} > ceiling {bound['max']}")

    return problems


def measure(
    case: Case, args: argparse.Namespace, sync: Callable[[], None]
) -> dict[str, Any]:
    """Measure one case's row.

    The row holds a warm-up call, the wall time unless `--counters-only`, and the
    counters unless `--timing-only`.
    """
    row: dict[str, Any] = {
        "row": case.row,
        "batch": case.batch,
        "loadavg": bench.load_average(),
    }

    result = case.call()
    if case.report is not None:
        row |= case.report(result)
    if not args.counters_only:
        row |= bench.wall_time(case.call, sync, repeats=args.repeats)

    if not args.timing_only:
        row["ops"], row["host_syncs"] = (
            bench.profile_counts(case.call) if case.profiled else (None, None)
        )
        if case.fn is not None:
            row["graph_breaks"], row["recompiles"] = compile_counts(
                case.fn, case.args, case.sweep
            )

    print(bench.row_line(row), flush=True)
    return row


def parse_args() -> argparse.Namespace:
    """Parse the command line, with the comma lists split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="max timed calls per row (fewer once a row passes 2 s)",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--rows", default=None, help="measure only these comma-separated row ids"
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--counters-only",
        action="store_true",
        help="counter rows only, no wall time; check thresholds",
    )
    mode.add_argument(
        "--timing-only", action="store_true", help="wall time only, no counters"
    )
    parser.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    args.rows = None if args.rows is None else set(args.rows.split(","))
    return args


def main() -> None:
    """Measure and write the rows, then check the counters and the accuracy.

    The run exits 1 on a problem.
    """
    args = parse_args()
    if os.environ.get("BETTER_ROBOT_INTERNAL_CHECKS") == "1":
        sys.exit(
            "BETTER_ROBOT_INTERNAL_CHECKS=1 adds host syncs and operators: "
            "unset it to benchmark"
        )

    # A benchmark pins its threads so rows compare. C-DEP-3 binds the library.
    torch.set_num_threads(args.threads)  # noqa: TID251
    device = torch.device(args.device)
    sync = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )
    meta = bench.context(REPO_ROOT, device, dtype=DTYPE)

    # Relative: no home directory in a tracked file.
    meta["package_file"] = os.path.relpath(br.__file__, REPO_ROOT)
    meta["malloc_env"] = {
        name: os.environ.get(name)
        for name in ("MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_")
    }
    started = time.perf_counter()
    print(bench.HEADER)

    cases = [
        case
        for case in counter_cases(device)
        if args.rows is None or case.row in args.rows
    ]
    rows = [measure(case, args, sync) for case in cases]

    meta["loadavg_end"] = bench.load_average()
    meta["total_s"] = round(time.perf_counter() - started, 1)
    out = (
        args.out
        or REPO_ROOT / "benchmarks" / "results" / f"{meta['commit']}_{args.device}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")
    print(f"wrote {out} ({meta['total_s']} s)")

    if args.timing_only:
        return
    problems = bench.check_thresholds(rows, THRESHOLDS, selected=args.rows)
    problems += accuracy_problems(rows, selected=args.rows)
    print(
        f"counters against {THRESHOLDS.relative_to(REPO_ROOT)}, "
        f"accuracy against {ACCURACY.relative_to(REPO_ROOT)}: "
        f"{len(problems)} problems"
    )
    for problem in problems:
        print(f"  {problem}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

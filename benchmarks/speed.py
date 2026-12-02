r"""The speed suite: wall time of each function per robot, device, compile mode and batch, with reference columns.

Usage, from the repository root. On CPU, pin one core whose SMT sibling is idle. Never
time CPU and CUDA at once.

    taskset -c 5 uv run python benchmarks/speed.py run --device cpu --grad \
        --out cpu.json
    taskset -c 5 uv run python benchmarks/speed.py run --device cpu --dtype float64 \
        --robots panda7,g1 --out cpu64.json
    CUDA_VISIBLE_DEVICES=4 uv run python benchmarks/speed.py run --device cuda --grad \
        --out cuda.json
    uv run python benchmarks/speed.py table cpu.json cpu64.json --before old_cpu.json \
        --reference frax_cpu.json
    # Time another version of the library:
    PYTHONPATH=/another/checkout/src uv run python benchmarks/speed.py run ...

Robots, from `tests/fixtures/robots`:

- `panda`: fixed base, nq = nv = 8. Seven arm joints and one finger coordinate, which
  the other finger mimics.
- `panda7`: the same with both fingers fixed, the 7-dof arm that frax ships.
- `g1`: free-flyer root, nq 36, nv 35, for every function.

Modes are `eager`, `compile` and `reduce-overhead` (in the default on CUDA only).
`adapt` is the one adapter from a mode to a callable: the library's
`kinematics.compiled`, or for a solve, whose loop breaks the graph, the solve's own
`step=` hook.

Functions. A call does what a user's call does and returns what it computes, so
compiled code cannot drop it. Each function works on a fresh state:

- `forward_kinematics` returns `forward_kinematics(model, q).joint_transforms`.
- `forward_kinematics_frames` returns the joint and the frame transforms. An eager
  state may compute the frames for both rows, compiled code only for the second.
- `joint_poses`.
- `frame_jacobian`, of the first `IK_FRAMES` frame.
- `joint_jacobians`: the state's `jacobian_columns`, the column table that each joint's
  Jacobian masks, as Pinocchio's `computeJointJacobians`.
- `inverse_dynamics`, `mass_matrix`, `forward_dynamics` and `center_of_mass`.

`--grad` adds for each of these a row of forward and backward,
`torch.autograd.grad(sum(output.sum()), q)`. On CPU at batch 1 the run adds Pinocchio
float64 rows (group `test-oracles`) on the same models, one call per sample.

IK, aligned with the frax reference run as far as the two algorithms allow:

- start, `start_configuration`: frax's home pose for the Panda, with the fingers at
  `q_neutral`. The G1 stands at (0, 0, 0.793) with every joint at zero (frax's
  `default_configuration`).
- targets: the `IK_FRAMES` poses at seeded `terms.random_start` configurations of the
  start. Every limited joint is uniform within its limits, and the G1's base stays at
  the start pose. Batch `B` takes the first `B` targets, so a batch above `POOL` draws
  fresh ones.
- success: every target frame within 1 mm and 0.01 rad, over at least `POOL` targets
  (`success_targets`). A row with `B < POOL` reports an eager solve of the whole pool,
  since a solve treats each sample on its own: LM freezes a done element, and the
  starts draw per sample.
- `ik_step`: one `LevenbergMarquardt.step` from `init(start)`. frax: one QP step from
  `init(start)`, which is zeros.
- `solve_ik`: the default call, one start. frax: at most 200 steps, stopping at 1e-4
  on max |v|.
- `solve_ik_multistart`: the library's multi-start call with `MULTISTART` (`seeds`,
  `iterations`). Every start of every target runs in one batch, and the best is kept.
  frax: five samples. The two solve rows compare a library's own call for one start
  and for several, at its own budget, by time and success.
- `iterations`: `Result.iterations`, the steps that every sample of the batch runs.
  frax: the median over samples of its own count, summed over the starts.
- `seeds`: the starts per target.
- `ik_step_constrained`: one `SequentialQP.step` from `init(start)` of the same problem
  with clearance rows. `CLEARANCE` gives an obstacle sphere and the robot's own sphere
  pairs, kept `MARGIN_M` apart, with the `closest` pairs as rows. The joint limits are
  the step's box.
- `solve_ik_constrained`: `CONSTRAINED_ITERATIONS` such steps (`Phase(stop_every=0)`).
  The start holds every row. The row adds `max_violation_m` and `within_1e-4`: the
  largest violation over every row (all sphere pairs) and the share of targets within
  1e-4 m. `success_rate` counts every target, and a target whose configuration breaks
  a row cannot be reached (on the G1 almost every target does).
- compiled solves: the solver's step (LM, or `SequentialQP` for the constrained solve)
  is compiled once per row with `kinematics.compiled` and passed as `solve_ik(step=)`
  or `Phase(step=)` (adapter `solve_ik(step=)`).
- `track`: one `optim.track` call of the `ik_step` problem, with the joint limits as its
  box and steps of at most 5 mrad. It is warm started from the call before, a control
  loop's steady state. frax's `ik_step` is the same tick, cold.
- `track_constrained`: the same with the clearance rows of `ik_step_constrained`.

What still differs:

- LM with hard bounds, against frax's QP with a posture task and limit rows.
- The frames: `panda_hand` and the G1's `rubber_hand` and `ankle_roll` links, against
  frax's end-effector, hand and foot offsets.
- frax's G1 URDF revision and Panda inertias.
- frax.ik runs in float64 only, so compare it with a `--dtype float64` run.

Timing. A row is warmed up, then timed as the median over samples. Each sample is one or
more calls, at least `SAMPLE_S` long, between `torch.cuda.synchronize` calls. A row
takes at least `MIN_SAMPLES` samples and at most `--repeats`, and none starts after
`ROW_BUDGET_S`.

Compiles are cold. The run first compiles a throwaway function, the compiler's one-time
start-up. It then calls each function once eagerly at batch 1 to fill the model's
memo, whose construction a compiled first call would trace. Each compiled row then runs
after `torch.compiler.reset()` in an empty compile cache of its own.

`compile_seconds` sums the warm-up calls that compile a graph. `kinematics.compiled`
runs a key's first call eagerly and compiles on the second, and a solve compiles its
step inside, once per key it meets.

A compiled row's counted calls (the timed ones and one more) run with the garbage
collector off, as in the counter gate, so `recompiles` counts only graphs compiled after
the warm-up. That last call (a CUDA graph replay under reduce-overhead) is compared with
eager as `max_rel_diff_vs_eager`.

A failure is a row with `error`. The larger batches of that function, pass and mode are
then `skipped`, as are those after a call above `--max-call-s` or a compile above
`--max-compile-s`.

The run re-executes itself with glibc's allocator thresholds fixed (`FIXED_MALLOC`, see
the benchmark guide). Otherwise a large-batch time can double from page faults alone.

`meta` names the library measured: `src_root`, `src_commit`, `src_tree` (the git tree
of its `src/`) and `src_dirty`. `PYTHONPATH` may take the library from another checkout
than the harness's. `meta` also records the cores and how busy their SMT siblings were
at start and end.

Row schema, shared by every row of a run and of a reference JSON
(`{"meta": {...}, "rows": [...]}`):

    library           "better_robot", "pinocchio", "frax", ...
    function          one of FUNCTIONS
    robot             one of ROBOTS; REFERENCE_ROBOTS maps a reference's own name
    device            "cpu" or "cuda"
    dtype             "float32" or "float64"
    batch             samples per call
    mode              one of MODES; a reference names its own ("jit", "jit(vmap)",
                      "c++")
    seconds_per_call  median wall time of one call; absent when the row has "error"
                      or "skipped" (text)
    compile_seconds   the warm-up calls of a compiled row that compile a graph,
                      summed (optional)

A run's rows add `grad`, `nq`, `nv`, `seconds_min`, `seconds_spread` (interquartile
range over the median), `samples`, `calls_per_sample`, `page_faults` per call and
`loadavg`. On CUDA they add `gpu_other_pids`, the other processes on the GPU at the
row's start or end: a row with any was timed on a shared GPU. Compiled rows add
`adapter` (`ADAPTERS`), `graph_breaks`, `graphs`, `recompiles`, `cudagraph_skips` and
`max_rel_diff_vs_eager`, the largest `max |compiled - eager| / max |eager|` over the
outputs. IK rows add `iterations`. Solves add `seeds`, `success_rate`,
`success_targets`, `median_position_error_m` and `median_rotation_error_rad`.

`table` prints the rows of one or more runs as two markdown tables, kinematics and
dynamics, then IK. A row shows microseconds per sample, spread, samples, compile seconds
and page faults per call. IK rows show iterations, microseconds per iteration (per
sample over `iterations`) and success in place of the page faults.

- `--before` adds the same row of older runs and the speedup `before / after`.
- Each library of `--reference`, and the runs' own Pinocchio rows, adds its microseconds
  per sample, its dtype and mode (and nv when it differs), on IK rows its iterations,
  microseconds per iteration and success, and the ratio `ours / reference`.
- A ratio within the two rows' spreads (`|ratio - 1|` at most their sum) is marked `~`,
  one without a spread `?`, and one across dtypes `*`. A cell of `NOT_COMPARABLE` reads
  `n/c`.
- A reference row matches on function, robot, device and batch, preferring the same
  dtype. A Pinocchio row (a serial loop) matches every device and batch at its batch-1
  time per sample.
- CPU rows above `CPU_HEADLINE_BATCH` are flagged: page faults dominate them.
"""  # noqa: E501, W505

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import gc
import json
import math
import os
import platform
import resource
import shlex
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path
from typing import Any

import torch
from torch._dynamo.utils import counters as dynamo_counters
from torch._inductor.utils import fresh_cache

import better_robot as br
from better_robot.model import JointFixed
from better_robot.optim import LevenbergMarquardt, Phase, SequentialQP, State
from better_robot.testing.bench import device_name, git, load_average

REPO_ROOT = Path(__file__).resolve().parent.parent
ROBOT_DIR = REPO_ROOT / "tests" / "fixtures" / "robots"
URDFS = {
    "panda": ROBOT_DIR / "panda" / "panda.urdf",
    "panda7": ROBOT_DIR / "panda" / "panda.urdf",
    "g1": ROBOT_DIR / "g1" / "g1_29dof.urdf",
}
ROBOTS = tuple(URDFS)
FIXED_FINGERS = ("panda_finger_joint1", "panda_finger_joint2")  # fixed in panda7

# frax's Panda home pose.
PANDA_HOME = (0.0, -math.pi / 6, 0.0, -3 * math.pi / 4, 0.0, 5 * math.pi / 9, 0.0)

# frax's G1 default: identity orientation, every joint at zero.
G1_BASE_POSITION = (0.0, 0.0, 0.793)

IK_FRAMES = {
    "panda": ("panda_hand",),
    "panda7": ("panda_hand",),
    "g1": (
        "left_rubber_hand",
        "right_rubber_hand",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ),
}
REFERENCE_ROBOTS = {("frax", "panda"): "panda7"}  # frax's Panda has its fingers fixed
NOT_COMPARABLE = {
    ("frax", "joint_jacobians"): (
        "frax returns every joint's full Jacobian, 2 x (nv, 3, nv)"
    ),
}

BATCHES = "1,64,1024,4096,16384,65536"
CPU_HEADLINE_BATCH = 4096
POOL = 1024
SAMPLE_S = 0.01
MIN_SAMPLES = 3
ROW_BUDGET_S = 1.0
IK_POSITION_M, IK_ROTATION_RAD = 1e-3, 1e-2
FIXED_MALLOC = {
    "MALLOC_MMAP_THRESHOLD_": "134217728",
    "MALLOC_TRIM_THRESHOLD_": "268435456",
}
MODES = ("eager", "compile", "reduce-overhead")
SOLVES = ("solve_ik", "solve_ik_multistart", "solve_ik_constrained")
ADAPTERS = ("kinematics.compiled", "solve_ik(step=)")
COMPILE_MODES = {"compile": "default", "reduce-overhead": "reduce-overhead"}

# (seeds, iterations) of solve_ik_multistart: success 1.000 Panda, 0.991 G1 (I1
# measurement).
MULTISTART = (32, 16)


def adapter(function: str) -> str:
    """Return the `ADAPTERS` entry that compiles `function`.

    A solve compiles through its own `step=` hook, any other function through
    `kinematics.compiled`.
    """
    return ADAPTERS[1] if function in SOLVES else ADAPTERS[0]


def adapt(
    fn: Callable[..., Any], mode: str, compiler: str = ADAPTERS[0]
) -> Callable[..., Any]:
    """Return the callable of `fn` in `mode`.

    The callable is `fn` itself in eager mode, and for a `solve_ik(step=)` case, which
    compiled its step itself. Otherwise it is `fn` compiled by `compiler` (see
    `adapter`) in that mode.
    """
    if mode == "eager" or compiler == ADAPTERS[1]:
        return fn
    return br.kinematics.compiled(fn, mode="default" if mode == "compile" else mode)


def fk_frames(
    model: br.Model, frame: int, q: torch.Tensor, v: torch.Tensor, a: torch.Tensor
) -> tuple:
    """Return the joint and the frame transforms of `q`."""
    state = br.forward_kinematics(model, q)
    return state.joint_transforms, state.frame_transforms


KINEMATICS: dict[str, Callable[..., torch.Tensor | tuple]] = {
    "forward_kinematics": lambda model, frame, q, v, a: (
        br.forward_kinematics(model, q).joint_transforms
    ),
    "forward_kinematics_frames": fk_frames,
    "joint_poses": lambda model, frame, q, v, a: (
        br.forward_kinematics(model, q).joint_poses
    ),
    "frame_jacobian": lambda model, frame, q, v, a: br.frame_jacobian(
        model, br.forward_kinematics(model, q), frame=frame
    ),
    "joint_jacobians": lambda model, frame, q, v, a: (
        br.forward_kinematics(model, q).jacobian_columns
    ),
    "inverse_dynamics": lambda model, frame, q, v, a: br.inverse_dynamics(
        model, br.forward_kinematics(model, q), v=v, a=a
    ),
    "mass_matrix": lambda model, frame, q, v, a: br.mass_matrix(
        model, br.forward_kinematics(model, q)
    ),
    "forward_dynamics": lambda model, frame, q, v, a: br.forward_dynamics(
        model, br.forward_kinematics(model, q), v=v, tau=a
    ),
    "center_of_mass": lambda model, frame, q, v, a: br.center_of_mass(
        model, br.forward_kinematics(model, q)
    ),
}
FUNCTIONS = (
    *KINEMATICS,
    "ik_step",
    "solve_ik",
    "solve_ik_multistart",
    "ik_step_constrained",
    "solve_ik_constrained",
    "track",
    "track_constrained",
)

# Sphere file, obstacle (x, y, z, radius) and the number of closest self pairs of the
# constrained IK rows.
CLEARANCE = {
    "panda": ("panda.json", (0.45, 0.25, 0.45, 0.10), 8),
    "panda7": ("panda.json", (0.45, 0.25, 0.45, 0.10), 8),
    "g1": ("g1.json", (0.50, 0.0, 1.00, 0.12), 64),
}
MARGIN_M = 0.02
CONSTRAINED_ITERATIONS = 50

# One call per sample: its batch-1 time per sample holds at every batch.
SERIAL_REFERENCES = {"pinocchio"}


def load_model(robot: str, dtype: torch.dtype, device: torch.device) -> br.Model:
    """Load one of `ROBOTS` from the tracked URDFs (module docstring)."""
    ir = br.io.parse_urdf(URDFS[robot])

    # panda7 turns both fingers into fixed joints, without limits or a mimic source.
    if robot == "panda7":
        fixed = {
            "joint": JointFixed(),
            "lower": None,
            "upper": None,
            "velocity_limit": None,
            "effort_limit": None,
        }
        fixed |= {"mimic_source": None}

        ir.joints = [
            dataclasses.replace(j, **fixed) if j.name in FIXED_FINGERS else j
            for j in ir.joints
        ]

    root_joint = br.JointFreeFlyer() if robot == "g1" else None
    return br.io.build_model(ir, root_joint=root_joint, dtype=dtype).to(device=device)


def start_configuration(robot: str, model: br.Model) -> torch.Tensor:
    """Return the (nq,) IK start of `robot` (module docstring)."""
    start = model.q_neutral.clone()
    if robot == "g1":
        start[:3] = torch.tensor(G1_BASE_POSITION, dtype=model.dtype)
        start[7:] = 0.0
    else:
        start[:7] = torch.tensor(PANDA_HOME, dtype=model.dtype)
    return start


def clearance_rows(
    robot: str, model: br.Model, start: torch.Tensor
) -> tuple[Callable[[br.optim.Problem], None], Callable[[torch.Tensor], torch.Tensor]]:
    """Build the clearance rows of the constrained IK rows (module docstring).

    A self pair closer than `MARGIN_M + 0.01` at `start` is left out, so the start
    holds every row.

    Args:
        start: (nq,) IK start.

    Returns:
        `(add, worst)`. `add(problem)` registers the obstacle and self clearances as
        inequality terms. `worst(q)` maps q (B, nq) to the (B,) largest violation
        over every row.
    """
    file, obstacle, closest = CLEARANCE[robot]
    spheres, ignore = br.collision.load_spheres(br.collision.SPHERE_SETS / file, model)
    pairs = br.collision.self_collision_pairs(model, spheres, ignore=ignore)

    # Keep the self pairs that the start clears by MARGIN_M + 0.01.
    state = br.forward_kinematics(model, start)
    pairs = pairs[
        br.collision.self_distances(spheres, state, pairs=pairs) >= MARGIN_M + 0.01
    ]
    centre, radius = (
        torch.tensor(obstacle[:3], dtype=model.dtype, device=model.device),
        obstacle[3],
    )

    # The signed distance of each sphere from the obstacle sphere.
    def to_obstacle(centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        return (centers - centre).norm(dim=-1) - radii - radius

    def add(problem: br.optim.Problem) -> None:
        avoid = br.terms.sphere_clearance(
            spheres, to_obstacle, margin=MARGIN_M, hinge=False
        )
        apart = br.terms.self_clearance(
            spheres, pairs=pairs, margin=MARGIN_M, hinge=False, closest=closest
        )
        problem.inequality("obstacle", avoid, upper=0.0)
        problem.inequality("self", apart, upper=0.0)

    def worst(q: torch.Tensor) -> torch.Tensor:
        state = br.forward_kinematics(model, q)
        distances = [to_obstacle(spheres.centers(state), spheres.radii)]
        distances.append(br.collision.self_distances(spheres, state, pairs=pairs))

        # The joint limits count as rows too, on the euclidean columns of q.
        limits = torch.maximum(
            model.lower_position_limit - q, q - model.upper_position_limit
        )
        limits = limits[:, br.kinematics.euclidean_columns(model)[0]].amax(-1)

        clearance = (MARGIN_M - torch.cat(distances, dim=-1)).amax(-1)
        return torch.maximum(clearance, limits).clamp_min(0.0)

    return add, worst


def ik_case(
    function: str,
    robot: str,
    model: br.Model,
    q_target: torch.Tensor,
    start: torch.Tensor,
    mode: str = "eager",
) -> tuple[Callable[..., Any], tuple[Any, ...], Callable[[Any], dict[str, Any]]]:
    """Build an IK row toward the `IK_FRAMES` poses at `q_target`.

    `mode` compiles a solve's step (see `adapter`). `fn(*args)` returns `(q, ...)`,
    and `report(output)` gives the call's iterations and, for a solve, its accuracy.

    Args:
        q_target: (B, nq) configurations whose frame poses are the targets.
        start: (nq,) IK start.

    Returns:
        `(fn, args, report)` of the row.
    """
    frames, frame_ids = (
        IK_FRAMES[robot],
        [model.frame_id(name) for name in IK_FRAMES[robot]],
    )
    with torch.no_grad():
        reached = br.forward_kinematics(model, q_target)
        targets = reached.frame_transforms[:, frame_ids]  # (B, F, 3, 4)
        poses = tuple(reached.frame_poses[:, frame_ids].unbind(1))

    q0 = start.expand(q_target.shape[0], model.nq).clone()
    constrained = function.endswith("_constrained")
    solver = SequentialQP() if constrained else LevenbergMarquardt()
    add, worst = (
        clearance_rows(robot, model, start)
        if constrained
        else (lambda problem: None, None)
    )

    # A tracking tick, warm started from the solution of one tick at case
    # construction: a control loop's steady state.
    if function.startswith("track"):
        goals = dict(zip(frames, poses, strict=True))
        problem = br.terms.ik_problem(model, goals, q0=q0)
        add(problem)

        def tick(q: torch.Tensor, warm: br.optim.QPSolution) -> tuple:
            x, solution = br.optim.track(problem, {"q": q}, warm=warm, step=0.005)
            return x["q"], solution.x, solution.dual

        return (
            tick,
            (q0, br.optim.track(problem, {"q": q0}, step=0.005)[1]),
            lambda output: {"iterations": 1},
        )

    # One solver step from init(start).
    if function in ("ik_step", "ik_step_constrained"):
        goals = dict(zip(frames, poses, strict=True))
        problem = br.terms.ik_problem(model, goals, q0=q0)
        add(problem)

        def step(state: State) -> tuple:
            new = solver.step(problem, state)
            return new.x["q"], new.loss, new.done, new.extra["damping"]

        return (
            step,
            (solver.init(problem, {"q": q0}),),
            lambda output: {"iterations": 1},
        )

    # The constrained solve: CONSTRAINED_ITERATIONS steps of one phase, its step
    # compiled as the phase's hook outside eager mode.
    if worst is not None:
        hook = (
            br.kinematics.compiled(solver.step, mode=COMPILE_MODES[mode])
            if mode != "eager"
            else None
        )

        def held(q0: torch.Tensor, *poses: torch.Tensor) -> tuple[torch.Tensor, int]:
            problem = br.terms.ik_problem(
                model, dict(zip(frames, poses, strict=True)), q0=q0
            )
            add(problem)
            result = br.optim.run(
                problem,
                [Phase(solver, CONSTRAINED_ITERATIONS, stop_every=0, step=hook)],
            )
            return result.x["q"], result.iterations

        def within(output: tuple[torch.Tensor, int]) -> dict[str, Any]:
            violation = worst(output[0])
            fields = {
                "max_violation_m": violation.max().item(),
                "within_1e-4": (violation <= 1e-4).double().mean().item(),
            }

            return (
                {"iterations": output[1], "seeds": 1}
                | fields
                | ik_accuracy(robot, model, output[0], targets)
            )

        return held, (q0, *poses), within

    # The unconstrained solves, from one start or from MULTISTART seeds.
    seeds, iterations = MULTISTART if function == "solve_ik_multistart" else (1, None)
    keywords: dict[str, Any] = {"seeds": seeds} | (
        {"iterations": iterations} if iterations else {}
    )
    if mode != "eager":
        keywords["solver"] = solver
        keywords["step"] = br.kinematics.compiled(solver.step, mode=COMPILE_MODES[mode])

    def solve(q0: torch.Tensor, *poses: torch.Tensor) -> tuple[torch.Tensor, int]:
        generator = (
            torch.Generator(device=q0.device).manual_seed(1) if seeds > 1 else None
        )

        result = br.solve_ik(
            model,
            dict(zip(frames, poses, strict=True)),
            q0=q0,
            generator=generator,
            **keywords,
        )
        return result.x["q"], result.iterations

    def report(output: tuple[torch.Tensor, int]) -> dict[str, Any]:
        return {"iterations": output[1], "seeds": seeds} | ik_accuracy(
            robot, model, output[0], targets
        )

    return solve, (q0, *poses), report


def ik_accuracy(
    robot: str, model: br.Model, q: torch.Tensor, targets: torch.Tensor
) -> dict[str, Any]:
    """Measure the success rate and median worst-frame errors of an IK result.

    Args:
        q: (B, nq) configurations the solve reached.
        targets: (B, F, 3, 4) target transforms of the IK frames.

    Returns:
        The fields `success_rate`, `success_targets`, `median_position_error_m` and
        `median_rotation_error_rad`.
    """
    frames = [model.frame_id(name) for name in IK_FRAMES[robot]]
    state = br.forward_kinematics(model, q)
    reached = state.frame_transforms[:, frames].double()
    targets = targets.double()
    position = (reached[..., 3] - targets[..., 3]).norm(dim=-1)  # (B, F)

    # The rotation angle from the target to the reached frame, from its sine and
    # cosine.
    relative = targets[..., :3].transpose(-1, -2) @ reached[..., :3]
    skew = relative - relative.transpose(-1, -2)  # 2 sin(angle) [axis]x
    skew_vector = torch.stack(
        [skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]], dim=-1
    )
    sine = skew_vector.norm(dim=-1) / 2
    cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    angle = torch.atan2(sine, cosine)

    # A target is reached when every frame is within both tolerances. The medians
    # are over the worst frame of each target.
    success = ((position < IK_POSITION_M) & (angle < IK_ROTATION_RAD)).all(dim=-1)
    return {
        "success_rate": success.double().mean().item(),
        "success_targets": success.numel(),
        "median_position_error_m": position.amax(dim=-1).median().item(),
        "median_rotation_error_rad": angle.amax(dim=-1).median().item(),
    }


def pool_accuracy(
    function: str,
    robot: str,
    model: br.Model,
    q_target: torch.Tensor,
    start: torch.Tensor,
) -> dict:
    """Measure the accuracy fields of one eager solve toward every pool target.

    Args:
        q_target: (POOL, nq) configurations whose frame poses are the targets.
        start: (nq,) IK start.
    """
    fn, args, report = ik_case(function, robot, model, q_target, start)
    with torch.no_grad():
        fields = report(fn(*args))
    del fields["iterations"]
    return fields


def time_call(
    call: Callable[[], object], sync: Callable[[], None], repeats: int
) -> dict[str, Any]:
    """Time `call`, already warmed up, as the module docstring says.

    Returns:
        The median seconds per call over samples of `calls_per_sample` calls each,
        with the fastest sample, the spread, the sample count and the page faults
        per call.
    """
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt

    # One probe call sets how many calls make a sample of at least SAMPLE_S.
    sync()
    began = time.perf_counter()
    call()
    sync()
    probe = time.perf_counter() - began
    inner = max(1, int(SAMPLE_S / max(probe, 1e-7)))

    samples: list[float] = []
    while len(samples) < MIN_SAMPLES or (
        len(samples) < repeats and time.perf_counter() - began < ROW_BUDGET_S
    ):
        sync()
        start = time.perf_counter()
        for _ in range(inner):
            call()
        sync()
        samples.append((time.perf_counter() - start) / inner)

    # The page faults per call count the probe call too.
    median = statistics.median(samples)
    quartiles = statistics.quantiles(samples, n=4)
    return {
        "seconds_per_call": median,
        "seconds_min": min(samples),
        "seconds_spread": (quartiles[2] - quartiles[0]) / median,
        "samples": len(samples),
        "calls_per_sample": inner,
        "page_faults": (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults)
        / (1 + inner * len(samples)),
    }


def tensors(output: object) -> list[torch.Tensor]:
    """Return the tensors of a call's output, a tensor or a tuple."""
    items = output if isinstance(output, tuple) else (output,)
    return [item for item in items if isinstance(item, torch.Tensor)]


def max_rel_diff(outputs: list[torch.Tensor], references: list[torch.Tensor]) -> float:
    """Return the largest relative difference over pairs of tensors.

    The relative difference of a pair is `max |output - reference| / max |reference|`.
    """
    tiny = torch.finfo(torch.float64).tiny
    pairs = zip(outputs, references, strict=True)
    return max(
        float(
            (a.double() - b.double()).abs().max()
            / b.double().abs().max().clamp_min(tiny)
        )
        for a, b in pairs
    )


def forward_backward(
    fn: Callable[..., Any], args: tuple[torch.Tensor, ...]
) -> Callable[[], tuple]:
    """Build a call of `fn(q, *rest)` and the gradient of its summed outputs.

    The gradient is taken with respect to `q = args[0]`.
    """
    q = args[0].detach().requires_grad_(True)

    def call() -> tuple:
        return torch.autograd.grad(
            sum(output.sum() for output in tensors(fn(q, *args[1:]))), q
        )

    return call


def measure(
    case: Callable[..., tuple],
    mode: str,
    device: torch.device,
    repeats: int,
    eager_output: list[torch.Tensor] | None,
    *,
    grad: bool,
    compiler: str,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Time one row's call, or its forward and backward (module docstring).

    The case gives `fn, args, report = case(mode)`, and the timed call is
    `adapt(fn, mode, compiler)(*args)`.

    Returns:
        The row's fields and the tensors of its output.
    """
    sync = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )
    fn, args, report = case(mode)
    row: dict[str, Any] = {}
    compiled = mode != "eager"

    # A compiled row runs in an empty compile cache, after a reset of the compiler
    # and of the dynamo counters. A row without a backward runs under no_grad.
    with (
        fresh_cache() if compiled else contextlib.nullcontext(),
        contextlib.nullcontext() if grad else torch.no_grad(),
    ):
        if compiled:
            torch.compiler.reset()
            dynamo_counters.clear()
        call = (
            forward_backward(adapt(fn, mode, compiler), args)
            if grad
            else partial(adapt(fn, mode, compiler), *args)
        )

        # The warm-up. Its calls that compile a graph add to compile_seconds.
        compile_seconds = 0.0
        for _ in range((4 if compiler == ADAPTERS[0] else 3) if compiled else 1):
            graphs = dynamo_counters["stats"]["unique_graphs"]
            sync()
            start = time.perf_counter()
            output = call()
            sync()
            if dynamo_counters["stats"]["unique_graphs"] > graphs:
                compile_seconds += time.perf_counter() - start
        if compiled:
            row["compile_seconds"] = compile_seconds
            gc.collect()
            # A collection inside a compiled call runs weakref callbacks that dynamo
            # counts as frames.
            gc.disable()

        # The counted calls: the timed ones, then one more that is compared with eager.
        try:
            frames = dynamo_counters["frames"]["ok"]
            others = gpu_other_pids(device) if device.type == "cuda" else []
            row |= time_call(call, sync, repeats)
            # The replayed call: a CUDA graph overwrites the outputs of earlier ones.
            output = call()
            if compiled and eager_output is not None:
                row["max_rel_diff_vs_eager"] = max_rel_diff(
                    tensors(output), eager_output
                )
            recompiles = dynamo_counters["frames"]["ok"] - frames
        finally:
            gc.enable()
        if not grad:
            row |= report(output) if report is not None else {}

    # The compile counters of a compiled row, and the GPU's other processes.
    if compiled:
        row["adapter"] = compiler
        row["graph_breaks"] = sum(dynamo_counters["graph_break"].values())
        row["graphs"] = dynamo_counters["stats"]["unique_graphs"]
        row["recompiles"] = recompiles
        row["cudagraph_skips"] = dynamo_counters["inductor"]["cudagraph_skips"]
    if device.type == "cuda":
        row["gpu_other_pids"] = sorted(set(others) | set(gpu_other_pids(device)))
    return row, tensors(output)


def row_fields(
    measured: Callable[[], tuple[dict[str, Any], list[torch.Tensor]]],
    pool: Callable[[], dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[torch.Tensor] | None]:
    """Measure a row, and turn a failure into its `error` field.

    A solve row takes its accuracy from `pool()` when given.

    Returns:
        The fields and output tensors of `measured()`, or its `error` and None.
    """
    try:
        fields, output = measured()
        if "success_rate" in fields and pool is not None:
            fields |= pool()
    except Exception as exc:  # noqa: BLE001
        # A failure (out of memory, a compile error) is a row.
        return {"error": f"{type(exc).__name__}: {str(exc)[:400]}"}, None
    return fields, output


def stop_reason(row: dict[str, Any], args: argparse.Namespace) -> str | None:
    """Return why the batches above `row` are skipped, or None if they run.

    The batches are those of the row's function, pass and mode.
    """
    if "error" in row:
        return f"batch {row['batch']} failed"

    if row["seconds_per_call"] > args.max_call_s:
        return (
            f"batch {row['batch']} took {row['seconds_per_call']:.1f} s per call"
            " > --max-call-s"
        )
    if row.get("compile_seconds", 0.0) > args.max_compile_s:
        return (
            f"batch {row['batch']} compiled in {row['compile_seconds']:.0f} s"
            " > --max-compile-s"
        )
    return None


def nvidia_smi(device: torch.device, query: str) -> list[list[str]]:
    """Query `nvidia-smi` for the lines that name `device`.

    Returns:
        The fields after the uuid of each line of `nvidia-smi --query-<query>`.
    """
    uuid = f"GPU-{torch.cuda.get_device_properties(device).uuid}"
    command = ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"]
    listing = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    lines = [line.split(", ") for line in listing.splitlines() if line.strip()]
    return [fields[1:] for fields in lines if fields[0] == uuid]


def gpu_other_pids(device: torch.device) -> list[int]:
    """List the processes besides this one with a CUDA context on `device`."""
    return sorted(
        {
            int(pid)
            for (pid,) in nvidia_smi(device, "compute-apps=gpu_uuid,pid")
            if int(pid) != os.getpid()
        }
    )


def gpu_state(device: torch.device) -> dict[str, Any]:
    """Return the utilization, memory used and other processes of `device`."""
    ((utilization, memory),) = nvidia_smi(
        device, "gpu=uuid,utilization.gpu,memory.used"
    )
    return {
        "utilization_percent": int(utilization),
        "memory_used_mib": int(memory),
        "other_pids": gpu_other_pids(device),
    }


def siblings_busy(cores: list[int], seconds: float = 1.0) -> dict[str, float]:
    """Measure how busy each SMT sibling of `cores` is over `seconds`.

    The siblings inside `cores` are left out. The times come from `/proc/stat`.

    Returns:
        The busy fraction of each sibling, keyed by its CPU number as text.
    """
    # Each core's siblings are a comma list of CPUs and first-last ranges.
    siblings: set[int] = set()
    for core in cores:
        path = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")
        text = path.read_text().strip()
        for part in text.split(","):
            first, _, last = part.partition("-")
            cpus = range(int(first), int(last or first) + 1)
            siblings |= set(cpus)

    # The (all, idle + iowait) times of each sibling.
    def times() -> dict[int, tuple[int, int]]:
        out = {}
        for line in Path("/proc/stat").read_text().splitlines():
            name, *fields = line.split()
            if name[3:].isdigit() and int(name[3:]) in siblings:
                values = [int(field) for field in fields]
                out[int(name[3:])] = (sum(values), values[3] + values[4])
        return out

    siblings -= set(cores)
    before = times()
    time.sleep(seconds)
    after = times()
    return {
        str(c): round(
            1 - (after[c][1] - before[c][1]) / max(after[c][0] - before[c][0], 1), 3
        )
        for c in after
    }


def kinematics_case(
    function: str,
    robot: str,
    model: br.Model,
    q: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    mode: str = "eager",
) -> tuple[Callable[..., Any], tuple[torch.Tensor, ...], None]:
    """Build a `KINEMATICS` row, which `adapt` compiles for `mode`.

    Args:
        q: (B, nq) configurations.
        v: (B, nv) velocities.
        a: (B, nv) accelerations, the torques of `forward_dynamics`.

    Returns:
        `(fn, args, None)` of the row.
    """
    return (
        partial(KINEMATICS[function], model, model.frame_id(IK_FRAMES[robot][0])),
        (q, v, a),
        None,
    )


def make_case(
    function: str,
    robot: str,
    model: br.Model,
    batch: int,
    inputs: tuple[torch.Tensor, ...],
    ik_q: torch.Tensor,
    start: torch.Tensor,
) -> Callable[..., tuple]:
    """Build the case of a row at `batch`.

    A kinematics row tiles the pool `inputs = (q, v, a)` to `batch` samples. An IK
    row aims at the first `batch` targets of `ik_q`.

    Args:
        ik_q: (N, nq) target configurations of the IK rows.
    """
    if function in KINEMATICS:
        q, v, a = (
            values[torch.arange(batch) % POOL].to(model.device) for values in inputs
        )
        return partial(kinematics_case, function, robot, model, q, v, a)
    return partial(
        ik_case, function, robot, model, ik_q[:batch].to(model.device), start
    )


def warm_compiler(device: torch.device, modes: list[str]) -> None:
    """Compile a throwaway function forward and backward in each compiled mode.

    The compiler's one-time start-up is then not part of the first row's
    `compile_seconds`.
    """
    x = torch.ones(8, device=device, requires_grad=True)
    for mode in (mode for mode in modes if mode != "eager"):
        with fresh_cache():
            torch.compiler.reset()
            compiled = adapt(lambda t: t.sin() * 2, mode)
            # kinematics.compiled compiles a key on its second call.
            for _ in range(2):
                with torch.no_grad():
                    compiled(x)
                torch.autograd.grad(compiled(x).sum(), x)

    torch.compiler.reset()


def better_robot_rows(
    args: argparse.Namespace,
    device: torch.device,
    rows: list[dict[str, Any]],
    save: Callable[[], None],
) -> None:
    """Measure and append every row of the run, saving after each.

    The rows are `--robots` x `--functions` x passes x `--batches` x `--modes`
    (module docstring).
    """
    warm_compiler(device, args.modes)
    for robot in args.robots:
        model = load_model(robot, args.dtype, torch.device("cpu"))

        # The seeded pools of kinematics inputs, and the IK targets drawn around the
        # start.
        generator = torch.Generator().manual_seed(0)
        pool_q = torch.stack(
            [model.random_configuration(generator=generator) for _ in range(POOL)]
        )
        pool_v, pool_a = (
            torch.randn(POOL, model.nv, generator=generator, dtype=args.dtype)
            for _ in range(2)
        )
        start = start_configuration(robot, model)
        draws = start.expand(max(POOL, *args.batches), model.nq).contiguous()
        # Seed 2: the solves' starts draw seed 1.
        ik_q = br.terms.random_start(
            model, draws, generator=torch.Generator().manual_seed(2)
        )
        model, start = model.to(device=device), start.to(device)

        # (function, grad, mode) -> why its larger batches are skipped.
        stopped: dict[tuple[str, bool, str], str] = {}
        for function in args.functions:
            # One eager call at batch 1 fills the model's memo: no compiled row traces
            # its construction.
            fn, warm_args, _ = make_case(
                function, robot, model, 1, (pool_q, pool_v, pool_a), ik_q, start
            )()
            with torch.no_grad():
                fn(*warm_args)

            # A solve row below the pool size reports the accuracy of the whole pool,
            # solved once per function.
            pool_solve = cache(
                partial(
                    pool_accuracy, function, robot, model, ik_q[:POOL].to(device), start
                )
            )
            for grad in (
                (False, True) if args.grad and function in KINEMATICS else (False,)
            ):
                for batch in args.batches:
                    case = make_case(
                        function,
                        robot,
                        model,
                        batch,
                        (pool_q, pool_v, pool_a),
                        ik_q,
                        start,
                    )

                    # An eager row's output is the reference of the compiled rows
                    # after it.
                    eager_output = output = None
                    for mode in args.modes:
                        row: dict[str, Any] = {
                            "library": "better_robot",
                            "function": function,
                            "robot": robot,
                        }
                        row |= {
                            "device": device.type,
                            "dtype": str(args.dtype).removeprefix("torch."),
                            "batch": batch,
                        }
                        row |= {
                            "mode": mode,
                            "grad": grad,
                            "nq": model.nq,
                            "nv": model.nv,
                            "loadavg": load_average(),
                        }

                        if (function, grad, mode) in stopped:
                            row["skipped"] = stopped[function, grad, mode]
                        else:
                            measured = partial(
                                measure,
                                case,
                                mode,
                                device,
                                args.repeats,
                                eager_output,
                                grad=grad,
                                compiler=adapter(function),
                            )
                            fields, output = row_fields(
                                measured, pool_solve if batch < POOL else None
                            )
                            row |= fields
                            eager_output = output if mode == "eager" else eager_output
                            reason = stop_reason(row, args)
                            if reason is not None:
                                stopped[function, grad, mode] = reason

                        rows.append(row)
                        save()
                        print_row(row)

                    # Free the batch's tensors before the next batch.
                    eager_output = output = None
                    if device.type == "cuda":
                        torch.cuda.empty_cache()


def pinocchio_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Time Pinocchio float64 rows at batch 1 on the same models.

    The rows give the reference cost per sample of a serial loop.
    """
    # Pinocchio is the oracle of the test-oracles group, imported only for its rows,
    # and numpy comes with it.
    import numpy as np  # noqa: PLC0415
    import pinocchio as pin  # noqa: PLC0415

    rows = []
    for robot in args.robots:
        # The same models: G1 with a free-flyer root, panda7 with its fingers fixed.
        root = (pin.JointModelFreeFlyer(),) if robot == "g1" else ()
        model = pin.buildModelFromUrdf(str(URDFS[robot]), *root)
        if robot == "panda7":
            fixed = [model.getJointId(name) for name in FIXED_FINGERS]
            model = pin.buildReducedModel(model, fixed, pin.neutral(model))
        data = model.createData()

        rng = np.random.default_rng(1)
        q = pin.neutral(model)
        v, a = (rng.standard_normal(model.nv) for _ in range(2))
        frame = model.getFrameId(IK_FRAMES[robot][0])

        calls = {
            "forward_kinematics": lambda: pin.forwardKinematics(model, data, q),
            "forward_kinematics_frames": lambda: pin.framesForwardKinematics(
                model, data, q
            ),
            "frame_jacobian": lambda: pin.computeFrameJacobian(
                model, data, q, frame, pin.LOCAL_WORLD_ALIGNED
            ),
            "joint_jacobians": lambda: pin.computeJointJacobians(model, data, q),
            "inverse_dynamics": lambda: pin.rnea(model, data, q, v, a),
            "mass_matrix": lambda: pin.crba(model, data, q),
            "forward_dynamics": lambda: pin.aba(model, data, q, v, a),
            "center_of_mass": lambda: pin.centerOfMass(model, data, q),
        }

        for function in (name for name in args.functions if name in calls):
            row = {
                "library": "pinocchio",
                "function": function,
                "robot": robot,
                "device": "cpu",
                "dtype": "float64",
            }
            row |= {
                "batch": 1,
                "mode": "c++",
                "nq": model.nq,
                "nv": model.nv,
                "loadavg": load_average(),
            }

            # One call warms up, then the timed ones.
            calls[function]()
            rows.append(row | time_call(calls[function], lambda: None, args.repeats))
            print_row(rows[-1])
    return rows


def print_row(row: dict[str, Any]) -> None:
    """Print one progress line for `row`.

    The line holds the row's key and either its microseconds per sample, spread,
    compile seconds and IK success, or its failure or skip reason.
    """
    key = (
        f"{row['library']}/{row['function']}{'+grad' if row.get('grad') else ''}"
        f"/{row['robot']}/{row['device']}"
    )
    key += f"/{row['dtype']}/B{row['batch']}/{row['mode']}"
    if "seconds_per_call" not in row:
        print(f"{key:72} {row.get('error') or row.get('skipped')}", flush=True)
        return

    line = (
        f"{key:72} {1e6 * row['seconds_per_call'] / row['batch']:12.3f} us/sample "
        f"{row['seconds_spread']:6.1%}"
    )
    if "compile_seconds" in row:
        line += f"  compile {row['compile_seconds']:6.1f} s"
    if "success_rate" in row:
        line += f"  success {row['success_rate']:.3f} iterations {row['iterations']}"
    print(line, flush=True)


def run(args: argparse.Namespace) -> None:
    """Measure the rows and write the JSON (module docstring)."""
    # Re-execute with the allocator thresholds fixed (module docstring), and refuse
    # the internal checks.
    if any(os.environ.get(name) != value for name, value in FIXED_MALLOC.items()):
        os.execve(
            sys.executable, [sys.executable, *sys.argv], {**os.environ, **FIXED_MALLOC}
        )
    if os.environ.get("BETTER_ROBOT_INTERNAL_CHECKS") == "1":
        sys.exit(
            "BETTER_ROBOT_INTERNAL_CHECKS=1 adds host syncs and operators: "
            "unset it to benchmark"
        )

    # A benchmark pins its threads so rows compare. C-DEP-3 binds the library.
    torch.set_num_threads(args.threads)  # noqa: TID251
    device = torch.device(args.device)
    src_root = Path(br.__file__).resolve().parents[2]
    cores = sorted(os.sched_getaffinity(0))

    # The context of the run (module docstring).
    meta: dict[str, Any] = {
        "commit": git(REPO_ROOT, "rev-parse", "HEAD"),
        "dirty": bool(git(REPO_ROOT, "status", "--porcelain", "--", "benchmarks")),
        "src_root": str(src_root),
        "src_commit": git(src_root, "rev-parse", "HEAD"),
        # Equal trees: the same library.
        "src_tree": git(src_root, "rev-parse", "HEAD:src"),
        "src_dirty": bool(git(src_root, "status", "--porcelain", "--", "src")),
        "command": shlex.join(sys.argv),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "host": platform.node(),
        "device": args.device,
        "device_name": device_name(device),
        "dtype": str(args.dtype).removeprefix("torch."),
        "grad": args.grad,
        "threads": torch.get_num_threads(),
        "affinity": cores,
        "siblings_busy_start": siblings_busy(cores),
        "malloc_env": {name: os.environ.get(name) for name in FIXED_MALLOC},
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "loadavg_start": load_average(),
    }
    if device.type == "cuda":
        meta["gpu_start"] = gpu_state(device)

    out = (
        args.out
        or REPO_ROOT
        / "benchmarks"
        / "results"
        / f"speed_{meta['commit'][:7]}_{args.device}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    def save() -> None:
        out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")

    # The Pinocchio rows run on CPU at batch 1, when the optional oracle is installed.
    started = time.perf_counter()
    if device.type == "cpu" and 1 in args.batches:
        try:
            rows += pinocchio_rows(args)
        except ImportError as exc:
            meta["pinocchio"] = f"not measured: {exc}"
    better_robot_rows(args, device, rows, save)

    meta["loadavg_end"] = load_average()
    meta["siblings_busy_end"] = siblings_busy(cores)
    if device.type == "cuda":
        meta["gpu_end"] = gpu_state(device)
    meta["total_s"] = round(time.perf_counter() - started, 1)
    save()
    print(f"wrote {out} ({meta['total_s']} s)")


def per_sample_us(row: dict[str, Any]) -> float | None:
    """Return the microseconds per sample of a timed row, or None."""
    return (
        1e6 * row["seconds_per_call"] / row["batch"]
        if "seconds_per_call" in row
        else None
    )


def spread(row: dict[str, Any]) -> float | None:
    """Return the interquartile range over the median of a timed row, or None.

    A frax row gives its quartiles instead.
    """
    if row.get("seconds_spread") is not None:
        return row["seconds_spread"]
    if "seconds_per_call_q75" in row:
        interquartile = row["seconds_per_call_q75"] - row["seconds_per_call_q25"]
        return interquartile / row["seconds_per_call"]
    return None


def ratio(numerator: dict[str, Any], denominator: dict[str, Any]) -> str:
    """Format `numerator / denominator` in time per sample (module docstring).

    The ratio is marked `~` inside the noise, `?` without a spread and `*` across
    dtypes.
    """
    value = per_sample_us(numerator) / per_sample_us(denominator)
    spreads = [spread(numerator), spread(denominator)]
    mark = "?" if None in spreads else "~" if abs(value - 1) <= sum(spreads) else ""
    return (
        f"{value:.3g}x{mark}{'*' if numerator['dtype'] != denominator['dtype'] else ''}"
    )


def row_key(row: dict[str, Any]) -> tuple:
    """Return what makes a row of a run the same row of another run."""
    return (
        row["function"],
        row["robot"],
        row["device"],
        row["dtype"],
        row["batch"],
        row["mode"],
        bool(row.get("grad")),
    )


def match_reference(
    candidates: list[dict[str, Any]], library: str, row: dict[str, Any]
) -> dict[str, Any] | None:
    """Find the row of `library` among `candidates` that `row` compares with.

    The module docstring gives the rule. The result is None when no row matches.
    """
    serial = library in SERIAL_REFERENCES

    # A serial reference matches every device and batch. A gradient row matches none.
    matches = [
        candidate
        for candidate in candidates
        if (
            candidate["function"],
            REFERENCE_ROBOTS.get((library, candidate["robot"]), candidate["robot"]),
        )
        == (row["function"], row["robot"])
        and (
            serial
            or (candidate["device"], candidate["batch"])
            == (row["device"], row["batch"])
        )
        and not row.get("grad")
    ]

    # Prefer a match of the same dtype.
    return min(
        matches, key=lambda candidate: candidate["dtype"] != row["dtype"], default=None
    )


def reference_cells(
    library: str, match: dict[str, Any] | None, row: dict[str, Any], *, ik: bool
) -> list[str]:
    """Build the cells of one reference library for `row`.

    Returns:
        The time per sample, run, IK cells and ratio cells, then the note.
    """
    run_cell = f"{match['dtype']} {match['mode']}" if match else "-"
    if match and match.get("nv") not in (None, row.get("nv")):
        run_cell += f" nv {match['nv']}"

    reference_us = per_sample_us(match) if match else None
    cells = [number(reference_us), run_cell] + (ik_cells(match) if ik else [])

    not_comparable = NOT_COMPARABLE.get((library, row["function"])) if match else None
    if not_comparable:
        return [*cells, "n/c", f"{library}: {not_comparable}"]
    return [
        *cells,
        ratio(row, match) if match and "seconds_per_call" in row else "-",
        "",
    ]


def table(args: argparse.Namespace) -> None:
    """Print the markdown tables of the runs (module docstring).

    Each row is compared with its row in `--before` and with the references.
    """
    runs = [row for path in args.run for row in json.loads(path.read_text())["rows"]]

    # Our rows that the command line selects, in table order.
    ours = [
        row
        for row in runs
        if row["library"] == "better_robot"
        and row["function"] in args.functions
        and row["robot"] in args.robots
        and row["batch"] in args.batches
        and row["mode"] in args.modes
    ]
    ours.sort(
        key=lambda row: (
            FUNCTIONS.index(row["function"]),
            ROBOTS.index(row["robot"]),
            row["dtype"],
            bool(row.get("grad")),
            MODES.index(row["mode"]),
            row["batch"],
        )
    )

    # The timed rows of the older runs, by row key.
    old_rows = [
        row for path in args.before for row in json.loads(path.read_text())["rows"]
    ]
    before = {
        row_key(row): row
        for row in old_rows
        if row["library"] == "better_robot" and "seconds_per_call" in row
    }

    # The timed rows of every other library, from the runs and the references.
    references: dict[str, list[dict[str, Any]]] = {}
    for row in runs + [
        row for path in args.reference for row in json.loads(path.read_text())["rows"]
    ]:
        if row["library"] != "better_robot" and "seconds_per_call" in row:
            references.setdefault(row["library"], []).append(row)

    # One table of kinematics and dynamics, then one of IK.
    for ik in (False, True):
        section = [row for row in ours if (row["function"] in KINEMATICS) != ik]
        libraries = [
            name
            for name, rows in references.items()
            if any((r["function"] in KINEMATICS) != ik for r in rows)
        ]
        if not section:
            continue

        header = ["function", "robot", "device", "dtype", "batch", "mode"] + (
            [] if ik else ["pass"]
        )
        header += ["us/sample", "spread", "n", "compile s"] + (
            ["iterations", "us/iteration", "success"] if ik else []
        )
        header += [] if ik else ["faults/call"]
        header += (
            ["before us/sample", "before/after"] + (["before success"] if ik else [])
            if args.before
            else []
        )

        # The columns of each reference library.
        for library in libraries:
            header += [f"{library} us/sample", f"{library} run"]
            header += (
                [
                    f"{library} iterations",
                    f"{library} us/iteration",
                    f"{library} success",
                ]
                if ik
                else []
            )
            header += [f"ours/{library}"]

        print("| " + " | ".join([*header, "note"]) + " |")
        print("|" + "---|" * (len(header) + 1))

        for row in section:
            cells = [
                row["function"],
                row["robot"],
                row["device"],
                row["dtype"],
                str(row["batch"]),
                row["mode"],
            ]
            cells += [] if ik else ["fwd+bwd" if row.get("grad") else "fwd"]
            cells += [
                number(per_sample_us(row)),
                percent(spread(row)),
                str(row.get("samples", "-")),
            ]
            cells += [number(row.get("compile_seconds"))] + (
                ik_cells(row) if ik else [number(row.get("page_faults"))]
            )

            notes = [str(row.get("error") or row.get("skipped") or "")[:60]]
            notes.append("GPU shared" if row.get("gpu_other_pids") else "")
            large = row["device"] == "cpu" and row["batch"] > CPU_HEADLINE_BATCH
            notes.append("above the CPU headline batch: page faults" if large else "")

            if args.before:
                old = before.get(row_key(row))
                cells += [number(per_sample_us(old) if old else None)]
                cells += [ratio(old, row) if old and "seconds_per_call" in row else "-"]
                cells += (
                    [number(old.get("success_rate") if old else None)] if ik else []
                )
            for library in libraries:
                match = match_reference(references[library], library, row)
                *reference, note = reference_cells(library, match, row, ik=ik)
                cells += reference
                notes.append(note)

            notes_cell = "; ".join(note for note in notes if note)
            print("| " + " | ".join([*cells, notes_cell]) + " |")
        print()


def ik_cells(row: dict[str, Any] | None) -> list[str]:
    """Format the iterations, us per iteration and success of an IK row.

    A missing row gives three dashes.
    """
    if row is None:
        return ["-", "-", "-"]
    iterations = row.get("iterations")
    us = per_sample_us(row)
    per_iteration = us / iterations if us is not None and iterations else None
    return [number(iterations), number(per_iteration), number(row.get("success_rate"))]


def number(value: float | None, suffix: str = "") -> str:
    """Format a number to three significant digits, or `-` for None."""
    return "-" if value is None else f"{value:.3g}{suffix}"


def percent(value: float | None) -> str:
    """Format a fraction as a whole percentage, or `-` for None."""
    return "-" if value is None else f"{100 * value:.0f}%"


def parse_args() -> argparse.Namespace:
    """Parse the command line and split its comma lists."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    # The options of both commands.
    for name in ("run", "table"):
        command = commands.add_parser(name)
        command.add_argument("--functions", default=",".join(FUNCTIONS))
        command.add_argument("--robots", default=",".join(ROBOTS))
        command.add_argument("--batches", default=BATCHES)
        command.add_argument(
            "--modes",
            default=None,
            help="default: eager,compile on cpu, and reduce-overhead on cuda",
        )

    run_parser, table_parser = commands.choices["run"], commands.choices["table"]
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_parser.add_argument(
        "--dtype", choices=("float32", "float64"), default="float32"
    )
    run_parser.add_argument(
        "--grad",
        action="store_true",
        help="add forward-and-backward rows of the kinematics",
    )
    run_parser.add_argument(
        "--repeats", type=int, default=15, help="most samples per row"
    )
    run_parser.add_argument("--threads", type=int, default=1)

    # Limits past which a function's larger batches are skipped.
    run_parser.add_argument(
        "--max-call-s",
        type=float,
        default=5.0,
        help="skip larger batches past this call time",
    )
    run_parser.add_argument(
        "--max-compile-s",
        type=float,
        default=300.0,
        help="skip larger batches past this compile",
    )
    run_parser.add_argument("--out", type=Path, default=None)

    table_parser.add_argument("run", type=Path, nargs="+")
    table_parser.add_argument("--before", type=Path, nargs="*", default=[])
    table_parser.add_argument("--reference", type=Path, nargs="*", default=[])

    # Split the comma lists and check their names.
    args = parser.parse_args()
    args.functions = args.functions.split(",")
    args.robots = args.robots.split(",")
    args.batches = [int(batch) for batch in args.batches.split(",")]
    unknown = (set(args.functions) - set(FUNCTIONS)) | (set(args.robots) - set(ROBOTS))
    if unknown:
        parser.error(
            f"unknown functions or robots {sorted(unknown)}: "
            f"use {','.join(FUNCTIONS)} and {','.join(ROBOTS)}"
        )

    # The default modes: those of the run's device, or every mode for a table.
    if args.command == "run":
        args.dtype = getattr(torch, args.dtype)
        default_modes = (
            "eager,compile,reduce-overhead"
            if args.device == "cuda"
            else "eager,compile"
        )
        args.modes = (args.modes or default_modes).split(",")
    else:
        args.modes = (args.modes or ",".join(MODES)).split(",")
    if set(args.modes) - set(MODES):
        unknown_modes = sorted(set(args.modes) - set(MODES))
        parser.error(f"unknown modes {unknown_modes}: use {','.join(MODES)}")
    return args


def main() -> None:
    """Dispatch `run` or `table`."""
    args = parse_args()
    if args.command == "run":
        run(args)
    else:
        table(args)


if __name__ == "__main__":
    main()

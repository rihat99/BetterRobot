"""Fit a floating-base humanoid to a clip of noisy markers, in phases.

This is the shape of a human-motion fit: a root-only warm-up with Levenberg-Marquardt,
a first-order polish with batched L-BFGS, then Levenberg-Marquardt on the
block-tridiagonal system.
The terms are the same in every phase; a phase only changes weights, the free
coordinates and the solver.

    uv run python examples/03_clip_fit_phases.py
"""

from __future__ import annotations

import time

import torch
from robot_descriptions import g1_description

import better_robot as br
from better_robot import forward_kinematics, optim, terms

KNOTS, FPS = 120, 30.0


def main() -> None:
    model = br.load(
        g1_description.URDF_PATH, root_joint=br.JointFreeFlyer(), dtype=torch.float64
    )

    # The first six frames on the pelvis, ankles, wrists or head serve as markers.
    markers = [
        n
        for n in model.frame_names
        if any(k in n for k in ("pelvis", "ankle_roll", "wrist_yaw", "head"))
    ][:6]
    marker_ids = [model.frame_id(n) for n in markers]

    # Synthetic clip: a walking-like reference, markers with noise and a few gross
    # outliers.
    generator = torch.Generator().manual_seed(0)
    phase = torch.linspace(0, 6.28, KNOTS, dtype=torch.float64)[:, None]
    q_true = model.q_neutral.repeat(KNOTS, 1)
    q_true[:, 7:] += 0.4 * torch.sin(
        phase + torch.arange(model.nq - 7, dtype=torch.float64)
    )
    q_true[:, 0] += 0.5 * phase[:, 0] / 6.28

    true_poses = forward_kinematics(model, q_true[None]).frame_poses
    true_positions = true_poses[:, :, marker_ids, :3]  # (1, T, M, 3)
    observed = true_positions + 0.005 * torch.randn(
        true_positions.shape, generator=generator, dtype=torch.float64
    )
    outliers = torch.rand(true_positions.shape[:-1], generator=generator) < 0.02
    observed[outliers] += 0.5

    problem = optim.Problem(
        {"q": model.q_neutral.repeat(1, KNOTS, 1)},
        manifolds={"q": terms.RobotManifold(model)},
        data={"observed": observed},
        time=("q",),
    )
    problem.cached(terms.kinematic_state(model), name="state")

    # One custom term for all markers. The last axis (xyz of one marker) is one robust
    # group.
    problem.residual(
        "markers",
        lambda state, observed: state.frame_poses[:, :, marker_ids, :3] - observed,
        kernel=optim.Huber(delta=0.03),
        window=1,
    )

    # Smooth accelerations, and the joints (not the root) pulled toward neutral.
    problem.residual(
        "smooth", terms.finite_difference(model, order=2, dt=1 / FPS), weight=1e-5
    )
    problem.residual(
        "rest", lambda q: q[..., 7:] - model.q_neutral[7:], weight=1e-3, window=1
    )

    # A root-only warm-up without smoothing, then L-BFGS and LM on every coordinate.
    root_only = torch.zeros(KNOTS, model.nv, dtype=torch.bool)
    root_only[:, :6] = True
    phases = [
        optim.Phase(
            optim.LevenbergMarquardt(),
            5,
            name="root",
            free={"q": root_only.flatten()},
            weights={"smooth": 0.0},
        ),
        optim.Phase(optim.LBFGS(), 30, name="lbfgs"),
        optim.Phase(optim.LevenbergMarquardt(), 15, name="lm"),
    ]

    start = time.perf_counter()
    result = optim.run(problem, phases)
    seconds = time.perf_counter() - start

    fitted = forward_kinematics(model, result.x["q"]).frame_poses[:, :, marker_ids, :3]
    error = (fitted - true_positions).norm(dim=-1)
    for name, losses in result.history.items():
        first = float(losses[0].mean())
        last = float(losses[-1].mean())
        print(f"phase {name:6s}: loss {first:.4f} -> {last:.4f} in {len(losses)} steps")
    print(f"{KNOTS} frames, {KNOTS * model.nv} unknowns, {seconds:.1f} s")

    mean_mm = float(error.mean()) * 1e3
    max_mm = float(error.max()) * 1e3
    print(
        f"marker error against the clean reference: mean {mean_mm:.1f} mm, "
        f"max {max_mm:.1f} mm (noise 5 mm, 2% outliers of 0.5 m)"
    )


if __name__ == "__main__":
    main()

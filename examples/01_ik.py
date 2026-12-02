"""Batched inverse kinematics with `optim` and `terms`.

Shows the three levels: the one-line recipe, the open problem with a custom term added,
and the same problem under a `torch.optim` optimizer.

    uv run python examples/01_ik.py
"""

from __future__ import annotations

import torch
from robot_descriptions import panda_description

import better_robot as br
from better_robot import forward_kinematics, optim, solve_ik, terms

FRAME = "panda_hand"


def position_error(
    model: br.Model, q: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Return the distance between the hand and the target position.

    Args:
        q: (B, nq) joint configurations.
        target: (B, 7) target poses, of which only the position counts.

    Returns:
        (B,) distances.
    """
    pose = forward_kinematics(model, q).frame_poses[:, model.frame_id(FRAME)]
    return (pose[:, :3] - target[:, :3]).norm(dim=-1)


def main() -> None:
    model = br.load(panda_description.URDF_PATH, dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)

    # 256 reachable targets: the hand poses of random configurations.
    q0 = model.q_neutral.expand(256, -1)
    q_goal = terms.random_start(model, q0, generator=generator)
    target = forward_kinematics(model, q_goal).frame_poses[:, model.frame_id(FRAME)]

    # 1. Recipe: LM, hard joint limits, several starts per target in one batch for the
    # local minima.
    result = solve_ik(model, {FRAME: target}, q0=q0, seeds=8, generator=generator)
    error = position_error(model, result.x["q"], target)
    reached = float((error < 1e-4).float().mean())
    print(
        f"recipe      : reached (<0.1 mm) {reached:.3f}, "
        f"median {float(error.median()):.1e} m"
    )

    # 2. Open problem: add a term that is just a function of named tensors. Its
    # Jacobian is automatic.
    problem = terms.ik_problem(model, {FRAME: target}, q0=q0)
    problem.residual("elbow", lambda q: q[:, 3:4] + 1.8, weight=1e-3)
    result = optim.solve(problem, optim.LevenbergMarquardt(), iterations=100)
    _, losses, _ = problem.evaluate(result.x)
    per_term = ", ".join(f"{k}: {float(v.mean()):.2e}" for k, v in losses.items())
    print(f"custom term : per-term loss {{{per_term}}}")

    # 3. The same problem under any torch.optim optimizer.
    result = optim.solve(
        problem,
        optim.TorchOptim(lambda params: torch.optim.Adam(params, lr=0.05)),
        iterations=1500,
    )
    error = position_error(model, result.x["q"], target)
    median = float(error.median())
    print(f"Adam        : median position error {median:.1e} m after 1500 steps")


if __name__ == "__main__":
    main()

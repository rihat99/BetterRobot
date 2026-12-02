"""Inverse kinematics as a differentiable layer inside network training.

A small network maps a task code to a hand target. The target is solved by IK and the
loss is taken on the joint configuration, so gradients flow through the solver.

    uv run python examples/04_ik_layer.py
"""

from __future__ import annotations

import torch
from robot_descriptions import panda_description

import better_robot as br
from better_robot import forward_kinematics, optim, terms

FRAME = "panda_hand"


def main() -> None:
    generator = torch.Generator().manual_seed(0)
    model = br.load(panda_description.URDF_PATH, dtype=torch.float64)
    frame_id = model.frame_id(FRAME)

    # The hand pose at the home configuration.
    q_home = torch.tensor(
        [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.02], dtype=torch.float64
    )
    home_pose = forward_kinematics(model, q_home[None]).frame_poses[0, frame_id]

    # Ground truth: each task code moves the hand by a fixed linear map of the code.
    codes = torch.randn(64, 4, generator=generator, dtype=torch.float64)
    true_map = 0.05 * torch.randn(4, 3, generator=generator, dtype=torch.float64)

    def solve(offset: torch.Tensor) -> torch.Tensor:
        """Solve IK for the hand at the home position plus `offset`.

        The hand keeps the home orientation, and the result is differentiable in
        `offset`.

        Args:
            offset: (B, 3) hand offset from the home position.

        Returns:
            (B, nq) joint configuration.
        """
        position = home_pose[:3] + offset
        orientation = home_pose[3:].expand(offset.shape[0], 4)
        target = torch.cat([position, orientation], dim=-1)
        q0 = q_home.expand(offset.shape[0], -1)
        problem = terms.ik_problem(model, {FRAME: target}, q0=q0)
        result = optim.solve_layer(problem, optim.LevenbergMarquardt(), iterations=30)
        return result.x["q"]

    q_teacher = solve(codes @ true_map).detach()

    # A linear network learns the map from zero, with the loss on the joints.
    network = torch.nn.Linear(4, 3, bias=False, dtype=torch.float64)
    torch.nn.init.zeros_(network.weight)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    for step in range(61):
        optimizer.zero_grad()
        q_learned = solve(network(codes))
        loss = (q_learned - q_teacher).square().mean()
        loss.backward()
        optimizer.step()
        if step % 20 == 0:
            map_error = (network.weight.T - true_map).abs().max()
            gap = float(map_error.detach())
            print(
                f"step {step:3d}: joint loss {float(loss):.2e}, "
                f"largest error of the learned map {gap:.4f}"
            )


if __name__ == "__main__":
    main()

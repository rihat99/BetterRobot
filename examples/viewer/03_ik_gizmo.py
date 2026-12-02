"""Interactive IK: drag the gizmo, the Panda follows (LM on `solve_ik`).

uv run python examples/viewer/03_ik_gizmo.py
uv run python examples/viewer/03_ik_gizmo.py --check
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from robot_descriptions import panda_description

import better_robot as br
from better_robot import Viewer, forward_kinematics, solve_ik
from better_robot.testing import FakeServer
from better_robot.viewer import RobotVisual
from better_robot.viewer.tools import PoseGizmo

URDF = panda_description.URDF_PATH
FRAME = "panda_hand"
READY = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4, 0.04]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="solve one moved target on the stand-in server and exit",
    )
    args = parser.parse_args()

    model = br.load(URDF, dtype=torch.float64)
    q = torch.tensor(READY, dtype=torch.float64)
    pose = forward_kinematics(model, q).frame_poses[model.frame_id(FRAME)]

    viewer = Viewer(server=FakeServer() if args.check else None)
    geometry = br.io.load_geometry(URDF, model)
    robot = viewer.add(
        RobotVisual(model, q, geometry=geometry, root=URDF, frames=[FRAME])
    )

    # PoseGizmo calls `follow` on its own worker thread with only the newest pose, one
    # call at a time, so `robot.q` has a single writer. A short warm-started solve keeps
    # up with the mouse.
    def follow(target: np.ndarray) -> None:
        target_pose = torch.from_numpy(target).to(q)[None]
        result = solve_ik(model, {FRAME: target_pose}, q0=robot.q, iterations=15)
        robot.update(result.x["q"])

    gizmo = PoseGizmo(viewer, "hand target", pose=pose.numpy(), on_change=follow)

    # Move the target by 10 cm once, as a drag would, and report the hand's residual.
    if args.check:
        moved = pose.clone()
        moved[0] += 0.1
        gizmo.pose = moved.numpy()
        follow(gizmo.pose)  # what a drag hands over: float32

        poses = forward_kinematics(model, robot.q).frame_poses
        reached = poses[0, model.frame_id(FRAME)]
        residual = float((reached[:3] - moved[:3]).norm())
        print(f"target moved 10 cm, residual {residual:.1e} m")
        return

    print(f"drag the gizmo (now at {gizmo.pose[:3]}) at {viewer.url}; Ctrl-C to exit")
    viewer.serve()


if __name__ == "__main__":
    main()

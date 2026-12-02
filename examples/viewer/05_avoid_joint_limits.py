"""Joint limits while tracking: turn the target about the hand's axis.

`optim.track` keeps every joint in its range.

    # Serve the demo, then open http://127.0.0.1:8080:
    uv run python examples/viewer/05_avoid_joint_limits.py
    # The scripted path on the stand-in server:
    uv run python examples/viewer/05_avoid_joint_limits.py --check
    # The scripted path, recorded:
    uv run python examples/viewer/05_avoid_joint_limits.py --record limits.webm

`terms.ik_problem` passes the position limits as the problem's bounds, and `track`
makes them a box on every step. The box holds exactly at any step size, since it is
linear in the configuration. The GUI switches the limits between that box ("rows"), a
cost term (`terms.joint_limits`, which gives way a little) and off. A joint at its
limit gets an amber marker, a joint past it a red one. The scripted path turns the
target 4.5 rad about the hand's axis and back, 2.4 rad more than the last joint
allows. It shows the Panda without limits (left) beside the Panda with the box (right).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import torch

from better_robot import Viewer, forward_kinematics, lie, optim, terms
from better_robot.viewer import RobotVisual, SpheresLayer
from better_robot.viewer.tools import PoseGizmo

# Beside this file: the command line, robots and scripted run the avoidance demos share.
import avoidance

FRAME = "panda_hand"

# Rad per tick (the box needs no small step), rad, and ticks of the scripted path.
STEP, TURN, TICKS = 0.02, 4.5, 800

# The GUI's choices: the limits as the box, as a cost term, or no limits.
FORMS = ("rows", "cost", "off")
AMBER, RED = (0.95, 0.65, 0.1), (0.9, 0.1, 0.1)


def main() -> None:
    args = avoidance.arguments()
    model, q0, geometry = avoidance.load("panda")  # q0 (1, nq): the ready pose
    start_poses = forward_kinematics(model, q0).frame_poses
    start = start_poses[:, model.frame_id(FRAME)]  # (1, 7)
    lower, upper = model.lower_position_limit, model.upper_position_limit

    def unbounded() -> optim.Problem:
        """Build `terms.ik_problem` without its bounds."""
        problem = optim.Problem(
            {"q": q0},
            manifolds={"q": terms.RobotManifold(model)},
            data={f"target/{FRAME}": start},
        )

        state = problem.cached(terms.kinematic_state(model), name="state")
        problem.residual(
            f"pose/{FRAME}",
            terms.frame_pose(model, frame=FRAME, target=f"target/{FRAME}", state=state),
        )
        return problem

    problems = {
        "rows": terms.ik_problem(model, {FRAME: start}, q0=q0),
        "cost": unbounded(),
        "off": unbounded(),
    }
    problems["cost"].residual(
        "limits", terms.joint_limits(model, margin=0.05), weight=1e3
    )

    def tick(
        form: str, target: torch.Tensor, x: dict, warm: optim.QPSolution | None
    ) -> tuple:
        """Take one `track` step toward the (1, 7) `target`."""
        return optim.track(
            problems[form].with_(data={f"target/{FRAME}": target}),
            x,
            warm=warm,
            step=STEP,
        )

    def look(q: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return each arm joint's position and its distance inside its range.

        Args:
            q: (T, nq) configurations.

        Returns:
            (T, 7, 3) joint positions, and (T, 7) distances inside the range, negative
            past a limit.
        """
        poses = forward_kinematics(model, q).joint_poses
        positions = poses[:, 1:8, :3].numpy()
        inside = torch.minimum(q - lower, upper - q)[:, :7].numpy()
        return positions, inside

    viewer = avoidance.viewer(check=args.check)

    def draw(
        group: str,
        q: torch.Tensor,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> list:
        """Draw the robot and a marker on each joint at or past its limit.

        A joint at its limit gets an amber marker, a joint past it a red one, all under
        `group`.

        Args:
            q: (T, nq) configurations.

        Returns:
            The robot layer and the two marker layers.
        """
        joints, inside = look(q)
        radii = np.full(7, 0.07)

        layers = [
            RobotVisual(
                model, q, name="robot", geometry=geometry, root=avoidance.URDFS["panda"]
            ),
            SpheresLayer(
                "at the limit", joints, radii=radii, colors=AMBER, opacity=0.8
            ),
            SpheresLayer(
                "past the limit", joints, radii=radii, colors=RED, opacity=0.8
            ),
        ]

        viewer.add(layers[:1], tags=group, pose=offset)
        viewer.add(
            layers[1:2],
            tags=(group, "markers"),
            pose=offset,
            valid=np.abs(inside) <= 1e-3,
        )
        viewer.add(
            layers[2:], tags=(group, "markers"), pose=offset, valid=inside < -1e-3
        )

        return layers

    if not (args.check or args.record):
        follow(
            viewer,
            tick,
            look,
            draw("robot", q0),
            x=dict(problems["rows"].variables),
            start=start[0],
        )
        return

    # The scripted path: the target turns about hand z and back.
    alpha = 0.5 - 0.5 * torch.cos(
        torch.linspace(0, 2 * math.pi, TICKS, dtype=torch.float64)
    )
    rotation_vectors = torch.stack([0 * alpha, 0 * alpha, TURN * alpha], dim=-1)
    turns = lie.so3.exp(rotation_vectors)  # (TICKS, 4) about hand z
    hand_positions = start[:, :3].expand(TICKS, 3)
    hand_orientations = lie.so3.compose(start[:, 3:], turns)
    path = torch.cat([hand_positions, hand_orientations], dim=-1)  # (TICKS, 7)

    for side, form in enumerate(("off", "rows")):
        q, seconds = avoidance.run(tick, form, dict(problems[form].variables), path)
        inside = look(q)[1]
        deepest = max(0.0, -inside.min())
        worst_joint = int(inside.min(0).argmin()) + 1
        print(
            f"limits {form:4s}: deepest joint {deepest:.5f} rad past its limit "
            f"(panda_joint{worst_joint}), tick {1e3 * seconds:.1f} ms (median)"
        )

        # Every 8th tick: 100 Hz ticks at twice real time.
        draw(form, q[::8], (0.0, 1.0 * side - 0.5, 0.0))

    if args.record:
        avoidance.record(viewer, args.record)


def follow(
    viewer: Viewer,
    tick: Callable,
    look: Callable,
    robot: list,
    *,
    x: dict,
    start: torch.Tensor,
) -> None:
    """Track a gizmo until Ctrl-C, with the form the GUI selects.

    The layers of `robot` are redrawn after every tick.

    Args:
        start: (7,) start pose of the gizmo.
    """
    with viewer.sidebar.section("Joint limits"):  # after the Robot and Layers sections
        form = viewer.sidebar.gui.add_dropdown("Form", FORMS)
        readout = viewer.sidebar.gui.add_markdown("")
    gizmo = PoseGizmo(viewer, "target", pose=start.numpy(), scale=0.2)

    warm, last = None, form.value
    print(f"turn the target at {viewer.url}; Ctrl-C to exit")
    while True:
        began = time.perf_counter()
        # Another program: the warm start no longer fits.
        if form.value != last:
            warm, last = None, form.value
        x, warm = tick(
            form.value, torch.from_numpy(gizmo.pose).to(start)[None], x, warm
        )
        seconds = time.perf_counter() - began

        joints, inside = look(x["q"])
        robot[0].update(x["q"])
        robot[1].centers[:] = robot[2].centers[:] = joints
        robot[1].valid[:], robot[2].valid[:] = np.abs(inside) <= 1e-3, inside < -1e-3
        viewer.redraw("markers")

        joint = int(inside[0].argmin())
        readout.content = (
            f"panda_joint{joint + 1} is closest: "
            f"**{inside[0, joint]:+.3f} rad** inside its range  \n"
            f"tick {1e3 * seconds:.1f} ms"
        )
        remaining = 0.01 - (time.perf_counter() - began)
        time.sleep(max(0.0, remaining))


if __name__ == "__main__":
    main()

"""Obstacle avoidance while tracking: drag the obstacle into the robot.

`optim.track` keeps the robot's spheres 2 cm away from the obstacle.

    # Serve the demo, then open http://127.0.0.1:8080:
    uv run python examples/viewer/08_avoid_obstacle.py
    uv run python examples/viewer/08_avoid_obstacle.py --robot g1
    # The scripted path on the stand-in server:
    uv run python examples/viewer/08_avoid_obstacle.py --check
    # The scripted path, recorded:
    uv run python examples/viewer/08_avoid_obstacle.py --record obstacle.webm

The obstacle is a sphere `[x, y, z, radius]` in a tensor that the distance function
reads. The loop moves it in place (`copy_`) before each tick, so the problem, and a
compiled tick, stay the same. The rows see the obstacle where it is when the tick
starts: one that closes in by `v` per tick would end a tick `v / gain` inside the
margin, so its radius is padded by that much. The GUI switches the obstacle between
its rows, a cost term (a weighted hinge, which gives way a little) and off. Robot
spheres more than 1 mm inside the margin turn red. The scripted path holds the hand
still while the obstacle sweeps through it at 1 mm per tick. It shows the robot
without the rows (left) beside the robot with them (right).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch

from better_robot import Viewer, collision, forward_kinematics, optim, terms
from better_robot.viewer import RobotVisual, SpheresLayer
from better_robot.viewer.tools import PoseGizmo

# Beside this file: the command line, robots and scripted run the avoidance demos share.
import avoidance

# IK frames (the first follows the target), step per tick, and closest spheres as rows.
ROBOTS = {
    "panda": (("panda_hand",), 0.005, 8),
    "g1": (
        (
            "left_rubber_hand",
            "right_rubber_hand",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ),
        0.0063,
        None,
    ),
}

# In m, m, track's gain, ticks, and m per tick.
RADIUS, MARGIN, GAIN, TICKS, SPEED = 0.06, 0.02, 0.5, 1000, 0.001

# The GUI's choices: the obstacle as rows, as a cost term, or ignored.
FORMS = ("rows", "cost", "off")
RED, GREY = (0.9, 0.1, 0.1), (0.45, 0.45, 0.5)


def main() -> None:
    args = avoidance.arguments(ROBOTS)
    model, q0, geometry = avoidance.load(args.robot)
    frames, step, closest = ROBOTS[args.robot]
    spheres, _ = collision.load_spheres(
        collision.SPHERE_SETS / f"{args.robot}.json", model
    )
    start_poses = forward_kinematics(model, q0).frame_poses
    start = start_poses[:, [model.frame_id(f) for f in frames]]  # (1, F, 7)

    # The obstacle starts 50 cm from the hand along -y.
    hand = start[0, 0, :3]
    obstacle = torch.cat(
        [
            hand + torch.tensor([0.03, -0.5, 0.0], dtype=torch.float64),
            torch.tensor([RADIUS]),
        ]
    )

    def to_obstacle(centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        """Return the clearance of each sphere to the obstacle.

        Args:
            centers: (B, S, 3) sphere centres.
            radii: (S,) sphere radii.

        Returns:
            (B, S) clearances.
        """
        return (centers - obstacle[:3]).norm(dim=-1) - radii - obstacle[3]

    problems = {
        form: terms.ik_problem(model, dict(zip(frames, start.unbind(1))), q0=q0)
        for form in FORMS
    }
    row = terms.sphere_clearance(
        spheres, to_obstacle, margin=MARGIN, hinge=False, closest=closest
    )
    problems["rows"].inequality("obstacle", row, upper=0.0)
    problems["cost"].residual(
        "obstacle",
        terms.sphere_clearance(spheres, to_obstacle, margin=MARGIN),
        weight=1e3,
    )

    def tick(
        form: str,
        target: torch.Tensor,
        center: torch.Tensor,
        x: dict,
        warm: optim.QPSolution | None,
    ) -> tuple:
        """Move the obstacle, then take one `track` step toward `target`.

        The obstacle's radius is padded by its move over `GAIN`. The target is the first
        frame's, and the other frames hold their start poses.

        Args:
            target: (1, 7) target pose of the first frame.
            center: (3,) new obstacle centre.
        """
        padded_radius = (
            RADIUS + (center - obstacle[:3]).norm(dim=0, keepdim=True) / GAIN
        )
        obstacle.copy_(torch.cat([center, padded_radius]))

        problem = problems[form].with_(data={f"target/{frames[0]}": target})
        return optim.track(problem, x, warm=warm, gain=GAIN, step=step)

    def look(q: torch.Tensor, centers: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return the sphere centres and their clearances to the obstacle.

        The obstacle has the radius `RADIUS`.

        Args:
            q: (T, nq) configurations.
            centers: (T, 3) obstacle centres.

        Returns:
            (T, S, 3) sphere centres, and (T, S) clearances.
        """
        robot = spheres.centers(forward_kinematics(model, q))
        clearance = (robot - centers[:, None]).norm(dim=-1) - spheres.radii - RADIUS
        return robot.numpy(), clearance.numpy()

    radii = spheres.radii.numpy()
    viewer = avoidance.viewer(check=args.check)

    def draw(
        group: str,
        q: torch.Tensor,
        centers: torch.Tensor,
        offset: tuple[float, float, float] = (0, 0, 0),
    ) -> list:
        """Draw the robot, its spheres and the obstacle.

        The spheres inside the margin are red, and all layers go under `group`.

        Args:
            q: (T, nq) configurations.
            centers: (T, 3) obstacle centres.

        Returns:
            The robot layer, the obstacle layer and the marker layer.
        """
        robot, clearance = look(q, centers)

        layers = [
            # The Robot section's Collision box shows the spheres.
            RobotVisual(model, q, name="robot", geometry=geometry,
                        root=avoidance.URDFS[args.robot], spheres=spheres,
                        collision=True),
            SpheresLayer("obstacle", centers[:, None].numpy(),
                         radii=np.array([RADIUS]), colors=GREY, opacity=0.9),
            SpheresLayer("inside the margin", robot, radii=radii, colors=RED,
                         opacity=0.8),
        ]  # fmt: skip
        viewer.add(layers[:2], tags=group, pose=offset)
        viewer.add(layers[2:], tags=group, pose=offset, valid=clearance < MARGIN - 1e-3)
        return layers

    if not (args.check or args.record):
        # Where the scripted path starts: outside every margin on both robots.
        center = obstacle[:3].clone()
        robot = draw("robot", q0, center[None])
        follow(
            viewer,
            tick,
            look,
            robot,
            x=dict(problems["rows"].variables),
            start=start[0, 0],
            center=center,
        )
        return

    # The scripted path: the obstacle sweeps along y through the hand.
    first_center = obstacle[:3]
    distance = torch.linspace(0, SPEED * TICKS, TICKS, dtype=torch.float64)[:, None]
    direction = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    sweep = first_center + distance * direction  # (TICKS, 3): through the hand

    def hold(
        form: str, center: torch.Tensor, x: dict, warm: optim.QPSolution | None
    ) -> tuple:
        """Take one `tick` with the obstacle at the (1, 3) `center`.

        The target holds still at the hand's start.
        """
        return tick(form, start[:, 0], center[0], x, warm)

    for side, form in enumerate(("off", "rows")):
        obstacle[:3] = sweep[0]
        q, seconds = avoidance.run(hold, form, dict(problems[form].variables), sweep)
        hand_path = forward_kinematics(model, q).frame_poses[
            :, model.frame_id(frames[0]), :3
        ]
        gave_way = (hand_path - hand).norm(dim=-1)
        closest_mm = 1e3 * float(look(q, sweep)[1].min())
        print(
            f"obstacle {form:4s}: closest sphere {closest_mm:+8.3f} mm from it "
            f"(margin {1e3 * MARGIN:.0f}), "
            f"the hand gave way up to {1e3 * float(gave_way.max()):.0f} mm, "
            f"tick {1e3 * seconds:.1f} ms (median)"
        )

        # Every 10th tick: 2.5 times real time.
        draw(form, q[::10], sweep[::10], (1.2 * side - 0.6, 0.0, 0.0))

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
    center: torch.Tensor,
) -> None:
    """Track a target gizmo and an obstacle gizmo until Ctrl-C.

    The form is the one the GUI selects, and the layers of `robot` are redrawn after
    every tick.

    Args:
        start: (7,) start pose of the target gizmo.
        center: (3,) start centre of the obstacle gizmo.
    """
    with viewer.sidebar.section("Obstacle"):  # after the Robot and Layers sections
        form = viewer.sidebar.gui.add_dropdown("Form", FORMS)
        readout = viewer.sidebar.gui.add_markdown("")
    gizmo = PoseGizmo(viewer, "target", pose=start.numpy(), scale=0.2)
    mover = PoseGizmo(
        viewer,
        "obstacle",
        pose=np.concatenate([center.numpy(), [0.0, 0.0, 0.0, 1.0]]),
        scale=0.2,
    )

    warm, last = None, form.value
    print(f"drag the obstacle (or the target) at {viewer.url}; Ctrl-C to exit")
    while True:
        began = time.perf_counter()
        # Another row count: the warm start no longer fits.
        if form.value != last:
            warm, last = None, form.value
        center = torch.from_numpy(mover.pose[:3]).to(start)
        x, warm = tick(
            form.value, torch.from_numpy(gizmo.pose).to(start)[None], center, x, warm
        )
        seconds = time.perf_counter() - began

        centers, clearance = look(x["q"], center[None])
        robot[0].update(x["q"])
        robot[1].centers[:] = center.numpy()
        robot[2].centers[:] = centers
        robot[2].valid[:] = clearance < MARGIN - 1e-3
        robot[1].redraw()
        robot[2].redraw()

        readout.content = (
            f"closest sphere **{1e3 * clearance.min():.1f} mm** from the obstacle "
            f"(margin {1e3 * MARGIN:.0f})  \n"
            f"tick {1e3 * seconds:.1f} ms"
        )
        remaining = 0.01 - (time.perf_counter() - began)
        time.sleep(max(0.0, remaining))


if __name__ == "__main__":
    main()

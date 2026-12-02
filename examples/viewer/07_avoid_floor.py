"""Floor avoidance while tracking: drag the target below the floor.

`optim.track` keeps the robot's spheres 2 cm above the floor.

    # Serve the demo, then open http://127.0.0.1:8080 and drag the target:
    uv run python examples/viewer/07_avoid_floor.py
    uv run python examples/viewer/07_avoid_floor.py --robot g1
    # The scripted path on the stand-in server:
    uv run python examples/viewer/07_avoid_floor.py --check
    # The scripted path, recorded (Chromium):
    uv run python examples/viewer/07_avoid_floor.py --record floor.webm

Each sphere of the robot's sphere set is a row of the program `track` solves every tick
(`hinge=False`, `upper=0`). The GUI switches the floor between those rows, a cost term
(the same clearance as a weighted hinge, which gives way a little) and off. Spheres
more than 1 mm inside the margin turn red. The scripted path takes the target 65 cm
(Panda) or 105 cm (G1) down and back. It shows the robot without the floor (left)
beside the robot with the rows (right).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
import torch

from better_robot import Viewer, collision, forward_kinematics, optim, terms
from better_robot.viewer import GroundLayer, RobotVisual, SpheresLayer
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
STANDING = {
    "panda": ("panda_link0", "panda_link1"),
    "g1": ("left_ankle_roll_link", "right_ankle_roll_link"),
}

# The scripted target's lowest point, from its start.
PATH = {"panda": (0.25, 0.0, -0.65), "g1": (0.3, 0.0, -1.05)}
MARGIN, TICKS, RED = 0.02, 800, (0.9, 0.1, 0.1)

# The GUI's choices: the floor as rows, as a cost term, or no floor.
FORMS = ("rows", "cost", "off")


def main() -> None:
    args = avoidance.arguments(ROBOTS)
    model, q0, geometry = avoidance.load(args.robot)
    frames, step, closest = ROBOTS[args.robot]

    spheres, _ = collision.load_spheres(
        collision.SPHERE_SETS / f"{args.robot}.json", model
    )
    standing = torch.tensor(
        [model.frame_names[int(f)] in STANDING[args.robot] for f in spheres.frame_ids]
    )
    up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)

    def to_floor(centers: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
        """Return the clearance of each sphere above the floor.

        The spheres of the feet or the base (`STANDING`) get 1 m more.

        Args:
            centers: (B, S, 3) sphere centres.
            radii: (S,) sphere radii.

        Returns:
            (B, S) clearances.
        """
        clearance = collision.sphere_halfspace(centers, radii, normal=up, offset=0.0)
        return clearance + standing

    start_poses = forward_kinematics(model, q0).frame_poses
    start = start_poses[:, [model.frame_id(f) for f in frames]]  # (1, F, 7)

    problems = {
        form: terms.ik_problem(model, dict(zip(frames, start.unbind(1))), q0=q0)
        for form in FORMS
    }
    row = terms.sphere_clearance(
        spheres, to_floor, margin=MARGIN, hinge=False, closest=closest
    )
    problems["rows"].inequality("floor", row, upper=0.0)
    problems["cost"].residual(
        "floor", terms.sphere_clearance(spheres, to_floor, margin=MARGIN), weight=1e3
    )

    def tick(
        form: str, target: torch.Tensor, x: dict, warm: optim.QPSolution | None
    ) -> tuple:
        """Take one `track` step toward the (1, 7) `target` of the first frame.

        The other frames hold their start poses.
        """
        return optim.track(
            problems[form].with_(data={f"target/{frames[0]}": target}),
            x,
            warm=warm,
            step=step,
        )

    def look(q: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return the sphere centres and their clearances above the floor.

        Args:
            q: (T, nq) configurations.

        Returns:
            (T, S, 3) sphere centres, and (T, S) clearances.
        """
        centers = spheres.centers(forward_kinematics(model, q))
        return centers.numpy(), to_floor(centers, spheres.radii).numpy()

    viewer = avoidance.viewer(check=args.check, ground=False)

    # A solid floor: what sinks below it fades.
    viewer.add([GroundLayer(size=4.0, fill=0.5)])

    def draw(
        group: str,
        q: torch.Tensor,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> list:
        """Draw the robot, its spheres and the ones inside the margin in red.

        All layers go under `group`.

        Args:
            q: (T, nq) configurations.

        Returns:
            The robot layer and the marker layer.
        """
        centers, clearance = look(q)
        radii = spheres.radii.numpy()

        layers = [
            # The Robot section's Collision box shows the spheres.
            RobotVisual(model, q, name="robot", geometry=geometry,
                        root=avoidance.URDFS[args.robot], spheres=spheres,
                        collision=True),
            SpheresLayer("inside the margin", centers, radii=radii, colors=RED,
                         opacity=0.8),
        ]  # fmt: skip
        viewer.add(layers[:1], tags=group, pose=offset)
        viewer.add(layers[1:], tags=group, pose=offset, valid=clearance < MARGIN - 1e-3)
        return layers

    if not (args.check or args.record):
        follow(
            viewer,
            tick,
            look,
            draw("robot", q0),
            x=dict(problems["rows"].variables),
            start=start[0, 0],
        )
        return

    # The scripted path.
    alpha = (
        0.5
        - 0.5
        * torch.cos(torch.linspace(0, 2 * math.pi, TICKS, dtype=torch.float64))[:, None]
    )
    path = start[:, 0].repeat(TICKS, 1)  # (TICKS, 7): down and back up
    path[:, :3] += alpha * torch.tensor(PATH[args.robot], dtype=torch.float64)

    for side, form in enumerate(("off", "rows")):
        q, seconds = avoidance.run(tick, form, dict(problems[form].variables), path)
        lowest_mm = 1e3 * look(q)[1].min()
        print(
            f"floor {form:4s}: lowest sphere {lowest_mm:+8.3f} mm above the floor "
            f"(margin {1e3 * MARGIN:.0f}), tick {1e3 * seconds:.1f} ms (median)"
        )

        # Every 8th tick: 100 Hz ticks at twice real time.
        offset = (0.0, 1.2 * side - 0.6, 0.0)
        draw(form, q[::8], offset)
        target = SpheresLayer(
            "target",
            path[::8, None, :3].numpy(),
            radii=np.array([0.02]),
            colors=(0.1, 0.3, 0.9),
        )
        viewer.add([target], tags=form, pose=offset)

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
    with viewer.sidebar.section("Floor"):  # after the Robot and Layers sections
        form = viewer.sidebar.gui.add_dropdown("Form", FORMS)
        readout = viewer.sidebar.gui.add_markdown("")
    gizmo = PoseGizmo(viewer, "target", pose=start.numpy(), scale=0.2)

    warm, last = None, form.value
    print(f"drag the target at {viewer.url}; Ctrl-C to exit")
    while True:
        began = time.perf_counter()
        # Another row count: the warm start no longer fits.
        if form.value != last:
            warm, last = None, form.value
        x, warm = tick(
            form.value, torch.from_numpy(gizmo.pose).to(start)[None], x, warm
        )
        seconds = time.perf_counter() - began

        centers, clearance = look(x["q"])
        robot[0].update(x["q"])
        robot[1].centers[:] = centers
        robot[1].valid[:] = clearance < MARGIN - 1e-3
        robot[1].redraw()

        readout.content = (
            f"lowest sphere **{1e3 * clearance.min():.1f} mm** above the floor "
            f"(margin {1e3 * MARGIN:.0f})  \n"
            f"tick {1e3 * seconds:.1f} ms"
        )
        remaining = 0.01 - (time.perf_counter() - began)
        time.sleep(max(0.0, remaining))


if __name__ == "__main__":
    main()

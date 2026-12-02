"""Signed distances between spheres, capsules and simple shapes.

The package also approximates a robot by spheres or capsules.

- Geometry is attached to the robot as `RobotSpheres`: sphere `s` is rigidly fixed to
  frame `frame_ids[s]` at `offsets[s]`, in that frame's coordinates, with radius
  `radii[s]`. `RobotSpheres.centers(state)` places them in `WORLD` from a
  `KinematicState`. `RobotCapsules` does the same for the segments from `starts[c]`
  to `ends[c]` with radius `radii[c]` (`segments(state)`).
- Every distance function returns a signed scalar per query, `(...)`. Positive is the
  gap between surfaces, zero is touching, and negative is penetration depth.
  Gradients stay finite at coincident points.
- `load_spheres(path, model)` reads a sphere file into `RobotSpheres` and its
  self-collision ignore list. `SPHERE_SETS` is the folder of the files that ship with
  the package (Panda, G1).
- `self_collision_pairs` lists the sphere or capsule pairs that can collide.
  `self_distances` and `self_capsule_distances` return `(B..., P)` for them.
- Functional, batched over leading axes, differentiable, torch only. The robot terms
  built on this live in `better_robot.terms`.
"""

from __future__ import annotations

from .distance import (
    capsule_capsule,
    sphere_box,
    sphere_capsule,
    sphere_halfspace,
    sphere_sdf,
    sphere_sphere,
)
from .robot_capsules import RobotCapsules, self_capsule_distances
from .robot_spheres import (
    SPHERE_SETS,
    RobotSpheres,
    load_spheres,
    self_collision_pairs,
    self_distances,
)

__all__ = [
    "SPHERE_SETS",
    "RobotCapsules",
    "RobotSpheres",
    "capsule_capsule",
    "load_spheres",
    "self_capsule_distances",
    "self_collision_pairs",
    "self_distances",
    "sphere_box",
    "sphere_capsule",
    "sphere_halfspace",
    "sphere_sdf",
    "sphere_sphere",
]

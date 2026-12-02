"""Spatial algebra on tensors: twists, wrenches and rigid-body inertias.

The package also holds a helper for the face table of a mesh.

- Twist (motion) and wrench (force) `(..., 6)`: linear first, angular second, the order
  of the `lie` tangents. `cross_motion` and `cross_force` are the spatial cross
  products. `transform_motion`, `transform_force` and `transform_inertia` re-express a
  quantity in another frame, and take the pose first like `se3.act(pose, point)`.
- Inertia `(..., 10)` = `[mass, cx, cy, cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`: the centre
  of mass `c` and the rotational inertia about it, both in the body frame, in MuJoCo's
  `fullinertia` order. This is not Pinocchio's `toDynamicParameters`, which is about
  the frame origin. `inertia_matrix` gives the `(..., 6, 6)` matrix about the frame
  origin, and `rotational_inertia` the `(..., 3, 3)` matrix about the centre of mass.
  `inertia_from_mass_com`, `inertia_of_sphere`, `inertia_of_box`, `inertia_of_capsule`,
  `inertia_of_ellipsoid` and `inertia_of_mesh` build one.
- `orient_faces_by_component` rewinds the integer face table of a mesh outward, the
  input that `inertia_of_mesh` trusts.
"""

from __future__ import annotations

from .algebra import (
    cross_force,
    cross_motion,
    transform_force,
    transform_inertia,
    transform_motion,
)
from .inertia import (
    inertia_from_mass_com,
    inertia_matrix,
    inertia_of_box,
    inertia_of_capsule,
    inertia_of_ellipsoid,
    inertia_of_mesh,
    inertia_of_sphere,
    rotational_inertia,
)
from .mesh import orient_faces_by_component

__all__ = [
    "cross_motion",
    "cross_force",
    "transform_motion",
    "transform_force",
    "transform_inertia",
    "inertia_matrix",
    "rotational_inertia",
    "inertia_from_mass_com",
    "inertia_of_sphere",
    "inertia_of_box",
    "inertia_of_capsule",
    "inertia_of_ellipsoid",
    "inertia_of_mesh",
    "orient_faces_by_component",
]

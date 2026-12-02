"""`better_robot.kinematics`: forward kinematics, Jacobians, tree queries.

The package works on a `Model`. It holds forward kinematics, Jacobians, configuration
steps, tree queries and `compiled`, the opt-in compiled form of a library call.
"""

from __future__ import annotations

from .compilation import compiled
from .configuration import difference, euclidean_columns, full_configuration, integrate
from .forward import KinematicState, forward_kinematics
from .jacobians import (
    frame_jacobian,
    frame_jacobian_time_variation,
    joint_jacobian,
    joint_jacobian_time_variation,
    point_jacobian,
)
from .tree import subtree, support

__all__ = [
    "KinematicState",
    "compiled",
    "difference",
    "euclidean_columns",
    "forward_kinematics",
    "frame_jacobian",
    "frame_jacobian_time_variation",
    "full_configuration",
    "integrate",
    "joint_jacobian",
    "joint_jacobian_time_variation",
    "point_jacobian",
    "subtree",
    "support",
]

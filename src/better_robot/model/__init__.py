"""`better_robot.model`: the robot as one flat frozen record.

The package also holds the joint kinds, their manifolds and the robot's geometry.
"""

from __future__ import annotations

from .geometry import (
    AttachedShape,
    Box,
    Capsule,
    Cylinder,
    Geometry,
    Mesh,
    Shape,
    Sphere,
)
from .joints import (
    JointFixed,
    JointFreeFlyer,
    JointHelical,
    JointModel,
    JointPlanar,
    JointPrismatic,
    JointRevolute,
    JointRevoluteUnbounded,
    JointSpherical,
    JointTranslation,
)
from .manifolds import JointManifold
from .model import Model

__all__ = [
    "AttachedShape",
    "Box",
    "Capsule",
    "Cylinder",
    "Geometry",
    "JointFixed",
    "JointFreeFlyer",
    "JointHelical",
    "JointModel",
    "JointPlanar",
    "JointPrismatic",
    "JointRevolute",
    "JointRevoluteUnbounded",
    "JointSpherical",
    "JointTranslation",
    "JointManifold",
    "Mesh",
    "Model",
    "Shape",
    "Sphere",
]

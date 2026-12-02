"""MJCF parser: `parse_mjcf` reads the `MjModel` that MuJoCo compiles.

MuJoCo resolves defaults, units (`compiler angle="degree"`), `limited="auto"`, `euler`
and `axisangle` orientations, `fromto` geoms and geom-derived inertias, so nothing
here re-implements them. Oracle: `tests/parity/mujoco/test_mjcf_kinematics.py`
compares body poses, site frames and limits with `mj_kinematics`.

MuJoCo moves a body about `jnt_pos`, a point of the body frame, and BetterRobot moves a
body about its joint frame's origin. A body's joint frame is therefore its MuJoCo body
frame translated by `jnt_pos`, and every quantity MuJoCo gives in the body frame
(centre of mass, sites, geoms, child body positions) is shifted by `-jnt_pos`. MuJoCo
moves a hinge or slide by `qpos - ref`, and the joint's motion at `-ref` is folded
into its placement. So a model's `q` is MuJoCo's `qpos`, the limits stay in `qpos`
units, and `q_neutral` is `qpos0` (a free body's `pos` and `quat` included) clamped
into the limits.

A body carries at most one joint (a chain of joints in one body needs a body per
joint). A body without a joint is attached by a fixed joint named after the body.
Geoms of the world body are scenery, not robot geometry, and are not read. A
world-body site is a frame on `"universe"`. A linear two-joint `<equality><joint>`
becomes a mimic joint. The scope is the passive rigid tree. What the parser ignores by
rule and what raises is listed in `src/better_robot/io/__init__.py::load`. `mujoco`
is imported here only (extra `mjcf`).
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from ..exceptions import ModelError, OptionalDependencyError
from ..lie import se3, so3
from ..model.geometry import Box, Capsule, Cylinder, Mesh, Shape, Sphere
from ..model.joints import (
    JointFixed,
    JointFreeFlyer,
    JointModel,
    JointPrismatic,
    JointRevolute,
    JointSpherical,
)
from .ir import IRBody, IRFrame, IRJoint, IRModel, IRShape


def _pose(position: np.ndarray, quaternion_wxyz: np.ndarray) -> torch.Tensor:
    """Convert MuJoCo `pos` (3,) and `quat` (w, x, y, z) to one float64 pose.

    The pose is (7,) `[t, qx, qy, qz, qw]`.
    """
    w, x, y, z = (float(value) for value in quaternion_wxyz)
    return torch.tensor([*position.tolist(), x, y, z, w], dtype=torch.float64)


def _named(element: Any, kind: str, index: int, path: Path) -> str:
    """Return the name of `element`, the `index`-th `kind`.

    An unnamed body, joint or site is an error, because names are the API.
    """
    if not element.name:
        raise ModelError(
            f"{path}: {kind} {index} has no name; name every body, joint and site"
        )
    return element.name


def _joint(mujoco: ModuleType, compiled: Any, body: int, path: Path) -> IRJoint | None:
    """Return the one joint that moves `body` relative to its parent.

    None means a fixed attachment.
    """
    count = int(compiled.body_jntnum[body])
    name = _named(compiled.body(body), "body", body, path)
    if count > 1:
        raise ModelError(
            f"{path}: body {name!r} has {count} joints; "
            "BetterRobot takes one joint per body"
        )
    if count == 0:
        return None

    # The kind, from the joint type. The axis is a unit vector: MuJoCo's compiler
    # normalises it.
    joint = int(compiled.body_jntadr[body])
    joint_type = compiled.jnt_type[joint]
    x, y, z = (float(value) for value in compiled.jnt_axis[joint])
    kind: JointModel
    if joint_type == mujoco.mjtJoint.mjJNT_HINGE:
        kind = JointRevolute(axis=(x, y, z))
    elif joint_type == mujoco.mjtJoint.mjJNT_SLIDE:
        kind = JointPrismatic(axis=(x, y, z))
    elif joint_type == mujoco.mjtJoint.mjJNT_BALL:
        if compiled.jnt_limited[joint]:
            raise ModelError(
                f"{path}: ball joint {compiled.joint(joint).name!r} has a range "
                "(a cone limit), which BetterRobot does not model; "
                'remove the range or set limited="false"'
            )
        kind = JointSpherical()
    else:
        kind = JointFreeFlyer()

    limited = isinstance(kind, (JointRevolute, JointPrismatic)) and bool(
        compiled.jnt_limited[joint]
    )
    dof = int(compiled.jnt_dofadr[joint])
    start = int(compiled.jnt_qposadr[joint])
    qpos0 = compiled.qpos0[start : start + kind.nq]
    if kind.nq in (4, 7):  # MuJoCo writes a quaternion w first
        qpos0 = np.concatenate([qpos0[:-4], qpos0[-3:], qpos0[-4:-3]])

    return IRJoint(
        name=_named(compiled.joint(joint), "joint", joint, path),
        # The caller, which knows the body names, fills the parent.
        parent_body="",
        child_body=name,
        joint=kind,
        lower=float(compiled.jnt_range[joint, 0]) if limited else None,
        upper=float(compiled.jnt_range[joint, 1]) if limited else None,
        damping=float(compiled.dof_damping[dof]),
        armature=float(compiled.dof_armature[dof]),
        neutral=torch.tensor(qpos0, dtype=torch.float64),
    )


def _shapes(
    mujoco: ModuleType,
    compiled: Any,
    spec: Any,
    body: int,
    offset: np.ndarray,
    path: Path,
) -> list[IRShape]:
    """Convert the geoms of `body` to shapes placed in the body's joint frame.

    A geom that collides with nothing is display only.
    """
    meshes = {mesh.name: mesh for mesh in spec.meshes}
    name = compiled.body(body).name
    shapes: list[IRShape] = []
    for geom in range(compiled.ngeom):
        if int(compiled.geom_bodyid[geom]) != body:
            continue

        geom_type = compiled.geom_type[geom]
        size = compiled.geom_size[geom]
        pose = _pose(compiled.geom_pos[geom] - offset, compiled.geom_quat[geom])
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            # MuJoCo recentres a mesh on its inertial frame (mesh_pos, mesh_quat) and
            # folds that frame into the geom pose. The shape keeps the file's vertices,
            # so the recentring is undone here.
            data = int(compiled.geom_dataid[geom])
            mesh_frame = _pose(compiled.mesh_pos[data], compiled.mesh_quat[data])
            pose = se3.compose_raw(pose, se3.inverse_raw(mesh_frame))
        tx, ty, tz, qx, qy, qz, qw = pose.tolist()
        placement = (tx, ty, tz, qx, qy, qz, qw)

        # As MuJoCo draws it: a geom's own rgba is any but the default, which leaves it
        # its material's colour.
        rgba = compiled.geom_rgba[geom]
        material = int(compiled.geom_matid[geom])
        if material >= 0 and (rgba == (0.5, 0.5, 0.5, 1.0)).all():
            rgba = compiled.mat_rgba[material]
        red, green, blue, alpha = (float(value) for value in rgba)
        color = (red, green, blue, alpha)

        shape: Shape
        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            shape = Sphere(radius=float(size[0]), placement=placement, color=color)
        elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            shape = Capsule(
                radius=float(size[0]),
                length=2.0 * float(size[1]),
                placement=placement,
                color=color,
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            shape = Cylinder(
                radius=float(size[0]),
                length=2.0 * float(size[1]),
                placement=placement,
                color=color,
            )
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            x, y, z = (2.0 * float(value) for value in size)
            shape = Box(size=(x, y, z), placement=placement, color=color)
        elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = meshes[compiled.mesh(int(compiled.geom_dataid[geom])).name]
            uri = str(Path(spec.meshdir) / mesh.file) if spec.meshdir else mesh.file
            x, y, z = (float(value) for value in mesh.scale)
            shape = Mesh(uri=uri, scale=(x, y, z), placement=placement, color=color)
        else:
            raise ModelError(
                f"{path}: geom {geom} of body {name!r} is a "
                f"{mujoco.mjtGeom(int(geom_type)).name}, which BetterRobot "
                "has no shape for; use a sphere, capsule, cylinder, box or mesh"
            )

        # MuJoCo's collision filter: a geom with contype and conaffinity both 0 never
        # collides.
        collision = (
            int(compiled.geom_contype[geom]) != 0
            or int(compiled.geom_conaffinity[geom]) != 0
        )
        shapes.append(IRShape(body=name, shape=shape, collision=collision))
    return shapes


def _fold_joint_equalities(
    mujoco: ModuleType, compiled: Any, joints: dict[str, IRJoint], path: Path
) -> None:
    """Turn each `<equality><joint>` into mimic fields of its `joint1`.

    Any other equality raises. MuJoCo's joint equality is
    `y - y0 = a0 + a1 (x - x0) + a2 (x - x0)^2 + ...`, with `y0` and `x0` the two
    joints' `qpos0`. Its linear form is the mimic `y = a1 x + (a0 + y0 - a1 x0)`.
    """
    for equality in range(compiled.neq):
        label = compiled.equality(equality).name or f"#{equality}"
        kind = int(compiled.eq_type[equality])
        if kind != mujoco.mjtEq.mjEQ_JOINT:
            raise ModelError(
                f"{path}: equality {label} is a {mujoco.mjtEq(kind).name} constraint; "
                "BetterRobot loads the open kinematic tree only: remove it"
            )

        # Only an active linear coupling of two joints loads.
        target = int(compiled.eq_obj1id[equality])
        source = int(compiled.eq_obj2id[equality])
        a0, a1, *higher = (float(value) for value in compiled.eq_data[equality, :5])
        if source < 0 or any(higher) or not compiled.eq_active0[equality]:
            raise ModelError(
                f"{path}: joint equality {label} is not an active linear coupling of "
                "two joints (joint1, joint2 and polycoef='a0 a1 0 0 0'), "
                "the one form BetterRobot loads (as a mimic joint)"
            )

        # The linear form as a mimic, at the two joints' qpos0.
        target_zero = float(compiled.qpos0[int(compiled.jnt_qposadr[target])])
        source_zero = float(compiled.qpos0[int(compiled.jnt_qposadr[source])])
        joint = joints[compiled.joint(target).name]
        if joint.mimic_source is not None:
            raise ModelError(
                f"{path}: joint {joint.name!r} is joint1 of two joint equalities "
                f"(the second is {label}); a mimic joint follows one source: "
                "remove one"
            )

        joint.mimic_source = compiled.joint(source).name
        joint.mimic_multiplier = a1
        joint.mimic_offset = a0 + target_zero - a1 * source_zero


def parse_mjcf(path: str | Path) -> IRModel:
    """Parse an MJCF file into an `IRModel` through MuJoCo's compiler.

    Args:
        path: The MJCF file.

    Raises:
        ModelError: Any failure the file causes, naming the file.
        OptionalDependencyError: No `mujoco` installed (the `mjcf` extra).
    """
    try:
        import mujoco  # noqa: PLC0415 - the mjcf extra, imported at its boundary
    except ImportError as exc:
        raise OptionalDependencyError("mujoco", install="uv sync --extra mjcf") from exc

    path = Path(path)
    if not path.is_file():
        raise ModelError(f"{path}: no such file")
    try:
        spec = mujoco.MjSpec.from_file(str(path))
        compiled = spec.compile()
    except ValueError as exc:
        raise ModelError(f"{path}: {exc}") from exc

    # The joint of each body (None for the world and a fixed attachment), and the
    # offset `jnt_pos` of each body's joint frame. A free joint has no offset.
    joints = [None] + [
        _joint(mujoco, compiled, body, path) for body in range(1, compiled.nbody)
    ]
    offsets = np.zeros((compiled.nbody, 3))
    for body, joint in enumerate(joints):
        if joint is not None and not isinstance(joint.joint, JointFreeFlyer):
            offsets[body] = compiled.jnt_pos[int(compiled.body_jntadr[body])]

    bodies: list[IRBody] = []
    ir_joints: list[IRJoint] = []
    frames: list[IRFrame] = []
    shapes: list[IRShape] = []
    for body in range(1, compiled.nbody):
        name = compiled.body(body).name
        parent = int(compiled.body_parentid[body])
        parent_name = "world" if parent == 0 else compiled.body(parent).name

        # The joint's placement in the parent joint frame: the parent's offset undone,
        # the body pose, this body's offset applied.
        placement = _pose(
            compiled.body_pos[body] - offsets[parent], compiled.body_quat[body]
        )
        body_offset = torch.tensor(offsets[body], dtype=torch.float64)
        placement = se3.compose_raw(placement, se3.from_translation_raw(body_offset))

        joint = joints[body]
        if joint is None:
            joint = IRJoint(
                name=name, parent_body=parent_name, child_body=name, joint=JointFixed()
            )
        elif isinstance(joint.joint, JointFreeFlyer):
            # A free joint places the body in the world by `qpos` alone.
            placement = se3.identity(dtype=torch.float64)
        elif isinstance(joint.joint, (JointRevolute, JointPrismatic)):
            # MuJoCo moves a hinge or slide by `qpos - ref`: the joint's own motion at
            # `-ref`, folded into the placement, keeps q equal to qpos, so the limits
            # stay in qpos units.
            placement = se3.compose_raw(
                placement, joint.joint.placement(-joint.neutral)
            )

        joint.parent_body = parent_name
        joint.origin = placement
        ir_joints.append(joint)

        # The inertia, given about the principal axes of `body_iquat`, turned into the
        # body frame.
        inertial_quaternion = _pose(np.zeros(3), compiled.body_iquat[body])[3:]
        inertial_rotation = so3.to_matrix_raw(inertial_quaternion)
        mass = float(compiled.body_mass[body])
        com = torch.tensor(
            compiled.body_ipos[body] - offsets[body], dtype=torch.float64
        )
        principal = torch.diag(torch.tensor(compiled.body_inertia[body]))
        inertia = inertial_rotation @ principal @ inertial_rotation.T
        bodies.append(IRBody(name=name, mass=mass, com=com, inertia=inertia))
        shapes.extend(_shapes(mujoco, compiled, spec, body, offsets[body], path))

    for site in range(compiled.nsite):
        body = int(compiled.site_bodyid[site])
        frames.append(
            IRFrame(
                name=_named(compiled.site(site), "site", site, path),
                parent_body="universe" if body == 0 else compiled.body(body).name,
                placement=_pose(
                    compiled.site_pos[site] - offsets[body], compiled.site_quat[site]
                ),
            )
        )

    joints_by_name = {joint.name: joint for joint in ir_joints}
    _fold_joint_equalities(mujoco, compiled, joints_by_name, path)
    gravity = torch.cat(
        [
            torch.tensor(compiled.opt.gravity, dtype=torch.float64),
            torch.zeros(3, dtype=torch.float64),
        ]
    )
    return IRModel(
        name=spec.modelname,
        bodies=bodies,
        joints=ir_joints,
        frames=frames,
        shapes=shapes,
        gravity=gravity,
    )

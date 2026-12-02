"""MJCF kinematics parity.

The oracle is MuJoCo (`mujoco.MjModel` and `mj_kinematics`). Body poses, site frames,
geometry, joint limits and the neutral configuration of a model loaded through
`parse_mjcf` match MuJoCo's own kinematics on two files:

- `cases.xml`: body `pos`/`quat`, `euler` and `axisangle` orientations, degree ranges,
  `limited="auto"`, a `fromto` capsule, a ball joint at an offset `jnt_pos`, a
  jointless body, sites (one on the world body), a hinge and a slide with a `ref`, and
  a scaled mesh MuJoCo recentres.
- `floating.xml`: a free root away from the origin, a ball joint and a hinge.

`equality.xml` couples two joints to a third by linear joint equalities.
Configurations are drawn from a seeded generator whose seed is in the test id. The
mass matrix, gravity and torques at a nonzero velocity and acceleration match
`mj_fullM`, `qfrc_bias` and `mj_inverse`. scipy turns quaternions into matrices, so
no `better_robot.lie` call is in an assertion.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import better_robot as br

FILES = {
    "cases": Path(__file__).parent / "cases.xml",
    "floating": Path(__file__).parent / "floating.xml",
}
EQUALITY = Path(__file__).parent / "equality.xml"
# float64 end to end, and quaternion-to-matrix rounding is a few eps.
TOLERANCE = 1e-12


def _random_qpos(compiled: mujoco.MjModel, seed: int) -> np.ndarray:
    """Sample a random MuJoCo configuration.

    Scalar joints lie inside their range (else in [-1, 1]), and quaternions elsewhere
    are unit. A free joint's position lies in [-0.5, 0.5].

    Returns:
        (nq,) MuJoCo `qpos`.
    """
    generator = np.random.default_rng(seed)
    qpos = np.zeros(compiled.nq)
    for joint in range(compiled.njnt):
        start = int(compiled.jnt_qposadr[joint])
        joint_type = compiled.jnt_type[joint]

        if joint_type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            low, high = (
                compiled.jnt_range[joint]
                if compiled.jnt_limited[joint]
                else (-1.0, 1.0)
            )
            qpos[start] = generator.uniform(low, high)
        else:
            if joint_type == mujoco.mjtJoint.mjJNT_FREE:
                qpos[start : start + 3] = generator.uniform(-0.5, 0.5, size=3)
                start += 3
            quaternion = generator.normal(size=4)
            qpos[start : start + 4] = quaternion / np.linalg.norm(quaternion)
    return qpos


def _q_from_mujoco(
    model: br.Model, compiled: mujoco.MjModel, qpos: np.ndarray
) -> torch.Tensor:
    """Convert a MuJoCo `qpos` into a BetterRobot configuration.

    Joints are matched by name, and quaternions move from w-first to w-last.

    Returns:
        (nq,) float64 configuration.
    """
    q = torch.zeros(model.nq, dtype=torch.float64)
    for joint_id, name in enumerate(model.joint_names):
        width = model.nqs[joint_id]
        if width == 0:
            continue

        start = int(compiled.jnt_qposadr[compiled.joint(name).id])
        values = qpos[start : start + width]
        if width in (4, 7):
            values = np.concatenate([values[:-4], values[-3:], values[-4:-3]])
        tensor_values = torch.from_numpy(values)
        q[model.idx_qs[joint_id] : model.idx_qs[joint_id] + width] = tensor_values
    return q


def _matrix(pose: np.ndarray) -> np.ndarray:
    """Return the (3, 3) rotation of a pose `[tx, ty, tz, qx, qy, qz, qw]`.

    scipy converts it, not `better_robot`.
    """
    return Rotation.from_quat(pose[3:]).as_matrix()


def _compose(pose: np.ndarray, placement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compose the pose `placement`, taken in the frame of `pose`.

    Returns:
        The (3,) translation and the (3, 3) rotation.
    """
    rotation = _matrix(pose)
    return pose[:3] + rotation @ placement[:3], rotation @ _matrix(placement)


def _joint_offsets(compiled: mujoco.MjModel) -> np.ndarray:
    """Return the (nbody, 3) `jnt_pos` of each body's joint.

    BetterRobot's joint frame is the body frame moved there.
    """
    offsets = np.zeros((compiled.nbody, 3))
    for joint in range(compiled.njnt):
        if compiled.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            offsets[int(compiled.jnt_bodyid[joint])] = compiled.jnt_pos[joint]
    return offsets


def _assert_bodies_and_sites_match(
    model: br.Model,
    state: br.KinematicState,
    compiled: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """Assert that the joint frames and sites of `state` match MuJoCo's `data`.

    Every body's joint frame and every site of `state` must sit where `mj_kinematics`
    put them in `data`.
    """
    offsets = _joint_offsets(compiled)
    poses = state.joint_poses.numpy()
    for joint_id in range(1, model.njoints):
        body = compiled.body(model.body_names[joint_id]).id
        expected = data.xpos[body] + data.xmat[body].reshape(3, 3) @ offsets[body]
        translation_error = float(np.abs(poses[joint_id, :3] - expected).max())
        rotation_delta = _matrix(poses[joint_id]) - data.xmat[body].reshape(3, 3)
        rotation_error = float(np.abs(rotation_delta).max())
        assert translation_error <= TOLERANCE, model.body_names[joint_id]
        assert rotation_error <= TOLERANCE, model.body_names[joint_id]

    for site in range(compiled.nsite):
        pose = state.frame_pose_of(compiled.site(site).name).numpy()
        site_translation_error = float(np.abs(pose[:3] - data.site_xpos[site]).max())
        site_rotation_delta = _matrix(pose) - data.site_xmat[site].reshape(3, 3)
        site_rotation_error = float(np.abs(site_rotation_delta).max())
        assert site_translation_error <= TOLERANCE, compiled.site(site).name
        assert site_rotation_error <= TOLERANCE, compiled.site(site).name


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("file", sorted(FILES))
def test_body_and_site_poses_match_mujoco(file: str, seed: int) -> None:
    """Joint frames and sites match `mj_kinematics` at a random configuration."""
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    data = mujoco.MjData(compiled)
    data.qpos[:] = _random_qpos(compiled, seed)
    mujoco.mj_kinematics(compiled, data)

    model = br.load(FILES[file], dtype=torch.float64)
    state = br.forward_kinematics(model, _q_from_mujoco(model, compiled, data.qpos))
    _assert_bodies_and_sites_match(model, state, compiled, data)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_linear_joint_equality_is_a_mimic_joint(seed: int) -> None:
    """A linear joint equality loads as a mimic joint that matches MuJoCo.

    `equality.xml` couples a hinge and a slide to a driver hinge, all with a `ref`. Only
    the driver is a coordinate, and the followers sit where MuJoCo's equality puts them
    (its residual is checked to be zero).
    """
    compiled = mujoco.MjModel.from_xml_path(str(EQUALITY))
    data = mujoco.MjData(compiled)
    model = br.load(EQUALITY, dtype=torch.float64)
    assert [
        name for name, width in zip(model.joint_names, model.nqs, strict=True) if width
    ] == ["driver"]

    generator = np.random.default_rng(seed)
    driver = float(generator.uniform(-1.0, 1.0))
    qpos = compiled.qpos0.copy()
    qpos[int(compiled.jnt_qposadr[compiled.joint("driver").id])] = driver

    # y - y0 = a0 + a1 (x - x0), MuJoCo's linear joint equality.
    for equality in range(compiled.neq):
        follower = int(compiled.eq_obj1id[equality])
        source = int(compiled.eq_obj2id[equality])
        a0, a1 = compiled.eq_data[equality, :2]
        follower_zero = compiled.qpos0[int(compiled.jnt_qposadr[follower])]
        source_zero = compiled.qpos0[int(compiled.jnt_qposadr[source])]
        qpos[int(compiled.jnt_qposadr[follower])] = (
            follower_zero + a0 + a1 * (driver - source_zero)
        )

    data.qpos[:] = qpos
    mujoco.mj_forward(compiled, data)
    equality_rows = data.efc_type[: data.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    assert int(equality_rows.sum()) == 2
    residual = float(np.abs(data.efc_pos[: data.nefc][equality_rows]).max())
    assert residual <= TOLERANCE, "MuJoCo's equality residual at the coupled qpos"

    state = br.forward_kinematics(model, torch.tensor([driver], dtype=torch.float64))
    _assert_bodies_and_sites_match(model, state, compiled, data)


# The `fromto` capsule of each file: its body and the two end points the file writes
# in that body's frame.
FROMTO = {
    "cases": ("upper", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5)]),
    "floating": ("arm", [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)]),
}


def _obj_vertices(path: Path) -> np.ndarray:
    """Read the (n, 3) vertices, the `v` lines, of an OBJ file."""
    rows = [
        line.split()[1:4]
        for line in path.read_text().splitlines()
        if line.startswith("v ")
    ]
    return np.array(rows, dtype=np.float64)


def _furthest_nearest(points: np.ndarray, others: np.ndarray) -> float:
    """Return the largest distance from a point to its nearest other point.

    Args:
        points: (n, 3) points.
        others: (m, 3) points to measure against.
    """
    distances = np.linalg.norm(points[:, None, :] - others[None, :, :], axis=-1)
    return float(distances.min(axis=1).max())


@pytest.mark.parametrize("seed", [0])
@pytest.mark.parametrize("file", sorted(FILES))
def test_geometry_matches_mujoco(file: str, seed: int) -> None:
    """Geom poses, sizes, mesh vertices and `fromto` ends match MuJoCo.

    It checks each geom's world pose and size, a mesh's vertices where MuJoCo puts
    them, and a `fromto` capsule's end points.
    """
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    data = mujoco.MjData(compiled)
    data.qpos[:] = _random_qpos(compiled, seed)
    mujoco.mj_kinematics(compiled, data)

    model = br.load(FILES[file], dtype=torch.float64)
    shapes = br.io.load_geometry(FILES[file], model).shapes
    state = br.forward_kinematics(model, _q_from_mujoco(model, compiled, data.qpos))
    geoms = [geom for geom in range(compiled.ngeom) if compiled.geom_bodyid[geom] != 0]
    assert len(shapes) == len(geoms)

    poses = state.joint_poses.numpy()
    for geom, attached in zip(geoms, shapes, strict=True):
        shape, size = attached.shape, compiled.geom_size[geom]
        assert (
            model.body_names[attached.body]
            == compiled.body(int(compiled.geom_bodyid[geom])).name
        )
        translation, rotation = _compose(
            poses[attached.body], np.array(shape.placement)
        )

        # A mesh: its vertices, against MuJoCo's recentred copy.
        if isinstance(shape, br.model.Mesh):
            mesh = int(compiled.geom_dataid[geom])
            start, count = (
                int(compiled.mesh_vertadr[mesh]),
                int(compiled.mesh_vertnum[mesh]),
            )
            recentred = compiled.mesh_vert[start : start + count].astype(np.float64)
            vertices = _obj_vertices(FILES[file].parent / shape.uri)
            local = vertices * np.array(shape.scale)

            ours = translation + local @ rotation.T
            theirs = (
                data.geom_xpos[geom] + recentred @ data.geom_xmat[geom].reshape(3, 3).T
            )
            mesh_error = max(
                _furthest_nearest(ours, theirs), _furthest_nearest(theirs, ours)
            )

            # MuJoCo stores the recentred vertices in float32: rounding noise of that
            # storage, 4 eps at their scale.
            mesh_tolerance = (
                4.0 * float(np.finfo(np.float32).eps) * float(np.abs(recentred).max())
            )
            assert mesh_error <= mesh_tolerance, f"mesh vertices of geom {geom}"
            continue

        # Any other shape: its pose, then its size.
        translation_error = float(np.abs(translation - data.geom_xpos[geom]).max())
        rotation_error = float(
            np.abs(rotation - data.geom_xmat[geom].reshape(3, 3)).max()
        )
        assert translation_error <= TOLERANCE, f"geom {geom} position"
        assert rotation_error <= TOLERANCE, f"geom {geom} orientation"

        if isinstance(shape, br.model.Sphere):
            sizes, expected = [shape.radius], [size[0]]
        elif isinstance(shape, br.model.Box):
            sizes, expected = list(shape.size), list(2.0 * size)
        else:
            sizes, expected = [shape.radius, shape.length], [size[0], 2.0 * size[1]]
        size_error = float(np.abs(np.array(sizes) - np.array(expected)).max())
        assert size_error <= TOLERANCE, f"geom {geom} size"

    # The `fromto` capsule: its two end points, against the ones the file writes.
    body_name, ends = FROMTO[file]
    capsule = next(
        attached.shape
        for attached in shapes
        if model.body_names[attached.body] == body_name
    )
    translation, rotation = _compose(
        poses[model.body_id(body_name)], np.array(capsule.placement)
    )

    half = rotation @ np.array([0.0, 0.0, capsule.length / 2.0])
    ours = np.stack([translation + half, translation - half])
    body = compiled.body(body_name).id
    theirs = data.xpos[body] + np.array(ends) @ data.xmat[body].reshape(3, 3).T
    fromto_error = _furthest_nearest(ours, theirs)
    assert fromto_error <= TOLERANCE, f"fromto end points of the {body_name} capsule"


def _velocity_map(
    model: br.Model, compiled: mujoco.MjModel, data: mujoco.MjData
) -> np.ndarray:
    """Map a BetterRobot velocity to MuJoCo's `qvel`.

    Joints are matched by name. A free joint's linear velocity is in the body frame here
    and in the world frame in MuJoCo.

    Returns:
        (nv_mujoco, nv) map.
    """
    velocity_map = np.zeros((compiled.nv, model.nv))
    for joint_id, name in enumerate(model.joint_names):
        width = model.nvs[joint_id]
        if width == 0:
            continue
        joint = compiled.joint(name).id
        rows = slice(
            int(compiled.jnt_dofadr[joint]), int(compiled.jnt_dofadr[joint]) + width
        )
        columns = slice(model.idx_vs[joint_id], model.idx_vs[joint_id] + width)

        block = np.eye(width)
        if compiled.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            block[:3, :3] = data.xmat[int(compiled.jnt_bodyid[joint])].reshape(3, 3)
        velocity_map[rows, columns] = block
    return velocity_map


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("file", sorted(FILES))
def test_mass_matrix_and_gravity_torque_match_mujoco(file: str, seed: int) -> None:
    """The mass matrix and the gravity torque match MuJoCo.

    Inertias and armature (`cases.xml` gives every joint 0.01) are checked through the
    mass matrix (`mj_fullM`), and gravity through the bias force at rest. The floating
    file compares its full matrix, base block included.
    """
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    data = mujoco.MjData(compiled)
    data.qpos[:] = _random_qpos(compiled, seed)
    mujoco.mj_forward(compiled, data)
    mass_matrix = np.zeros((compiled.nv, compiled.nv))
    mujoco.mj_fullM(compiled, mass_matrix, data.qM)

    model = br.load(FILES[file], dtype=torch.float64)
    state = br.forward_kinematics(model, _q_from_mujoco(model, compiled, data.qpos))
    velocity_map = _velocity_map(model, compiled, data)
    rest = torch.zeros(model.nv, dtype=torch.float64)

    ours = br.mass_matrix(model, state).numpy()
    expected = velocity_map.T @ mass_matrix @ velocity_map
    mass_matrix_error = float(np.abs(ours - expected).max())
    assert mass_matrix_error <= TOLERANCE, "mass matrix vs mj_fullM"

    gravity_torque = br.inverse_dynamics(model, state, v=rest, a=rest).numpy()
    gravity_torque_error = float(
        np.abs(gravity_torque - velocity_map.T @ data.qfrc_bias).max()
    )
    assert gravity_torque_error <= TOLERANCE, "gravity torque vs qfrc_bias"


def _velocity_map_rate(
    model: br.Model, compiled: mujoco.MjModel, data: mujoco.MjData, v: np.ndarray
) -> np.ndarray:
    """Compute the time derivative of `_velocity_map` times `v`.

    A free joint's world-frame linear velocity `R v_linear` changes at
    `R (ω × v_linear)`, with `ω` its body-frame angular velocity. Every other block is
    constant.

    Returns:
        (nv_mujoco,) rate.
    """
    rate = np.zeros(compiled.nv)
    for joint_id, name in enumerate(model.joint_names):
        if (
            model.nvs[joint_id] == 0
            or compiled.jnt_type[compiled.joint(name).id] != mujoco.mjtJoint.mjJNT_FREE
        ):
            continue

        joint, start = compiled.joint(name).id, model.idx_vs[joint_id]
        rotation = data.xmat[int(compiled.jnt_bodyid[joint])].reshape(3, 3)
        row = int(compiled.jnt_dofadr[joint])
        rate[row : row + 3] = rotation @ np.cross(
            v[start + 3 : start + 6], v[start : start + 3]
        )
    return rate


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("file", sorted(FILES))
def test_inverse_dynamics_in_motion_matches_mujoco(file: str, seed: int) -> None:
    """Torques in motion match `mj_inverse` and `M qacc + qfrc_bias`.

    The torques at a nonzero velocity and acceleration are compared against
    `mj_inverse` and against `M qacc + qfrc_bias` (`mj_fullM`, the bias at that
    velocity). MuJoCo's passive forces and constraints are off, because BetterRobot
    models neither damping nor contacts. `qvel = V v` and `qacc = V a + V̇ v`
    (`_velocity_map`, `_velocity_map_rate`).
    """
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    compiled.opt.disableflags |= (
        mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        | mujoco.mjtDisableBit.mjDSBL_DAMPER
        | mujoco.mjtDisableBit.mjDSBL_SPRING
    )
    data = mujoco.MjData(compiled)
    data.qpos[:] = _random_qpos(compiled, seed)
    mujoco.mj_kinematics(compiled, data)

    model = br.load(FILES[file], dtype=torch.float64)
    state = br.forward_kinematics(model, _q_from_mujoco(model, compiled, data.qpos))
    velocity_map = _velocity_map(model, compiled, data)

    v, a = np.random.default_rng(seed).normal(size=(2, model.nv))
    data.qvel[:] = velocity_map @ v
    data.qacc[:] = velocity_map @ a + _velocity_map_rate(model, compiled, data, v)
    mujoco.mj_inverse(compiled, data)
    mass_matrix = np.zeros((compiled.nv, compiled.nv))
    mujoco.mj_fullM(compiled, mass_matrix, data.qM)

    ours = br.inverse_dynamics(
        model, state, v=torch.from_numpy(v), a=torch.from_numpy(a)
    ).numpy()
    inverse_error = float(np.abs(ours - velocity_map.T @ data.qfrc_inverse).max())
    assert inverse_error <= TOLERANCE, "inverse dynamics vs mj_inverse"

    expected_bias = velocity_map.T @ (mass_matrix @ data.qacc + data.qfrc_bias)
    bias_error = float(np.abs(ours - expected_bias).max())
    assert bias_error <= TOLERANCE, "inverse dynamics vs M qacc + qfrc_bias"


@pytest.mark.parametrize("file", sorted(FILES))
def test_scalar_joint_limits_match_mujoco(file: str) -> None:
    """Hinge and slide ranges match MuJoCo's, in the compiled units.

    `limited="auto"` without a range is unlimited.
    """
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    model = br.load(FILES[file], dtype=torch.float64)
    checked = 0
    for joint_id, name in enumerate(model.joint_names):
        if model.nqs[joint_id] != 1:
            continue

        joint = compiled.joint(name).id
        start = model.idx_qs[joint_id]
        expected = (
            compiled.jnt_range[joint]
            if compiled.jnt_limited[joint]
            else (-np.inf, np.inf)
        )
        assert float(model.lower_position_limit[start]) == expected[0], name
        assert float(model.upper_position_limit[start]) == expected[1], name
        checked += 1

    assert checked == (5 if file == "cases" else 1)


@pytest.mark.parametrize("file", sorted(FILES))
def test_neutral_configuration_is_qpos0(file: str) -> None:
    """`q_neutral` is MuJoCo's `qpos0` clamped into the limits.

    `qpos0` holds a `ref` and a free body's `pos`/`quat`.
    """
    compiled = mujoco.MjModel.from_xml_path(str(FILES[file]))
    model = br.load(FILES[file], dtype=torch.float64)
    qpos0 = _q_from_mujoco(model, compiled, compiled.qpos0)
    expected = torch.clamp(
        qpos0, model.lower_position_limit, model.upper_position_limit
    )
    neutral_error = float((model.q_neutral - expected).abs().max())
    assert neutral_error <= TOLERANCE, "q_neutral vs qpos0"

    name, coordinate, value = {
        "cases": ("ref_hinge", 0, math.radians(30.0)),
        "floating": ("root", 2, 1.0),
    }[file]
    index = model.idx_qs[model.joint_id(name)] + coordinate
    start_error = abs(float(model.q_neutral[index]) - value)
    assert start_error <= TOLERANCE, (
        f"{name} starts at its qpos0, not at the kind's neutral"
    )

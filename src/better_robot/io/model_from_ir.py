"""Build one frozen `Model` from an `IRModel` through named stages.

`build_model(ir, root_joint=...)` runs the stages in order, and each returns a named
result: the root (`_root`), the joint order (`_joint_order`: a Kahn sort, parents
first, that keeps the file's order wherever it is already topological), the topology
(`_topology`), the coordinate layout (`_layout`), the limits (`_limits`), the inertias
(`_inertias`), the frames (`_frames`: one per body named after it, then the IR
frames), the reduced mimic coordinates (`_mimic`) and the neutral configuration
(`_neutral`, clamped into the limits). One `Model(...)` call takes them all.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import final

import torch

from .. import _internal_checks
from ..exceptions import ModelError
from ..lie import se3
from ..lie.checks import check_dtype
from ..model.joints import (
    JointFixed,
    JointHelical,
    JointModel,
    JointPrismatic,
    JointRevolute,
)
from ..model.manifolds import CIRCLE, PLANE, RIGID, ROTATION, JointManifold
from ..model.model import Model
from .ir import IRBody, IRJoint, IRModel

# Parent body name that connects a joint to the universe (joint 0) directly.
_WORLD_SENTINEL = "world"
_SUPPORTED_MIMIC_JOINTS = (JointRevolute, JointPrismatic, JointHelical)
_INF = float("inf")

# Position bounds a manifold puts on its coordinates (a quaternion lies in [-1, 1]). A
# joint on any other manifold takes its IR joint's `lower` and `upper`.
_MANIFOLD_BOUNDS: dict[JointManifold, tuple[list[float], list[float]]] = {
    CIRCLE: ([-_INF] * 2, [_INF] * 2),
    ROTATION: ([-1.0] * 4, [1.0] * 4),
    PLANE: ([-_INF, -_INF, -1.0, -1.0], [_INF, _INF, 1.0, 1.0]),
    RIGID: ([-_INF] * 7, [_INF] * 7),
}

# How far a placement's quaternion may be from unit norm: the square root of float32's
# rounding, the tolerance of the library's own placements (`_internal_checks`), so a
# quaternion normalised in float32 passes in either dtype.
_UNIT_TOLERANCE = torch.finfo(torch.float32).eps ** 0.5


@final
@dataclass(frozen=True, slots=True)
class _Root:
    """Joint 1 of the model: the root body and the joint that holds it.

    The root body hangs under the universe.

    Attributes:
        body: Name of the root body.
        joint: The kind of the joint that holds it.
        name: Name of that joint.
        ir_joint: The IR joint from "world" to the root body, when the description
            wrote one.
        regular: IR indices of every other joint.
    """

    body: str
    joint: JointModel
    name: str
    ir_joint: IRJoint | None
    regular: tuple[int, ...]


@final
@dataclass(frozen=True, slots=True)
class _Topology:
    """The tree in model order.

    Joint `i` moves body `i` and hangs under joint `parent_joint_ids[i]`.

    Attributes:
        joint_names: Name of each joint.
        body_names: Name of each body.
        parent_joint_ids: Parent joint of each joint.
        joints: Kind of each joint.
        ir_joints: The IR joint behind each model joint. The universe and a synthetic
            root have none.
        joint_placements: (njoints, 7) placement of each joint.
    """

    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    parent_joint_ids: tuple[int, ...]
    joints: tuple[JointModel, ...]
    ir_joints: tuple[IRJoint | None, ...]
    joint_placements: torch.Tensor


@final
@dataclass(frozen=True, slots=True)
class _Layout:
    """Width and start of each joint's slice of `q` and `v`, and the totals.

    Attributes:
        nqs: Width of each joint's slice of `q`.
        nvs: Width of each joint's slice of `v`.
        idx_qs: Start of each joint's slice of `q`.
        idx_vs: Start of each joint's slice of `v`.
        nq: Size of `q`.
        nv: Size of `v`.
    """

    nqs: tuple[int, ...]
    nvs: tuple[int, ...]
    idx_qs: tuple[int, ...]
    idx_vs: tuple[int, ...]
    nq: int
    nv: int


@final
@dataclass(frozen=True, slots=True)
class _Limits:
    """Per-coordinate limits and joint dynamics.

    `_limits` builds them over every joint's coordinates, (nq_full,) and (nv_full,).
    `_mimic_limits` reduces them to the public coordinates, (nq,) and (nv,).

    Attributes:
        lower: (nq_full,) or (nq,) lower position limits.
        upper: (nq_full,) or (nq,) upper position limits.
        velocity: (nv_full,) or (nv,) velocity limits.
        effort: (nv_full,) or (nv,) effort limits.
        armature: (nv_full,) or (nv,) armature.
        damping: (nv_full,) or (nv,) damping.
    """

    lower: torch.Tensor
    upper: torch.Tensor
    velocity: torch.Tensor
    effort: torch.Tensor
    armature: torch.Tensor
    damping: torch.Tensor


@final
@dataclass(frozen=True, slots=True)
class _Frames:
    """Every frame of the model.

    One frame per body comes first, named after it and at the joint's origin, then the
    IR frames.

    Attributes:
        names: Name of each frame.
        parent_joint_ids: Parent joint of each frame.
        placements: (nframes, 7) placement of each frame.
    """

    names: tuple[str, ...]
    parent_joint_ids: tuple[int, ...]
    placements: torch.Tensor


@final
@dataclass(frozen=True, slots=True)
class _MimicReduction:
    """The public layout and limits after mimic targets fold into sources.

    `source_ids`, `multipliers` and `offsets` hold each joint's resolved chain: the
    public root joint, the total scale and the total offset. A joint that is not a
    mimic target maps to itself with 1 and 0.

    Attributes:
        layout: The public layout.
        source_ids: Public root joint of each joint.
        multipliers: Total scale of each joint's chain.
        offsets: Total offset of each joint's chain.
        limits: The limits reduced to the public coordinates.
    """

    layout: _Layout
    source_ids: tuple[int, ...]
    multipliers: tuple[float, ...]
    offsets: tuple[float, ...]
    limits: _Limits


def _root(ir: IRModel, root_joint: JointModel | None) -> _Root:
    """Find the root body and its joint.

    The root body is the child of the IR joint from "world" when there is one, else
    the one body that no joint moves, held by `root_joint` or a fixed joint. Every
    other body must be moved by a joint.
    """
    world = [
        index
        for index, joint in enumerate(ir.joints)
        if joint.parent_body == _WORLD_SENTINEL
    ]
    if len(world) > 1:
        names = [ir.joints[index].name for index in world]
        raise ModelError(
            f"Multiple joints with parent_body='world' is not supported; found: {names}"
        )

    # A URDF's own "world" link that a joint leaves is the universe, which no joint
    # moves. Without such a joint it is an ordinary link, so a stray one fails below
    # instead of vanishing.
    moved = {joint.child_body for joint in ir.joints}
    unmoved = [
        body.name
        for body in ir.bodies
        if body.name not in moved and not (world and body.name == _WORLD_SENTINEL)
    ]

    if world:
        ir_joint = ir.joints[world[0]]
        if unmoved:
            raise ModelError(
                f"bodies {unmoved} are moved by no joint, and the joint "
                f"{ir_joint.name!r} from 'world' holds the root "
                f"{ir_joint.child_body!r}; connect or remove them"
            )

        return _Root(
            body=ir_joint.child_body,
            joint=root_joint if root_joint is not None else ir_joint.joint,
            name=ir_joint.name,
            ir_joint=ir_joint,
            regular=tuple(
                index for index in range(len(ir.joints)) if index != world[0]
            ),
        )

    if len(unmoved) != 1:
        raise ModelError(
            "expected exactly one root body (a body no joint moves), "
            f"found {len(unmoved)}: {unmoved}; connect or remove the others"
        )
    return _Root(
        body=unmoved[0],
        joint=root_joint if root_joint is not None else JointFixed(),
        name="root_joint",
        ir_joint=None,
        regular=tuple(range(len(ir.joints))),
    )


def _joint_order(
    ir: IRModel, root_body: str, indices: tuple[int, ...]
) -> tuple[int, ...]:
    """Order the IR joints `indices` parents first, by Kahn's algorithm.

    Among the joints ready at once, the lowest IR index goes first, so a description
    whose order is already topological keeps it exactly.
    """
    by_parent: dict[str, list[int]] = {}
    for index in indices:
        by_parent.setdefault(ir.joints[index].parent_body, []).append(index)

    ready = list(by_parent.get(root_body, ()))
    heapq.heapify(ready)
    order: list[int] = []
    reached = {root_body}

    while ready:
        index = heapq.heappop(ready)
        child = ir.joints[index].child_body
        if child in reached:
            raise ModelError(
                f"Cycle detected: body {child!r} reachable via multiple paths"
            )
        reached.add(child)
        order.append(index)
        for next_index in by_parent.get(child, ()):
            heapq.heappush(ready, next_index)

    if len(order) != len(indices):
        placed = set(order)
        names = [ir.joints[index].name for index in indices if index not in placed]
        raise ModelError(f"Disconnected joints (not reachable from root): {names}")
    return tuple(order)


def _unique(kinds: str, names: list[str]) -> None:
    """Raise `ModelError` at the first of `names` used twice.

    Names are how a model is addressed.
    """
    seen: set[str] = set()

    for name in names:
        if name in seen:
            given = (
                " (build_model names joint 0 and body 0 'universe', "
                "and an added root joint 'root_joint')"
            )
            hint = given if name in ("universe", "root_joint") else ""
            raise ModelError(f"two {kinds} are named {name!r}{hint}; rename one")
        seen.add(name)


def _placement(
    owner: str, field: str, pose: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Return `pose` in `dtype` once it is a (7,) pose with a unit quaternion.

    A description's pose is the caller's input, which the library refuses rather than
    normalises.

    Raises:
        ModelError: Another shape, or a quaternion off unit norm, naming the `field` of
            `owner`.
    """
    if tuple(pose.shape) != (7,):
        raise ModelError(
            f"{owner}: {field} has shape {tuple(pose.shape)}, "
            "expected (7,) [tx, ty, tz, qx, qy, qz, qw]"
        )

    placement = pose.to(dtype=dtype)
    norm = float(torch.linalg.vector_norm(placement[3:]))
    if abs(norm - 1.0) > _UNIT_TOLERANCE:
        raise ModelError(
            f"{owner}: {field} has a quaternion of norm {norm:.6g}; "
            "pass a unit quaternion (divide it by its norm)"
        )
    return placement


def _topology(
    ir: IRModel, root: _Root, order: tuple[int, ...], dtype: torch.dtype
) -> _Topology:
    """Build the tree in model order.

    Joint 0 is the universe, joint 1 the root, then the IR joints in `order`. A body is
    named by its joint. Joint names and body names are each unique, "universe"
    included.
    """
    _unique("bodies", ["universe", *(body.name for body in ir.bodies)])
    identity = se3.identity(dtype=dtype)

    # Joint 0, the universe, and joint 1, the root.
    joint_names = ["universe", root.name]
    body_names = ["universe", root.body]
    parent_joint_ids = [-1, 0]
    joints: list[JointModel] = [JointFixed(), root.joint]
    ir_joints: list[IRJoint | None] = [None, root.ir_joint]

    root_origin = (
        identity
        if root.ir_joint is None
        else _placement(f"joint {root.name!r}", "origin", root.ir_joint.origin, dtype)
    )
    placements = [identity, root_origin]
    joint_of_body = {root.body: 1}

    for index in order:
        joint = ir.joints[index]
        joint_of_body[joint.child_body] = len(joint_names)
        joint_names.append(joint.name)
        body_names.append(joint.child_body)
        parent_joint_ids.append(joint_of_body[joint.parent_body])
        joints.append(joint.joint)
        ir_joints.append(joint)
        placements.append(
            _placement(f"joint {joint.name!r}", "origin", joint.origin, dtype)
        )

    _unique("joints", joint_names)
    return _Topology(
        joint_names=tuple(joint_names),
        body_names=tuple(body_names),
        parent_joint_ids=tuple(parent_joint_ids),
        joints=tuple(joints),
        ir_joints=tuple(ir_joints),
        joint_placements=torch.stack(placements, dim=0),
    )


def _layout(nqs: tuple[int, ...], nvs: tuple[int, ...]) -> _Layout:
    """Accumulate the widths into start indices."""
    idx_qs, nq = _cumulative(nqs)
    idx_vs, nv = _cumulative(nvs)
    return _Layout(nqs=nqs, nvs=nvs, idx_qs=idx_qs, idx_vs=idx_vs, nq=nq, nv=nv)


def _cumulative(widths: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """Return the start of each width, and the total."""
    starts: list[int] = []
    offset = 0
    for width in widths:
        starts.append(offset)
        offset += width
    return tuple(starts), offset


def _joint_limits(
    joint: JointModel, ir_joint: IRJoint | None
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Return the lower, upper, velocity and effort limits of one joint.

    The joint's manifold bounds its coordinates where it has bounds, else the IR
    joint's `lower` and `upper` do. A joint that no IR joint describes (a synthetic
    root) and a free flyer move unlimited. An IR joint's scalars fill the rest, 0.0
    where it has none.
    """
    if ir_joint is None or joint.manifold is RIGID:
        velocity = effort = _INF
    else:
        velocity = (
            ir_joint.velocity_limit if ir_joint.velocity_limit is not None else 0.0
        )
        effort = ir_joint.effort_limit if ir_joint.effort_limit is not None else 0.0

    if joint.manifold in _MANIFOLD_BOUNDS:
        lower, upper = _MANIFOLD_BOUNDS[joint.manifold]
    else:
        if (
            ir_joint is not None
            and ir_joint.lower is not None
            and ir_joint.upper is not None
        ):
            if ir_joint.lower > ir_joint.upper:
                raise ModelError(
                    f"joint {ir_joint.name!r}: lower limit {ir_joint.lower} > "
                    f"upper limit {ir_joint.upper}; swap them"
                )
        lower = [
            ir_joint.lower
            if ir_joint is not None and ir_joint.lower is not None
            else -_INF
        ] * joint.nq
        upper = [
            ir_joint.upper
            if ir_joint is not None and ir_joint.upper is not None
            else _INF
        ] * joint.nq

    return lower, upper, [velocity] * joint.nv, [effort] * joint.nv


def _limits(topology: _Topology, dtype: torch.dtype) -> _Limits:
    """Build the limits, armature and damping over every joint's coordinates.

    Mimic targets are included.
    """
    lower: list[float] = []
    upper: list[float] = []
    velocity: list[float] = []
    effort: list[float] = []
    armature: list[float] = []
    damping: list[float] = []

    for joint, behind in zip(topology.joints, topology.ir_joints):
        # A root_joint= that replaced the description's world joint keeps only that
        # joint's placement.
        ir_joint = behind if behind is not None and behind.joint is joint else None
        joint_lower, joint_upper, joint_velocity, joint_effort = _joint_limits(
            joint, ir_joint
        )
        lower.extend(joint_lower)
        upper.extend(joint_upper)
        velocity.extend(joint_velocity)
        effort.extend(joint_effort)

        # One scalar per IR joint applies to each of its velocity coordinates, like the
        # limits above.
        armature.extend([ir_joint.armature if ir_joint is not None else 0.0] * joint.nv)
        damping.extend([ir_joint.damping if ir_joint is not None else 0.0] * joint.nv)

    return _Limits(
        lower=torch.tensor(lower, dtype=dtype),
        upper=torch.tensor(upper, dtype=dtype),
        velocity=torch.tensor(velocity, dtype=dtype),
        effort=torch.tensor(effort, dtype=dtype),
        armature=torch.tensor(armature, dtype=dtype),
        damping=torch.tensor(damping, dtype=dtype),
    )


def _pack_inertia(body: IRBody, dtype: torch.dtype) -> torch.Tensor:
    """Pack the inertia of one body into 10 numbers.

    The layout is `[m, cx, cy, cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`.
    """
    mass = torch.tensor([float(body.mass)], dtype=dtype)
    inertia = body.inertia.to(dtype=dtype)
    upper = torch.stack(
        [
            inertia[0, 0],
            inertia[1, 1],
            inertia[2, 2],
            inertia[0, 1],
            inertia[0, 2],
            inertia[1, 2],
        ]
    )

    return torch.cat([mass, body.com.to(dtype=dtype), upper])


def _inertias(
    ir: IRModel, body_names: tuple[str, ...], dtype: torch.dtype
) -> torch.Tensor:
    """Pack the inertia of every body, (nbodies, 10).

    The universe weighs nothing.
    """
    bodies = {body.name: body for body in ir.bodies}
    rows = [torch.zeros(10, dtype=dtype)]

    for name in body_names[1:]:
        if name not in bodies:
            raise ModelError(
                f"body {name!r} is moved by a joint but is not among the IR bodies; "
                "add an IRBody of that name"
            )
        rows.append(_pack_inertia(bodies[name], dtype))

    return torch.stack(rows, dim=0)


def _frames(ir: IRModel, topology: _Topology, dtype: torch.dtype) -> _Frames:
    """Build a frame per body, then the IR frames with their own names.

    A body's frame is named after it and sits at its joint's origin.
    """
    joint_of_body = {name: index for index, name in enumerate(topology.body_names)}
    names = list(topology.body_names)
    parent_joint_ids = list(range(len(names)))
    placements = [se3.identity(dtype=dtype)] * len(names)
    taken = set(names)

    for frame in ir.frames:
        if frame.name in taken:
            raise ModelError(
                f"frame {frame.name!r} is already the name of a body or of another "
                "frame; rename one"
            )
        if frame.parent_body not in joint_of_body:
            raise ModelError(
                f"frame {frame.name!r} is attached to unknown body "
                f"{frame.parent_body!r}"
            )

        taken.add(frame.name)
        names.append(frame.name)
        parent_joint_ids.append(joint_of_body[frame.parent_body])
        placements.append(
            _placement(f"frame {frame.name!r}", "placement", frame.placement, dtype)
        )

    return _Frames(
        names=tuple(names),
        parent_joint_ids=tuple(parent_joint_ids),
        placements=torch.stack(placements, dim=0),
    )


def _mimic_chains(
    topology: _Topology,
) -> tuple[set[int], list[tuple[int, float, float]]]:
    """Find the mimic targets and resolve each chain to its public root.

    Each chain is `(root, scale, offset)`, with `q = scale · q_root + offset`. A joint
    that mimics none is its own root, with 1 and 0.
    """
    joint_names = topology.joint_names
    joint_of_name = {
        joint.name: index
        for index, joint in enumerate(topology.ir_joints)
        if joint is not None
    }
    njoints = len(topology.joints)
    source_of = list(range(njoints))
    multiplier_of = [1.0] * njoints
    offset_of = [0.0] * njoints
    targets: set[int] = set()

    for index, ir_joint in enumerate(topology.ir_joints):
        if ir_joint is None or ir_joint.mimic_source is None:
            continue
        source = joint_of_name.get(ir_joint.mimic_source)
        if source is None:
            raise ModelError(
                f"Mimic source {ir_joint.mimic_source!r} not found "
                f"(referenced by joint {ir_joint.name!r})"
            )

        targets.add(index)
        source_of[index] = source
        multiplier_of[index] = float(ir_joint.mimic_multiplier)
        offset_of[index] = float(ir_joint.mimic_offset)

    for target in targets:
        if source_of[target] == target:
            raise ModelError(
                f"Mimic cycle detected: joint {joint_names[target]!r} references itself"
            )
        for role, index in (("target", target), ("source", source_of[target])):
            if not isinstance(topology.joints[index], _SUPPORTED_MIMIC_JOINTS):
                raise ModelError(
                    f"Mimic {role} joint {joint_names[index]!r} has unsupported kind "
                    f"{type(topology.joints[index]).__name__}; "
                    "reduced mimic coordinates currently require concrete "
                    "scalar Euclidean revolute, prismatic, or helical joints (nq=nv=1)"
                )

    state = [0] * njoints
    resolved: list[tuple[int, float, float] | None] = [None] * njoints

    def resolve(index: int, path: tuple[int, ...] = ()) -> tuple[int, float, float]:
        """Return the chain of joint `index`, memoised in `resolved`."""
        if index not in targets:
            return index, 1.0, 0.0
        if state[index] == 1:
            names = " -> ".join(joint_names[step] for step in (*path, index))
            raise ModelError(f"Mimic cycle detected: {names}")
        if state[index] == 2:
            result = resolved[index]
            assert result is not None
            return result

        state[index] = 1
        root, source_scale, source_offset = resolve(source_of[index], (*path, index))
        result = (
            root,
            multiplier_of[index] * source_scale,
            multiplier_of[index] * source_offset + offset_of[index],
        )
        resolved[index] = result
        state[index] = 2
        return result

    return targets, [resolve(index) for index in range(njoints)]


def _mimic_limits(
    layout: _Layout,
    public: _Layout,
    limits: _Limits,
    targets: set[int],
    chains: list[tuple[int, float, float]],
    joint_names: tuple[str, ...],
) -> _Limits:
    """Reduce the limits to the public coordinates.

    Each public joint keeps its own limits, narrowed (positions, velocity) or summed
    (effort, armature, damping) by the targets that follow it.
    """
    lower = limits.lower.new_empty((public.nq,))
    upper = limits.upper.new_empty((public.nq,))
    velocity = limits.velocity.new_empty((public.nv,))
    effort = limits.effort.new_empty((public.nv,))
    armature = limits.armature.new_empty((public.nv,))
    damping = limits.damping.new_empty((public.nv,))

    # Each public joint's own limits.
    for index, (nq_joint, nv_joint) in enumerate(zip(layout.nqs, layout.nvs)):
        if index in targets:
            continue

        full_q = layout.idx_qs[index]
        full_v = layout.idx_vs[index]
        public_q = public.idx_qs[index]
        public_v = public.idx_vs[index]
        lower[public_q : public_q + nq_joint] = limits.lower[full_q : full_q + nq_joint]
        upper[public_q : public_q + nq_joint] = limits.upper[full_q : full_q + nq_joint]
        own_velocity = limits.velocity[full_v : full_v + nv_joint]
        velocity[public_v : public_v + nv_joint] = own_velocity
        own_effort = limits.effort[full_v : full_v + nv_joint]
        effort[public_v : public_v + nv_joint] = own_effort
        own_armature = limits.armature[full_v : full_v + nv_joint]
        armature[public_v : public_v + nv_joint] = own_armature
        own_damping = limits.damping[full_v : full_v + nv_joint]
        damping[public_v : public_v + nv_joint] = own_damping

    # Each target narrows or adds to the limits of its public root.
    for target in targets:
        root, scale, offset = chains[target]
        full_q = layout.idx_qs[target]
        full_v = layout.idx_vs[target]
        public_q = public.idx_qs[root]
        public_v = public.idx_vs[root]
        target_lower = float(limits.lower[full_q])
        target_upper = float(limits.upper[full_q])

        # A constant mimic only needs its offset inside its limits.
        if scale == 0.0:
            if offset < target_lower or offset > target_upper:
                raise ModelError(
                    f"Constant mimic joint {joint_names[target]!r} has offset "
                    f"{offset}, outside its position limits "
                    f"[{target_lower}, {target_upper}]"
                )
            continue

        # The source's positions where the target stays inside its own limits.
        mapped_a = (target_lower - offset) / scale
        mapped_b = (target_upper - offset) / scale
        lower[public_q] = torch.maximum(
            lower[public_q], lower.new_tensor(min(mapped_a, mapped_b))
        )
        upper[public_q] = torch.minimum(
            upper[public_q], upper.new_tensor(max(mapped_a, mapped_b))
        )

        if float(lower[public_q]) > float(upper[public_q]):
            raise ModelError(
                f"Mimic limits for source joint {joint_names[root]!r} are empty "
                f"after applying target {joint_names[target]!r}"
            )

        absolute_scale = abs(scale)
        # 0.0 stores "no limit": it never narrows a velocity limit, and it leaves a
        # summed effort unlimited.
        own = velocity[public_v]
        follower = limits.velocity[full_v] / absolute_scale
        velocity[public_v] = torch.where(
            (own > 0) & (follower > 0), torch.minimum(own, follower), own + follower
        )
        own = effort[public_v]
        follower = absolute_scale * limits.effort[full_v]
        effort[public_v] = torch.where((own > 0) & (follower > 0), own + follower, 0.0)
        armature[public_v] = armature[public_v] + scale**2 * limits.armature[full_v]
        damping[public_v] = damping[public_v] + scale**2 * limits.damping[full_v]

    return _Limits(
        lower=lower,
        upper=upper,
        velocity=velocity,
        effort=effort,
        armature=armature,
        damping=damping,
    )


def _mimic(topology: _Topology, layout: _Layout, limits: _Limits) -> _MimicReduction:
    """Resolve every mimic chain to its public root.

    The targets drop out of the public layout, and the limits reduce to it.
    """
    targets, chains = _mimic_chains(topology)
    public_nqs = tuple(
        0 if index in targets else width for index, width in enumerate(layout.nqs)
    )
    public_nvs = tuple(
        0 if index in targets else width for index, width in enumerate(layout.nvs)
    )
    public = _layout(public_nqs, public_nvs)

    return _MimicReduction(
        layout=public,
        source_ids=tuple(root for root, _, _ in chains),
        multipliers=tuple(scale for _, scale, _ in chains),
        offsets=tuple(offset for _, _, offset in chains),
        limits=_mimic_limits(
            layout, public, limits, targets, chains, topology.joint_names
        ),
    )


def _neutral(
    topology: _Topology, public: _Layout, limits: _Limits, dtype: torch.dtype
) -> torch.Tensor:
    """Build the neutral configuration (nq,) of the public joints.

    Each joint takes its IR joint's `neutral`, else the kind's. The result is clamped
    into the limits, so the neutral pose is a valid one.
    """
    parts: list[torch.Tensor] = []

    for joint, behind, width in zip(topology.joints, topology.ir_joints, public.nqs):
        if width == 0:
            continue
        # A root_joint= that replaced the description's world joint starts from its own
        # neutral.
        given = behind.neutral if behind is not None and behind.joint is joint else None
        if given is not None and tuple(given.shape) != (joint.nq,):
            raise ModelError(
                f"joint {behind.name!r}: neutral has shape {tuple(given.shape)}, "
                f"expected ({joint.nq},)"
            )
        parts.append((joint.neutral() if given is None else given).to(dtype=dtype))

    neutral = torch.cat(parts, dim=-1) if parts else torch.zeros(0, dtype=dtype)
    return torch.clamp(neutral, limits.lower, limits.upper)


def build_model(
    ir: IRModel,
    *,
    root_joint: JointModel | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Model:
    """Build the frozen `Model` of `ir`, on `device` in `dtype`.

    The root body is the child of the one IR joint whose parent is "world", else the
    one body that no joint moves. Every other body must be moved by a joint. Joints
    follow the description's order wherever it is topological. A body is named by the
    joint that moves it and gets a frame of its own name. The neutral configuration is
    clamped into the limits.

    Args:
        ir: The description.
        root_joint: Replaces the joint that holds the root under the universe.
            Without it, that joint is the description's, or a `JointFixed` when the
            description wrote none.
        device: The device of the model's tensors.
        dtype: The dtype of the model's tensors, float32 or float64.

    Raises:
        ModelError: A description that cannot be a robot, among them a joint
            `origin` or frame `placement` that is not a (7,) pose with a unit
            quaternion.
        DtypeMismatchError: A `dtype` other than float32 or float64.
    """
    check_dtype(dtype)
    root = _root(ir, root_joint)
    order = _joint_order(ir, root.body, root.regular)
    topology = _topology(ir, root, order, dtype)
    full = _layout(
        tuple(joint.nq for joint in topology.joints),
        tuple(joint.nv for joint in topology.joints),
    )
    limits = _limits(topology, dtype)
    reduction = _mimic(topology, full, limits)
    frames = _frames(ir, topology, dtype)
    public = reduction.layout

    model = Model(
        name=ir.name,
        joint_names=topology.joint_names,
        body_names=topology.body_names,
        frame_names=frames.names,
        joints=topology.joints,
        parent_joint_ids=topology.parent_joint_ids,
        frame_parent_joint_ids=frames.parent_joint_ids,
        nqs=public.nqs,
        nvs=public.nvs,
        idx_qs=public.idx_qs,
        idx_vs=public.idx_vs,
        nqs_full=full.nqs,
        nvs_full=full.nvs,
        idx_qs_full=full.idx_qs,
        idx_vs_full=full.idx_vs,
        mimic_source_ids=reduction.source_ids,
        mimic_multipliers=reduction.multipliers,
        mimic_offsets=reduction.offsets,
        joint_placements=topology.joint_placements,
        body_inertias=_inertias(ir, topology.body_names, dtype),
        frame_placements=frames.placements,
        lower_position_limit=reduction.limits.lower,
        upper_position_limit=reduction.limits.upper,
        velocity_limit=reduction.limits.velocity,
        effort_limit=reduction.limits.effort,
        armature=reduction.limits.armature,
        damping=reduction.limits.damping,
        gravity=ir.gravity.to(dtype=dtype),
        q_neutral=_neutral(topology, public, reduction.limits, dtype),
    )

    if _internal_checks.ENABLED:
        _internal_checks.check_unit_quaternions(
            model.joint_placements, name="joint_placements"
        )
        _internal_checks.check_unit_quaternions(
            model.frame_placements, name="frame_placements"
        )
    return model if device is None else model.to(device=device)

"""A robot approximated by spheres, and their self-collision distances.

Each sphere is rigidly attached to a frame of the robot. `RobotSpheres` stores, per
sphere, a frame id, an offset in that frame and a radius. `load_spheres` reads them
from a sphere file (`SPHERE_SETS` holds those that ship with the package).
`self_collision_pairs` filters out the pairs that cannot collide: on the same rigid
body, on bodies joined by one moving joint, or on frame pairs the caller ignores.
`self_distances` evaluates the signed sphere-sphere distances for the remaining pairs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard, final, override

import torch

from ..exceptions import (
    ArgumentError,
    DeviceMismatchError,
    DtypeMismatchError,
    ModelError,
    ShapeError,
)
from ..kinematics import KinematicState
from ..lie.checks import check_index_tensor, check_tensor
from ..model.model import Model
from .distance import sphere_sphere_raw

if TYPE_CHECKING:
    from .robot_capsules import RobotCapsules

# The folder of the sphere files that ship with the package: `panda.json` (Franka
# Panda) and `g1.json` (Unitree G1 with 29 joints), fitted by `tools/fit_spheres.py`
# to their descriptions' collision shapes.
SPHERE_SETS = Path(__file__).parent / "sphere_sets"


@final
@dataclass(frozen=True, kw_only=True)
class RobotSpheres:
    """S spheres, each rigidly attached to a model frame.

    Sphere `s` has its centre at `offsets[s]` in the coordinates of frame
    `frame_ids[s]`, and radius `radii[s]`. Build it with `from_frames`, so that dtype
    and device match the model, and move it with `to`.

    ```python
    frames = {"panda_link7": [((0.0, 0.0, 0.05), 0.06)]}
    spheres = RobotSpheres.from_frames(model, frames)
    centers = spheres.centers(forward_kinematics(model, q))  # (B..., S, 3), WORLD
    ```

    Attributes:
        frame_ids: (S,) long id of the frame that carries each sphere.
        offsets: (S, 3) or batched (B..., S, 3) centre of each sphere in its frame's
            coordinates. Per-sample offsets broadcast against the state's batch axes.
        radii: (S,) radius of each sphere.
    """

    frame_ids: torch.Tensor
    offsets: torch.Tensor
    radii: torch.Tensor

    def __post_init__(self) -> None:
        """Check the types, dtypes, devices and shapes of the three tables.

        Each sphere has one id, one offset and one radius.
        """
        check_index_tensor("frame_ids", self.frame_ids, shape=("S",))
        count = self.frame_ids.shape[0]

        check_tensor(
            "offsets",
            self.offsets,
            shape=(count, 3),
            device=self.frame_ids.device,
            owner="frame_ids",
        )

        check_tensor(
            "radii",
            self.radii,
            shape=(count,),
            dtype=self.offsets.dtype,
            device=self.offsets.device,
            owner="offsets",
        )

        # check_tensor accepts leading axes, and a sphere has a single radius.
        if self.radii.ndim != 1:
            raise ShapeError(
                f"radii must have shape ({count},), one radius per sphere, got "
                f"{tuple(self.radii.shape)}"
            )

    @override
    def __repr__(self) -> str:
        dtype = str(self.radii.dtype).removeprefix("torch.")
        return (
            f"RobotSpheres({self.frame_ids.shape[0]} spheres, {dtype}, "
            f"{self.radii.device})"
        )

    @classmethod
    def from_frames(
        cls,
        model: Model,
        spheres: Mapping[str | int, Sequence[tuple[Sequence[float], float]]],
    ) -> RobotSpheres:
        """Build spheres on the frames of `model`, in its dtype and device.

        Frames resolve through `Model.frame_id`.

        Args:
            spheres: `{frame name or id: [(offset xyz, radius), ...]}`.

        Raises:
            UnknownNameError: A frame name the model lacks.
            ArgumentError: A frame id outside [0, nframes).
        """
        frame_ids, offsets, radii = [], [], []
        for frame, entries in spheres.items():
            frame_id = model.frame_id(frame)
            for offset, radius in entries:
                frame_ids.append(frame_id)
                offsets.append(list(offset))
                radii.append(radius)

        frame_id_table = torch.tensor(frame_ids, dtype=torch.long, device=model.device)
        offset_table = torch.tensor(offsets, dtype=model.dtype, device=model.device)
        offset_table = offset_table.reshape(-1, 3)
        return cls(
            frame_ids=frame_id_table,
            offsets=offset_table,
            radii=torch.tensor(radii, dtype=model.dtype, device=model.device),
        )

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> RobotSpheres:
        """Return the spheres on `device`, with the floating tables in `dtype`.

        The floating tables are `offsets` and `radii`, and `frame_ids` stay long. As
        with `Tensor.to`, a tensor already on that device in that dtype is shared, not
        copied.

        Args:
            device: The new device. None keeps the current one.
            dtype: The new floating dtype. None keeps the current one.
        """
        return RobotSpheres(
            frame_ids=self.frame_ids.to(device=device),
            offsets=self.offsets.to(device=device, dtype=dtype),
            radii=self.radii.to(device=device, dtype=dtype),
        )

    def centers(self, state: KinematicState) -> torch.Tensor:
        """Place the centre of every sphere in `WORLD`.

        Args:
            state: The frame poses that place the spheres.

        Returns:
            (B..., S, 3) sphere centres in `WORLD`.

        Raises:
            TypeError: A `state` that is not a `KinematicState`.
            DtypeMismatchError: Spheres that are not in the state's dtype. Move them
                with `to`.
            DeviceMismatchError: Spheres that are not on the state's device.
            ArgumentError: A frame id outside the frames of the state's model, on the
                CPU.
        """
        _check_attached("spheres", self.offsets, state)

        # A product-sum: a batched 3x3 matmul was 2.5x slower forward + backward.
        # Advanced indexing, not index_select, whose CUDA backward adds with atomics and
        # so is not bitwise reproducible. Reading the ids to check their range would
        # sync every call, so torch's own range error (CPU) is translated instead.
        try:
            rotation = state.frame_rotations[..., self.frame_ids, :, :]
        except IndexError as error:
            raise ArgumentError(
                "spheres.frame_ids holds a frame id "
                f"outside [0, {state.model.nframes}) of the state's model; build the "
                "spheres with RobotSpheres.from_frames(model, ...) for that model"
            ) from error

        translation = state.frame_translations[..., self.frame_ids, :]
        return translation + (rotation * self.offsets[..., None, :]).sum(-1)


def load_spheres(
    path: str | Path, model: Model
) -> tuple[RobotSpheres, list[tuple[str, str]]]:
    """Load the spheres of a sphere file, and the frame pairs it ignores.

    A sphere file is JSON. `"spheres"` maps a frame name to its spheres
    `[x, y, z, radius]`, with the centre in that frame's coordinates, finite numbers
    and a positive radius. `"ignore"` lists `[frame_a, frame_b, reason]`: the frame
    pairs to pass to `self_collision_pairs(model, spheres, ignore=...)` beyond those
    that function drops itself, each with why. Other keys are notes.

    ```python
    spheres, ignore = load_spheres(SPHERE_SETS / "panda.json", model)
    pairs = self_collision_pairs(model, spheres, ignore=ignore)  # (P, 2)
    ```

    Args:
        path: The sphere file.
        model: The model whose frames carry the spheres.

    Returns:
        The spheres on the frames of `model`, and the frame pairs that the file's
        self-collision ignores.

    Raises:
        ModelError: A file of another form.
        UnknownNameError: A frame the model lacks.
    """
    try:
        text = Path(path).read_text()
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ModelError(f"{path}: not JSON: {error}") from error

    spheres = data.get("spheres") if isinstance(data, dict) else None
    ignore = data.get("ignore", []) if isinstance(data, dict) else None
    if not (
        _sphere_table(spheres)
        and isinstance(ignore, list)
        and all(_ignore_row(row) for row in ignore)
    ):
        raise ModelError(
            f'{path}: a sphere file holds "spheres": '
            "{frame: [[x, y, z, radius], ...]} with finite numbers and positive "
            'radii, and "ignore": [[frame, frame, reason], ...]'
        )

    # The table stays inline: pyright infers its type from the parameter only there.
    robot = RobotSpheres.from_frames(
        model,
        {
            frame: [(row[:3], row[3]) for row in entries]
            for frame, entries in spheres.items()
        },
    )
    return robot, [(first, second) for first, second, _ in ignore]


def _sphere_table(spheres: object) -> TypeGuard[dict[str, list[list[float]]]]:
    """Return whether `spheres` maps frame names to lists of sphere rows.

    Each row is `[x, y, z, radius]` of finite numbers, with radius > 0.
    """
    return isinstance(spheres, dict) and all(
        isinstance(entries, list)
        and all(
            isinstance(row, list)
            and len(row) == 4
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in row
            )
            and row[3] > 0
            for row in entries
        )
        for entries in spheres.values()
    )


def _ignore_row(row: object) -> bool:
    """Return whether `row` is `[frame_a, frame_b, reason]`, three strings."""
    return (
        isinstance(row, list)
        and len(row) == 3
        and all(isinstance(value, str) for value in row)
    )


def self_collision_pairs(
    model: Model,
    spheres: RobotSpheres | RobotCapsules,
    *,
    ignore: Iterable[tuple[int | str, int | str]] | None = None,
) -> torch.Tensor:
    """List the sphere or capsule pairs that can move relative to each other.

    Excluded are spheres on the same rigid body (frames joined only by fixed joints),
    on bodies joined by one moving joint, which touch by construction, and on the frame
    pairs in `ignore`, such as links whose meshes overlap at every reachable `q`.

    Args:
        spheres: The spheres or capsules of the robot.
        ignore: Frame pairs, as frame names or frame ids in either order. Body ids
            are not accepted, since an int is read as a frame id.

    Returns:
        (P, 2) index pairs, with `i < j` in each.

    Raises:
        ArgumentError: A frame id of `spheres` or `ignore` outside [0, nframes).
        UnknownNameError: A frame name in `ignore` that the model lacks.
    """
    ignored = {
        frozenset((model.frame_id(a), model.frame_id(b))) for a, b in (ignore or ())
    }
    parents = model.parent_joint_ids

    def body(joint: int) -> int:
        # The nearest ancestor joint with coordinates. Fixed joints do not separate
        # bodies.
        while joint > 0 and model.nvs_full[joint] == 0:
            joint = parents[joint]
        return joint

    body_of = [body(joint) for joint in model.frame_parent_joint_ids]
    pairs = []
    frame_ids = spheres.frame_ids.tolist()
    if any(not 0 <= frame < model.nframes for frame in frame_ids):
        raise ArgumentError(
            f"spheres.frame_ids must lie in [0, {model.nframes}) for this model; "
            "build them with from_frames(model, ...)"
        )

    # Keep a pair unless its frames are ignored, share a rigid body, or sit on bodies
    # joined by one moving joint.
    for i, frame_i in enumerate(frame_ids):
        for j in range(i + 1, len(frame_ids)):
            body_i = body_of[frame_i]
            body_j = body_of[frame_ids[j]]
            if frozenset((frame_i, frame_ids[j])) in ignored:
                continue

            if (
                body_i != body_j
                and body(parents[body_i]) != body_j
                and body(parents[body_j]) != body_i
            ):
                pairs.append((i, j))

    pair_table = torch.tensor(pairs, dtype=torch.long, device=spheres.frame_ids.device)
    return pair_table.reshape(-1, 2)


def self_distances(
    spheres: RobotSpheres, state: KinematicState, *, pairs: torch.Tensor
) -> torch.Tensor:
    """Compute the signed distance between each pair of spheres.

    Args:
        spheres: The spheres of the robot.
        state: The frame poses that place the spheres.
        pairs: (P, 2) sphere index pairs, as `self_collision_pairs` returns them.

    Returns:
        (B..., P) signed distances.

    Raises:
        TypeError: `pairs` that is not a tensor, or a `state` that is not a
            `KinematicState`.
        ShapeError: `pairs` that is not (P, 2).
        DtypeMismatchError: `pairs` that is not long, or spheres that are not in the
            state's dtype.
        DeviceMismatchError: `pairs` that is not on the spheres' device, or spheres
            that are not on the state's device.
        ArgumentError: A frame id outside the state's model, or a sphere index outside
            the spheres, on the CPU.
    """
    check_index_tensor(
        "pairs", pairs, shape=("P", 2), device=spheres.frame_ids.device, owner="spheres"
    )
    centers = spheres.centers(state)
    first = pairs[:, 0]
    second = pairs[:, 1]

    # As in centers: torch's range error (CPU) is translated, with no per-call read of
    # the indices.
    try:
        radius_a, radius_b = spheres.radii[first], spheres.radii[second]
    except IndexError as error:
        count = spheres.radii.shape[0]
        raise ArgumentError(
            f"pairs holds a sphere index outside [0, {count}); "
            "build it with self_collision_pairs(model, spheres)"
        ) from error

    return sphere_sphere_raw(
        centers[..., first, :],
        radius_a,
        center_b=centers[..., second, :],
        radius_b=radius_b,
    )


def _check_attached(name: str, values: torch.Tensor, state: KinematicState) -> None:
    """Raise unless `values` is in the dtype and on the device of `state`.

    `values` is a sphere or capsule table. The message names the call of `to` on
    `name` that moves it.

    Raises:
        TypeError: A `state` that is not a `KinematicState`.
        DtypeMismatchError: `values` in another dtype.
        DeviceMismatchError: `values` on another device.
    """
    if not isinstance(state, KinematicState):
        raise TypeError(f"state must be a KinematicState, got {type(state).__name__}")

    dtype = state.frame_transforms.dtype
    device = state.frame_transforms.device
    if values.dtype != dtype:
        raise DtypeMismatchError(
            f"{name}.dtype={values.dtype} != state.dtype={dtype}; "
            f"pass {name}.to(dtype={dtype})"
        )
    if values.device != device:
        raise DeviceMismatchError(
            f"{name}.device={values.device} != state.device={device}; "
            f"pass {name}.to(device={device})"
        )

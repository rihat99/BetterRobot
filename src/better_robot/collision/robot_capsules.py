"""A robot approximated by capsules, and their self-collision distances.

Each capsule is rigidly attached to a frame of the robot. `RobotCapsules` stores, per
capsule, a frame id, the two end points of its segment in that frame and a radius.
Equal end points make a sphere. `self_collision_pairs` filters the pairs with the same
rules as for spheres, and `self_capsule_distances` evaluates the signed
capsule-capsule distances for the remaining pairs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import final, override

import torch

from ..exceptions import ShapeError
from ..kinematics import KinematicState
from ..lie.checks import check_index_tensor, check_tensor
from ..model.model import Model
from .distance import capsule_capsule_raw
from .robot_spheres import _check_attached


@final
@dataclass(frozen=True, kw_only=True)
class RobotCapsules:
    """C capsules, each rigidly attached to a model frame.

    Capsule `c` is every point within `radii[c]` of the segment from `starts[c]` to
    `ends[c]`, both in the coordinates of frame `frame_ids[c]`. Build it with
    `from_frames`, so that dtype and device match the model, and move it with `to`.

    ```python
    capsules = RobotCapsules.from_frames(
        model, {"left_knee_link": [((0.01, 0, 0), (0.01, 0, -0.15), 0.045)]}
    )
    # Each (B..., C, 3), in WORLD.
    starts, ends = capsules.segments(forward_kinematics(model, q))
    ```

    Attributes:
        frame_ids: (C,) long id of the frame that carries each capsule.
        starts: (C, 3) start of each segment, in its frame's coordinates.
        ends: (C, 3) end of each segment, in its frame's coordinates.
        radii: (C,) radius of each capsule.
    """

    frame_ids: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    radii: torch.Tensor

    def __post_init__(self) -> None:
        """Check the types, dtypes, devices and shapes of the four tables.

        Each capsule has one id, two end points and a radius.
        """
        check_index_tensor("frame_ids", self.frame_ids, shape=("C",))
        count = self.frame_ids.shape[0]

        check_tensor(
            "starts",
            self.starts,
            shape=(count, 3),
            device=self.frame_ids.device,
            owner="frame_ids",
        )

        for name, table, shape in (
            ("ends", self.ends, (count, 3)),
            ("radii", self.radii, (count,)),
        ):
            check_tensor(
                name,
                table,
                shape=shape,
                dtype=self.starts.dtype,
                device=self.starts.device,
                owner="starts",
            )

        # check_tensor accepts leading axes, and a capsule has a single radius.
        if self.radii.ndim != 1:
            raise ShapeError(
                f"radii must have shape ({count},), one radius per capsule, got "
                f"{tuple(self.radii.shape)}"
            )

    @override
    def __repr__(self) -> str:
        dtype = str(self.radii.dtype).removeprefix("torch.")
        return (
            f"RobotCapsules({self.frame_ids.shape[0]} capsules, {dtype}, "
            f"{self.radii.device})"
        )

    @classmethod
    def from_frames(
        cls,
        model: Model,
        capsules: Mapping[
            str | int, Sequence[tuple[Sequence[float], Sequence[float], float]]
        ],
    ) -> RobotCapsules:
        """Build capsules on the frames of `model`, in its dtype and device.

        Frames resolve as in `RobotSpheres.from_frames`.

        Args:
            capsules: `{frame name or id: [(start xyz, end xyz, radius), ...]}`.
        """
        frame_ids, starts, ends, radii = [], [], [], []
        for frame, entries in capsules.items():
            frame_id = model.frame_id(frame)
            for start, end, radius in entries:
                frame_ids.append(frame_id)
                starts.append(list(start))
                ends.append(list(end))
                radii.append(radius)

        return cls(
            frame_ids=torch.tensor(frame_ids, dtype=torch.long, device=model.device),
            starts=torch.tensor(starts, dtype=model.dtype, device=model.device).reshape(
                -1, 3
            ),
            ends=torch.tensor(ends, dtype=model.dtype, device=model.device).reshape(
                -1, 3
            ),
            radii=torch.tensor(radii, dtype=model.dtype, device=model.device),
        )

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> RobotCapsules:
        """Return the capsules on `device`, with the floating tables in `dtype`.

        The floating tables are `starts`, `ends` and `radii`, and `frame_ids` stay long.
        As with `Tensor.to`, a tensor already on that device in that dtype is shared,
        not copied.

        Args:
            device: The new device. None keeps the current one.
            dtype: The new floating dtype. None keeps the current one.
        """
        return RobotCapsules(
            frame_ids=self.frame_ids.to(device=device),
            starts=self.starts.to(device=device, dtype=dtype),
            ends=self.ends.to(device=device, dtype=dtype),
            radii=self.radii.to(device=device, dtype=dtype),
        )

    def segments(self, state: KinematicState) -> tuple[torch.Tensor, torch.Tensor]:
        """Place the end points of every capsule in `WORLD`.

        Args:
            state: The frame poses that place the capsules.

        Returns:
            (B..., C, 3) start and (B..., C, 3) end of each segment, in `WORLD`.

        Raises:
            TypeError: A `state` that is not a `KinematicState`.
            DtypeMismatchError: Capsules that are not in the state's dtype. Move them
                with `to`.
            DeviceMismatchError: Capsules that are not on the state's device.
            IndexError: A frame id outside the state's model, on the CPU. It is
                torch's own error, raised by the indexing.
        """
        _check_attached("capsules", self.starts, state)

        # Advanced indexing, as in RobotSpheres.centers: index_select's CUDA backward
        # is not bitwise reproducible.
        rotation = state.frame_rotations[..., self.frame_ids, :, :]
        translation = state.frame_translations[..., self.frame_ids, :]
        starts = translation + (rotation * self.starts[..., None, :]).sum(-1)
        ends = translation + (rotation * self.ends[..., None, :]).sum(-1)
        return starts, ends


def self_capsule_distances(
    capsules: RobotCapsules, state: KinematicState, *, pairs: torch.Tensor
) -> torch.Tensor:
    """Compute the signed distance between each pair of capsules.

    Args:
        capsules: The capsules of the robot.
        state: The frame poses that place the capsules.
        pairs: (P, 2) capsule index pairs, as `self_collision_pairs` returns them.

    Returns:
        (B..., P) signed distances.

    Raises:
        TypeError: `pairs` that is not a tensor, or a `state` that is not a
            `KinematicState`.
        ShapeError: `pairs` that is not (P, 2).
        DtypeMismatchError: `pairs` that is not long, or capsules that are not in the
            state's dtype.
        DeviceMismatchError: `pairs` that is not on the capsules' device, or capsules
            that are not on the state's device.
        IndexError: A frame id outside the state's model, or a capsule index outside
            the capsules, on the CPU. It is torch's own error, not translated to
            `ArgumentError` as in `self_distances`.
    """
    check_index_tensor(
        "pairs",
        pairs,
        shape=("P", 2),
        device=capsules.frame_ids.device,
        owner="capsules",
    )

    starts, ends = capsules.segments(state)
    first = pairs[:, 0]
    second = pairs[:, 1]
    return capsule_capsule_raw(
        starts[..., first, :],
        ends[..., first, :],
        radius_a=capsules.radii[first],
        start_b=starts[..., second, :],
        end_b=ends[..., second, :],
        radius_b=capsules.radii[second],
    )

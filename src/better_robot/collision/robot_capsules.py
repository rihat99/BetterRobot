"""A robot approximated by capsules rigidly attached to its frames, and self-collision distances between them.

``RobotCapsules`` stores, per capsule, a frame id, the two end points of its segment in that frame and a radius; equal
end points make a sphere. ``self_collision_pairs`` filters the pairs with the same rules as for spheres;
``self_capsule_distances`` evaluates the signed capsule-capsule distances for the remaining pairs.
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
    """``C`` capsules, each rigidly attached to a model frame.

    Capsule ``c`` is every point within ``radii[c]`` of the segment from ``starts[c]`` to ``ends[c]``, both in the
    coordinates of frame ``frame_ids[c]``. Shapes: ``frame_ids (C,)`` long, ``starts, ends (C, 3)``, ``radii (C,)``;
    build it with ``from_frames`` so dtype and device match the model, and move it with ``to``.

    ```python
    capsules = RobotCapsules.from_frames(model, {"left_knee_link": [((0.01, 0, 0), (0.01, 0, -0.15), 0.045)]})
    starts, ends = capsules.segments(forward_kinematics(model, q))  # (B..., C, 3) each, WORLD
    ```
    """

    frame_ids: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    radii: torch.Tensor

    def __post_init__(self) -> None:
        """Check the four tables' types, dtypes, devices and shapes (one id, two end points and a radius per capsule)."""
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
        if self.radii.ndim != 1:
            raise ShapeError(
                f"radii must have shape ({count},), one radius per capsule, got {tuple(self.radii.shape)}"
            )

    @override
    def __repr__(self) -> str:
        dtype = str(self.radii.dtype).removeprefix("torch.")
        return f"RobotCapsules({self.frame_ids.shape[0]} capsules, {dtype}, {self.radii.device})"

    @classmethod
    def from_frames(
        cls,
        model: Model,
        capsules: Mapping[
            str | int, Sequence[tuple[Sequence[float], Sequence[float], float]]
        ],
    ) -> RobotCapsules:
        """Build from ``{frame name or id: [(start xyz, end xyz, radius), ...]}``, in the model's dtype and device.

        Frames resolve as in `RobotSpheres.from_frames`.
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
        """Return the capsules on ``device``, floating ``starts``/``ends``/``radii`` in ``dtype``.

        ``frame_ids`` stay ``long``. As ``Tensor.to``, a tensor already on that device in that dtype is shared, not
        copied.
        """
        return RobotCapsules(
            frame_ids=self.frame_ids.to(device=device),
            starts=self.starts.to(device=device, dtype=dtype),
            ends=self.ends.to(device=device, dtype=dtype),
            radii=self.radii.to(device=device, dtype=dtype),
        )

    def segments(self, state: KinematicState) -> tuple[torch.Tensor, torch.Tensor]:
        """End points ``(starts, ends)``, each ``(B..., C, 3)`` in ``WORLD``, from the frame poses in ``state``.

        Raises as `RobotSpheres.centers`.
        """
        _check_attached("capsules", self.starts, state)
        # Advanced indexing, as in RobotSpheres.centers: index_select's CUDA backward is not bitwise reproducible.
        rotation = state.frame_rotations[..., self.frame_ids, :, :]
        translation = state.frame_translations[..., self.frame_ids, :]
        starts = translation + (rotation * self.starts[..., None, :]).sum(-1)
        return starts, translation + (rotation * self.ends[..., None, :]).sum(-1)


def self_capsule_distances(
    capsules: RobotCapsules, state: KinematicState, *, pairs: torch.Tensor
) -> torch.Tensor:
    """Signed distances ``(B..., P)`` between the capsule pairs ``pairs: (P, 2)`` (see ``self_collision_pairs``).

    Raises as `self_distances`.
    """
    check_index_tensor(
        "pairs",
        pairs,
        shape=("P", 2),
        device=capsules.frame_ids.device,
        owner="capsules",
    )
    starts, ends = capsules.segments(state)
    first, second = pairs[:, 0], pairs[:, 1]
    return capsule_capsule_raw(
        starts[..., first, :],
        ends[..., first, :],
        radius_a=capsules.radii[first],
        start_b=starts[..., second, :],
        end_b=ends[..., second, :],
        radius_b=capsules.radii[second],
    )

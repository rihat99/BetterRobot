"""The `SkinnedMeshLayer`: linear blend skinning on the client.

Per step only the bone poses are sent.
"""

from __future__ import annotations

from typing import Any, final, override

import numpy as np
import torch

from ...exceptions import ShapeError
from ...lie import so3
from ..layer import Bounds, Layer, as_frames, as_triangles
from ..theme import RGB, rgb_uint8

_IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)


@final
class SkinnedMeshLayer(Layer):
    """A mesh skinned by linear blend skinning on the client.

    A vertex follows `sum_j w_ij * T_j(t) * T_j(bind)^-1`. viser keeps the four
    largest weights per vertex, so `skin` does the same. Poses are xyzw (BetterRobot
    order). `bone_poses` is read at every push. The rest arrays `vertices`,
    `bind_poses` and `weights` are sent once, when the layer is built.

    Args:
        name: Name of the layer.
        vertices: (V, 3) bind-pose positions.
        faces: (F, 3) vertex indices of triangles.
        weights: (V, J) skin weights, one column per bone of `bind_poses`. For a
            `RobotVisual`'s `Skin` that is one per model joint, the universe
            included.
        bind_poses: (J, 7) world bone poses the vertices are given in.
        bone_poses: (T, J, 7) bone poses, or static (J, 7).
        color: Colour of the mesh.
        opacity: Opacity in (0, 1], where 1 is opaque.

    Raises:
        ShapeError: An array of another shape.
        ArgumentError: A face index outside the vertices, or an opacity outside
            (0, 1].
    """

    def __init__(
        self,
        name: str,
        vertices: np.ndarray,
        *,
        faces: np.ndarray,
        weights: np.ndarray,
        bind_poses: np.ndarray,
        bone_poses: np.ndarray,
        color: RGB = (0.85, 0.72, 0.62),
        opacity: float = 1.0,
    ) -> None:
        self.bone_poses = as_frames(bone_poses, 2, name="bone_poses", width=7)
        super().__init__(name, self.bone_poses.shape[0])

        self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ShapeError(
                "vertices must be (V, 3) bind-pose positions, "
                f"got {self.vertices.shape}"
            )
        self.faces = as_triangles(faces, vertices=len(self.vertices))

        self.bind_poses = np.ascontiguousarray(bind_poses, dtype=np.float32)
        if self.bind_poses.ndim != 2 or self.bind_poses.shape[1] != 7:
            raise ShapeError(
                "bind_poses must be (J, 7) world bone poses (xyzw), "
                f"got {self.bind_poses.shape}"
            )
        n_bones = self.bind_poses.shape[0]
        if self.bone_poses.shape[1:] != (n_bones, 7):
            raise ShapeError(
                f"bone_poses must be (T, J, 7) with the J = {n_bones} bones of "
                f"bind_poses, got {self.bone_poses.shape}"
            )

        if np.shape(weights) != (len(self.vertices), n_bones):
            raise ShapeError(
                f"weights must be (V, J) = ({len(self.vertices)}, {n_bones}), "
                "one column per bone of bind_poses (for a "
                "RobotVisual's Skin, per model joint, the universe included), "
                f"got {np.shape(weights)}"
            )
        self.weights = top_k_weights(np.asarray(weights, dtype=np.float32), 4)

        # For bounds without skinning: per bone, the box in its bind frame of the
        # vertices it carries at least a quarter of (each vertex's main bone always
        # does), turned with the bone at each step. A vertex is a blend of points in
        # these boxes, plus what its bones under a quarter add. `local` stays one
        # statement so that its per-vertex temporaries die with it.
        main = np.minimum(0.25, self.weights.max(axis=1, keepdims=True))
        rows, bones = np.nonzero((self.weights > 0.0) & (self.weights >= main))
        local = so3.act(
            so3.inverse(torch.from_numpy(self.bind_poses[bones, 3:])),
            torch.from_numpy(self.vertices[rows] - self.bind_poses[bones, :3]),
        ).numpy()

        # The box of each bone that carries a vertex, in the bone's bind frame.
        low = np.full((n_bones, 3), np.inf, np.float32)
        high = np.full((n_bones, 3), -np.inf, np.float32)
        np.minimum.at(low, bones, local)
        np.maximum.at(high, bones, local)
        self._carriers = np.unique(bones)  # (B,) the bones that carry a vertex
        low, high = low[self._carriers], high[self._carriers]
        # Centre and half extent, each (B, 3).
        self._boxes = ((low + high) / 2.0, (high - low) / 2.0)

        self.color = color
        self._store_opacity(opacity)
        self._mesh: Any = None

    @override
    def build(self, scene: Any, root: str) -> None:
        # viser takes the four largest weights per vertex and so needs four bones. Fewer
        # get unweighted bones at the origin, which never move.
        pad = max(0, 4 - len(self.bind_poses))
        bind = np.concatenate([self.bind_poses, np.tile(_IDENTITY_POSE, (pad, 1))])

        self._mesh = self._track(
            scene.add_mesh_skinned(
                f"{root}/mesh",
                self.vertices,
                self.faces,
                # viser's quaternions are scalar first.
                bone_wxyzs=bind[:, [6, 3, 4, 5]],
                bone_positions=bind[:, :3],
                skin_weights=np.pad(self.weights, ((0, 0), (0, pad))),
                color=rgb_uint8(self.color),
                **self._surface(),
            )
        )

    @override
    def set_step(self, step: int) -> None:
        poses = self.bone_poses[step]
        wxyz = poses[:, [6, 3, 4, 5]]

        # Padded bones stay at the origin: zip stops at the last real bone.
        for handle, rotation, pose in zip(self._mesh.bones, wxyz, poses):
            handle.wxyz = rotation
            handle.position = pose[:3]

    def set_opacity(self, opacity: float) -> None:
        """Draw the mesh at `opacity`, live and after a rebuild.

        Args:
            opacity: Opacity in (0, 1], where 1 is opaque.
        """
        self._fade(opacity)

    @override
    def bounds(self, step: int) -> Bounds | None:
        """Return a box per bone that carries vertices, without skinning a vertex.

        Each box is the box of the vertices the bone carries at least a quarter of,
        turned with the bone. It holds every vertex blended from such bones. On SMPL and
        SMPL-X under random poses it held every vertex and reached 2 to 5 cm beyond the
        skinned mesh's box in the median, 16 cm at most. It assumes that weights under a
        quarter move a vertex little, which those skins hold and another skin need not.

        Returns:
            `(lo, hi)`, each (B, 3).
        """
        poses = self.bone_poses[step, self._carriers]
        matrices = so3.to_matrix(torch.from_numpy(poses[:, 3:]))
        turn = matrices.numpy()  # (B, 3, 3)
        centre, half = self._boxes
        middle = poses[:, :3] + np.einsum("bij,bj->bi", turn, centre)
        # The half extent of the turned box along the world axes.
        reach = np.einsum("bij,bj->bi", np.abs(turn), half)
        return middle - reach, middle + reach

    def skin(self, step: int) -> np.ndarray:
        """Return the posed (V, 3) vertices of `step` by linear blend skinning.

        It runs on the CPU, in numpy.
        """
        bind = torch.from_numpy(self.bind_poses)
        posed = torch.from_numpy(self.bone_poses[step])

        # (V, J, 3) each vertex in the bind frame of each bone.
        local = torch.from_numpy(self.vertices)[:, None] - bind[None, :, :3]
        local = so3.act(so3.inverse(bind[None, :, 3:]), local)
        world = (so3.act(posed[None, :, 3:], local) + posed[None, :, :3]).numpy()
        return np.einsum("vj,vjk->vk", self.weights, world).astype(np.float32)


def top_k_weights(weights: np.ndarray, k: int) -> np.ndarray:
    """Keep the `k` largest weights per row and renormalise rows to sum to one.

    Args:
        weights: (V, J) weights.
        k: Number of weights kept per row.

    Returns:
        (V, J) weights with at most `k` nonzero entries per row.
    """
    if weights.shape[1] <= k:
        return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)

    top = np.argpartition(weights, -k, axis=1)[:, -k:]
    kept = np.zeros_like(weights)
    np.put_along_axis(kept, top, np.take_along_axis(weights, top, axis=1), axis=1)
    return kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)

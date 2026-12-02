"""Ray, sphere-brush and rectangle-marquee selection over vertices.

The module uses numpy and imports no viser. It reproduces these viser conventions
(viser 1.1.1):

- A pointer's `screen_pos`, `screen_min` and `screen_max` are image coordinates in
  [0, 1], with (0, 0) top left.
- The camera frame follows OpenCV: it looks along +z, its up is -y and its right +x.
- `fov` is the vertical field of view in radians, and `aspect` is width over height.

Rays, centres and cameras are in the world. Vertices are too, unless a (7,) `pose`
gives the world pose of the frame they are in. A layer's arrays under a tag placed by
`Viewer.set_pose` are picked with `pose=viewer.pose(tag)`.
"""

from __future__ import annotations

import math
from dataclasses import KW_ONLY, dataclass
from typing import Any, final, override

import numpy as np
import torch

from ...exceptions import ShapeError
from ...lie import se3, so3


@final
@dataclass(frozen=True)
class CameraFrustum:
    """A browser's camera as picking needs it.

    It projects world points the way viser's client does.

    Attributes:
        pose: (7,) camera-to-world pose [x, y, z, qx, qy, qz, qw], with OpenCV axes
            (+z forward, +x right, +y down).
        fov: Vertical field of view in radians.
        aspect: Width of the view over its height.

    Raises:
        ShapeError: A `pose` that is not (7,).
    """

    pose: np.ndarray
    _: KW_ONLY
    fov: float
    aspect: float

    def __post_init__(self) -> None:
        """Raise `ShapeError` unless `pose` is (7,)."""
        if np.shape(self.pose) != (7,):
            raise ShapeError(
                "pose must be (7,) = [x, y, z, qx, qy, qz, qw], "
                f"got {np.shape(self.pose)}"
            )

    @override
    def __repr__(self) -> str:
        pose_array = np.asarray(self.pose, dtype=np.float64)
        pose = np.round(pose_array, 3).tolist()
        return (
            f"CameraFrustum(pose={pose}, fov={self.fov:.3f}, aspect={self.aspect:.3f})"
        )

    @classmethod
    def from_camera(cls, camera: Any) -> CameraFrustum:
        """Return the frustum of a viser camera as it is now.

        viser's scalar-first `wxyz` is reordered into the pose's [qx, qy, qz, qw].

        Args:
            camera: A `viser.CameraHandle`, such as `client.camera`.
        """
        wxyz = np.asarray(camera.wxyz, dtype=np.float64)
        position = np.asarray(camera.position, dtype=np.float64)
        return cls(
            np.concatenate([position, wxyz[[1, 2, 3, 0]]]),
            fov=float(camera.fov),
            aspect=float(camera.aspect),
        )


def _world(vertices: np.ndarray, pose: np.ndarray | None) -> np.ndarray:
    """Return vertices in the world.

    Args:
        vertices: (V, 3) vertices, in the world for `pose=None`, else in the frame
            that `pose` places.
        pose: (7,) world pose of the vertices' frame, or None.

    Raises:
        ShapeError: A `pose` that is not (7,) or None.
    """
    if pose is None:
        return vertices

    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,):
        raise ShapeError(
            f"pose must be (7,) = [x, y, z, qx, qy, qz, qw] or None, got {pose.shape}"
        )

    pose_tensor = torch.from_numpy(pose)
    points = torch.from_numpy(np.asarray(vertices, dtype=np.float64))
    return se3.act(pose_tensor, points).numpy()


def ray_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    *,
    vertices: np.ndarray,
    faces: np.ndarray,
    pose: np.ndarray | None = None,
) -> tuple[np.ndarray, int] | None:
    """Find where a ray first meets a triangle of a mesh, from either side.

    The test is Möller–Trumbore's.

    Args:
        origin: (3,) start of the ray.
        direction: (3,) direction of the ray.
        vertices: (V, 3) mesh vertices.
        faces: (F, 3) triangles, as vertex indices.
        pose: (7,) pose that places vertices given in a tag's frame, or None.

    Returns:
        `(point, face)`: the (3,) world point where the ray first meets a triangle,
        and that triangle's index. None when the ray meets none ahead of `origin`.
    """
    origin = np.asarray(origin, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    vertices = np.asarray(_world(vertices, pose), dtype=np.float64)

    v0 = vertices[faces[:, 0]]
    edge1 = vertices[faces[:, 1]] - v0
    edge2 = vertices[faces[:, 2]] - v0
    pvec = np.cross(direction, edge2)
    det = (edge1 * pvec).sum(-1)

    # det is |direction| |edge1| |edge2| times two sines (ray to plane, corner
    # angle), so the floor scales with it: an absolute floor of 1e-8 dropped every
    # triangle with edges under 1e-4 m. "<=" still drops a zero-area triangle.
    scale = (
        np.linalg.norm(direction)
        * np.linalg.norm(edge1, axis=-1)
        * np.linalg.norm(edge2, axis=-1)
    )
    parallel = np.abs(det) <= 1e-8 * scale
    inv_det = 1.0 / np.where(parallel, 1.0, det)

    # Barycentric coordinates u, v of the hit and its ray parameter t.
    tvec = origin - v0
    u = (tvec * pvec).sum(-1) * inv_det
    qvec = np.cross(tvec, edge1)
    v = (direction * qvec).sum(-1) * inv_det
    t = (edge2 * qvec).sum(-1) * inv_det

    tol = 1e-6
    valid = ~parallel & (u >= -tol) & (v >= -tol) & (u + v <= 1.0 + tol) & (t > 1e-8)
    if not valid.any():
        return None
    face = int(np.argmin(np.where(valid, t, np.inf)))
    return origin + t[face] * direction, face


def nearest_on_ray(
    points: np.ndarray,
    origin: np.ndarray,
    *,
    direction: np.ndarray,
    radius: float,
    pose: np.ndarray | None = None,
) -> int | None:
    """Pick the point near a ray that lies nearest the ray's origin.

    Points behind the origin are ignored.

    Args:
        points: (N, 3) candidate points.
        origin: (3,) start of the ray.
        direction: (3,) direction of the ray; it need not be unit length.
        radius: Largest distance of a picked point from the ray.
        pose: (7,) pose that places points given in a tag's frame, or None.

    Returns:
        The index of the point within `radius` of the ray that lies nearest `origin`
        along it, or None.
    """
    points = _world(points, pose)
    direction = direction / np.linalg.norm(direction)
    along = (points - origin) @ direction
    distance = np.linalg.norm(points - origin - along[:, None] * direction, axis=-1)
    hits = np.flatnonzero((distance <= radius) & (along > 0))
    return None if hits.size == 0 else int(hits[np.argmin(along[hits])])


def vertices_in_sphere(
    vertices: np.ndarray,
    center: np.ndarray,
    *,
    radius: float,
    pose: np.ndarray | None = None,
) -> np.ndarray:
    """Select the vertices within a radius of a centre.

    Args:
        vertices: (V, 3) vertices.
        center: (3,) centre of the sphere.
        radius: Radius of the sphere.
        pose: (7,) pose that places vertices given in a tag's frame, or None.

    Returns:
        (K,) indices of the vertices within `radius` of `center`.
    """
    world = np.asarray(_world(vertices, pose))
    distance_squared = ((world - np.asarray(center)) ** 2).sum(-1)
    return np.nonzero(distance_squared <= radius * radius)[0]


def vertices_in_rect(
    vertices: np.ndarray,
    camera: CameraFrustum,
    *,
    rect_min: np.ndarray,
    rect_max: np.ndarray,
    pose: np.ndarray | None = None,
) -> np.ndarray:
    """Select the vertices in front of a camera that project into a rectangle.

    The rectangle is in screen coordinates, as viser's box selection gives it.

    Args:
        vertices: (V, 3) vertices.
        rect_min: (2,) one corner, in [0, 1] with the origin top left.
        rect_max: (2,) the opposite corner. The two corners may come in either order.
        pose: (7,) pose that places vertices given in a tag's frame, or None.

    Returns:
        (K,) indices of the vertices inside the rectangle.
    """
    lower = np.minimum(rect_min, rect_max)
    upper = np.maximum(rect_min, rect_max)
    screen, depth = project(vertices, camera, pose=pose)
    inside = (depth > 0) & (screen >= lower).all(-1) & (screen <= upper).all(-1)
    return np.nonzero(inside)[0]


def project(
    vertices: np.ndarray, camera: CameraFrustum, *, pose: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Project points onto the screen of a camera.

    Args:
        vertices: (V, 3) points, in the world unless `pose` is given.
        pose: (7,) pose that places vertices given in a tag's frame, or None.

    Returns:
        `(screen, depth)`: (V, 2) screen coordinates in [0, 1] with (0, 0) top left,
        as viser's pointer events give them, and (V,) distance along the camera's +z,
        positive in front of it.
    """
    # Rotate the points into the camera frame.
    view = np.asarray(camera.pose, dtype=np.float64)
    xyzw = view[3:] / max(float(np.linalg.norm(view[3:])), 1e-8)
    points = np.asarray(_world(vertices, pose), dtype=np.float64)
    world = torch.from_numpy(points - view[:3])
    world_to_camera = so3.inverse(torch.from_numpy(xyzw))
    camera_space = so3.act(world_to_camera, world).numpy()

    # Perspective divide into [-1, 1], then into screen coordinates in [0, 1]. A
    # point at or behind the camera divides by 1, and its depth marks it.
    depth = camera_space[..., 2]
    safe_depth = np.where(depth > 0, depth, 1.0)
    tan_half = math.tan(camera.fov / 2.0)
    ndc_x = camera_space[..., 0] / safe_depth / (tan_half * camera.aspect)
    ndc_y = camera_space[..., 1] / safe_depth / tan_half
    return np.stack([0.5 + 0.5 * ndc_x, 0.5 + 0.5 * ndc_y], axis=-1), depth

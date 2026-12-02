"""Interactive and offline viewing of robots, bodies and data clips.

The viewer is built on viser. A `Viewer` runs a viser server (`http://127.0.0.1:8080`
by default) and holds `Layer`s under tags. A tag is toggled, placed (a pose) and
removed as one unit. Every layer is fed preloaded numpy arrays with a leading time axis
(T, ...), and static input counts as T = 1. A layer keeps its arrays as float32
attributes (`layer.points`), the input itself when it already is C-contiguous float32.

One `Timeline` drives all layers:

- `show(k)` pushes frame `k`.
- `layer.redraw()` pushes one layer again after its arrays were edited in place.
- `serve()` plays by wall clock until interrupted.
- `save(path)` writes a `.viser` recording for viser's static web client.
- `record(path)` draws the live scene in a headless Chromium into a video (`.mp4` or
  `.webm`) or a still (`.png`).

The `Sidebar` holds the controls in ordered sections, and one `Theme` sets the colours
and the backdrop. These layers draw data: `PointsLayer` (a list of arrays is a cloud
whose size changes), `LinesLayer`, `ArrowsLayer`, `MeshLayer` (one colour or one per
vertex) and `CameraLayer` (a frustum from the intrinsics `K`).

A robot is one layer, `RobotVisual(model, q)`. It runs forward kinematics over a (nq,)
`q` or a (T, nq) clip. It shows the robot as its `"meshes"` (a `Geometry` from
`io.load_geometry`, or a `Skin`), or as a `"minimal"` or `"medium"` skeleton laid out
by a `SkeletonRecipe` (`MINIMAL`, `MEDIUM`). It adds a collision overlay and frame
triads. The style switches while the viewer runs, and `update(q)` shows new
configurations. `load_meshes(geometry, root=)` gives a geometry's shapes as arrays
(`MeshSpec`) to code without a viewer.

`viewer.tools` adds a draggable `PoseGizmo` and numpy picking (`ray_hit`,
`vertices_in_sphere`, `vertices_in_rect`). `LIGHT` and `DARK` are the built-in `Theme`s.
`Theme(up="+y")` sets the up axis of the browser scene and of the `record` camera.
viser is imported only when a `Viewer` is created.

```python
import numpy as np
from better_robot.viewer import PointsLayer, Viewer

viewer = Viewer()
# T = 100 frames of 50 points
viewer.add(PointsLayer("cloud", np.random.rand(100, 50, 3)))
viewer.serve()  # plays and blocks until Ctrl-C
```
"""

from __future__ import annotations

from .layer import Layer
from .layers.arrows import ArrowsLayer
from .layers.camera import CameraLayer
from .layers.frames import FramesLayer
from .layers.ground import GroundLayer
from .layers.image import ImagePanel
from .layers.lines import LinesLayer
from .layers.mesh import MeshLayer, MeshSpec, RigidMeshLayer, SpheresLayer
from .layers.plot import PlotPanel
from .layers.points import PointsLayer
from .layers.skinned import SkinnedMeshLayer
from .robot import RobotVisual, Skin, load_meshes
from .sidebar import Sidebar
from .skeleton import MEDIUM, MINIMAL, SkeletonRecipe
from .theme import DARK, LIGHT, Theme
from .timeline import Timeline
from .viewer import Viewer
from . import tools

__all__ = [
    "DARK",
    "LIGHT",
    "MEDIUM",
    "MINIMAL",
    "ArrowsLayer",
    "CameraLayer",
    "FramesLayer",
    "GroundLayer",
    "ImagePanel",
    "Layer",
    "LinesLayer",
    "MeshLayer",
    "MeshSpec",
    "PlotPanel",
    "PointsLayer",
    "RigidMeshLayer",
    "RobotVisual",
    "Sidebar",
    "SkeletonRecipe",
    "Skin",
    "SkinnedMeshLayer",
    "SpheresLayer",
    "Theme",
    "Timeline",
    "Viewer",
    "load_meshes",
    "tools",
]

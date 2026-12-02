"""The matrix frame changes of the world-frame core agree with `spatial`.

This is principle 1.9. `src/better_robot/dynamics/_world.py` keeps matrix copies of
the frame changes for speed: `WorldKinematics.to_joint_frames`, `to_world_force` and
`world_inertias`. Oracle: `spatial.transform_motion`, `spatial.transform_force` and
`spatial.transform_inertia` with quaternion poses. Each joint's pose is taken about the
state's reference `origin` as the copies use it.
"""

from __future__ import annotations

import pytest
import torch

import better_robot as br
from better_robot import kinematics, spatial
from better_robot.dynamics._world import world_kinematics
from better_robot.lie import se3, so3
from tests.support.robots import panda_urdf

TOLERANCE = 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_matrix_frame_changes_match_spatial(seed: int) -> None:
    """The matrix copies move twists, wrenches and inertias as `spatial` does."""
    model = br.load(panda_urdf(), dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    q = torch.stack([model.random_configuration(generator=generator) for _ in range(3)])
    kin = world_kinematics(model, kinematics.forward_kinematics(model, q))

    # The (N, njoints, 7) poses about the origin.
    poses = torch.cat((kin.translations, so3.from_matrix(kin.rotations)), dim=-1)
    twists = torch.randn(*poses.shape[:-1], 6, generator=generator, dtype=torch.float64)
    wrenches = torch.randn(
        *poses.shape[:-1], 6, generator=generator, dtype=torch.float64
    )

    joint_twists = kin.to_joint_frames(twists)
    oracle_twists = spatial.transform_motion(se3.inverse(poses), twists)
    motion_error = float((joint_twists - oracle_twists).abs().max())

    world_wrenches = kin.to_world_force(wrenches).mT
    oracle_wrenches = spatial.transform_force(poses, wrenches)
    force_error = float((world_wrenches - oracle_wrenches).abs().max())

    oracle_inertias = spatial.inertia_matrix(
        spatial.transform_inertia(poses, model.body_inertias)
    )
    world_inertias = kin.world_inertias()
    inertia_error = float((world_inertias - oracle_inertias).abs().max())

    assert motion_error <= TOLERANCE, (
        "twist to joint frames vs spatial.transform_motion"
    )
    assert force_error <= TOLERANCE, "wrench to world vs spatial.transform_force"
    assert inertia_error <= TOLERANCE, "world inertias vs spatial.transform_inertia"

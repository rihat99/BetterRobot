"""Generate `fk_reference.npz`, the frozen FK regression oracle.

Captures forward-kinematics output of the Panda and G1 (free-flyer) robots at fixed
seeds in fp64. Run this once when the oracle needs to be bumped (after a deliberate
algorithmic change). The result is committed to git as `fk_reference.npz` and read by
`tests.kinematics.test_fk_regression`.

Re-running this script with the same seed and pinned versions must reproduce the
numerical arrays. Archive bytes and the `generated_at` metadata may differ between
runs.

Run from the repository root (`tests.support` must import):

    PYTHONPATH=. uv run python tests/kinematics/_generate_fk_reference.py
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import torch

import better_robot as br
from tests.support.robots import g1_urdf, panda_without_mimic

ORACLE_VERSION = "5"
GENERATION_SEED = 0
GENERATED_WITH = "better_robot.forward_kinematics"
N_CONFIGS = 32  # keep small — < 200 KB total


def _g1() -> br.Model:
    """Load G1 in float64 with a free-flyer root."""
    return br.load(g1_urdf(), root_joint=br.model.JointFreeFlyer(), dtype=torch.float64)


# The robots of the oracle, by the prefix of their arrays. The Panda keeps its two
# finger coordinates independent, because the oracle predates reduced mimic
# coordinates.
ROBOTS = {"panda": panda_without_mimic, "g1": _g1}


def _sample_qs(model, n: int, *, seed: int) -> torch.Tensor:
    """Sample (n, nq) float64 configurations from `seed`.

    A free-flyer base gets a position in [-0.2, 0.2] and a unit quaternion, and the
    joints lie in [-0.3, 0.3].
    """
    rng = torch.Generator().manual_seed(seed)
    nq = model.nq
    out = torch.zeros(n, nq, dtype=torch.float64)
    free_flyer = (
        isinstance(model.joints[1], br.model.JointFreeFlyer)
        if model.njoints > 1
        else False
    )

    if free_flyer:
        out[:, 0:3] = (torch.rand(n, 3, generator=rng, dtype=torch.float64) - 0.5) * 0.4
        quats = torch.randn(n, 4, generator=rng, dtype=torch.float64)
        out[:, 3:7] = quats / quats.norm(dim=-1, keepdim=True)
        joint_offset = 7
    else:
        joint_offset = 0

    if nq > joint_offset:
        out[:, joint_offset:] = (
            torch.rand(n, nq - joint_offset, generator=rng, dtype=torch.float64) - 0.5
        ) * 0.6
    return out


def main() -> None:
    """Write the oracle to `fk_reference.npz` beside this script."""
    out_path = Path(__file__).parent / "fk_reference.npz"
    payload: dict[str, np.ndarray] = {}

    for name, build_fn in ROBOTS.items():
        model = build_fn()
        qs = _sample_qs(model, N_CONFIGS, seed=GENERATION_SEED)
        joint_poses = []
        frame_poses = []
        for i in range(N_CONFIGS):
            state = br.forward_kinematics(model, qs[i])
            joint_pose = state.joint_poses.detach().cpu().numpy()
            joint_poses.append(joint_pose)
            frame_pose = state.frame_poses.detach().cpu().numpy()
            frame_poses.append(frame_pose)

        payload[f"{name}_q"] = qs.numpy()
        payload[f"{name}_joint_pose_world"] = np.stack(joint_poses)
        payload[f"{name}_frame_pose_world"] = np.stack(frame_poses)

    payload["meta"] = np.array(
        [
            f"oracle_version={ORACLE_VERSION}",
            f"generation_seed={GENERATION_SEED}",
            f"generated_with={GENERATED_WITH}",
            "fk_dtype=float64",
            f"generated_at={_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%d')}",
        ]
    )

    np.savez_compressed(out_path, **payload)
    size_kb = out_path.stat().st_size / 1024
    print(  # noqa: T201 - the generator script's report
        f"wrote {out_path.name} ({size_kb:.1f} KB)"
    )


if __name__ == "__main__":
    main()

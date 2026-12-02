"""The public API equals its snapshot, `tests/contract/public_api.json`.

The snapshot tracks every path of the `__all__` tree with its kind and signature
(`better_robot.testing.public_api`). A change to the public surface is then a reviewed
edit of the snapshot, never a side effect. After an intended change, the command
`uv run python -m better_robot.testing.api_snapshot` with the arguments
`better_robot tests/contract/public_api.json --check` lists it. With `--write` in
place of `--check` it records the change, and the commit message says it.
"""

from __future__ import annotations

from pathlib import Path

from better_robot.testing import snapshot_differences

SNAPSHOT = Path(__file__).resolve().parent / "public_api.json"


def test_public_api_matches_the_snapshot() -> None:
    """The public API has no difference from the tracked snapshot.

    A path added, removed or with a changed signature fails until the snapshot
    records it.
    """
    changed = snapshot_differences("better_robot", SNAPSHOT)
    assert not changed, (
        "the public API differs from tests/contract/public_api.json; review it with "
        "`uv run python -m better_robot.testing.api_snapshot better_robot "
        "tests/contract/public_api.json --check`, then record it with "
        "`--write`:\n  " + "\n  ".join(changed)
    )

"""Tree queries on a model.

The queries return the subtree below a joint and the support chain above it. They read
the `parent_joint_ids` tuple of a `Model`. Joint 0 is always the universe root
(`parent_joint_ids[0] == -1`) and every parent precedes its child
(`parent_joint_ids[i] < i`), so the joint order itself is topological.
"""

from __future__ import annotations

from ..model.model import Model


def build_subtrees(parent_joint_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Return the joint ids of the subtree rooted at each joint.

    `subtrees[i]` holds `i` itself and every joint below it, in topological order.

    Args:
        parent_joint_ids: Parent joint of each joint, -1 for the root.

    Returns:
        The subtree of each joint, as a tuple of joint ids.
    """
    n = len(parent_joint_ids)
    children: list[list[int]] = [[] for _ in range(n)]
    for j, p in enumerate(parent_joint_ids):
        if p >= 0:
            children[p].append(j)

    # Children have larger ids, so in reverse joint order every child's subtree is
    # ready before its parent's.
    result: list[tuple[int, ...]] = [() for _ in range(n)]
    for j in reversed(range(n)):
        subtree = [j]
        for child in children[j]:
            subtree.extend(result[child])
        result[j] = tuple(subtree)
    return tuple(result)


def build_supports(parent_joint_ids: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Return the chain from joint 0 down to each joint, both ends included.

    Args:
        parent_joint_ids: Parent joint of each joint, -1 for the root.

    Returns:
        The support chain of each joint, as a tuple of joint ids.
    """
    result: list[tuple[int, ...]] = []
    for j, p in enumerate(parent_joint_ids):
        result.append((j,) if p < 0 else result[p] + (j,))
    return tuple(result)


def subtree(model: Model, *, joint: int | str) -> tuple[int, ...]:
    """Return the ids of `joint` and every joint below it, parents first.

    Args:
        joint: Name or id of the subtree's root joint.

    Raises:
        UnknownNameError: A name the model lacks.
        ArgumentError: An id out of range.
    """
    return build_subtrees(model.parent_joint_ids)[model.joint_id(joint)]


def support(model: Model, *, joint: int | str) -> tuple[int, ...]:
    """Return the ids of the joints from the universe down to `joint`.

    Both ends are included.

    Args:
        joint: Name or id of the last joint of the chain.

    Raises:
        UnknownNameError: A name the model lacks.
        ArgumentError: An id out of range.
    """
    return build_supports(model.parent_joint_ids)[model.joint_id(joint)]


__all__ = ["build_subtrees", "build_supports", "subtree", "support"]

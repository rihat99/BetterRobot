"""Every public function taking `(model, state)` checks the state's model.

The state must belong to the model (contract 06, C-STATE-6). Another structure raises
`ModelError`, another dtype or device the mismatch error, never wrong numbers or a raw
torch error. The functions are found from the packages' `__all__`.
"""

from __future__ import annotations

import copy
import inspect

import pytest
import torch

from better_robot import collision, dynamics, kinematics
from better_robot.exceptions import DtypeMismatchError, ModelError, ShapeError
from tests.support.robots import two_link_arm

from ._public_ops import build_case

PACKAGES = (kinematics, dynamics, collision)


def _takes_model_and_state(function: object) -> bool:
    """Return whether `function` is a function that takes `model, state` first."""
    if not inspect.isfunction(function):
        return False
    return list(inspect.signature(function).parameters)[:2] == ["model", "state"]


STATE_FUNCTIONS = sorted(
    name
    for package in PACKAGES
    for name in package.__all__
    if _takes_model_and_state(getattr(package, name))
)


@pytest.mark.parametrize("name", STATE_FUNCTIONS)
def test_state_of_another_model_is_rejected(name: str) -> None:
    """The call rejects another structure, another dtype and a bare `q`."""
    function, (model, state), kwargs = build_case(
        name, torch.float64, torch.device("cpu")
    )

    # The same robot with new values is fine.
    rescaled = model.with_values(armature=model.armature + 0.1)
    function(rescaled, state, **kwargs)

    with pytest.raises(ModelError, match="whose structure differs"):
        function(
            two_link_arm(torch.float64, axes=((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))),
            state,
            **kwargs,
        )
    with pytest.raises(
        DtypeMismatchError,
        match=r"state\.dtype=torch\.float64 != model\.dtype=torch\.float32",
    ):
        function(model.to(dtype=torch.float32), state, **kwargs)
    with pytest.raises(TypeError, match="state must be a KinematicState"):
        function(model, state.q, **kwargs)


@pytest.mark.parametrize("name", STATE_FUNCTIONS)
def test_state_of_a_copy_with_other_placements_or_a_wider_value_batch_is_rejected(
    name: str,
) -> None:
    """The call rejects other placements, a wider value batch and a deepcopy.

    The state's poses come from its model's placements: a copy with other placements
    would read stale poses, and a value batch wider than the state's has no state row
    to pair with.
    """
    function, (model, state), kwargs = build_case(
        name, torch.float64, torch.device("cpu")
    )

    for field in ("joint_placements", "frame_placements"):
        moved = getattr(model, field).clone()
        moved[..., -1, 0] += 5.0
        with pytest.raises(ModelError, match=f"other {field}"):
            function(model.with_values(**{field: moved}), state, **kwargs)

    with pytest.raises(ShapeError, match=r"does not broadcast to the state batch \(\)"):
        function(
            model.with_values(body_inertias=model.body_inertias.expand(2, -1, -1)),
            state,
            **kwargs,
        )

    # A deepcopy holds equal placements in tensors of its own. The message names that
    # cause and the fix.
    with pytest.raises(
        ModelError,
        match=r"after copy\.deepcopy, .* recompute the state with forward_kinematics",
    ):
        function(copy.deepcopy(model), state, **kwargs)

"""C-TENS-1/2: public ops keep the dtype and device, and batch per element.

Public kinematics, dynamics, Lie and spatial ops preserve the input dtype and device.
The robot passes refuse a tensor input in another dtype than the model's (no silent
promotion). Leading batch axes `(2,)` and `(3, 1)` give each element the result it has
alone. The entry points are every public function of those packages (`_public_ops`),
less the reasoned `NOT_DRIVEN` ones.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import pytest
import torch

from better_robot import spatial
from better_robot.exceptions import DtypeMismatchError
from better_robot.kinematics import KinematicState, forward_kinematics
from better_robot.model import Model
from tests.support.cases import failures

from ._public_ops import (
    CASE_NAMES,
    NOT_DRIVEN,
    PUBLIC_FUNCTIONS,
    build_case,
    tensors_of,
)

BATCHES = ((2,), (3, 1))


def _tensor_inputs(args: tuple, kwargs: dict) -> list[tuple[str | int, torch.Tensor]]:
    """List the plain tensor arguments after the model.

    The state is a record, not an input tensor, so it is not listed.

    Returns:
        `(index or keyword, tensor)` of each plain tensor argument.
    """
    positional = [
        (index, value)
        for index, value in enumerate(args)
        if isinstance(value, torch.Tensor)
    ]

    return positional + [
        (name, value)
        for name, value in kwargs.items()
        if isinstance(value, torch.Tensor)
    ]


ROBOT_CASES_WITH_TENSOR_INPUTS = tuple(
    name
    for name in CASE_NAMES
    if "." not in name
    and _tensor_inputs(*build_case(name, torch.float64, torch.device("cpu"))[1:])
)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_output_matches_input_dtype_and_device(name: str) -> None:
    """Every output keeps the input dtype and device.

    In float32 and in float64.
    """
    device = torch.device("cpu")

    def check(dtype: torch.dtype) -> None:
        fn, args, kwargs = build_case(name, dtype, device)
        outputs = tensors_of(fn(*args, **kwargs))
        assert outputs, f"{name} returned no tensors"
        for output in outputs:
            assert output.dtype == dtype, f"{name}: {output.dtype} != {dtype}"
            assert output.device == device, f"{name}: {output.device} != {device}"

    failed = failures(check, (torch.float32, torch.float64))
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("name", ROBOT_CASES_WITH_TENSOR_INPUTS)
def test_tensor_input_in_another_dtype_raises(name: str) -> None:
    """Each tensor input in float32 raises against a float64 model."""
    fn, args, kwargs = build_case(name, torch.float64, torch.device("cpu"))
    for key, value in _tensor_inputs(args, kwargs):
        cast_args, cast_kwargs = list(args), dict(kwargs)
        if isinstance(key, int):
            cast_args[key] = value.float()
        else:
            cast_kwargs[key] = value.float()
        with pytest.raises(DtypeMismatchError):
            fn(*cast_args, **cast_kwargs)


def test_the_cases_cover_every_public_function() -> None:
    """Each public function in scope has a case or a reason it has none.

    The functions in scope are the public kinematics, dynamics, lie and spatial ones.
    """
    assert sorted(CASE_NAMES) == sorted(PUBLIC_FUNCTIONS.keys() - NOT_DRIVEN.keys())
    assert NOT_DRIVEN.keys() <= PUBLIC_FUNCTIONS.keys()


def test_the_cases_inertia_is_a_body_in_every_variant() -> None:
    """The cases' inertia matrix is positive definite in every variant.

    The cases' inertia `[m, c, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` is a body's: its 6x6
    matrix is positive definite in every variant. Written in another order, it read
    Iyy = Izz = 0 with products of inertia 0.03 and 0.04.
    """
    for variant in range(3):
        _, (inertia,), _ = build_case(
            "spatial.inertia_matrix",
            torch.float64,
            torch.device("cpu"),
            variant=variant,
        )

        assert bool(
            (torch.linalg.eigvalsh(spatial.inertia_matrix(inertia)) > 0).all()
        ), inertia


def _stacked(values: list[Any], batch: tuple[int, ...], model: Model | None) -> Any:
    """Build one argument for a batch of variants.

    Floating tensors are stacked to `(*batch, *event)`, and a state is recomputed from
    its stacked configuration. Anything else (the model, ids, an integer table) is the
    first variant's.
    """
    first = values[0]
    if isinstance(first, torch.Tensor) and first.is_floating_point():
        return torch.stack(values).reshape(*batch, *first.shape)
    if isinstance(first, KinematicState):
        stacked_q = torch.stack([value.q for value in values])
        return forward_kinematics(model, stacked_q.reshape(*batch, *first.q.shape))
    return first


def _check_batch(name: str, batch: tuple[int, ...]) -> None:
    """Check that each element of a batched call equals its call alone."""
    variants = [
        build_case(name, torch.float64, torch.device("cpu"), variant=k)
        for k in range(math.prod(batch))
    ]
    fn, args, kwargs = variants[0]
    model = args[0] if isinstance(args[0], Model) else None

    # Stack the arguments of every variant into one batched call.
    batched_args = [
        _stacked([case[1][i] for case in variants], batch, model)
        for i in range(len(args))
    ]
    batched_kwargs = {
        key: _stacked([case[2][key] for case in variants], batch, model)
        for key in kwargs
    }
    results = tensors_of(fn(*batched_args, **batched_kwargs))

    # Compare each element of the batched results with the call of its variant alone.
    for k, (_, element_args, element_kwargs) in enumerate(variants):
        index = tuple(int(i) for i in torch.unravel_index(torch.tensor(k), batch))
        expected = tensors_of(fn(*element_args, **element_kwargs))
        assert len(results) == len(expected), name

        for result, alone in zip(results, expected, strict=True):
            assert result.shape == (*batch, *alone.shape), (
                f"{name}: {tuple(result.shape)} for {batch} + {alone.shape}"
            )
            torch.testing.assert_close(
                result[index],
                alone,
                msg=f"{name}: element {index} differs from its call alone",
            )


@pytest.mark.parametrize("name", CASE_NAMES)
def test_leading_batch_axes_give_each_element_its_own_result(name: str) -> None:
    """C-TENS-2: each element of a batched call equals its call alone.

    Inputs `(*batch, n)` give results `(*batch, ...)` whose every element equals the
    `(n,)` call, for each batch of `BATCHES`.
    """
    failed = failures(partial(_check_batch, name), BATCHES)
    assert not failed, "\n".join(failed)

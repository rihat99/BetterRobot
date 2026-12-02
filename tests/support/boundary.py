"""The one boundary checker of the tensor functions.

It applies the rule of C-ERR-1 as `better_robot.lie.checks` does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest
import torch

from better_robot.exceptions import DeviceMismatchError, DtypeMismatchError, ShapeError


def check_boundary(
    function: Callable[..., object],
    shapes: Mapping[str, tuple[int, ...]],
    **inputs: object,
) -> None:
    """Assert that `function` rejects a bad version of each tensor parameter.

    Each rejection must raise the typed error that names the parameter. The valid call
    passes `torch.zeros(2, *shape)` (float32, batch (2,)) for each parameter of
    `shapes`, and `inputs` for the other parameters or in place of one, every argument
    by keyword. One at a time, each tensor becomes an int64 tensor. With a trailing
    shape it also becomes a list, and a tensor with one entry too many on its last axis.
    After the first parameter it also becomes a float64 tensor, a meta tensor and a
    tensor with batch (3,).

    Args:
        function: The tensor function under test.
        shapes: Each floating tensor parameter, in the order the function checks them,
            to its trailing shape. An empty shape `()` takes any shape. The first
            parameter is the one the others must match in dtype, device and batch axes.
        **inputs: The other parameters, or a value in place of one tensor parameter.
    """
    valid = {name: torch.zeros(2, *shape) for name, shape in shapes.items()} | inputs
    function(**valid)

    reference = next(iter(shapes))
    for index, (name, shape) in enumerate(shapes.items()):
        good = valid[name]
        assert isinstance(good, torch.Tensor)
        bad_inputs = [
            (
                good.long(),
                DtypeMismatchError,
                rf"{name}\.dtype=torch\.int64 is not float32 or float64",
            )
        ]

        # A wrong type and a wrong trailing size, for a parameter with a trailing shape.
        if shape:
            sizes = ", ".join(map(str, shape))
            bad_inputs += [
                (
                    good.tolist(),
                    TypeError,
                    rf"{name} must be a torch\.Tensor, got list",
                ),
                (
                    torch.zeros(*good.shape[:-1], good.shape[-1] + 1),
                    ShapeError,
                    rf"{name} must have shape \(\.\.\., {sizes}\), got",
                ),
            ]

        # A mismatch with the first parameter, for every later one.
        if index:
            bad_inputs += [
                (
                    good.double(),
                    DtypeMismatchError,
                    rf"{name}\.dtype=torch\.float64 != "
                    rf"{reference}\.dtype=torch\.float32",
                ),
                (
                    good.to("meta"),
                    DeviceMismatchError,
                    rf"{name}\.device=meta != {reference}\.device=cpu; "
                    rf"pass {name}\.to\(cpu\)",
                ),
                (
                    torch.zeros(3, *shape),
                    ShapeError,
                    rf"{reference} has batch axes \(2,\) and {name} \(3,\), "
                    rf"which do not broadcast",
                ),
            ]

        for bad, error, match in bad_inputs:
            with pytest.raises(error, match=match):
                function(**{**valid, name: bad})

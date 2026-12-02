"""The one input validator of the library (contract 06, C-ERR-1).

The boundaries of `lie`, `spatial`, `model`, `kinematics`, `dynamics`, `collision`,
`io` and `terms` call it. It reads types, shapes, dtypes and devices, never tensor
values. It is public, so that a library built on BetterRobot checks its inputs with the
same rules and messages instead of a copy. `check_tensors` and `broadcast_batch` serve
the library's own boundaries and stay out of `__all__`.
"""

from __future__ import annotations

import torch

from ..exceptions import DeviceMismatchError, DtypeMismatchError, ShapeError

_DTYPES = (torch.float32, torch.float64)


def check_dtype(dtype: object) -> torch.dtype:
    """Return `dtype` once it is float32 or float64.

    These are the dtypes the library computes in.

    Args:
        dtype: The value to check.

    Raises:
        DtypeMismatchError: Any other value.
    """
    if not isinstance(dtype, torch.dtype) or dtype not in _DTYPES:
        raise DtypeMismatchError(
            f"dtype={dtype!r} is not float32 or float64; "
            "pass torch.float32 or torch.float64"
        )
    return dtype


def check_tensor(
    name: str,
    value: object,
    *,
    shape: tuple[int, ...],
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    owner: str = "model",
) -> torch.Tensor:
    """Return `value` once it is a float32 or float64 tensor of this layout.

    Its last axes must be `shape`, and it must be in `dtype` on `device` when they are
    given. Every message names the fix.

    Args:
        name: The argument's name, for the message.
        value: The value to check.
        shape: The trailing axes. `()` accepts any.
        dtype: The dtype the tensor must have, if given.
        device: The device the tensor must be on, if given.
        owner: Whose dtype and device they are, for the message.

    Returns:
        The tensor `value`.

    Raises:
        TypeError: A value that is not a `torch.Tensor`. It is the Python type error,
            because the error tree has no node for it (C-ERR-2).
        DtypeMismatchError: Another dtype.
        ShapeError: Other trailing axes.
        DeviceMismatchError: Another device.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")

    if value.dtype not in _DTYPES:
        raise DtypeMismatchError(
            f"{name}.dtype={value.dtype} is not float32 or float64; "
            f"pass {name}.float() or {name}.double()"
        )

    if (
        value.ndim < len(shape)
        or tuple(value.shape[value.ndim - len(shape) :]) != shape
    ):
        raise ShapeError(
            f"{name} must have shape (..., {', '.join(map(str, shape))}), "
            f"got {tuple(value.shape)}"
        )

    if dtype is not None and value.dtype != dtype:
        raise DtypeMismatchError(
            f"{name}.dtype={value.dtype} != {owner}.dtype={dtype}; "
            f"pass {name}.to({dtype})"
        )

    if device is not None and value.device != device:
        raise DeviceMismatchError(
            f"{name}.device={value.device} != {owner}.device={device}; "
            f"pass {name}.to({device})"
        )
    return value


def check_index_tensor(
    name: str,
    value: object,
    *,
    shape: tuple[int | str, ...],
    dtypes: tuple[torch.dtype, ...] = (torch.int64,),
    device: torch.device | None = None,
    owner: str = "model",
) -> torch.Tensor:
    """Return `value` once it is an integer tensor of the given layout.

    It reads no value: an index outside its table is the caller's check.

    Args:
        name: The argument's name, for the message.
        value: The value to check.
        shape: Exactly the axes of the tensor, where a name stands for any size
            (`("P", 2)` is `(P, 2)`).
        dtypes: The integer dtypes the tensor may have.
        device: The device the tensor must be on, if given.
        owner: Whose device it is, for the message.

    Returns:
        The tensor `value`.

    Raises:
        TypeError: A value that is not a `torch.Tensor`.
        DtypeMismatchError: A dtype outside `dtypes`.
        ShapeError: Other axes.
        DeviceMismatchError: Another device.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")

    if value.dtype not in dtypes:
        allowed = " or ".join(map(str, dtypes))
        raise DtypeMismatchError(
            f"{name}.dtype={value.dtype} is not {allowed}; pass {name}.long()"
        )

    if value.ndim != len(shape) or any(
        isinstance(size, int) and size != got for size, got in zip(shape, value.shape)
    ):
        layout = ", ".join(map(str, shape)) + ("," if len(shape) == 1 else "")
        raise ShapeError(f"{name} must have shape ({layout}), got {tuple(value.shape)}")

    if device is not None and value.device != device:
        raise DeviceMismatchError(
            f"{name}.device={value.device} != {owner}.device={device}; "
            f"pass {name}.to({device})"
        )
    return value


def check_tensors(**tensors: tuple[object, tuple[int, ...]]) -> None:
    """Run `check_tensor` on each `name=(value, shape)`.

    Every value must be in the first value's dtype on its device, and the leading
    (batch) axes before each `shape` must broadcast together.

    Args:
        **tensors: The value and its trailing shape, by argument name.

    Raises:
        ShapeError: Leading axes that do not broadcast, naming both arguments. Each
            value raises as in `check_tensor` too.
    """
    (first_name, (first, first_shape)), *others = tensors.items()
    reference = check_tensor(first_name, first, shape=first_shape)
    batches = {first_name: tuple(reference.shape[: reference.ndim - len(first_shape)])}

    for name, (value, shape) in others:
        checked = check_tensor(
            name,
            value,
            shape=shape,
            dtype=reference.dtype,
            device=reference.device,
            owner=first_name,
        )
        batches[name] = tuple(checked.shape[: checked.ndim - len(shape)])
    check_broadcast(**batches)


def broadcast_batch(*batches: tuple[int, ...]) -> tuple[int, ...]:
    """Return the shape the batch shapes `batches` broadcast to.

    The result is what `torch.broadcast_shapes` gives. Python shape arithmetic on
    purpose: the first `torch.broadcast_shapes` call of a process imports sympy, about
    0.2 s warm and over a second cold, which every first forward kinematics,
    `integrate` or `spatial` call paid.

    Args:
        *batches: The batch shapes.

    Raises:
        ShapeError: Two of them do not broadcast. A public entry catches it and names
            its arguments.
    """
    # A loop, not max(..., default=0): torch.compile traces this function.
    ndim = 0
    for batch in batches:
        ndim = max(ndim, len(batch))

    result = [1] * ndim
    for batch in batches:
        for axis, size in enumerate(batch, start=ndim - len(batch)):
            if size != 1:
                if result[axis] not in (1, size):
                    raise ShapeError(
                        f"batch shapes {', '.join(str(tuple(b)) for b in batches)} "
                        "do not broadcast"
                    )
                result[axis] = size
    return tuple(result)


def check_broadcast(**batches: tuple[int, ...]) -> tuple[int, ...]:
    """Return the shape the batch axes `name=shape` broadcast to.

    Args:
        **batches: The batch axes of each argument, by name.

    Raises:
        ShapeError: Two arguments whose axes do not broadcast, named in the message.
    """
    named = list(batches.items())
    for index, (name, batch) in enumerate(named):
        for earlier, earlier_batch in named[:index]:
            if any(
                a != b and 1 not in (a, b)
                for a, b in zip(reversed(batch), reversed(earlier_batch))
            ):
                raise ShapeError(
                    f"{earlier} has batch axes {tuple(earlier_batch)} and {name} "
                    f"{tuple(batch)}, which do not "
                    "broadcast; give both the same leading axes (size 1 repeats)"
                )

    return broadcast_batch(*batches.values())


__all__ = ["check_broadcast", "check_dtype", "check_index_tensor", "check_tensor"]

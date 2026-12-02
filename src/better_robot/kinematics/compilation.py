"""Opt-in compilation of library calls.

`compiled` is the one place the library calls `torch.compile` (C-PERF-5). Eager stays
the default; a caller who repeats a call asks for a compiled one. The wrapper handles
what measurement found to go wrong when a library call is handed to `torch.compile`
directly:

- Plans and memoised model values built inside the trace. A model's first call builds
  its plans; traced, that call compiles a graph that rebuilds them in every call (386
  operators for the Panda's FK instead of 33), as a traced call stores no plan
  (`Model._plan`), until an eager call stores them and a recompile reads them. A
  memoised value, such as the placements folded into the FK map, was derived again in
  every compiled call. The first call of each key (below), and of each model argument
  new to it, runs eagerly, and a compiled call reads the model memo (`Model._value`), so
  both enter the graph as inputs.
- Batched products of small matrices (`3x4 @ 4x4`, `3x3 @ 3x1`, `6x6 @ 6x1`) left by
  inductor as extern batched matrix products, about half of a compiled batch-4096 call
  on CPU. While `compiled` traces (`fused_forms`), `small_matmul` writes them as a
  multiply and a sum, which inductor fuses with their neighbours; otherwise as `@`.
  Eagerly the multiply and sum is slower, and a caller's own `torch.compile` with a
  backend that does not fuse (`backend="eager"`) would materialise it (G1 mass matrix at
  batch 4096: 298 ms against 97).
- CUDA graphs (`mode="reduce-overhead"`) replay into one memory pool, so the next call
  overwrites the tensors the previous call returned, without an error. The wrapper
  clones every CUDA tensor of the result (`_owned`).
- Torch keeps at most 8 graphs per compiled function, and `fullgraph=True` makes a ninth
  an error. Grad modes, dtypes, frame names and models each need a graph of their own,
  so each key (the grad and inference mode and the `_signature` of the arguments) gets
  its own `torch.compile` with its own 8 (`isolate_recompiles`), and only batch sizes
  count against them. The first call of a key and of a shape holds a lock: threads
  compiling one key at once compiled a graph each.
- Batch sizes. `torch.compile`'s own policy applies: the first batch size compiles a
  graph specialised to it, a second size one graph for every size, and batch 1 one graph
  of its own. A graph for every size is up to a fifth slower on CPU, so this is cheaper
  than compiling for every size from the start.
- Errors. A library error raised while a call traces reaches the caller as a torch
  error; that call then runs eagerly, which raises the library's own class. A graph that
  already ran for the call's shapes raises its own error as it is: an eager run after it
  would repeat an in-place change of an input.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import threading
import weakref
from collections.abc import Callable, Hashable
from typing import Any, Literal, ParamSpec, TypeVar, cast, final

import torch
from torch.utils import _pytree

from ..exceptions import ArgumentError
from ..model.model import Model

_P = ParamSpec("_P")
_R = TypeVar("_R")
_MODES = ("default", "reduce-overhead")
# Values a key holds as they are; an object of another type adds only its type
# (`_signature`).
_VALUES = (
    str,
    int,
    float,
    complex,
    bool,
    type(None),
    torch.dtype,
    torch.device,
    enum.Enum,
)


@final
class _Tracing(threading.local):
    # True while `compiled` runs a graph in this thread.
    active = False


_TRACING = _Tracing()


# Read once while tracing, then a constant of the graph, without a guard.
@torch.compiler.assume_constant_result
def _entry_point_active() -> bool:
    return _TRACING.active


def fused_forms() -> bool:
    """Return whether `compiled` is tracing the calling kernel.

    The kernel then takes the forms inductor fuses.
    """
    return torch.compiler.is_compiling() and _entry_point_active()


def small_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply batches of small matrices, `a @ b`.

    While `compiled` traces, the product is a multiply and a sum over `k`, which
    inductor fuses into the neighbouring kernels. Otherwise it is `@`, as the multiply
    and sum would materialise a `(..., m, k, n)` product.

    Args:
        a: (..., m, k) left matrices.
        b: (..., k, n) right matrices.

    Returns:
        (..., m, n) products.
    """
    if fused_forms():
        return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)
    return a @ b


def compiled(
    fn: Callable[_P, _R], *, mode: Literal["default", "reduce-overhead"] = "default"
) -> Callable[_P, _R]:
    """Compile `fn` into one graph with the same arguments and results.

    `fn` is a function of tensors that calls the library, such as
    `lambda q: forward_kinematics(model, q).joint_transforms`. A graph break in it
    raises.

    Calls are grouped by key. The key holds the grad mode and inference mode, and for
    each argument, also inside tuples, lists, dicts and dataclasses:

    - a tensor's dtype, device, `requires_grad` and number of axes;
    - a model's structure (`Model.structure_key`, so two robots that share a name do not
      share graphs) and its tensors';
    - a string, number, dtype, device or enum itself (a number in a dataclass, such as a
      solver state's iteration, only its type);
    - of another object only its type, so a new problem or function of the same kind
      shares the key and torch's guards tell them apart.

    The first call of a key runs `fn` eagerly and returns its result, which builds the
    plans and memoised values. The second compiles (seconds), and later calls run the
    graph. A model argument new to a key runs eagerly once too, so a graph never builds
    plans: a model made anew for every call runs eagerly every time. A side effect of
    `fn` runs once per call. The returned function keeps its own graphs: build it once,
    not once per call.

    Each key compiles at most 8 graphs, torch's limit, and a ninth raises. Batch sizes
    take three (the first size, one graph for every later size, and batch 1). A value
    `fn` reads from outside its arguments (a closure or global variable, such as a frame
    name) takes a graph of its key each time it changes: pass it as an argument. A
    Python number argument that changes on every call (an iteration count) compiles once
    per value, up to torch's 256 graphs per function: pass it as a tensor. Calls that
    may compile (a new key or shape) run one at a time. `fn` must not call another
    compiled function: that call runs in the eager first call and raises torch's
    `Unsupported` in every later one, so call the inner function uncompiled.

    `mode="reduce-overhead"` replays CUDA graphs on CUDA, which removes the launch cost
    of small batches. Every CUDA tensor of the result, at any depth of tuples, lists,
    dicts and dataclasses, is then a clone, valid after the next call (a replay
    overwrites its own outputs without an error). A model in the result is the caller's
    object.

    A library error raised while a call traces (a new key or shape) is raised again by
    an eager run of the call, as the library's own class. An error of a graph that
    already ran for those shapes is raised as it is, so an in-place change of an input
    the graph made before failing is not repeated.

    Args:
        fn: Function of tensors that calls the library.
        mode: "default", or "reduce-overhead" to replay CUDA graphs.

    Returns:
        The compiled function, with the arguments and results of `fn`.

    Raises:
        ArgumentError: Another `mode`.
    """
    if mode not in _MODES:
        raise ArgumentError(f"mode must be one of {_MODES}, got {mode!r}")

    # Each key's own torch.compile, made by its eager first call.
    graphs: dict[Hashable, Callable[_P, _R]] = {}
    # The model arguments each key's eager calls warmed.
    warmed: dict[Hashable, weakref.WeakSet[Model]] = {}
    # (key, shapes) that ran its graph once, no compile ahead, to the graph and the
    # key's warmed models: a warm call hashes its key once, and a big robot's structure
    # takes microseconds to hash.
    ready: dict[Hashable, tuple[Callable[_P, _R], weakref.WeakSet[Model]]] = {}
    lock = threading.Lock()

    def run(graph: Callable[_P, _R], /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        _TRACING.active = True
        try:
            result = graph(*args, **kwargs)
        finally:
            _TRACING.active = False
        return _owned(result) if mode == "reduce-overhead" else result

    @functools.wraps(fn)
    def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        shapes: list[torch.Size] = []
        models: list[Model] = []
        key = (
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
            _signature(args, shapes, models),
        )
        if kwargs:
            key += (_signature(kwargs, shapes, models),)

        # A warm call: its graph ran once for these shapes, and knows its models.
        seen = (key, *shapes)
        hit = ready.get(seen)
        if hit is not None and (not models or hit[1].issuperset(models)):
            return run(hit[0], *args, **kwargs)

        with lock:
            # A new key, or a model new to the key, runs eagerly. A new key also gets
            # its own torch.compile.
            if key not in graphs or not warmed[key].issuperset(models):
                # Memoise under the no-grad key, the one a compiled call reads.
                if torch.is_inference_mode_enabled():
                    with torch.inference_mode(False), torch.no_grad():
                        result = fn(*args, **kwargs)
                else:
                    result = fn(*args, **kwargs)

                if key not in graphs:
                    # torch 2.13's overloads of torch.compile omit isolate_recompiles,
                    # which the function takes.
                    graphs[key] = cast("Any", torch.compile)(
                        fn,
                        fullgraph=True,
                        mode=None if mode == "default" else mode,
                        isolate_recompiles=True,
                    )
                    warmed[key] = weakref.WeakSet()
                warmed[key].update(models)
                return result

            # The first run of the graph for these shapes, which may compile.
            try:
                result = run(graphs[key], *args, **kwargs)
            except Exception:
                # This call traces its shapes, where a library error arrives as a torch
                # error: eagerly, it raises as its own class. Not after the graph ran
                # once: a run-time failure there would repeat fn's side effects.
                fn(*args, **kwargs)
                raise

            ready[seen] = graphs[key], warmed[key]
            return result

    return call


def _signature(
    value: Any,
    shapes: list[torch.Size],
    models: list[Model],
    *,
    in_dataclass: bool = False,
) -> Hashable:
    """Return what of `value` selects the graphs of `compiled`'s key.

    It appends the shape of every tensor to `shapes` and every model to `models`. A
    number in a dataclass field, such as a solver state's iteration, adds only its
    type: torch makes a number that changes dynamic after one recompile, while a key
    per value would compile at every step.
    """
    if isinstance(value, torch.Tensor):
        shapes.append(value.shape)
        return (value.dtype, value.device, value.requires_grad, value.ndim)

    if isinstance(value, (tuple, list)):
        return (
            type(value),
            *[
                _signature(item, shapes, models, in_dataclass=in_dataclass)
                for item in value
            ],
        )

    if isinstance(value, dict):
        return (
            type(value),
            *[
                (name, _signature(item, shapes, models, in_dataclass=in_dataclass))
                for name, item in value.items()
            ],
        )

    if isinstance(value, Model):
        models.append(value)
        return (
            Model,
            value.structure_key,
            *[
                _signature(tensor, shapes, models)
                for tensor in _pytree.tree_leaves(value)
            ],
        )

    if _is_instance(value):
        fields = dataclasses.fields(value)
        return (
            type(value),
            *[
                _signature(
                    getattr(value, field.name), shapes, models, in_dataclass=True
                )
                for field in fields
                if field.init
            ],
        )

    number = isinstance(value, (int, float, complex)) and not isinstance(value, bool)
    return (
        (type(value), value)
        if isinstance(value, _VALUES) and not (in_dataclass and number)
        else type(value)
    )


def _map_tensors(apply: Callable[[torch.Tensor], torch.Tensor], value: Any) -> Any:
    """Return `value` with `apply` applied to every tensor at any depth.

    The depth runs through tuples, lists, dicts and dataclasses. A `Model` is kept as
    it is, and a dataclass is rebuilt from its init fields.
    """

    def visit(leaf: Any) -> Any:
        if isinstance(leaf, torch.Tensor):
            return apply(leaf)
        if isinstance(leaf, Model) or not _is_instance(leaf):
            return leaf

        fields = dataclasses.fields(leaf)
        return dataclasses.replace(
            leaf,
            **{
                f.name: _map_tensors(apply, getattr(leaf, f.name))
                for f in fields
                if f.init
            },
        )

    return _pytree.tree_map(
        visit, value, is_leaf=lambda leaf: isinstance(leaf, Model) or _is_instance(leaf)
    )


def _owned(result: Any) -> Any:
    """Return `result` with its CUDA tensors cloned out of the CUDA-graph pool.

    The tensors are mapped with `_map_tensors`.
    """
    return _map_tensors(
        lambda tensor: tensor.clone() if tensor.is_cuda else tensor, result
    )


def _is_instance(value: Any) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


__all__ = ["compiled"]

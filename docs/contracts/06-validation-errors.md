# 06 Validation and errors

A *public boundary* is a function listed in a package `__all__`. It validates structure (shapes, dtype,
device, model attachment through `check_state` (C-STATE-6), id resolution) once; everything it calls trusts the validated input. Validation
is about structure, not values: no finiteness scans by default. A value check is allowed only behind a keyword
flag that defaults to off, such as `check_quaternion_norm=False` on `forward_kinematics`
(`src/better_robot/kinematics/forward.py::forward_kinematics`), so the hot path pays nothing unless the caller asks.

## C-ERR-1 Validate at public boundaries only (MUST)

Private helpers (`_name`) and the raw tensor passes in `kinematics`/`dynamics` do no checks. Public wrappers
check each tensor input once with the one validator, `better_robot.lie.checks.check_tensor` (`check_tensors` for
several tensors on one dtype and device; `lie`, `spatial` and the model boundaries all call it; an integer index
table, such as faces, frame ids or sphere pairs, goes through `check_index_tensor`), align batches with
`better_robot.model._checks`, and nothing else re-checks. The validator accepts float32 and float64 tensors.
`check_tensors` also requires the batch axes before each trailing shape to broadcast
(`src/better_robot/lie/checks.py::check_broadcast`): a mismatch raises `ShapeError` naming both arguments, not
torch's `RuntimeError` from inside the computation. `lie.checks` is public (`check_tensor`, `check_index_tensor`,
`check_dtype`, `check_broadcast`), so a library built on BetterRobot checks its own boundaries with the same rules
and messages instead of a copy.
Validation must not read tensor values (no `isfinite`, no `.item()`), because that is a host sync (`02`) and
breaks `vmap` (`04`).

`optim.Problem` checks its variables when it is built: float32 or float64, one dtype and one device
(`DtypeMismatchError`, `DeviceMismatchError`). Each evaluation checks every term's output by shape only, a residual
`(B, ...)` with an axis after `B` and a scalar `(B,)`, and a wrong shape raises `ShapeError` naming the term
(`src/better_robot/optim/evaluation.py::term_output`).

```python { .no-run }
# good  (illustrative; real entry point: src/better_robot/kinematics/forward.py::forward_kinematics)
def forward_kinematics(model, q):
    check_tensor("q", q, shape=(model.nq,), dtype=model.dtype, device=model.device)
    return _forward_kinematics(model, q)
# bad
def _fk_pass(model, q):
    if q.shape[-1] != model.nq: raise ...           # re-validates on every internal call
```

Enforcement: `tests/contract/test_boundary_validation_count.py` (every public kinematics, dynamics, lie and
spatial function checks each floating tensor input exactly once, under its parameter name); `[review]`.

## C-ERR-2 Specific exception types from the `BetterRobotError` tree (MUST)

Every raised error is a subclass of `better_robot.exceptions.BetterRobotError` (`ShapeError`,
`DeviceMismatchError`, `ModelError`, `UnknownNameError`, ...). Plain `ValueError`, `RuntimeError`, `KeyError` and `IndexError` are not raised by the library, called or bare. The one
exception: a value of the wrong Python type (not a `torch.Tensor`, not a `KinematicState`) raises Python's
`TypeError` (the tree has no node for it; `PLAIN_RAISES` in `tests/contract/test_error_tree.py` lists each
site). An exception class exists only if something raises it; never-raised types are removed.
An unknown name (a model's joint, frame or body, a problem's term or variable, a viewer's tag) raises
`UnknownNameError` (also a `KeyError`) with one message shape, `unknown <kind> '<name>' (valid names: [...])`, or
`(<n> valid names)` when there are more than 20; every
public id argument accepts `int | str` and resolves through `model.joint_id` / `model.frame_id` / `model.body_id`.

Enforcement: `tests/contract/test_error_tree.py` (every class in `exceptions.__all__` is raised somewhere in
`src/`); `[review]`.

## C-ERR-3 Messages say expected vs received (MUST)

A message names the parameter, the expected structure and what arrived, with no internal jargon:
`"q: expected shape (..., 7) for model 'panda', got (3, 9)"`. Include the frame/joint name when an id fails to
resolve, and the list of valid names when it is short (≤ 20).

```python { .no-run }
# good
raise ShapeError(f"q: expected trailing axis {model.nq}, got {q.shape[-1]}")
# bad
raise ShapeError("bad q")
```

Enforcement: `tests/contract/test_error_tree.py::test_unknown_name_lists_the_valid_names`; `[review]`.

## C-ERR-4 No silent fallbacks, no broad excepts (MUST)

Never catch `Exception`/bare `except`, never fall back to a default on failure (a missing frame is an error, not
the world frame). Optional dependencies raise `ImportError` with the install hint at first use (`07`), not
later with an `AttributeError`.

```python { .no-run }
# good
try:
    import viser
except ImportError as exc:
    raise ImportError("better_robot.viewer needs viser: `uv add better-robot[viewer]`") from exc
# bad
try: ...
except Exception: return None
```

Enforcement: `[ruff:BLE001,E722]`; `[review]`.

## C-ERR-5 String-wired reads fail when the problem is built (MUST)

Terms and cached values name what they read by string (`reads=("state",)`). An unknown name raises
`UnknownNameError` (a `KeyError`) from the registration calls `Problem.residual`, `Problem.scalar` and
`Problem.cached` (`src/better_robot/optim/problem.py::Problem._resolve_reads`), never from inside a
solve: wiring mistakes are found before the first step, with the message naming the known values. Reads left to
the parameter names are the positional ones, passed by position, so a keyword-only parameter is no read. A keyword
that `functools.partial` binds keeps its value. Any other keyword-only parameter raises `ArgumentError`: one without
a default at registration, one with a default when its name is a variable, data entry or cached value, at
registration or at the `Problem.cached` or `Problem.with_(data=)` call that adds that name later. The message says to
make the parameter positional to read it, or to bind it with `functools.partial` to fix its value.

Enforcement: `tests/optim/test_problem.py::test_unknown_read_fails_at_registration`,
`tests/optim/test_problem.py::test_a_keyword_that_partial_binds_is_no_read`,
`tests/optim/test_problem.py::test_a_keyword_only_default_named_like_an_entry_is_refused`.

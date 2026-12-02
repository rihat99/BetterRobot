"""Turn a missing optional package into an error with its install line.

`needs_extra` makes a package that is not installed raise `OptionalDependencyError`
with the line that installs it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from ..exceptions import OptionalDependencyError


@contextlib.contextmanager
def needs_extra(extra: str) -> Iterator[None]:
    """Turn a missing package inside the block into `OptionalDependencyError`.

    The error names the missing package and `uv sync --extra <extra>`, the extra of
    `pyproject.toml` that installs it.

    Args:
        extra: Name of the extra of `pyproject.toml` that installs the package.

    Raises:
        OptionalDependencyError: A `ModuleNotFoundError` raised inside the block.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        raise OptionalDependencyError(
            error.name or extra, install=f"uv sync --extra {extra}"
        ) from error

"""The entries of the Google `Attributes` block of a class docstring.

The field contract tests read a dataclass field's documentation from this block, as
well as from the older forms each test names.
"""

from __future__ import annotations

import inspect
import re

ENTRY = re.compile(r"    (\w+): (.+)")


def docstring_attributes(cls: type) -> dict[str, str]:
    """Map each field under `Attributes:` in `cls`'s docstring to its entry.

    An entry is a line `name: text` indented four spaces below the heading. A line
    indented eight spaces continues it, joined with one space. The block ends at the
    first other line that is not blank.

    Args:
        cls: The class whose docstring is read.

    Returns:
        The text of each entry, keyed by field name.
    """
    entries: dict[str, str] = {}
    # The current entry: None outside the block, "" in the block before its first
    # entry.
    name = None

    for line in (inspect.getdoc(cls) or "").splitlines():
        if line == "Attributes:":
            name = ""
        elif name is None or not line.strip():
            continue
        elif match := ENTRY.fullmatch(line):
            name = match[1]
            entries[name] = match[2]
        elif name and line.startswith(" " * 8):
            entries[name] += " " + line.strip()
        else:
            name = None
    return entries

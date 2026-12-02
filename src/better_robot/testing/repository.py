"""Check a repository's layout and agent files against the standard.

The standard is that of chapters 9 and 10 of the principles repository. A library runs
these checks from its contract tests with its own package and folders, so a rule
changes in one place. Each function returns one line per problem, naming the path, the
rule and the fix, and an empty list for a repository that follows the standard. They
read the working tree and `git`, so `root` is a git checkout.

The layout (`layout_problems`):

- The tracked top-level entries are exactly the standard ones the caller lists (9.1).
- Every package under `src/<package>/` has a `tests/` folder of its name, and every
  `tests/` folder is a package's or a named suite's (9.2).
- No tracked path is a symlink, which would replace an ignored directory on checkout,
  or a file over 1 MiB, which weighs on every clone forever (9.3).
- Every directory on disk outside the ignored ones holds a tracked file (9.6).

The agent files (`agent_file_problems`):

- The root `CLAUDE.md` has at most 200 lines and a nested one at most 60 (10.2).
- No agent file or skill writes a word in capitals for emphasis (6.1, 10.2).
- `AGENTS.md` at the root is one line naming `CLAUDE.md`, and no other tool's
  instruction file exists (10.1).
- `.gitignore` admits exactly the shared parts of `.claude/`, and every shared file
  there is tracked (10.3).
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Collection
from pathlib import Path, PurePosixPath

__all__ = ["agent_file_problems", "layout_problems"]

_SIZE_LIMIT = 1024 * 1024
_ROOT_LIMIT = 200
_NESTED_LIMIT = 60
_EMPHASIS = re.compile(
    r"\b(?:ALWAYS|NEVER|IMPORTANT|CRITICAL|MUST|SHOULD|REQUIRED|NOTE|WARNING"
    r"|DO|NOT|NO|ONLY)\b"
)
# Other tools' instruction files, by file name or by a folder on their path. AGENTS.md
# is allowed at the root only.
_OTHER_NAMES = (
    "AGENTS.md",
    "GEMINI.md",
    ".cursorrules",
    ".windsurfrules",
    ".clinerules",
    "copilot-instructions.md",
)
_OTHER_FOLDERS = (".cursor", ".windsurf", ".clinerules")
_SHARED = ("settings.json", "rules/example", "skills/example")  # under .claude/
_PER_MACHINE = ("settings.local.json", "autoresearch")  # under .claude/


def _git(root: Path, *arguments: str) -> list[str]:
    """Run git in `root` and return the lines it prints."""
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()


def layout_problems(
    root: Path,
    *,
    package: str,
    top_level: Collection[str],
    suites: Collection[str],
    large_on_purpose: Collection[str] = (),
) -> list[str]:
    """List the breaks of the standard layout in a git checkout.

    The module docstring lists the rules.

    Args:
        root: The git checkout.
        package: The name of `src/<package>/`.
        top_level: The allowed top-level entries.
        suites: The `tests/` folders that are not a package's (contract, parity,
            docs).
        large_on_purpose: The tracked files allowed over 1 MiB, each kept by the
            caller beside its reason.

    Returns:
        One line per break.
    """
    tracked = [
        (line.split()[0], line.split("\t", 1)[1])
        for line in _git(root, "ls-files", "-s")
    ]
    paths = [path for _, path in tracked]

    # 9.1: exactly the standard top-level entries.
    entries = {path.split("/", 1)[0] for path in paths}
    allowed = set(top_level)
    problems = [
        f"{entry}: move it into one of the standard homes (principle 9.1)"
        for entry in sorted(entries - allowed)
    ]
    problems += [
        f"{entry}: this standard top-level entry is missing (principle 9.1)"
        for entry in sorted(allowed - entries)
    ]

    # 9.2: a tests/ folder per package, and no tests/ folder of nothing.
    packages = {
        path.split("/")[2]
        for path in paths
        if PurePosixPath(path).match(f"src/{package}/*/__init__.py")
    }
    folders = {
        path.split("/")[1]
        for path in paths
        if path.startswith("tests/") and path.count("/") >= 2
    }

    problems += [
        f"src/{package}/{name}: give this package its tests/ folder (principle 9.2)"
        for name in sorted(packages - folders)
    ]
    problems += [
        f"tests/{name}: neither a src package nor a suite; "
        "move its tests into the folder of the package or the suite "
        "they test (principle 9.2)"
        for name in sorted(folders - packages - set(suites))
    ]

    # 9.3: no tracked symlink, and no tracked file over the size limit.
    for mode, path in tracked:
        if mode == "120000":
            problems.append(
                f"{path}: replace this tracked symlink by a file or an ignore line "
                "(principle 9.3)"
            )

        # A file over the size limit, unless the caller allows it.
        elif (
            path not in large_on_purpose
            and (size := (root / path).stat().st_size) > _SIZE_LIMIT
        ):
            problems.append(
                f"{path}: {size} B; shrink it under 1 MiB, "
                "or allow it with its reason (principle 9.3)"
            )

    # 9.6: every directory holds a tracked file.
    problems += [
        f"{folder}: holds no tracked file; move it to the trash (principle 9.6)"
        for folder in _ghosts(root, paths)
    ]
    return problems


def _ghosts(root: Path, paths: list[str]) -> list[str]:
    """List the directories on disk that hold no tracked file.

    Ignored directories and `.git` are left aside.
    """
    holding = {str(PurePosixPath(path).parent) for path in paths}
    holding |= {
        str(parent)
        for folder in list(holding)
        for parent in PurePosixPath(folder).parents
    }

    # Directories an ignore rule names itself (.venv/, site/), not those that only hold
    # ignored files.
    listing = _git(
        root, "ls-files", "--others", "--ignored", "--exclude-standard", "--directory"
    )
    folders = "\n".join(path for path in listing if path.endswith("/"))

    # check-ignore exits 1 when it ignores none of them.
    named = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=root,
        input=folders,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    skipped = {path.rstrip("/") for path in named.splitlines()} | {".git"}

    # Walk the disk without descending into a skipped directory.
    ghosts = []
    for folder, subfolders, _ in os.walk(root):
        folder_path = Path(folder).relative_to(root)
        relative = folder_path.as_posix()
        subfolders[:] = [
            name
            for name in subfolders
            if Path(relative, name).as_posix() not in skipped
        ]

        if relative not in holding:
            ghosts.append(relative)
    return ghosts


def agent_file_problems(root: Path) -> list[str]:
    """List the breaks of the agent-file rules in a git checkout.

    The module docstring lists the rules.

    Args:
        root: The git checkout.

    Returns:
        One line per break.
    """
    # 10.2: line limits, and no word in capitals for emphasis.
    listed = _git(root, "ls-files", "--cached", "--others", "--exclude-standard")
    problems = []
    for path in sorted(
        p for p in set(listed) if p.endswith("CLAUDE.md") or p.startswith(".claude/")
    ):
        if not (root / path).is_file():
            continue
        text = (root / path).read_text()

        limit = _ROOT_LIMIT if path == "CLAUDE.md" else _NESTED_LIMIT
        count = len(text.splitlines())
        if path.endswith("CLAUDE.md") and count > limit:
            problems.append(
                f"{path}: {count} lines, limit {limit}; "
                "move procedures into .claude/skills/ and design notes into "
                "module docstrings, and drop what the code shows (principle 10.2)"
            )

        if path.endswith(".md"):
            problems += [
                f"{path}: {match[0]}; write the word in lower case, "
                "and make a rule that must hold a contract test "
                "(principles 6.1, 10.2)"
                for match in _EMPHASIS.finditer(text)
            ]

    # 10.1: AGENTS.md names CLAUDE.md only, and no other tool's instruction file.
    lines = (root / "AGENTS.md").read_text().splitlines()
    if len(lines) != 1 or set(re.findall(r"[\w./-]+\.md\b", "\n".join(lines))) != {
        "CLAUDE.md"
    }:
        problems.append(
            f"AGENTS.md: {lines}; "
            "make it one line that names CLAUDE.md only (principle 10.1)"
        )

    others = {
        path
        for path in listed
        if path != "AGENTS.md"
        and (
            path.rsplit("/", 1)[-1] in _OTHER_NAMES
            or any(part in _OTHER_FOLDERS for part in path.split("/")[:-1])
        )
    }

    # An ignored one at the root counts too, because it still steers the agent of
    # whoever has it.
    others |= {
        name
        for name in (
            *_OTHER_NAMES[1:],
            *_OTHER_FOLDERS,
            str(Path(".github", "copilot-instructions.md")),
        )
        if (root / name).exists()
        and not any(path.startswith(f"{name}/") for path in others)
    }

    problems += [
        f"{path}: fold it into CLAUDE.md and remove it (principle 10.1)"
        for path in sorted(others)
    ]

    # 10.3: .gitignore admits exactly the shared files, and each one is tracked.
    probe = subprocess.run(
        ["git", "check-ignore", "--no-index", *_SHARED, *_PER_MACHINE],
        cwd=root / ".claude",
        capture_output=True,
        text=True,
        check=False,
    )

    if probe.returncode not in (0, 1):  # 1: none of the paths is ignored
        problems.append(
            ".claude: git check-ignore failed, so the shared files are unchecked: "
            f"{probe.stderr.strip()}"
        )
    elif (ignored := set(probe.stdout.splitlines())) != set(_PER_MACHINE):
        problems.append(
            f".gitignore: ignores {sorted(ignored)} under .claude/; "
            f"admit {list(_SHARED)} and ignore the rest "
            "(principle 10.3)"
        )

    problems += [
        f"{path}: commit this shared agent file, "
        "or move it out of .claude/ (principle 10.3)"
        for path in _git(
            root, "ls-files", "--others", "--exclude-standard", "--", ".claude"
        )
    ]
    return problems

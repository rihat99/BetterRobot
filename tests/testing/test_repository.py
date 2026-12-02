"""`testing.repository` on small git repositories written to `tmp_path`.

A clean repository has no problem. Each planted break of a layout or agent-file rule is
a line that names its path and its principle.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from better_robot.testing import repository

CLEAN = {
    ".gitignore": (
        ".claude/*\n!.claude/settings.json\n!.claude/rules/\n!.claude/skills/\n"
    ),
    "./.claude/settings.json": "{}\n",
    "AGENTS.md": "Read CLAUDE.md.\n",
    "CLAUDE.md": "# Toy\n",
    "./src/toy/__init__.py": "",
    "./src/toy/core/__init__.py": "",
    "./tests/core/test_core.py": "",
    "./tests/contract/test_rules.py": "",
}
TOP_LEVEL = {".claude", ".gitignore", "AGENTS.md", "CLAUDE.md", "src", "tests"}


def _repo(root: Path, files: dict[str, str]) -> Path:
    """Write the files under `root`, track them with git and return `root`."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    return root


def _paths(problems: list[str]) -> list[str]:
    """Return the path that each problem names, as the fixtures write it.

    A nested path is written from the root, as in `./src/toy/io`.
    """
    paths = [line.split(": ", 1)[0] for line in problems]
    return [f"./{path}" if "/" in path else path for path in paths]


def test_a_clean_repository_has_no_problem(tmp_path: Path) -> None:
    """A clean repository has no layout problem and no agent-file problem."""
    root = _repo(tmp_path, CLEAN)
    assert (
        repository.layout_problems(
            root, package="toy", top_level=TOP_LEVEL, suites={"contract"}
        )
        == []
    )
    assert repository.agent_file_problems(root) == []


def test_each_layout_break_is_a_line(tmp_path: Path) -> None:
    """Each layout break is one line, and an allowed break is not."""
    files = {
        **CLEAN,
        "notes.txt": "",
        "./src/toy/io/__init__.py": "",
        "./tests/misc/test_x.py": "",
    }
    root = _repo(tmp_path, {**files, "big.bin": "x" * (1024 * 1024 + 1)})
    (root / "CLAUDE.md").rename(root / "AGENTS.txt")
    (root / "link").symlink_to("AGENTS.txt")
    (root / "empty" / "__pycache__").mkdir(parents=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)

    problems = repository.layout_problems(
        root, package="toy", top_level=TOP_LEVEL, suites={"contract"}
    )

    assert _paths(problems) == [
        "AGENTS.txt", "big.bin", "link", "notes.txt", "CLAUDE.md", "./src/toy/io",
        "./tests/misc", "big.bin", "link", "empty", "./empty/__pycache__",
    ]  # fmt: skip
    assert [line[line.index("(principle") :] for line in problems] == [
        "(principle 9.1)"
    ] * 5 + ["(principle 9.2)"] * 2 + ["(principle 9.3)"] * 2 + ["(principle 9.6)"] * 2

    # Allowing the planted paths leaves the other breaks. A symlink is never allowed.
    planted_top_level = {"AGENTS.txt", "big.bin", "link", "notes.txt"}
    allowed = repository.layout_problems(
        root, package="toy", top_level=(TOP_LEVEL | planted_top_level) - {"CLAUDE.md"},
        suites={"contract", "misc"}, large_on_purpose={"big.bin"},
    )  # fmt: skip
    assert _paths(allowed) == [
        "./src/toy/io",
        "link",
        "empty",
        "./empty/__pycache__",
    ]


def test_each_agent_file_break_is_a_line(tmp_path: Path) -> None:
    """Each agent-file break is one line that names its path."""
    files = {
        **CLEAN,
        "CLAUDE.md": "line\n" * 201,
        "./src/toy/core/CLAUDE.md": "You MUST read this.\n" + "line\n" * 60,
        "AGENTS.md": "Read CLAUDE.md.\nThen README.md.\n",
        "./docs/GEMINI.md": "",
        "./.cursor/rules/style.mdc": "",
        "./.claude/skills/release/SKILL.md": "NEVER push.\n",
    }
    root = _repo(tmp_path, files)
    (root / ".gitignore").write_text(".claude/*\n!.claude/skills/\n")
    (root / ".claude" / "rules").mkdir()
    (root / ".claude" / "rules" / "new.md").write_text("")
    # Ignored or not, it steers the agent of whoever has it.
    (root / ".cursorrules").write_text("")
    (root / ".git" / "info" / "exclude").write_text(".cursorrules\n")

    problems = repository.agent_file_problems(root)

    assert _paths(problems) == [
        "./.claude/skills/release/SKILL.md", "CLAUDE.md", "./src/toy/core/CLAUDE.md",
        "./src/toy/core/CLAUDE.md", "AGENTS.md", "./.cursor/rules/style.mdc",
        ".cursorrules", "./docs/GEMINI.md", ".gitignore",
    ]  # fmt: skip
    assert (
        "NEVER" in problems[0]
        and "201 lines, limit 200" in problems[1]
        and "61 lines, limit 60" in problems[2]
    )
    assert "MUST" in problems[3] and "settings.json" in problems[-1]

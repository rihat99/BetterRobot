"""Run every Python fence of the docs and README, and compare its output.

The pages are `docs/**/*.md` and `README.md`. Every fence runs once, and each `output`
fence is compared in full. `better_robot.testing.snippets.check_page` does the run and
the comparison (its docstring has the rules). This module also checks that output
fences dock under a Python fence and that every referenced image exists.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from better_robot.testing.snippets import check_page
from tests.support.cases import failures

REPO = Path(__file__).parents[2]
DOCS = REPO / "docs"
OUTPUT_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```[ \t]*output[^\n]*\n(?P<body>.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
IMAGE = re.compile(r"!\[[^\]]*\]\((?P<path>[^)\s]+)")
VIDEO_SRC = re.compile(r"""(?:src|poster)=["'](?P<path>[^"']+)["']""")
FIGURE = re.compile(
    r"(?<![\w/])(?P<path>(?:\.\./)*(?:figures|images)/[\w./-]+"
    r"\.(?:svg|png|jpg|gif|webm|mp4|webp))"
)
FOLDER_REASONS = {
    "docs/contracts/": (
        "a contract's or a record's example illustrates a rule or a decided call "
        "site: its 'bad' half is wrong on purpose, and it names objects the page "
        "does not build"
    ),
}


def _pages() -> list[Path]:
    """Return every Markdown page under `docs`, sorted."""
    return sorted(DOCS.rglob("*.md"))


def _check_page(page: Path) -> None:
    """Run the page's fences and check that every output fence was compared."""
    compared = check_page(page, root=REPO, folder_reasons=FOLDER_REASONS)
    assert compared == len(OUTPUT_FENCE.findall(page.read_text())), (
        f"{page.name}: an output fence went unchecked"
    )


def _opted_out(page: Path) -> bool:
    """Return whether the page lies in a folder of `FOLDER_REASONS`."""
    path = page.relative_to(REPO).as_posix()
    return path.startswith(tuple(FOLDER_REASONS))


@pytest.mark.parametrize(
    "page",
    [*(page for page in _pages() if not _opted_out(page)), REPO / "README.md"],
    ids=lambda p: p.relative_to(REPO).as_posix(),
)
def test_page_fences_run_and_print_their_output_fences(page: Path) -> None:
    """Every fence of the page runs, and every output fence is compared.

    Each fence runs once, CPU only, seeded, with a fake viser server, and each output
    fence is compared in full.
    """
    _check_page(page)


def test_pages_of_an_opted_out_folder_pass_the_same_check() -> None:
    """Every page of an opted-out folder passes the same page check.

    The fences of a `FOLDER_REASONS` folder opt out together, so its pages run nothing.
    One test checks them all.
    """
    failed = failures(
        lambda page: _check_page(REPO / page),
        [p.relative_to(REPO) for p in _pages() if _opted_out(p)],
    )
    assert not failed, "\n".join(failed)


def _output_fences(page: Path) -> list[tuple[int, str, str]]:
    """Return `(line, indent, body)` of every `output` fence on the page."""
    text = page.read_text()
    return [
        (text.count("\n", 0, m.start()), m["indent"], m["body"])
        for m in OUTPUT_FENCE.finditer(text)
    ]


def _check_output_fences_dock(page: Path) -> None:
    """Check that every output fence of the page docks under a Python fence."""
    lines = page.read_text().splitlines()
    for line, indent, _ in _output_fences(page):
        assert line > 0 and lines[line - 1] == indent + "```", (
            f"{page.relative_to(REPO)}:{line + 1} output fence is not docked"
        )

        # The nearest fence line above must open a Python fence.
        start = next(
            i for i in range(line - 2, -1, -1) if lines[i].startswith(indent + "```")
        )
        assert lines[start].startswith(indent + "```python"), (
            f"{page.relative_to(REPO)}:{line + 1} output follows a non-python fence"
        )


def test_output_fences_follow_python() -> None:
    """Every output fence docks right under a Python fence.

    The Python fence closes on the line before the output fence.
    """
    failed = failures(
        lambda page: _check_output_fences_dock(REPO / page),
        [p.relative_to(REPO) for p in _pages()],
    )
    assert not failed, "\n".join(failed)


def test_index_has_runnable_snippet() -> None:
    """The landing page example is part of the snippet run."""
    assert re.search(r"^```python\n", (DOCS / "index.md").read_text(), re.MULTILINE)


def _check_references(page: Path) -> None:
    """Check that every image, figure and video the page references exists."""
    text = page.read_text()
    paths = {m["path"] for m in IMAGE.finditer(text)} | {
        m["path"] for m in FIGURE.finditer(text)
    }

    # mkdocs rewrites Markdown links but leaves raw HTML alone. With directory URLs a
    # page lives one level deeper in the built site than its source: a page becomes the
    # index page of a folder named after it.
    built_dir = page.parent if page.name == "index.md" else page.parent / page.stem
    video_paths = {
        m["path"]
        for video in re.findall(r"<video.*?</video>", text, re.DOTALL)
        for m in VIDEO_SRC.finditer(video)
    }

    missing_images = [
        path
        for path in sorted(paths)
        if "://" not in path
        and not (page.parent / path.split("#")[0]).resolve().exists()
    ]
    missing_videos = [
        path
        for path in sorted(video_paths)
        if not (built_dir / path).resolve().exists()
    ]
    missing = missing_images + missing_videos
    assert not missing, f"{page.relative_to(REPO)} references missing files: {missing}"


def test_referenced_images_exist() -> None:
    """Every image and figure reference of the docs and README resolves.

    The references are `![...](path)`, `figures/*.svg` and `images/*`.
    """
    pages = [p.relative_to(REPO) for p in [*_pages(), REPO / "README.md"]]
    failed = failures(lambda page: _check_references(REPO / page), pages)
    assert not failed, "\n".join(failed)

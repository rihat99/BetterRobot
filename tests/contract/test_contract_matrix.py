"""C-DOC-3: the 00-index enforcement matrix matches every contract page.

For each `## C-<AREA>-<n>` heading on a page, the paragraph starting with
`Enforcement:` names its enforcers: test paths (`tests/...py`, optionally
`::test_name`), ruff codes (`[ruff:CODE,...]`) or `[review]`. The matrix row for
that rule must carry exactly the same set. Every cited test file exists, and so
does every cited test function (a parametrised id names its function). Every
ruff code must be a rule ruff knows, selected and not ignored in
`pyproject.toml`. No enforcer is `[planned]`. A rule that only `[review]` checks waits
in `tests/contract/ratchets/review_only.json` (rule id to reason) for a test or its
deletion. The ratchet only shrinks.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "docs" / "contracts"
RULE_RE = re.compile(r"^## (C-[A-Z]+-\d+)\b", re.MULTILINE)
RANGE_RE = re.compile(r"(C-[A-Z]+)-(\d+)\.\.(\d+)")
TEST_RE = re.compile(r"`(tests/[\w/]+\.py)(?:::(\w+(?:\[[^\]`]*\])?))?`")
RUFF_RE = re.compile(r"`\[ruff:([A-Z0-9,]+)\]`")
REVIEW_RE = re.compile(r"`\[review\]`")
REVIEW_ONLY = ROOT / "tests" / "contract" / "ratchets" / "review_only.json"


def _enforcers(text: str) -> set[str]:
    """Collect the test paths, ruff codes and review marks that `text` cites."""
    out: set[str] = set()
    for path, test in TEST_RE.findall(text):
        out.add(f"{path}::{test}" if test else path)
    for codes in RUFF_RE.findall(text):
        out.update(f"ruff:{c}" for c in codes.split(","))
    if REVIEW_RE.search(text):
        out.add("review")
    return out


def _page_rules() -> dict[str, tuple[str, set[str], str]]:
    """Return rule id -> (page name, enforcer set, enforcement paragraph)."""
    rules: dict[str, tuple[str, set[str], str]] = {}

    for page in sorted(CONTRACTS.glob("[0-9][0-9]-*.md")):
        if page.name.startswith("00-"):
            continue
        text = page.read_text()
        heads = list(RULE_RE.finditer(text))

        for i, head in enumerate(heads):
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            body = text[head.end() : end]
            para = next(
                (p for p in body.split("\n\n") if p.startswith("Enforcement:")), ""
            )
            assert para, f"{page.name}: {head.group(1)} has no 'Enforcement:' paragraph"
            rules[head.group(1)] = (page.name, _enforcers(para), para)
    return rules


def _matrix_rows() -> dict[str, set[str]]:
    """Map each rule id of the index's enforcement matrix to its enforcers."""
    text = (CONTRACTS / "00-index.md").read_text()
    section = text.split("## Enforcement matrix", 1)[1]
    rows: dict[str, set[str]] = {}

    for line in section.splitlines():
        if not line.startswith("| C-"):
            continue
        rule_cell, enforcer_cell = (c.strip() for c in line.strip("|").split("|", 1))

        # A rule cell lists rule ids and ranges such as `C-API-1..3`.
        ids: list[str] = []
        for cell in (part.strip() for part in rule_cell.split(",")):
            match = RANGE_RE.fullmatch(cell)
            if match:
                ids += [
                    f"{match[1]}-{k}" for k in range(int(match[2]), int(match[3]) + 1)
                ]
            else:
                ids.append(cell)

        for rule in ids:
            rows[rule] = _enforcers(enforcer_cell)
    return rows


def test_every_rule_in_matrix_with_same_enforcers() -> None:
    """Every rule is in the matrix, with the enforcers its page names."""
    rules = _page_rules()
    rows = _matrix_rows()

    assert set(rules) == set(rows), {
        "on pages only": sorted(set(rules) - set(rows)),
        "in matrix only": sorted(set(rows) - set(rules)),
    }

    mismatch = {
        r: (sorted(rules[r][1]), sorted(rows[r]))
        for r in rules
        if rules[r][1] != rows[r]
    }
    assert not mismatch, mismatch


def test_cited_tests_exist() -> None:
    """Every test file and test function the matrix cites exists.

    A test file the matrix cites exists, and so does a test it names (`path::test`, a
    parametrised id `test[case]` as its function). The change that removes or renames
    a test updates its rows.
    """
    missing = []
    cited = sorted({enforcer for row in _matrix_rows().values() for enforcer in row})
    for enforcer in cited:
        path, _, test = enforcer.partition("::")
        if not path.startswith("tests/"):
            continue
        if not (ROOT / path).is_file():
            missing.append(f"{path} (no such file)")
            continue

        tree = ast.parse((ROOT / path).read_text())
        functions = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        }
        if test and test.split("[")[0] not in functions:
            missing.append(f"{enforcer} (no such test)")
    assert not missing, f"cited in docs/contracts/00-index.md, but missing: {missing}"


@cache
def _known_ruff_codes() -> frozenset[str]:
    """Return the code of every rule the installed ruff knows."""
    command = [sys.executable, "-m", "ruff", "rule", "--all", "--output-format", "json"]
    run = subprocess.run(command, capture_output=True, text=True, check=True)
    rules = json.loads(run.stdout)
    return frozenset(rule["code"] for rule in rules)


def _ruff_code_problem(code: str) -> str | None:
    """Say why `code` cannot enforce a rule, or return `None` when it can.

    It cannot when ruff has no such rule, or when `pyproject.toml` does not select it
    or ignores it. A code that only matches a selected prefix (`PLC9999` under `PLC`)
    is no rule.
    """
    pyproject_text = (ROOT / "pyproject.toml").read_text()
    lint = tomllib.loads(pyproject_text)["tool"]["ruff"]["lint"]

    if code not in _known_ruff_codes():
        return f"ruff code {code} is no ruff rule"
    if (
        not any(code.startswith(prefix) for prefix in lint["select"])
        or code in lint["ignore"]
    ):
        return f"ruff code {code} not selected"
    return None


def test_a_ruff_code_cited_as_an_enforcer_names_a_selected_rule() -> None:
    """Unknown and unselected ruff codes are refused, a selected rule is not.

    A code ruff does not know under a selected prefix, `[ruff:PLC9999]` under `PLC`,
    is not an enforcer.
    """
    assert _ruff_code_problem("PLC9999") == "ruff code PLC9999 is no ruff rule"
    # PLR2004 is selected through PLR, then ignored.
    assert _ruff_code_problem("PLR2004") == "ruff code PLR2004 not selected"
    assert _ruff_code_problem("PLC0415") is None


def test_cited_ruff_codes_are_selected() -> None:
    """Every ruff code a contract page cites names a selected rule."""
    missing: list[str] = []
    for rule, (page, _, para) in _page_rules().items():
        for codes in RUFF_RE.findall(para):
            for code in codes.split(","):
                if problem := _ruff_code_problem(code):
                    missing.append(f"{page} {rule}: {problem}")
    assert not missing, "\n".join(missing)


def test_no_enforcer_is_planned() -> None:
    """No contract page or matrix row cites a `[planned]` enforcer.

    An enforcer exists today or is not cited: a plan is not a check.
    """
    planned = [
        rule for rule, (_, _, para) in _page_rules().items() if "[planned" in para
    ]

    index_text = (CONTRACTS / "00-index.md").read_text()
    matrix = index_text.split("## Enforcement matrix", 1)[1]
    planned += [
        line.split("|")[1].strip()
        for line in matrix.splitlines()
        if line.startswith("| C-") and "[planned" in line
    ]
    assert not planned, f"cite an existing test or ruff code: {sorted(set(planned))}"


def _review_only() -> set[str]:
    """Return the rules whose page cites only `[review]` as enforcer."""
    return {
        rule
        for rule, (_, enforcers, _) in _page_rules().items()
        if enforcers == {"review"}
    }


def test_no_new_review_only_rule() -> None:
    """Every review-only rule is in the review-only ratchet.

    A rule is a test, a ratchet or deleted: a new rule that only review checks fails.
    """
    new = sorted(_review_only() - json.loads(REVIEW_ONLY.read_text()).keys())
    assert not new, f"give these rules a test or ruff code: {new}"


def test_review_only_ratchet_has_no_stale_entries() -> None:
    """Every entry of the review-only ratchet is still a review-only rule.

    A rule that gained a test, or was deleted, leaves the ratchet in that commit.
    """
    stale = sorted(json.loads(REVIEW_ONLY.read_text()).keys() - _review_only())
    assert not stale, (
        f"drop these entries from tests/contract/ratchets/review_only.json: {stale}"
    )

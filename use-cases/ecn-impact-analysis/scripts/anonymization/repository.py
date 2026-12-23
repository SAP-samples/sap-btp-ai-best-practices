"""Rewrite repository text files and rename files with the shared rules.

Only git-tracked files under the configured ``include`` paths are touched.
Binary files are skipped (PDF drawings are handled by ``datasets``).

Renaming: each path segment goes through ``TextAnonymizer.apply_filename``.
Because file names may use extra file-name-only rules (for example a plant
name written ``plant-a`` instead of the identifier form ``plant_a``), every
reference to a renamed file inside text is then aligned with the new name.

Example:
    >>> plan = plan_repository(root, config, anonymizer)   # doctest: +SKIP
    >>> apply_plan(root, plan)                             # doctest: +SKIP
"""

from __future__ import annotations

import fnmatch
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .config import AnonymizationConfig
from .replacer import TextAnonymizer


@dataclass
class RepositoryPlan:
    """Changes computed for the repository (nothing is written yet).

    Attributes:
        contents: ``{relative path: new text}`` for files whose text changes.
        renames: ``{old relative path: new relative path}``.
        changed_lines: ``(path, line number, old line, new line)`` for review.
    """

    contents: dict[str, str] = field(default_factory=dict)
    renames: dict[str, str] = field(default_factory=dict)
    changed_lines: list[tuple[str, int, str, str]] = field(default_factory=list)


def tracked_files(root: Path, config: AnonymizationConfig) -> list[str]:
    """Return git-tracked files under the include paths, minus excluded globs."""
    output = subprocess.run(
        ["git", "ls-files", "-z", "--", *config.repository.include],
        cwd=root, check=True, capture_output=True,
    ).stdout.decode("utf-8")
    files = [path for path in output.split("\0") if path]
    return [path for path in files if not any(fnmatch.fnmatch(path, glob) for glob in config.repository.exclude)]


def _read_text(path: Path) -> str | None:
    """Return the UTF-8 text of a file, or ``None`` for binary files."""
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def plan_repository(root: Path, config: AnonymizationConfig, anonymizer: TextAnonymizer) -> RepositoryPlan:
    """Compute new contents and new names for every tracked file in scope.

    Args:
        root: Repository root.
        config: The private configuration.
        anonymizer: The shared text engine.

    Returns:
        A ``RepositoryPlan``.
    """
    plan = RepositoryPlan()
    files = tracked_files(root, config)

    # 1. Renames, segment by segment.
    reference_fixes: dict[str, str] = {}
    for relative in files:
        parts = PurePosixPath(relative).parts
        new_parts = [anonymizer.apply_filename(part) for part in parts]
        if new_parts != list(parts):
            plan.renames[relative] = str(PurePosixPath(*new_parts))
            for old, new in zip(parts, new_parts):
                text_form = anonymizer.apply(old)
                if text_form != new:
                    reference_fixes[text_form] = new

    # 2. Contents, then align references to renamed files.
    ordered_fixes = sorted(reference_fixes.items(), key=lambda item: -len(item[0]))
    for relative in files:
        original = _read_text(root / relative)
        if original is None:
            continue
        updated = anonymizer.apply(original)
        for text_form, file_form in ordered_fixes:
            updated = updated.replace(text_form, file_form)
        if updated != original:
            plan.contents[relative] = updated
            old_lines, new_lines = original.splitlines(), updated.splitlines()
            for number, (old, new) in enumerate(zip(old_lines, new_lines), start=1):
                if old != new:
                    plan.changed_lines.append((relative, number, old, new))
    return plan


def write_review(plan: RepositoryPlan, target: Path) -> None:
    """Write a private review file listing every rename and changed line.

    The file contains original text, so it belongs in the private work folder.
    """
    lines = ["# Repository anonymization review", "", "## Renames", ""]
    lines += [f"- `{old}` -> `{new}`" for old, new in sorted(plan.renames.items())]
    lines += ["", f"## Changed lines ({len(plan.changed_lines)})", ""]
    for path, number, old, new in plan.changed_lines:
        lines += [f"### {path}:{number}", "```", f"- {old.strip()[:400]}", f"+ {new.strip()[:400]}", "```"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_plan(root: Path, plan: RepositoryPlan) -> None:
    """Write new contents, then ``git mv`` renamed files (history keeps the link)."""
    for relative, text in plan.contents.items():
        (root / relative).write_text(text, encoding="utf-8")
    for old, new in sorted(plan.renames.items()):
        (root / new).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "mv", old, new], cwd=root, check=True)

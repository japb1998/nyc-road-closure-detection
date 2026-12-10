"""Validate notebook JSON structure and Python syntax across notebooks/."""

import ast
import json
import sys
from pathlib import Path


def strip_notebook_magics(cell_source: str) -> str:
    """Replace Jupyter shell/line magics with pass-safe comments before AST parsing."""
    cleaned_lines = []
    for raw_line in cell_source.splitlines():
        stripped = raw_line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned_lines.append(f"# {raw_line}")
        else:
            cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def validate_notebook(notebook_path: Path) -> list[str]:
    """Return a list of validation errors for a single .ipynb file."""
    errors = []
    try:
        notebook_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as decode_err:
        return [f"{notebook_path}: invalid JSON ({decode_err})"]

    if "cells" not in notebook_data or not isinstance(notebook_data["cells"], list):
        return [f"{notebook_path}: missing 'cells' list"]

    for cell_idx, cell_obj in enumerate(notebook_data["cells"]):
        if cell_obj.get("cell_type") != "code":
            continue
        raw_source = "".join(cell_obj.get("source", []))
        cleaned_source = strip_notebook_magics(raw_source)
        try:
            ast.parse(cleaned_source)
        except SyntaxError as syntax_err:
            errors.append(
                f"{notebook_path} [cell {cell_idx}]: SyntaxError on line {syntax_err.lineno}: {syntax_err.msg}"
            )
    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    notebooks_dir = repo_root / "notebooks"
    notebook_paths = sorted(notebooks_dir.glob("*.ipynb"))

    if not notebook_paths:
        print(f"No notebooks found in {notebooks_dir}")
        return 1

    all_errors = []
    for notebook_path in notebook_paths:
        all_errors.extend(validate_notebook(notebook_path))

    if all_errors:
        for error_msg in all_errors:
            print(f"ERROR: {error_msg}")
        return 1

    print(f"PASSED: validated {len(notebook_paths)} notebook(s) cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

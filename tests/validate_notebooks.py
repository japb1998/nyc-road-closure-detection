"""Validate notebooks, scripts, and tests for syntax, hygiene, and style rules.

Checks across notebooks/*.ipynb, scripts/*.py, and tests/*.py:
1. Valid JSON and nbformat >= 4 structure for every notebook.
2. Zero embedded cell outputs or stale execution counts in notebooks.
3. Valid Python AST syntax (safely handling Jupyter line/shell and %% cell magics).
4. Zero single-character variable, parameter, function, class, or alias names.
5. Zero unused top-level imports across each Python file and each notebook.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

PYTHON_CELL_MAGICS = {"%%time", "%%timeit", "%%capture", "%%prun"}


def strip_notebook_magics(cell_source: str) -> str:
    """Replace Jupyter magics/shell lines with comments while preserving line numbers."""
    raw_lines = cell_source.splitlines()
    for candidate_line in raw_lines:
        stripped_first = candidate_line.strip()
        if not stripped_first:
            continue
        if stripped_first.startswith("%%"):
            magic_token = stripped_first.split(maxsplit=1)[0].lower()
            if magic_token not in PYTHON_CELL_MAGICS:
                return ""
        break

    cleaned_lines: list[str] = []
    for raw_line in raw_lines:
        stripped = raw_line.lstrip()
        if stripped.startswith(("!", "%", "?")):
            leading_ws = raw_line[: len(raw_line) - len(stripped)]
            cleaned_lines.append(f"{leading_ws}# magic_omitted")
        else:
            cleaned_lines.append(raw_line)
    return "\n".join(cleaned_lines)


def find_single_char_violations(parsed_tree: ast.AST, location_label: str) -> list[str]:
    """Return violations for any single-character identifier in parsed_tree."""
    violations: list[str] = []

    def check_name(identifier: str | None, line_num: int, kind_label: str) -> None:
        if identifier is not None and len(identifier) == 1:
            violations.append(
                f"{location_label}: line {line_num}: single-character {kind_label} '{identifier}'"
            )

    for ast_node in ast.walk(parsed_tree):
        line_num = getattr(ast_node, "lineno", 0)
        if isinstance(ast_node, ast.Name):
            check_name(ast_node.id, line_num, "variable")
        elif isinstance(ast_node, ast.arg):
            check_name(ast_node.arg, line_num, "parameter")
        elif isinstance(ast_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            check_name(ast_node.name, line_num, "function")
        elif isinstance(ast_node, ast.ClassDef):
            check_name(ast_node.name, line_num, "class")
        elif isinstance(ast_node, ast.ExceptHandler):
            check_name(ast_node.name, line_num, "exception alias")
        elif isinstance(ast_node, ast.alias):
            check_name(ast_node.asname, line_num, "import alias")
        elif isinstance(ast_node, (ast.Global, ast.Nonlocal)):
            for scoped_name in ast_node.names:
                check_name(scoped_name, line_num, "scoped variable")
        elif hasattr(ast, "MatchAs") and isinstance(ast_node, ast.MatchAs):
            check_name(ast_node.name, line_num, "match variable")
        elif hasattr(ast, "MatchStar") and isinstance(ast_node, ast.MatchStar):
            check_name(ast_node.name, line_num, "match star variable")
        elif hasattr(ast, "MatchMapping") and isinstance(ast_node, ast.MatchMapping):
            check_name(ast_node.rest, line_num, "match rest variable")

    return violations


def collect_top_level_imports(parsed_tree: ast.Module) -> dict[str, int]:
    """Collect top-level imported local names -> line number (excluding __future__)."""
    imported_names: dict[str, int] = {}
    for stmt in parsed_tree.body:
        if isinstance(stmt, ast.Import):
            for alias_node in stmt.names:
                bound_name = alias_node.asname or alias_node.name.split(".", maxsplit=1)[0]
                imported_names.setdefault(bound_name, stmt.lineno)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.module == "__future__":
                continue
            for alias_node in stmt.names:
                if alias_node.name == "*":
                    continue
                bound_name = alias_node.asname or alias_node.name
                imported_names.setdefault(bound_name, stmt.lineno)
    return imported_names


def collect_referenced_names(parsed_tree: ast.AST) -> set[str]:
    """Collect identifier names referenced in expressions or type annotations."""
    referenced: set[str] = set()
    for ast_node in ast.walk(parsed_tree):
        if isinstance(ast_node, ast.Name) and isinstance(ast_node.ctx, ast.Load):
            referenced.add(ast_node.id)
    return referenced


def validate_python_file(script_path: Path, repo_root: Path) -> list[str]:
    """Validate syntax, zero single-char names, and zero unused imports for a .py file."""
    errors: list[str] = []
    rel_label = str(script_path.relative_to(repo_root))
    try:
        raw_source = script_path.read_text(encoding="utf-8")
    except OSError as read_err:
        return [f"{rel_label}: unable to read file ({read_err})"]

    try:
        parsed_tree = ast.parse(raw_source, filename=rel_label)
    except SyntaxError as syntax_err:
        return [f"{rel_label}: line {syntax_err.lineno}: SyntaxError: {syntax_err.msg}"]

    errors.extend(find_single_char_violations(parsed_tree, rel_label))

    imported_names = collect_top_level_imports(parsed_tree)
    referenced_names = collect_referenced_names(parsed_tree)
    for imported_name, import_line in sorted(imported_names.items(), key=lambda pair: pair[1]):
        if imported_name not in referenced_names:
            errors.append(f"{rel_label}: line {import_line}: unused top-level import '{imported_name}'")

    return errors


def validate_notebook(notebook_path: Path, repo_root: Path) -> list[str]:
    """Validate JSON/nbformat, outputs, syntax, naming, and unused imports for one .ipynb."""
    errors: list[str] = []
    rel_label = str(notebook_path.relative_to(repo_root))
    try:
        notebook_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as load_err:
        return [f"{rel_label}: invalid JSON ({load_err})"]

    if not isinstance(notebook_data, dict):
        return [f"{rel_label}: root JSON value must be an object"]

    nbformat_ver = notebook_data.get("nbformat")
    if not isinstance(nbformat_ver, int) or nbformat_ver < 4:
        errors.append(f"{rel_label}: expected nbformat >= 4, got {nbformat_ver!r}")

    cells_list = notebook_data.get("cells")
    if not isinstance(cells_list, list) or len(cells_list) == 0:
        return [f"{rel_label}: missing or empty 'cells' list"]

    nb_imports: dict[str, str] = {}
    nb_referenced: set[str] = set()

    for cell_idx, cell_obj in enumerate(cells_list):
        if not isinstance(cell_obj, dict):
            errors.append(f"{rel_label} [cell {cell_idx}]: cell is not a JSON object")
            continue
        if cell_obj.get("cell_type") != "code":
            continue

        cell_outputs = cell_obj.get("outputs", [])
        if cell_outputs:
            errors.append(
                f"{rel_label} [cell {cell_idx}]: non-empty embedded outputs ({len(cell_outputs)} item(s))"
            )
        if cell_obj.get("execution_count") is not None:
            errors.append(
                f"{rel_label} [cell {cell_idx}]: non-null execution_count ({cell_obj.get('execution_count')})"
            )

        raw_field = cell_obj.get("source", "")
        raw_source = "".join(raw_field) if isinstance(raw_field, list) else str(raw_field)
        cleaned_source = strip_notebook_magics(raw_source)
        if not cleaned_source.strip():
            continue

        cell_label = f"{rel_label} [cell {cell_idx}]"
        try:
            parsed_tree = ast.parse(cleaned_source, filename=cell_label)
        except SyntaxError as syntax_err:
            errors.append(f"{cell_label}: line {syntax_err.lineno}: SyntaxError: {syntax_err.msg}")
            continue

        errors.extend(find_single_char_violations(parsed_tree, cell_label))
        for imported_name, import_line in collect_top_level_imports(parsed_tree).items():
            nb_imports.setdefault(imported_name, f"{cell_label}: line {import_line}")
        nb_referenced.update(collect_referenced_names(parsed_tree))

    for imported_name, import_loc in nb_imports.items():
        if imported_name not in nb_referenced:
            errors.append(f"{import_loc}: unused top-level import '{imported_name}'")

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    notebooks_dir = repo_root / "notebooks"
    scripts_dir = repo_root / "scripts"
    tests_dir = repo_root / "tests"

    notebook_paths = sorted(notebooks_dir.glob("*.ipynb")) if notebooks_dir.exists() else []
    script_paths = sorted(scripts_dir.glob("*.py")) if scripts_dir.exists() else []
    test_paths = sorted(tests_dir.glob("*.py")) if tests_dir.exists() else []

    if not notebook_paths:
        print(f"ERROR: No notebooks found in {notebooks_dir}")
        return 1

    all_errors: list[str] = []
    for notebook_path in notebook_paths:
        all_errors.extend(validate_notebook(notebook_path, repo_root))
    for python_path in [*script_paths, *test_paths]:
        all_errors.extend(validate_python_file(python_path, repo_root))

    if all_errors:
        for error_msg in all_errors:
            print(f"ERROR: {error_msg}")
        return 1

    print(
        f"PASSED: validated {len(notebook_paths)} notebook(s) and "
        f"{len(script_paths) + len(test_paths)} Python file(s) cleanly."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

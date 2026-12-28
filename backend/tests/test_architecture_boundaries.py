"""Architecture boundary tests enforcing AGENTS.md dependency rules."""

import ast
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"


def _imported_modules(package_dir: Path) -> set[str]:
    modules: set[str] = set()
    for py_file in package_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    modules.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module)
    return modules


def test_intelligence_never_imports_measurement() -> None:
    imports = _imported_modules(APP_DIR / "intelligence")
    forbidden = {m for m in imports if m == "app.measurement" or m.startswith("app.measurement.")}
    assert not forbidden, f"Intelligence must not import measurement: {forbidden}"


def test_experimentation_never_imports_measurement() -> None:
    imports = _imported_modules(APP_DIR / "experimentation")
    forbidden = {m for m in imports if m == "app.measurement" or m.startswith("app.measurement.")}
    assert not forbidden, f"Experimentation must not import measurement: {forbidden}"


def test_data_and_core_stay_framework_independent() -> None:
    for pkg in ("data", "core"):
        imports = _imported_modules(APP_DIR / pkg)
        forbidden = {
            m
            for m in imports
            if m == "fastapi"
            or m.startswith("fastapi.")
            or m.startswith("app.api")
            or m.startswith("app.measurement")
        }
        assert not forbidden, f"app.{pkg} must stay framework/collector independent: {forbidden}"

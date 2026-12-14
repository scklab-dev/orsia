"""Check per-function Lizard metrics against reviewed, versioned allowances.

The JSON report is a candidate inventory for review. Normal checks never update
allowances. Python AST locations verify implementation coverage and qualify
method names; C/C++ metrics use Lizard's lexical reader without preprocessing.
"""

import argparse
import ast
import json
import sys
import tomllib
from collections import Counter
from contextlib import redirect_stderr
from fnmatch import fnmatchcase
from importlib.metadata import version
from io import StringIO
from pathlib import Path

import lizard


def main() -> int:
    """Report the current inventory or enforce the repository's allowances."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="print candidate inventory JSON")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        config = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["orsia-complexity"]
        metadata = {
            "schema": 1,
            "lizard": version("lizard"),
            "scope": config["scope"],
            "limits": config["limits"],
        }
        metrics, file_count = measure_sources(root, config["scope"])
        current = excessive_metrics(metrics, config["limits"])
        if args.report:
            print(json.dumps({**metadata, "functions": current}, indent=2, sort_keys=True))
            return 0
        baseline = json.loads((root / config["baseline"]).read_text())
        if any(baseline.get(key) != value for key, value in metadata.items()):
            raise ValueError("baseline tool version, scope or limits differ; review a fresh report")
        failures = compare_allowances(current, baseline["functions"], config["limits"])
        for failure in failures:
            print(failure, file=sys.stderr)
        print(
            f"Lizard {metadata['lizard']}: {file_count} files, {len(metrics)} functions, "
            f"{len(current)} functions above limits, {len(failures)} baseline differences."
        )
        return int(bool(failures))
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        print(f"Complexity check failed: {error}", file=sys.stderr)
        return 2


def measure_sources(
    root: Path, scope: dict[str, list[str]]
) -> tuple[dict[str, dict[str, int]], int]:
    """Measure configured files serially and reject missing Python bodies.

    Args:
        root: Repository root, also used for stable relative file identities.
        scope: Root globs, suffixes and exclusion globs from the check configuration.

    Returns:
        Per-function CCN, NLOC and parameter counts, and the analyzed file count.

    Raises:
        ValueError: A root is empty, analysis fails or implementations are missing.
    """
    paths = _source_paths(root, scope)
    metrics: dict[str, dict[str, int]] = {}
    for path in paths:
        source = path.read_text(encoding="utf-8")
        diagnostics = StringIO()
        with redirect_stderr(diagnostics):
            analysis = lizard.analyze_file.analyze_source_code(str(path), source)
        if diagnostics.getvalue():
            raise ValueError(f"{path}: {diagnostics.getvalue().strip()}")
        names = _python_names(source, analysis.function_list) if path.suffix == ".py" else {}
        occurrences: Counter[str] = Counter()
        for function in analysis.function_list:
            name = names.get(function.start_line, function.long_name)
            if name is None:
                raise ValueError(f"{path}: Lizard returned an unnamed function")
            occurrences[name] += 1
            identity = f"{path.relative_to(root).as_posix()}::{name}#{occurrences[name]}"
            metrics[identity] = {
                "ccn": function.cyclomatic_complexity,
                "nloc": function.nloc,
                "parameters": function.parameter_count,
            }
    if not metrics:
        raise ValueError("analysis found no functions")
    return metrics, len(paths)


def excessive_metrics(
    metrics: dict[str, dict[str, int]], limits: dict[str, int]
) -> dict[str, dict[str, int]]:
    """Return only metrics strictly above their configured limits."""
    excessive = {
        name: {metric: value for metric, value in values.items() if value > limits[metric]}
        for name, values in metrics.items()
    }
    return {name: values for name, values in excessive.items() if values}


def compare_allowances(
    current: dict[str, dict[str, int]],
    allowances: dict[str, dict[str, int]],
    limits: dict[str, int],
) -> list[str]:
    """Reject new/increased violations and allowances that need tightening.

    Improved or removed violations also fail so that old allowances cannot hide
    later regressions. The caller must review and decrease those entries.
    """
    failures = []
    for name in sorted(current.keys() | allowances.keys()):
        actual = current.get(name, {})
        allowed = allowances.get(name, {})
        for metric in sorted(actual.keys() | allowed.keys()):
            value = actual.get(metric)
            previous = allowed.get(metric)
            if value == previous:
                continue
            limit = limits[metric]
            if value is None or (previous is not None and value < previous):
                failures.append(
                    f"{name}: tighten stale {metric} allowance {previous} (limit {limit})"
                )
            else:
                failures.append(
                    f"{name}: {metric}={value} exceeds allowance "
                    f"{previous if previous is not None else limit} (limit {limit})"
                )
    return failures


def _source_paths(root: Path, scope: dict[str, list[str]]) -> list[Path]:
    paths: set[Path] = set()
    for pattern in scope["roots"]:
        selected = {
            path
            for directory in root.glob(pattern)
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix in scope["suffixes"]
            and not any(fnmatchcase(path.relative_to(root).as_posix(), p) for p in scope["exclude"])
        }
        if not selected:
            raise ValueError(f"no source files for root pattern {pattern!r}")
        paths.update(selected)
    return sorted(paths)


def _python_names(source: str, functions: list[lizard.FunctionInfo]) -> dict[int, str]:
    definitions = _python_definitions(ast.parse(source))
    found = {function.start_line for function in functions}
    missing = {
        line: name
        for line, (name, node) in definitions.items()
        if line not in found and not _declaration_only(node)
    }
    if missing:
        raise ValueError(f"Lizard missed Python implementations: {missing}")
    if found - definitions.keys():
        raise ValueError("Lizard returned Python functions without matching AST definitions")
    return {line: name for line, (name, _) in definitions.items()}


def _python_definitions(
    node: ast.AST, prefix: str = ""
) -> dict[int, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    definitions = {}
    for child in ast.iter_child_nodes(node):
        owner = prefix
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            owner = f"{prefix}.{child.name}" if prefix else child.name
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions[child.lineno] = (owner, child)
        definitions.update(_python_definitions(child, owner))
    return definitions


def _declaration_only(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return all(
        isinstance(statement, ast.Pass)
        or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and (statement.value.value is Ellipsis or isinstance(statement.value.value, str))
        )
        for statement in node.body
    )


if __name__ == "__main__":
    sys.exit(main())

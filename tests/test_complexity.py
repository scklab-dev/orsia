"""Regression checks for the maintained complexity gate and its parser coverage."""

import json
import subprocess
import sys
from pathlib import Path

import lizard
import pytest

from scripts.check_complexity import (
    _python_names,
    compare_allowances,
    excessive_metrics,
    measure_sources,
)

LIMITS = {"ccn": 20, "nloc": 150, "parameters": 8}
SCOPE = {
    "roots": ["src"],
    "suffixes": [".py", ".cpp", ".h"],
    "exclude": ["**/generated/**", "**/vendor/**", "**/build/**"],
}


def test_limits_are_strict_and_independent():
    assert excessive_metrics({"f": LIMITS}, LIMITS) == {}
    for metric, limit in LIMITS.items():
        values = {**LIMITS, metric: limit + 1}
        assert excessive_metrics({"f": values}, LIMITS) == {"f": {metric: limit + 1}}


def test_baseline_accepts_unchanged_violations():
    baseline = {"a": {"ccn": 21}, "b": {"nloc": 151, "parameters": 9}}
    assert compare_allowances(baseline, baseline, LIMITS) == []
    assert compare_allowances({}, {}, LIMITS) == []


@pytest.mark.parametrize(
    "current",
    [
        {"a": {"ccn": 22}},
        {"b": {"ccn": 21}},  # One removal cannot compensate for a new violation.
        {"a": {"ccn": 21, "parameters": 9}},
        {},
    ],
)
def test_new_worse_and_removed_violations_fail(current):
    assert compare_allowances(current, {"a": {"ccn": 21}}, LIMITS)


def test_improved_metric_must_be_tightened_before_it_can_regress():
    initial = {"f": {"ccn": 25}}
    improved = {"f": {"ccn": 23}}
    assert "tighten" in compare_allowances(improved, initial, LIMITS)[0]
    assert compare_allowances(improved, improved, LIMITS) == []
    assert "exceeds" in compare_allowances(initial, improved, LIMITS)[0]


def test_python_generics_methods_async_and_nested_definitions(tmp_path):
    source = """from typing import overload
class First[T]:
    def choose(self, x: T) -> T:
        def nested(y):
            return y
        if x:
            return nested(x)
        return x
class Second:
    def choose(self, x):
        return x
@overload
def identity[T](x: T) -> T: ...
def identity[T](x: T) -> T:
    return x
async def run(x):
    return x
"""
    (tmp_path / "src").mkdir()
    (tmp_path / "src/model.py").write_text(source)
    metrics, count = measure_sources(tmp_path, SCOPE)
    assert count == 1
    assert metrics["src/model.py::First.choose#1"]["ccn"] == 2
    assert metrics["src/model.py::First.choose.nested#1"]["ccn"] == 1
    assert metrics["src/model.py::Second.choose#1"]["ccn"] == 1
    assert metrics["src/model.py::identity#1"]["parameters"] == 1
    assert metrics["src/model.py::run#1"]["nloc"] == 2
    (tmp_path / "src/model.py").write_text("\n\n" + source)
    assert measure_sources(tmp_path, SCOPE)[0] == metrics


def test_missing_implementation_is_an_error():
    with pytest.raises(ValueError, match="missed Python implementations"):
        _python_names("def hidden():\n    return 1\n", [])
    assert _python_names("def declared(): ...\n", []) == {1: "declared"}
    with pytest.raises(ValueError, match="without matching AST"):
        _python_names(
            "pass",
            lizard.analyze_file.analyze_source_code(
                "x.py", "def f():\n    return 1\n"
            ).function_list,
        )


def test_cpp_templates_overloads_and_methods(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/kernel.h").write_text("""namespace science {
template<class T> T positive(T x) { if (x > 0) return x; return 0; }
double apply(double x) { return x; }
double apply(double x, double y) { return x + y; }
struct Model { double value(double x) { return x; } };
}
""")
    metrics, count = measure_sources(tmp_path, SCOPE)
    assert count == 1
    assert len(metrics) == 4
    assert sorted(value["parameters"] for value in metrics.values()) == [1, 1, 1, 2]
    assert sorted(value["ccn"] for value in metrics.values()) == [1, 1, 1, 2]


@pytest.mark.parametrize("metric", ["ccn", "nloc", "parameters"])
def test_parser_detects_deliberate_threshold_crossings(tmp_path, metric):
    (tmp_path / "src").mkdir()
    sources = {
        "ccn": "def f(x):\n" + "    if x:\n        x -= 1\n" * 20 + "    return x\n",
        "nloc": "def f(x):\n" + "    x += 1\n" * 150 + "    return x\n",
        "parameters": "def f(a,b,c,d,e,f,g,h,i):\n    return a\n",
    }
    (tmp_path / "src/probe.py").write_text(sources[metric])
    metrics, _ = measure_sources(tmp_path, SCOPE)
    excessive = excessive_metrics(metrics, LIMITS)
    assert excessive["src/probe.py::f#1"][metric] > LIMITS[metric]
    assert compare_allowances(excessive, {}, LIMITS)


def test_single_line_body_is_reported_as_missing(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/probe.py").write_text("def f(): return 1\n")
    with pytest.raises(ValueError, match="missed Python implementations"):
        measure_sources(tmp_path, SCOPE)


def test_parser_diagnostic_fails_closed(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/probe.py").write_text("def f():\n    return 1\n")
    analyze = lizard.analyze_file.analyze_source_code

    def diagnosed_analysis(filename, source):
        print("parser diagnostic", file=sys.stderr)
        return analyze(filename, source)

    monkeypatch.setattr(lizard.analyze_file, "analyze_source_code", diagnosed_analysis)
    with pytest.raises(ValueError, match="parser diagnostic"):
        measure_sources(tmp_path, SCOPE)


def test_scope_and_errors(tmp_path):
    with pytest.raises(ValueError, match="no source files"):
        measure_sources(tmp_path, SCOPE)
    (tmp_path / "src/generated").mkdir(parents=True)
    (tmp_path / "src/generated/bad.py").write_text("invalid python")
    (tmp_path / "src/empty.py").write_text("# no functions\n")
    with pytest.raises(ValueError, match="no functions"):
        measure_sources(tmp_path, SCOPE)
    (tmp_path / "src/empty.py").write_text("def f():\n    return 1\n")
    metrics, count = measure_sources(tmp_path, SCOPE)
    assert count == 1
    assert list(metrics) == ["src/empty.py::f#1"]
    (tmp_path / "src/empty.py").write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        measure_sources(tmp_path, SCOPE)


def test_cli_exit_codes_and_read_only_baseline(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/check_complexity.py").write_bytes(
        (root / "scripts/check_complexity.py").read_bytes()
    )
    (tmp_path / "src").mkdir()
    source = tmp_path / "src/model.py"
    source.write_text("def f(x):\n    return x\n")
    (tmp_path / "pyproject.toml").write_text("""[tool.orsia-complexity]
baseline = "baseline.json"
[tool.orsia-complexity.limits]
ccn = 20
nloc = 150
parameters = 8
[tool.orsia-complexity.scope]
roots = ["src"]
suffixes = [".py"]
exclude = []
""")
    command = [sys.executable, str(tmp_path / "scripts/check_complexity.py")]
    report = subprocess.run([*command, "--report"], capture_output=True, text=True, check=True)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(report.stdout)
    passing = subprocess.run(command, capture_output=True, text=True)
    assert passing.returncode == 0, passing.stderr
    source.write_text("def f(a,b,c,d,e,f,g,h,i):\n    return a\n")
    failing = subprocess.run(command, capture_output=True, text=True)
    assert failing.returncode == 1
    assert "parameters=9" in failing.stderr
    assert baseline.read_text() == report.stdout
    contents = json.loads(report.stdout)
    contents["lizard"] = "different-version"
    baseline.write_text(json.dumps(contents))
    mismatch = subprocess.run(command, capture_output=True, text=True)
    assert mismatch.returncode == 2
    assert "tool version" in mismatch.stderr
    baseline.unlink()
    missing = subprocess.run(command, capture_output=True, text=True)
    assert missing.returncode == 2

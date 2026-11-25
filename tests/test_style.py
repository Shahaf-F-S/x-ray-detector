"""The repository's code style: ruff layout, block spacing and keyword arguments (see `tools/`)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = ("xray_detector", "tests", "demos", "tools")
TARGET_VERSION_RULES = "I,UP"
"""Sorted imports and the idioms of the target Python version (`tool.ruff.target-version`)."""


def _run(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *arguments, *CODE], cwd=ROOT, capture_output=True, text=True)


def _require_ruff() -> None:
    if importlib.util.find_spec("ruff") is None:
        pytest.skip("ruff is not installed (pip install -e .[dev])")


def test_layout_follows_ruff_format():
    _require_ruff()
    result = _run("-m", "ruff", "format", "--check")
    assert result.returncode == 0, result.stdout + result.stderr


def test_imports_are_sorted_and_use_the_target_python():
    _require_ruff()
    result = _run("-m", "ruff", "check", "--select", TARGET_VERSION_RULES)
    assert result.returncode == 0, result.stdout + result.stderr


def test_blocks_are_separated_by_blank_lines_and_functions_are_not_nested():
    result = _run("tools/block_style.py", "--check")
    assert result.returncode == 0, result.stdout


def test_non_main_arguments_are_passed_by_keyword():
    result = _run("tools/keyword_arguments.py")
    assert result.returncode == 0, result.stdout

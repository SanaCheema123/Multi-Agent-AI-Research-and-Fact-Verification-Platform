
"""Tests for the project environment."""

import importlib
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEPENDENCIES = [
    "fastapi",
    "uvicorn",
    "streamlit",
    "pydantic",
    "requests",
    "dotenv",
    "pandas",
    "sklearn",
]


def test_python_version() -> None:
    """Check Python version."""
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("module_name", DEPENDENCIES)
def test_dependencies(module_name: str) -> None:
    """Check required libraries."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_project_folders() -> None:
    """Check modular project structure."""
    folders = [
        "src/retrieval",
        "src/verification",
        "src/agents",
        "src/citation",
        "src/report",
        "app",
        "eval",
        "data",
        "results",
    ]

    for folder in folders:
        assert (PROJECT_ROOT / folder).is_dir(), (
            f"Missing folder: {folder}"
        )


def test_virtual_environment() -> None:
    """Check isolated Python environment."""
    assert sys.prefix != sys.base_prefix

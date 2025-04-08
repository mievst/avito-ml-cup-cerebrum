"""Базовые тесты."""

import pytest

from src import __version__


def test_version() -> None:
    """Проверка версии проекта."""
    assert __version__ == "0.1.0"


def test_basic_math() -> None:
    """Тривиальный тест для примера."""
    assert 1 + 1 == 2
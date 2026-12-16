"""Tests for the Postgres loader settings."""

import pytest

from serving.load import jdbc_options


def test_jdbc_options_defaults(monkeypatch):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw")
    options = jdbc_options()
    assert options["url"] == "jdbc:postgresql://localhost:5432/batatastream"
    assert options["user"] == "batata"
    assert options["password"] == "pw"


def test_jdbc_options_env(monkeypatch):
    monkeypatch.setenv("POSTGRES_URL", "jdbc:postgresql://postgres:5432/batatastream")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw")
    assert jdbc_options()["url"] == "jdbc:postgresql://postgres:5432/batatastream"


def test_jdbc_options_needs_password(monkeypatch):
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    with pytest.raises(KeyError):
        jdbc_options()

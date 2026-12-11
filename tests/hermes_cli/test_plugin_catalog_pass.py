"""A catalog pass shares one parse of each catalog file among the reads inside it, and the parsed files are
dropped when the last open pass ends: a gateway does not hold the parsed catalog after its start reads."""

from __future__ import annotations

import threading

import pytest

import hermes_cli.plugin_catalog as catalog


@pytest.fixture
def catalog_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_YAML_CACHE", {})
    for name in ("alpha", "beta"):
        (tmp_path / f"{name}.yaml").write_text(
            f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: one\n",
            encoding="utf-8")
    return tmp_path


@pytest.fixture
def parsed(monkeypatch):
    texts: list[str] = []
    real = catalog.yaml.safe_load
    monkeypatch.setattr(catalog.yaml, "safe_load", lambda text: texts.append(text) or real(text))
    return texts


def test_the_parsed_catalog_is_dropped_when_the_pass_ends(catalog_dir):
    with catalog.catalog_pass():
        assert [e.name for e in catalog.load_catalog(catalog_dir)] == ["alpha", "beta"]
        assert len(catalog._YAML_CACHE) == 2

    assert catalog._YAML_CACHE == {}


def test_a_second_read_inside_a_pass_parses_nothing(catalog_dir, parsed):
    with catalog.catalog_pass():
        catalog.load_catalog(catalog_dir)
        parsed.clear()
        assert [e.name for e in catalog.load_catalog(catalog_dir)] == ["alpha", "beta"]

    assert parsed == []


def test_overlapping_passes_share_the_parse_until_the_last_one_ends(catalog_dir, parsed):
    """The launch recovery, the platform reconcile and each served profile's recovery overlap on their own
    threads: the first to finish must not drop what the others are still reading."""
    first_read = threading.Event()
    first_may_end = threading.Event()

    def first_pass() -> None:
        with catalog.catalog_pass():
            catalog.load_catalog(catalog_dir)
            first_read.set()
            assert first_may_end.wait(timeout=10)

    first = threading.Thread(target=first_pass)
    first.start()
    try:
        assert first_read.wait(timeout=10)
        with catalog.catalog_pass():
            parsed.clear()
            catalog.load_catalog(catalog_dir)
            assert parsed == []
            first_may_end.set()
            first.join(timeout=10)
            assert not first.is_alive()
            assert len(catalog._YAML_CACHE) == 2  # the second pass is still open
            catalog.load_catalog(catalog_dir)
            assert parsed == []
    finally:
        first_may_end.set()
        first.join(timeout=10)

    assert catalog._YAML_CACHE == {}


def test_a_pass_that_raises_still_drops_the_parse(catalog_dir):
    with pytest.raises(RuntimeError), catalog.catalog_pass():
        catalog.load_catalog(catalog_dir)
        raise RuntimeError("install failed")

    assert catalog._YAML_CACHE == {}
    with catalog.catalog_pass():  # the count came back down: a new pass is the only one open
        catalog.load_catalog(catalog_dir)
    assert catalog._YAML_CACHE == {}

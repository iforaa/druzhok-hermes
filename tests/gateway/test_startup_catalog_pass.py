"""The gateway-start plugin recovery reads the whole plugin catalog; once it is over the gateway must not keep
the parsed catalog (~14 MB) for the rest of its life."""

from __future__ import annotations

import hermes_cli.plugin_catalog as catalog


def test_the_gateway_start_recovery_drops_the_parsed_catalog_when_it_ends(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    entries = tmp_path / "catalog"
    entries.mkdir()
    for name in ("alpha", "beta"):
        (entries / f"{name}.yaml").write_text(
            f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: one\n",
            encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    monkeypatch.setattr(catalog, "_YAML_CACHE", {})
    held: list[int] = []

    def recover_in(home, *, report):
        catalog.load_catalog(entries)
        held.append(len(catalog._YAML_CACHE))
        return []

    monkeypatch.setattr("hermes_cli.left_core_migration.recover_at_startup", lambda **_: [])
    monkeypatch.setattr("hermes_cli.catalog_platforms.recover_in", recover_in)
    from gateway.run_startup import recover_left_core_at_gateway_start

    recover_left_core_at_gateway_start()

    assert held == [2]
    assert catalog._YAML_CACHE == {}

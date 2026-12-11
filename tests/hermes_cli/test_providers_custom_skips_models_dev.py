"""A ``custom`` endpoint without a ``catalog_provider`` alias is never in models.dev: resolving it must not
load the models.dev registry, which a gateway would then keep parsed for its whole life. With an alias the
catalog entry still backs it."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli.providers import get_provider, is_routing_aggregator

_REGISTRY = {"deepseek": {"id": "deepseek", "name": "DeepSeek", "env": ["DEEPSEEK_API_KEY"],
                          "api": "https://api.deepseek.com/v1", "doc": "https://deepseek.example/docs",
                          "models": {}}}


def _config(config):
    def _cfg_get(*keys, default=None, config_=config, **_):
        node = config_
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node
    return patch("agent.models_dev._cfg_get", side_effect=_cfg_get)


def _registry_reads(reads: list):
    def fetch(*_args, **_kwargs):
        reads.append(1)
        return _REGISTRY
    return patch("agent.models_dev.fetch_models_dev", side_effect=fetch)


@pytest.mark.parametrize("name", ["custom", "custom:gw"])
def test_custom_without_an_alias_never_loads_models_dev(name):
    reads: list = []
    with _config({"providers": {"gw": {"api": "http://gw.internal/v1"}}}), _registry_reads(reads):
        pdef = get_provider(name)
        get_provider(name, allow_network=False)
        is_routing_aggregator(name)

    assert reads == []
    assert pdef is None or pdef.source != "models.dev"


def test_custom_with_a_catalog_provider_alias_gets_the_models_dev_entry():
    reads: list = []
    config = {"providers": {"gw": {"api": "http://gw.internal/v1", "catalog_provider": "deepseek"}}}
    with _config(config), _registry_reads(reads):
        pdef = get_provider("custom:gw")

    assert reads
    assert pdef is not None and pdef.source == "models.dev"
    assert pdef.name == "DeepSeek" and "DEEPSEEK_API_KEY" in pdef.api_key_env_vars


def test_a_custom_named_profile_with_a_models_dev_id_keeps_its_catalog_entry():
    reads: list = []
    with _config({}), _registry_reads(reads), \
            patch("agent.models_dev._profile_models_dev_ids", return_value={"custom:gw": "deepseek"}):
        pdef = get_provider("custom:gw")

    assert reads
    assert pdef is not None and pdef.source == "models.dev" and pdef.name == "DeepSeek"


def test_a_raw_models_dev_alias_loads_the_registry_on_a_cold_cache():
    """No memory or disk cache yet: the alias is validated against the offline cache, which is empty, so
    the lookup itself must still reach the registry rather than be skipped as uncatalogued."""
    import agent.models_dev as md

    registry = {"rawvendor": {"id": "rawvendor", "name": "Raw Vendor", "env": [], "api": "", "models": {}}}

    cache: dict = {}

    def fetch(*_args, allow_network=True, **_kwargs):
        if allow_network:
            cache.update(registry)  # a network fetch fills the in-memory cache, as fetch_models_dev does
        return cache

    config = {"providers": {"gw": {"api": "http://gw.internal/v1", "catalog_provider": "rawvendor"}}}
    with _config(config), patch.object(md, "fetch_models_dev", side_effect=fetch):
        get_provider("custom:gw")
        pdef = get_provider("custom:gw")

    assert pdef is not None and pdef.name == "Raw Vendor"

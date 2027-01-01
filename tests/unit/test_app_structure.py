from importlib import import_module

import pytest

LAYERS = [
    "agents",
    "analyzers",
    "clients",
    "core",
    "db",
    "detectors",
    "middlewares",
    "models",
    "orchestrators",
    "preprocessors",
    "prompts",
    "renderers",
    "repositories",
    "routers",
    "schemas",
    "services",
]


@pytest.mark.parametrize("layer", LAYERS)
def test_import_when_layer_is_scaffolded_succeeds(layer: str) -> None:
    assert import_module(f"app.{layer}").__doc__

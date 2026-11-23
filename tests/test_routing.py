import pytest

from aicme_arb_bench import routing

REGISTRY = {"anthropic/claude-opus-5-5": {"default_parameters": {"reasoning_effort": "max"}, "max_tokens": 128000}}


def test_native_twin_sets_effort_budget_and_cache() -> None:
    route = routing.resolve_route("openrouter/anthropic/claude-opus-5.5", registry=REGISTRY)
    assert (route.native_twin, route.effort, route.max_tokens, route.cache) == (
        "anthropic/claude-opus-5-5",
        "max",
        128000,
        True,
    )
    body = route.extra_body()
    assert body["provider"] == {
        "order": ["anthropic"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
    }
    assert body["verbosity"] == "max" and body["cache_control"] == {"type": "ephemeral"}


def test_open_weight_models_are_pinned_to_their_hosts() -> None:
    route = routing.resolve_route("openrouter/deepseek/deepseek-v4.1-flash-1017", registry={})
    assert route.extra_body()["provider"]["order"] == ["together", "fireworks"]
    assert (route.effort, route.effort_source) == ("high", "documented")


def test_zero_retention_endpoints() -> None:
    assert routing.resolve_route("openrouter/x-ai/grok-4.7", registry={}).extra_body()["provider"]["zdr"] is True


def test_unknown_lab_and_bad_effort_fail() -> None:
    with pytest.raises(routing.RouteError):
        routing.resolve_route("openrouter/unknown/model", registry={})
    with pytest.raises(routing.RouteError):
        routing.resolve_route("openrouter/anthropic/claude-opus-5.5", "extreme", registry=REGISTRY)

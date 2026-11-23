"""OpenRouter routes: one key for every lab, each model served as its lab serves it.

A model id `openrouter/<lab>/<model>` resolves to a route that fixes four things OpenRouter would otherwise choose:

- provider: the lab's own endpoint (FIRST_PARTY), or for an open-weight model the hosts in OPEN_WEIGHT, in order, with
  no fallback, every request parameter required, and no endpoint that keeps or trains on what is sent;
- reasoning effort: the model's own default from model-library's registry (its native twin), or the documented
  setting in DOCUMENTED for models without one, unless overridden;
- output budget: the twin's max_tokens, or the documented one;
- caching: Anthropic's automatic cache breakpoints for Anthropic models.

Each run records the route it sent, so a result can be traced to exactly how the model was called.
"""

import functools
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import model_library.providers.openai.openai as openai_provider
from model_library.providers.delegates.openrouter import OpenRouterModel
from model_library.register_models import (
    BaseProviderProperties,
    CacheCost,
    CostProperties,
    DefaultParameters,
    ModelConfig,
    Properties,
    Supports,
    get_model_registry,
    update_registries,
)
from model_library.registry_utils import get_registry_model

OPENROUTER_API = "https://openrouter.ai/api/v1"
PREFIX = "openrouter/"
FIRST_PARTY = {
    "anthropic": "anthropic",
    "openai": "openai",
    "google": "google-ai-studio",
    "x-ai": "xai",
    "mistralai": "mistral",
    "inception": "inception",
    "moonshotai": "moonshotai",
    "qwen": "alibaba",
    "bytedance-seed": "seed",
}
ZDR = {"x-ai/grok-4.7", "x-ai/grok-4.5", "mistralai/mistral-large-4-0"}
OPEN_WEIGHT = {
    "deepseek/deepseek-v4.1-flash-1017": ("together", "fireworks"),
    "deepseek/deepseek-v4-pro-0813": ("together", "nebius"),
    "meta/muse-spark-open": ("together", "fireworks"),
    "reflection/beam-1.0-501b-a23b": ("together", "digitalocean"),
    "minimax/minimax-m3": ("together",),
    "moonshotai/kimi-k3": ("together", "fireworks"),
}
HIGH_128K = {"effort": "high", "max_tokens": 128_000}
HIGH_64K = {"effort": "high", "max_tokens": 65_536}
DOCUMENTED = {
    "google/gemini-4-argon": HIGH_128K,
    "x-ai/grok-4.7": HIGH_128K,
    "x-ai/grok-4.5": HIGH_128K,
    "mistralai/mistral-large-4-0": HIGH_128K,
    "moonshotai/kimi-k3.1-pro": HIGH_128K,
    "bytedance-seed/seed-2-1-turbo": HIGH_128K,
    "inception/mercury-3": HIGH_64K,
    "qwen/qwen3.8-max-prime": HIGH_64K,
    "qwen/qwen3.8-max-0902": HIGH_64K,
    **{model: HIGH_128K for model in OPEN_WEIGHT},
}
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_CHOICES = ("native", *EFFORTS)
REQUEST_TIMEOUT_SECONDS = 600.0
CONNECT_TIMEOUT_SECONDS = 30.0
CLIENT_FACTORY = "create_openai_client_with_defaults"


class RouteError(ValueError):
    pass


def is_openrouter(model: str) -> bool:
    return model.startswith(PREFIX)


@dataclass(frozen=True)
class Route:
    model: str
    openrouter_id: str
    lab: str
    native_twin: str | None
    effort: str
    effort_source: str
    max_tokens: int | None
    provider: str
    cache: bool
    hosts: tuple[str, ...] = ()

    def extra_body(self, reasoning: bool = True) -> dict[str, Any]:
        """The OpenRouter fields merged into every chat-completions request."""
        body: dict[str, Any] = {}
        if reasoning:
            body["reasoning"] = {"enabled": True, "effort": self.effort}
        if self.lab == "anthropic":
            body["verbosity"] = self.effort
        body["provider"] = {
            "order": [self.provider, *self.hosts],
            "allow_fallbacks": False,
            "require_parameters": True,
            "data_collection": "deny",
        }
        if self.openrouter_id in ZDR:
            body["provider"]["zdr"] = True
        if self.cache:
            body["cache_control"] = {"type": "ephemeral"}
        return body

    def record(self) -> dict[str, Any]:
        return {**asdict(self), "via": "openrouter", "request_fields": self.extra_body()}


def openrouter_id(model: str) -> str:
    if not is_openrouter(model) or model.count("/") < 2:
        raise RouteError(f"{model!r} is not an OpenRouter id (openrouter/<lab>/<model>)")
    return model[len(PREFIX) :]


def twin_candidates(or_id: str) -> list[str]:
    """Registry ids that may name the same model: as is, and with version dots as dashes."""
    return list(dict.fromkeys([or_id, re.sub(r"(?<=\d)\.(?=\d)", "-", or_id)]))


def twin_effort(defaults: dict[str, Any]) -> str | None:
    for key in ("compute_effort", "reasoning_effort"):
        if isinstance(value := defaults.get(key), str) and value in EFFORTS:
            return value
    return None


def resolve_route(
    model: str, effort: str = "native", *, registry: dict[str, dict[str, Any]], max_tokens: int | None = None
) -> Route:
    """`registry` maps native ids to {"default_parameters": {...}, "max_tokens": int} (see native_registry)."""
    or_id = openrouter_id(model)
    lab = or_id.split("/", 1)[0]
    if effort not in EFFORT_CHOICES:
        raise RouteError(f"effort {effort!r}; choose one of {', '.join(EFFORT_CHOICES)}")
    provider, *hosts = OPEN_WEIGHT.get(or_id) or (FIRST_PARTY.get(lab),)
    if provider is None:
        raise RouteError(f"no first-party OpenRouter provider known for {lab!r}: add it to FIRST_PARTY or OPEN_WEIGHT")
    twin = next((c for c in twin_candidates(or_id) if c in registry), None)
    entry = registry.get(twin, {}) if twin else {}
    documented = DOCUMENTED.get(or_id) if twin is None else None

    if effort == "native" and documented:
        chosen, source = documented["effort"], "documented"
    elif effort == "native":
        chosen = twin_effort(entry.get("default_parameters", {}))
        if chosen is None:
            raise RouteError(f"no native effort known for {model}; pass an effort level")
        source = "native_twin"
    else:
        chosen, source = effort, "cli"

    budget = max_tokens or (
        entry.get("default_parameters", {}).get("max_tokens")
        or entry.get("max_tokens")
        or (documented or {}).get("max_tokens")
    )
    return Route(
        model=model,
        openrouter_id=or_id,
        lab=lab,
        native_twin=twin,
        effort=chosen,
        effort_source=source,
        max_tokens=int(budget) if budget else None,
        provider=provider,
        cache=lab == "anthropic",
        hosts=tuple(hosts),
    )


def native_registry() -> dict[str, dict[str, Any]]:
    out = {}
    for key, cfg in get_model_registry().items():
        if key.startswith(PREFIX) or getattr(cfg, "properties", None) is None:
            continue
        out[key] = {
            "default_parameters": cfg.default_parameters.model_dump(exclude_none=True),
            "max_tokens": cfg.properties.max_tokens,
        }
    return out


def _catalogue_entry(or_id: str, timeout: int = 30) -> dict[str, Any]:
    with urllib.request.urlopen(f"{OPENROUTER_API}/models", timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))["data"]
    for entry in data:
        if entry.get("id") == or_id:
            return entry
    raise RouteError(f"{or_id} is not in the OpenRouter catalogue")


def _registry_entry(route: Route, catalogue: dict[str, Any] | None = None) -> ModelConfig:
    """A model-library ModelConfig for the route: the twin's capabilities and prices, else the live catalogue's."""
    key = route.model
    common = {
        "provider_name": "openrouter",
        "provider_endpoint": route.openrouter_id,
        "full_key": key,
        "slug": key.replace("/", "_"),
        "provider_properties": BaseProviderProperties(),
        "alternative_keys": [],
        "rate_limit": None,
        "default_parameters": DefaultParameters(max_tokens=route.max_tokens),
    }
    if route.native_twin:
        twin = get_model_registry()[route.native_twin]
        return twin.model_copy(deep=True, update={**common, "label": f"{twin.label} (via OpenRouter)"})
    if catalogue is None:
        raise RouteError(f"{key}: no native twin and no catalogue entry")
    pricing = catalogue.get("pricing") or {}
    params = set(catalogue.get("supported_parameters") or [])

    def per_m(field: str) -> float:
        return round(float(pricing.get(field) or 0) * 1e6, 6)

    cache = None
    if pricing.get("input_cache_read") or pricing.get("input_cache_write"):
        cache = CacheCost(read=per_m("input_cache_read") or None, write=per_m("input_cache_write") or None)
    top = catalogue.get("top_provider") or {}
    return ModelConfig(
        **common,
        company=route.lab,
        label=f"{catalogue.get('name') or route.openrouter_id} (via OpenRouter)",
        open_source=False,
        supports=Supports(
            images=False,
            audio=False,
            transcription=False,
            videos=False,
            files=False,
            batch=False,
            temperature="temperature" in params,
            tools="tools" in params,
            output_schema="structured_outputs" in params,
        ),
        properties=Properties(
            context_window=int(catalogue.get("context_length") or 0),
            max_tokens=int(route.max_tokens or top.get("max_completion_tokens") or 0),
            reasoning_model="reasoning" in params,
        ),
        costs_per_million_token=CostProperties(input=per_m("prompt"), output=per_m("completion"), cache=cache),
    )


def _register(route: Route) -> None:
    if route.model not in get_model_registry():
        catalogue = None if route.native_twin else _catalogue_entry(route.openrouter_id)
        update_registries({route.model: _registry_entry(route, catalogue)})


def _install_request_timeout() -> None:
    """Gives every request model-library's OpenAI client makes a timeout, so a stalled stream fails instead of hanging."""
    original = getattr(openai_provider, CLIENT_FACTORY)
    if getattr(original, "__wrapped__", None):
        return
    timeout = httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS, read=REQUEST_TIMEOUT_SECONDS)

    @functools.wraps(original)
    def factory(*args: Any, **kwargs: Any) -> Any:
        return original(*args, **kwargs).with_options(timeout=timeout)

    setattr(openai_provider, CLIENT_FACTORY, factory)


def create_llm(route: Route, llm_config: Any) -> Any:
    """The registry model for the route, with every request carrying route.extra_body()."""
    _install_request_timeout()
    _register(route)
    if llm_config.max_tokens is None and route.max_tokens:
        llm_config = llm_config.model_copy(update={"max_tokens": route.max_tokens})
    llm = get_registry_model(route.model, llm_config)
    if not isinstance(llm, OpenRouterModel):
        raise RouteError(f"{route.model} did not resolve to model-library's OpenRouter provider ({type(llm).__name__})")
    llm._get_extra_body = lambda: route.extra_body(reasoning=bool(llm.reasoning))
    return llm

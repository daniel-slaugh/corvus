"""Provider construction, model selection and discovery."""

from collections.abc import Sequence

from .providers.base import Provider, ProviderError
from .providers.ollama import DEFAULT_URL, OllamaProvider
from .providers.openai import DEFAULT_KEY_ENV, OpenAIProvider


def production(settings: dict) -> list[Provider]:
    options = settings.get("providers", {})
    openai = options.get("openai", {})
    return [
        OllamaProvider(options.get("ollama", {}).get("base_url", DEFAULT_URL)),
        OpenAIProvider(openai.get("api_key_env", DEFAULT_KEY_ENV), openai.get("auth", "api_key")),
    ]


class Router:
    def __init__(self, providers: Sequence[Provider], settings: dict):
        self.providers = {provider.name: provider for provider in providers}
        self.options = settings.get("providers", {})
        for name in self.options:
            if name not in self.providers:
                raise ValueError(f"Unknown provider '{name}'")
        defaults = settings.get("defaults", {})
        self.default = defaults.get("provider", providers[0].name)
        if self.default not in self.providers:
            raise ValueError(f"Unknown default provider '{self.default}'")
        self.model = defaults.get("model", "qwen3:8b")

    def enabled(self, name: str) -> bool:
        return self.options.get(name, {}).get("enabled", name != "openai")

    def get(self, name: str) -> Provider:
        if name not in self.providers:
            raise ValueError(f"Unknown provider '{name}'")
        if not self.enabled(name):
            raise ValueError(f"Provider '{name}' is disabled")
        return self.providers[name]

    def resolve(
        self, override: str | None, previous: tuple[str, str] | None = None
    ) -> tuple[Provider, str]:
        if previous and override is None:
            # Stored model IDs are already unqualified, even if they contain '/'.
            return self.get(previous[0]), previous[1]
        name = previous[0] if previous else self.default
        model = self.model if override is None else override
        prefix, slash, rest = model.partition("/")
        if slash and rest.startswith("/"):
            name, model = prefix, rest[1:]  # provider//model requires a known provider
        elif slash and prefix in self.providers:
            name, model = prefix, rest
        elif slash and name != "ollama":
            raise ValueError(f"Unknown provider '{prefix}' (use {name}/{model} for a namespace)")
        if not model or any(c.isspace() for c in model) or "" in model.split("/"):
            raise ValueError(f"Invalid model name '{model}'")
        return self.get(name), model

    def discover(self, selected: str | None) -> tuple[list[tuple[str, str, str]], list[str]]:
        providers = [self.get(selected)] if selected is not None else [
            p for p in self.providers.values() if self.enabled(p.name)
        ]
        rows = []
        failures = []
        for provider in providers:
            try:
                for model in provider.list_models():
                    display = getattr(provider, "display_names", {}).get(model)
                    label = f"{model} ({display})" if display and display != model else model
                    rows.append((provider.name, label, provider.location(model, refresh=False)))
            except ProviderError as error:
                failures.append(f"{provider.name}: {error}")
        if failures and not rows:
            raise ProviderError("\n".join(failures))
        return rows, failures

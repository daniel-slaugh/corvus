from typing import Protocol


class ProviderError(Exception):
    """A provider could not complete the requested operation."""


class ModelProvider(Protocol):
    def list_models(self) -> list[str]: ...

from collections.abc import Generator, Sequence
from typing import Literal, Protocol, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderError(Exception):
    """Inference service or response failure."""


class Provider(Protocol):
    name: str
    is_local: bool

    def list_models(self) -> list[str]: ...

    def chat(
        self, messages: Sequence[Message], model: str
    ) -> Generator[str, None, None]:
        """Yield text fragments and release resources on completion or close()."""
        ...

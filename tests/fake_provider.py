from collections.abc import Callable, Generator, Iterable, Sequence

from corvus.providers.base import Message


class FakeProvider:
    name = "fake"
    is_local = True

    def __init__(self):
        self.requests: list[tuple[list[Message], str]] = []
        self.stream: Callable[[], Iterable[str]] = lambda: ["reply"]
        self.closed = 0

    def list_models(self) -> list[str]:
        return ["one", "two"]

    def chat(
        self, messages: Sequence[Message], model: str
    ) -> Generator[str, None, None]:
        self.requests.append((list(messages), model))
        try:
            yield from self.stream()
        finally:
            self.closed += 1

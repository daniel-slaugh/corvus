from collections.abc import Callable, Generator, Iterable, Sequence

from corvus.providers.base import Location, Message


class FakeProvider:
    def __init__(self, name: str = "fake", location: Location = "local"):
        self.name = name
        self.inference = location
        self.requests: list[tuple[list[Message], str]] = []
        self.stream: Callable[[], Iterable[str]] = lambda: ["reply"]
        self.closed = 0

    def location(self, model: str, *, refresh: bool = True) -> Location:
        return self.inference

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

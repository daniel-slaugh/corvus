"""Assemble provider-neutral request messages without changing session history."""

from collections.abc import Sequence
from dataclasses import dataclass

from .providers.base import Message


@dataclass(frozen=True)
class BuiltContext:
    messages: list[Message]
    estimated_tokens: int
    omitted_messages: int


class InputBudgetError(ValueError):
    """Mandatory request content does not fit the input budget."""


def estimate_tokens(message: Message) -> int:
    """Allow four tokens for framing and one per four UTF-8 bytes, rounded up."""
    return 4 + (len(message["content"].encode("utf-8")) + 3) // 4


def build_context(
    references: Sequence[Message], history: Sequence[Message],
    prompt: str | None, input_budget: int | None = None,
) -> BuiltContext:
    """Keep ordered system/file references and the newest whole turns that fit.

    Only a promptless preview uses None. An empty string is still a real message.
    """
    if input_budget is not None and input_budget <= 0:
        raise ValueError("Input budget must be a positive integer.")

    current: list[Message] = [] if prompt is None else [{"role": "user", "content": prompt}]
    total = sum(estimate_tokens(message) for message in (*references, *current))
    if input_budget is not None and total > input_budget:
        raise InputBudgetError(
            f"Mandatory context requires an estimated {total} input tokens "
            f"(budget: {input_budget}). Increase --input-budget or shorten the "
            "prompt, system instructions, or context files."
        )

    start = len(history)
    while start:
        # A user prompt starts a turn, even if a provider failure left it unanswered.
        turn = start - 1
        while turn > 0 and history[turn]["role"] == "assistant":
            turn -= 1
        cost = sum(estimate_tokens(message) for message in history[turn:start])
        if input_budget is not None and total + cost > input_budget:
            break
        total += cost
        start = turn

    messages = [message.copy() for message in references]
    messages.extend(message.copy() for message in history[start:])
    messages.extend(current)
    return BuiltContext(messages, total, start)

"""Context provenance and transmission rules shared by all providers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .providers.base import Location

Privacy = Literal["unrestricted", "confirm", "local"]
POLICIES = ("unrestricted", "confirm", "local")


def strictest(*policies: Privacy) -> Privacy:
    return max(policies, key=POLICIES.index)


def decision(privacy: Privacy, location: Location) -> Literal["allow", "confirm", "deny"]:
    if location == "local" or privacy == "unrestricted":
        return "allow"
    return "confirm" if privacy == "confirm" else "deny"


@dataclass(frozen=True)
class Context:
    system_path: Path | None
    files: tuple[Path, ...]
    privacy: Privacy
    workspace: str | None = None
    project: str | None = None
    profile: str | None = None

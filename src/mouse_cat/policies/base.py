from __future__ import annotations

from typing import Protocol, TypeVar


ObservationT = TypeVar("ObservationT")
ActionT = TypeVar("ActionT")


class Policy(Protocol[ObservationT, ActionT]):
    def reset(self, seed: int | None = None) -> None: ...

    def act(self, observation: ObservationT) -> ActionT: ...


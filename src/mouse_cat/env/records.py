from __future__ import annotations

from dataclasses import dataclass, field

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.result import EpisodeResult
from mouse_cat.core.state import GameState
from mouse_cat.observation.models import ObservationPair


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    state_before: GameState
    observations: ObservationPair
    mouse_action: MouseAction
    cat_action: CatAction
    state_after: GameState
    mouse_reward: float
    cat_reward: float
    mouse_action_clipped: bool
    cat_action_clipped: bool
    mouse_speed_cost: float
    mouse_acceleration_cost: float
    mouse_turning_cost: float
    mouse_recovery: float
    mouse_exhausted_duration: float
    mouse_exhaustion_event: bool
    cat_burst_activated: bool
    cat_invalid_burst_request: bool
    cat_mode_durations: tuple[float, float, float, float]


@dataclass(slots=True)
class EpisodeTrace:
    initial_state: GameState
    transitions: list[TransitionRecord] = field(default_factory=list)
    result: EpisodeResult | None = None

    @property
    def states(self) -> list[GameState]:
        return [self.initial_state, *(item.state_after for item in self.transitions)]

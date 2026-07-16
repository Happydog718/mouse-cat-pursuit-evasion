from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TerminationReason(str, Enum):
    MOUSE_ESCAPED = "mouse_escaped"
    MOUSE_CAPTURED = "mouse_captured"
    TIME_LIMIT = "time_limit"


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    reason: TerminationReason
    winner: str
    terminal_time: float
    shore_angle: float | None = None
    cat_angle: float | None = None
    angular_separation: float | None = None


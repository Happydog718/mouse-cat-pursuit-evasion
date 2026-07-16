from __future__ import annotations

from dataclasses import dataclass

from mouse_cat.core.state import CatState, MouseState


@dataclass(frozen=True, slots=True)
class MouseObservation:
    time: float
    self_state: MouseState
    observed_cat: CatState


@dataclass(frozen=True, slots=True)
class CatObservation:
    time: float
    self_state: CatState
    observed_mouse: MouseState


@dataclass(frozen=True, slots=True)
class ObservationPair:
    mouse: MouseObservation
    cat: CatObservation


def full_observations(time: float, mouse: MouseState, cat: CatState) -> ObservationPair:
    # Reconstructing states creates independent, read-only NumPy buffers. This
    # prevents a policy from mutating simulator state through its observation.
    mouse_self = MouseState(mouse.position, mouse.velocity, mouse.stamina)
    mouse_seen = MouseState(mouse.position, mouse.velocity, mouse.stamina)
    cat_self = CatState(
        cat.angle,
        cat.angular_velocity,
        cat.mode,
        cat.mode_time_remaining,
        cat.burst_available,
    )
    cat_seen = CatState(
        cat.angle,
        cat.angular_velocity,
        cat.mode,
        cat.mode_time_remaining,
        cat.burst_available,
    )
    return ObservationPair(
        mouse=MouseObservation(time, mouse_self, cat_seen),
        cat=CatObservation(time, cat_self, mouse_seen),
    )


from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mouse_cat.core.action import CatAction, MouseAction
from mouse_cat.core.config import GameConfig
from mouse_cat.core.geometry import (
    circular_distance,
    first_segment_circle_intersection,
    position_angle,
    wrap_angle,
)
from mouse_cat.core.result import EpisodeResult, TerminationReason
from mouse_cat.core.state import CatMode, CatState, GameState, MouseState
from mouse_cat.dynamics.integrator import integrate_cat, integrate_mouse
from mouse_cat.env.records import EpisodeTrace, TransitionRecord
from mouse_cat.observation.models import ObservationPair, full_observations


@dataclass(frozen=True, slots=True)
class StepOutput:
    state: GameState
    observations: ObservationPair
    mouse_reward: float
    cat_reward: float
    terminated: bool
    result: EpisodeResult | None
    mouse_action_clipped: bool
    cat_action_clipped: bool


class MouseCatEnv:
    """Deterministic M1 environment with full, instantaneous observations."""

    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()
        self._rng = np.random.default_rng()
        self.state: GameState
        self.observations: ObservationPair
        self.result: EpisodeResult | None
        self.trace: EpisodeTrace
        self.reset()

    def reset(
        self,
        *,
        seed: int | None = None,
        mouse_position: tuple[float, float] | None = None,
        mouse_velocity: tuple[float, float] | None = None,
        cat_angle: float | None = None,
    ) -> tuple[GameState, ObservationPair]:
        self._rng = np.random.default_rng(seed)
        position = mouse_position or self.config.initial_mouse_position
        velocity = mouse_velocity or self.config.initial_mouse_velocity
        if float(np.linalg.norm(position)) >= self.config.radius:
            raise ValueError("the mouse must reset strictly inside the pool")
        if float(np.linalg.norm(velocity)) > self.config.mouse_max_speed + 1e-12:
            raise ValueError("reset mouse velocity exceeds mouse_max_speed")

        stamina_config = self.config.mouse_stamina
        mouse = MouseState(
            position=position,
            velocity=velocity,
            stamina=stamina_config.initial_stamina,
            exhausted=stamina_config.enabled
            and stamina_config.initial_stamina <= 0.0,
        )
        cat = CatState(
            angle=wrap_angle(
                self.config.initial_cat_angle if cat_angle is None else cat_angle
            ),
            mode=CatMode.NORMAL,
            burst_available=self.config.cat_burst.enabled,
        )
        self.state = GameState(time=0.0, step_count=0, mouse=mouse, cat=cat)
        self.observations = full_observations(0.0, mouse, cat)
        self.result = None
        self.trace = EpisodeTrace(initial_state=self.state)
        return self.state, self.observations

    def step(self, mouse_action: MouseAction, cat_action: CatAction) -> StepOutput:
        if self.state.terminated:
            raise RuntimeError("cannot step a terminated environment; call reset()")

        state_before = self.state
        observations_before = self.observations
        remaining = self.config.max_time - state_before.time
        dt = min(self.config.dt, max(remaining, 0.0))
        if dt <= 0.0:
            return self._terminate_at_time_limit(state_before)

        mouse_step = integrate_mouse(state_before.mouse, mouse_action, self.config, dt)
        cat_step = integrate_cat(state_before.cat, cat_action, self.config, dt)
        mouse_action_clipped = (
            mouse_step.acceleration_clipped or mouse_step.velocity_clipped
        )
        cat_action_clipped = cat_step.angular_velocity_clipped

        fraction = first_segment_circle_intersection(
            state_before.mouse.position,
            mouse_step.state.position,
            self.config.radius,
        )
        effective_mouse_step = mouse_step
        effective_dt = dt

        if fraction is not None:
            effective_dt = dt * fraction
            contact_step = integrate_mouse(
                state_before.mouse, mouse_action, self.config, dt * fraction
            )
            effective_mouse_step = contact_step
            contact_cat_step = integrate_cat(
                state_before.cat, cat_action, self.config, dt * fraction
            )
            next_state, result = self._shore_contact_state(
                state_before,
                mouse_step.state,
                contact_step.state,
                contact_cat_step.state,
                dt,
                fraction,
            )
            mouse_reward = (
                1.0 if result.reason is TerminationReason.MOUSE_ESCAPED else -1.0
            )
            cat_reward = -mouse_reward
        else:
            next_time = state_before.time + dt
            timed_out = next_time >= self.config.max_time - 1e-12
            next_state = GameState(
                time=next_time,
                step_count=state_before.step_count + 1,
                mouse=mouse_step.state,
                cat=cat_step.state,
                terminated=timed_out,
            )
            result = None
            mouse_reward = 0.0
            cat_reward = 0.0
            if timed_out:
                result = EpisodeResult(
                    reason=TerminationReason.TIME_LIMIT,
                    winner="cat",
                    terminal_time=next_time,
                )
                mouse_reward, cat_reward = -1.0, 1.0

        self.state = next_state
        self.result = result
        self.observations = full_observations(
            next_state.time, next_state.mouse, next_state.cat
        )
        record = TransitionRecord(
            state_before=state_before,
            observations=observations_before,
            mouse_action=mouse_action,
            cat_action=cat_action,
            state_after=next_state,
            mouse_reward=mouse_reward,
            cat_reward=cat_reward,
            mouse_action_clipped=mouse_action_clipped,
            cat_action_clipped=cat_action_clipped,
            mouse_speed_cost=effective_mouse_step.speed_cost,
            mouse_acceleration_cost=effective_mouse_step.acceleration_cost,
            mouse_turning_cost=effective_mouse_step.turning_cost,
            mouse_recovery=effective_mouse_step.recovery,
            mouse_exhausted_duration=(
                effective_dt if state_before.mouse.exhausted else 0.0
            ),
            mouse_exhaustion_event=(
                not state_before.mouse.exhausted and next_state.mouse.exhausted
            ),
            cat_burst_activated=cat_step.burst_activated,
            cat_invalid_burst_request=cat_step.invalid_burst_request,
            cat_mode_durations=(
                contact_cat_step.mode_durations
                if fraction is not None
                else cat_step.mode_durations
            ),
        )
        self.trace.transitions.append(record)
        if result is not None:
            self.trace.result = result

        return StepOutput(
            state=next_state,
            observations=self.observations,
            mouse_reward=mouse_reward,
            cat_reward=cat_reward,
            terminated=next_state.terminated,
            result=result,
            mouse_action_clipped=mouse_action_clipped,
            cat_action_clipped=cat_action_clipped,
        )

    def _shore_contact_state(
        self,
        previous: GameState,
        proposed_mouse: MouseState,
        contact_mouse: MouseState,
        contact_cat: CatState,
        dt: float,
        fraction: float,
    ) -> tuple[GameState, EpisodeResult]:
        contact_position = previous.mouse.position + fraction * (
            proposed_mouse.position - previous.mouse.position
        )
        norm = float(np.linalg.norm(contact_position))
        if norm > 0:
            contact_position = contact_position * (self.config.radius / norm)
        shore_angle = position_angle(contact_position)
        if shore_angle is None:
            raise RuntimeError("a circle contact point cannot be the pool center")

        contact_time = previous.time + fraction * dt
        cat_angle = contact_cat.angle
        separation = circular_distance(cat_angle, shore_angle)
        captured = separation <= self.config.capture_angle + 1e-12
        reason = (
            TerminationReason.MOUSE_CAPTURED
            if captured
            else TerminationReason.MOUSE_ESCAPED
        )
        winner = "cat" if captured else "mouse"
        mouse = MouseState(
            position=contact_position,
            velocity=contact_mouse.velocity,
            stamina=contact_mouse.stamina,
            exhausted=contact_mouse.exhausted,
        )
        cat = contact_cat
        state = GameState(
            time=contact_time,
            step_count=previous.step_count + 1,
            mouse=mouse,
            cat=cat,
            terminated=True,
        )
        result = EpisodeResult(
            reason=reason,
            winner=winner,
            terminal_time=contact_time,
            shore_angle=shore_angle,
            cat_angle=cat_angle,
            angular_separation=separation,
        )
        return state, result

    def _terminate_at_time_limit(self, state: GameState) -> StepOutput:
        result = EpisodeResult(
            reason=TerminationReason.TIME_LIMIT,
            winner="cat",
            terminal_time=state.time,
        )
        self.state = GameState(
            time=state.time,
            step_count=state.step_count,
            mouse=state.mouse,
            cat=state.cat,
            terminated=True,
        )
        self.result = result
        self.trace.result = result
        self.observations = full_observations(
            self.state.time, self.state.mouse, self.state.cat
        )
        return StepOutput(
            state=self.state,
            observations=self.observations,
            mouse_reward=-1.0,
            cat_reward=1.0,
            terminated=True,
            result=result,
            mouse_action_clipped=False,
            cat_action_clipped=False,
        )

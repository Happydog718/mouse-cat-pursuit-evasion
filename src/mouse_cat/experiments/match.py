from __future__ import annotations

from mouse_cat.env.records import EpisodeTrace
from mouse_cat.env.simulator import MouseCatEnv
from mouse_cat.policies.base import Policy


def run_episode(
    env: MouseCatEnv,
    mouse_policy: Policy,
    cat_policy: Policy,
    *,
    seed: int | None = None,
) -> EpisodeTrace:
    _, observations = env.reset(seed=seed)
    mouse_policy.reset(seed)
    cat_policy.reset(None if seed is None else seed + 1)

    while not env.state.terminated:
        mouse_action = mouse_policy.act(observations.mouse)
        cat_action = cat_policy.act(observations.cat)
        output = env.step(mouse_action, cat_action)
        observations = output.observations
    return env.trace


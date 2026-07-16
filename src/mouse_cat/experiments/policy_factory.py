from __future__ import annotations

from mouse_cat.core.config import GameConfig
from mouse_cat.policies.cat import AngleFollowCatPolicy, InterceptCatPolicy
from mouse_cat.policies.mouse import OrbitDashMousePolicy, RadialMousePolicy


MOUSE_POLICY_NAMES = ("radial", "orbit-dash")
CAT_POLICY_NAMES = ("angle-follow", "intercept")


def make_mouse_policy(name: str, config: GameConfig):
    if name == "radial":
        return RadialMousePolicy(config)
    if name == "orbit-dash":
        return OrbitDashMousePolicy(config)
    raise ValueError(f"unknown mouse policy {name!r}; choose from {MOUSE_POLICY_NAMES}")


def make_cat_policy(name: str, config: GameConfig):
    if name == "angle-follow":
        return AngleFollowCatPolicy(config)
    if name == "intercept":
        return InterceptCatPolicy(config)
    raise ValueError(f"unknown cat policy {name!r}; choose from {CAT_POLICY_NAMES}")


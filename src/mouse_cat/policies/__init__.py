"""Baseline policies for the deterministic game."""

from mouse_cat.policies.cat import AngleFollowCatPolicy, InterceptCatPolicy
from mouse_cat.policies.mouse import OrbitDashMousePolicy, RadialMousePolicy

__all__ = [
    "AngleFollowCatPolicy",
    "InterceptCatPolicy",
    "OrbitDashMousePolicy",
    "RadialMousePolicy",
]


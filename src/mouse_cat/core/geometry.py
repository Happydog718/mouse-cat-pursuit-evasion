from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike


TAU = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Return an angle in [-pi, pi)."""

    return (float(angle) + math.pi) % TAU - math.pi


def signed_angular_difference(target: float, source: float) -> float:
    """Shortest signed rotation from source to target."""

    return wrap_angle(target - source)


def circular_distance(angle_a: float, angle_b: float) -> float:
    return abs(signed_angular_difference(angle_a, angle_b))


def position_angle(position: ArrayLike, *, center_tolerance: float = 1e-12) -> float | None:
    vector = np.asarray(position, dtype=np.float64)
    if vector.shape != (2,):
        raise ValueError("position must be a two-dimensional vector")
    if float(np.linalg.norm(vector)) <= center_tolerance:
        return None
    return math.atan2(float(vector[1]), float(vector[0]))


def clip_norm(vector: ArrayLike, maximum: float) -> tuple[np.ndarray, bool]:
    if maximum < 0:
        raise ValueError("maximum must be nonnegative")
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= maximum or norm == 0.0:
        return np.array(value, dtype=np.float64, copy=True), False
    return np.array(value * (maximum / norm), dtype=np.float64), True


def first_segment_circle_intersection(
    start: ArrayLike,
    end: ArrayLike,
    radius: float,
    *,
    tolerance: float = 1e-12,
) -> float | None:
    """Return the first segment fraction at which the circle is reached.

    The intended use has ``start`` strictly inside the circle. Returning a
    fraction instead of a point lets the simulator interpolate time and cat
    position consistently.
    """

    p0 = np.asarray(start, dtype=np.float64)
    p1 = np.asarray(end, dtype=np.float64)
    if p0.shape != (2,) or p1.shape != (2,):
        raise ValueError("start and end must be two-dimensional")
    if radius <= 0:
        raise ValueError("radius must be positive")

    radius_sq = radius * radius
    start_sq = float(np.dot(p0, p0))
    if start_sq >= radius_sq - tolerance:
        return 0.0
    if float(np.dot(p1, p1)) < radius_sq - tolerance:
        return None

    direction = p1 - p0
    a = float(np.dot(direction, direction))
    if a <= tolerance:
        return None
    b = 2.0 * float(np.dot(p0, direction))
    c = start_sq - radius_sq
    discriminant = b * b - 4.0 * a * c
    if discriminant < -tolerance:
        return None
    discriminant = max(discriminant, 0.0)
    root = math.sqrt(discriminant)
    candidates = [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]
    valid = [min(max(value, 0.0), 1.0) for value in candidates if -tolerance <= value <= 1.0 + tolerance]
    return min(valid) if valid else None


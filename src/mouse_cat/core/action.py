from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from mouse_cat.core.state import readonly_vec2


@dataclass(frozen=True, slots=True)
class MouseAction:
    acceleration: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "acceleration", readonly_vec2(self.acceleration))


@dataclass(frozen=True, slots=True)
class CatAction:
    angular_velocity: float
    activate_burst: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.angular_velocity):
            raise ValueError("cat angular velocity must be finite")
        if not isinstance(self.activate_burst, (bool, np.bool_)):
            raise ValueError("activate_burst must be a boolean")
        object.__setattr__(self, "activate_burst", bool(self.activate_burst))

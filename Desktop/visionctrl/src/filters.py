"""
One Euro Filter (Casiez et al., 2012).

Chosen over plain EMA because it adapts cutoff frequency to signal speed:
slow, precise pointer motion gets heavy smoothing, fast motion gets low
lag. This is what makes a MediaPipe-driven cursor feel usable instead of
laggy-then-jittery.
"""
import time
from typing import Optional


class _LowPassFilter:
    __slots__ = ("_y", "_initialized")

    def __init__(self):
        self._y = 0.0
        self._initialized = False

    def filter(self, x: float, alpha: float) -> float:
        if not self._initialized:
            self._y = x
            self._initialized = True
        else:
            self._y = alpha * x + (1.0 - alpha) * self._y
        return self._y

    @property
    def last_value(self) -> float:
        return self._y


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * 3.14159265 * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Filters a single scalar stream. Instantiate one per axis (x, y)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time: Optional[float] = None

    def filter(self, x: float, timestamp: Optional[float] = None) -> float:
        t = timestamp if timestamp is not None else time.monotonic()
        if self._last_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(t - self._last_time, 1e-6)
        self._last_time = t

        prev_x = self._x_filter.last_value
        dx = (x - prev_x) / dt if self._x_filter._initialized else 0.0
        edx = self._dx_filter.filter(dx, _alpha(self.d_cutoff, dt))

        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter.filter(x, _alpha(cutoff, dt))

    def reset(self):
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time = None


class PointerSmoother:
    """Convenience wrapper: one filter for x, one for y."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def smooth(self, x: float, y: float) -> tuple:
        t = time.monotonic()
        return self._fx.filter(x, t), self._fy.filter(y, t)

    def reset(self):
        self._fx.reset()
        self._fy.reset()

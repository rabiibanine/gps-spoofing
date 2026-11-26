"""The planned route and the geometry we need from it."""

import numpy as np


class Route:
    def __init__(self, points: np.ndarray):
        self.points = points  # shape (N, 2): columns are x, y
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])  # distance along the route

    def nearest_index(self, x: float, y: float) -> int:
        d2 = (self.points[:, 0] - x) ** 2 + (self.points[:, 1] - y) ** 2
        return int(np.argmin(d2))

    def target_point(self, x: float, y: float, lookahead: float):
        """Point on the route `lookahead` metres ahead of the closest point."""
        i = self.nearest_index(x, y)
        j = int(np.searchsorted(self.s, self.s[i] + lookahead))
        j = min(j, len(self.points) - 1)
        return self.points[j]

    def cross_track_error(self, x: float, y: float) -> float:
        """Signed sideways distance to the route (positive = left of the route)."""
        i = self.nearest_index(x, y)
        i = min(i, len(self.points) - 2)
        tangent = self.points[i + 1] - self.points[i]
        offset = np.array([x, y]) - self.points[i]
        return float(
            (tangent[0] * offset[1] - tangent[1] * offset[0]) / np.linalg.norm(tangent)
        )

    def left_normal(self, x: float, y: float) -> np.ndarray:
        """Unit vector pointing to the LEFT of the route's direction of travel."""
        i = self.nearest_index(x, y)
        i = min(i, len(self.points) - 2)
        t = self.points[i + 1] - self.points[i]
        t = t / np.linalg.norm(t)
        return np.array([-t[1], t[0]])

    def initial_heading(self) -> float:
        d = self.points[1] - self.points[0]
        return float(np.arctan2(d[1], d[0]))

    def is_finished(self, x: float, y: float) -> bool:
        return self.nearest_index(x, y) >= len(self.points) - 2


def make_sine_route(cfg) -> Route:
    x = np.arange(0.0, cfg.route_length, cfg.route_spacing)
    y = cfg.route_amplitude * np.sin(2 * np.pi * x / cfg.route_wavelength)
    return Route(np.column_stack([x, y]))

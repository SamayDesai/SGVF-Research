"""Boundary waypoint samplers compatible with the GVF repository.

RoundedSquare/FigureEight are closed curves. YJunction is three separate
segments sharing an endpoint; never connect the branch tips to each other.
"""
import numpy as np


def rounded_square_waypoints(half_size=3.0, radius=0.5, points_per_arc=129):
    if not 0 < radius <= half_size or points_per_arc < 2:
        raise ValueError("Require 0 < radius <= half_size and points_per_arc >= 2")
    a = half_size - radius
    arcs = []
    for i, center in enumerate([(a, a), (-a, a), (-a, -a), (a, -a)]):
        theta = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, points_per_arc)
        arcs.append(np.asarray(center) + radius * np.column_stack((np.cos(theta), np.sin(theta))))
    return np.concatenate(arcs).astype(np.float32)


def figure_eight_waypoints(a=2.5, b=1.5, num_points=2048):
    if a <= 0 or b <= 0 or num_points < 8:
        raise ValueError("Require positive a/b and at least 8 points")
    t = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    return np.column_stack((a * np.sin(t), b * np.sin(2 * t))).astype(np.float32)


def y_junction_segments():
    return np.array([
        [[0.0, -2.5], [0.0, 0.0]],
        [[0.0, 0.0], [-2.0, 2.0]],
        [[0.0, 0.0], [2.0, 2.0]],
    ], dtype=np.float32)


class WaypointSampleable:
    """Uniform-by-length sampling on a piecewise-linear boundary, not its interior."""
    def __init__(self, device, waypoints=None, segments=None, closed=False, noise_std=0.0):
        self.device = device
        self.noise_std = float(noise_std)
        self.waypoints = None if waypoints is None else np.asarray(waypoints, dtype=np.float32)
        if segments is None:
            if self.waypoints is None or len(self.waypoints) < 2:
                raise ValueError("Provide at least two waypoints, or explicit segments")
            starts = self.waypoints if closed else self.waypoints[:-1]
            ends = np.roll(self.waypoints, -1, axis=0) if closed else self.waypoints[1:]
            segments = np.stack((starts, ends), axis=1)
        segments = np.asarray(segments, dtype=np.float32)
        if segments.ndim != 3 or segments.shape[1:] != (2, 2) or not np.isfinite(segments).all():
            raise ValueError("segments must be finite and shaped (N, 2, 2)")
        if self.noise_std < 0:
            raise ValueError("noise_std must be nonnegative")
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        keep = lengths > 1e-7
        self.segments = segments[keep]
        lengths = lengths[keep]
        if not len(lengths):
            raise ValueError("At least one nonzero segment is required")
        self.probabilities = lengths / lengths.sum()
        self._torch_cache = None

    @property
    def dim(self):
        return 2

    def sample(self, num_samples):
        import torch
        if num_samples < 0:
            raise ValueError("num_samples must be nonnegative")
        if self._torch_cache is None:
            edges = torch.as_tensor(self.segments, dtype=torch.float32, device=self.device)
            probabilities = torch.as_tensor(self.probabilities, dtype=torch.float32, device=self.device)
            self._torch_cache = (edges, probabilities)
        edges, probabilities = self._torch_cache
        if num_samples == 0:
            return torch.empty((0, 2), device=self.device)
        index = torch.multinomial(probabilities, num_samples, replacement=True)
        edge = edges[index]
        fraction = torch.rand((num_samples, 1), device=self.device)
        samples = edge[:, 0] + fraction * (edge[:, 1] - edge[:, 0])
        if self.noise_std:
            samples = samples + self.noise_std * torch.randn_like(samples)
        return samples


def make_new_shape(taskname, device):
    if taskname == "RoundedSquare":
        return WaypointSampleable(device, rounded_square_waypoints(radius=0.5), closed=True)
    if taskname == "RoundedSquareR1":
        return WaypointSampleable(device, rounded_square_waypoints(radius=1.0), closed=True)
    if taskname == "FigureEight":
        return WaypointSampleable(device, figure_eight_waypoints(), closed=True)
    if taskname == "YJunction":
        return WaypointSampleable(device, segments=y_junction_segments())
    raise ValueError(f"Unknown new shape: {taskname}")

"""
Torch wrapper so the new waypoint distributions drop into the existing pipeline
(train_score.py / train_tangent.py / path_following.py) exactly like
SquareSampleable, HexagonSampleable, ...

    from core.waypoint_sampleable import make_waypoint_sampleable, get_start_tensor
    p_data = make_waypoint_sampleable('figure_eight', 'nonuniform', num_waypoints=1000, device=device)
    x0_list = get_start_tensor('figure_eight', device=device)   # list of (1,2) tensors
"""
from typing import List, Optional

import numpy as np
import torch

from core.base_distributions import Sampleable
from core.waypoints import make_shape, sample_waypoints, get_start_positions


class WaypointSampleable(Sampleable):
    """A FIXED set of N waypoints; sample(n) draws n of them (like InputdataSampleable)."""

    def __init__(self, device: torch.device, points: np.ndarray, shuffle: bool = True):
        self.device = device
        self.shuffle = shuffle
        self.samples = torch.as_tensor(points, dtype=torch.float32, device=device)

    @property
    def dim(self) -> int:
        return 2

    def sample(self, num_samples: int) -> torch.Tensor:
        N = self.samples.shape[0]
        if num_samples <= N:
            idx = torch.randperm(N, device=self.device)[:num_samples]
        else:  # more requested than waypoints: resample with replacement
            idx = torch.randint(0, N, (num_samples,), device=self.device)
        return self.samples[idx]


def make_waypoint_sampleable(shape_name: str, preset: str = "uniform", num_waypoints: int = 1000,
                             device: Optional[torch.device] = None, noise_std: float = 0.0,
                             seed: int = 0) -> WaypointSampleable:
    """preset in {'uniform', 'nonuniform', 'critical_sparse'}; same N for every preset."""
    shape = make_shape(shape_name)
    pts = sample_waypoints(shape, preset, num_waypoints, noise_std=noise_std, seed=seed)
    return WaypointSampleable(device or torch.device("cpu"), pts)


def get_start_tensor(shape_name: str, device: Optional[torch.device] = None) -> List[torch.Tensor]:
    """Starting positions as a list of (1, 2) tensors, as path_following.py expects."""
    shape = make_shape(shape_name)
    return [torch.tensor(s.xy[None], dtype=torch.float32, device=device)
            for s in get_start_positions(shape, shape_name)]

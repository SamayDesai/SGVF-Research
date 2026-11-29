"""
Waypoint generators for the extra shapes in the project (rounded square,
figure-eight, Y-junction) with UNIFORM and NON-UNIFORM waypoint distributions,
plus a fixed set of agent starting positions per shape.

This file is pure numpy (no torch) so it can be tested/plotted anywhere.
The torch wrapper that plugs into train_score.py lives in
core/waypoint_sampleable.py.

Key idea
--------
A shape is a `ShapePath`: one or more dense polylines with an arclength
parameter s. A *distribution* is a density over s (really: over the path),
defined by a weight function w(x, y) evaluated along the path:

    w = 1                                   -> uniform (evenly spaced in arclength)
    w = 1 + dense_amp * bump(dense centers)
          * (1 - gap_depth * bump(gap centers))   -> non-uniform

Waypoints are the quantiles of the normalised cumulative weight, so the total
number of waypoints N is identical across distributions. Only *where* they sit
changes, which is exactly what the "uniform vs non-uniform" experiment needs.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Same convention as the repo: shapes live in [-3, 3]^2 (PARAMS["scale"] = 3.0)
SCALE = 3.0

# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


class ShapePath:
    """
    A path made of one or more ordered polylines.

    segments : list of (M_i, 2) arrays, each densely sampled
    closed   : True if the (single) polyline is a closed loop
    """

    def __init__(self, segments: List[np.ndarray], closed: bool, name: str = ""):
        self.name = name
        self.closed = closed
        self.segments = [np.asarray(s, dtype=float) for s in segments]
        # global arclength axis: segments are laid end to end
        self._seg_len = [
            np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
            for s in self.segments
        ]
        offsets = np.r_[0.0, np.cumsum([L[-1] for L in self._seg_len])]
        self._offsets = offsets[:-1]
        self.length = float(offsets[-1])
        # dense points with global s, used for sampling and distance queries
        self.dense_xy = np.vstack(self.segments)
        self.dense_s = np.concatenate(
            [o + L for o, L in zip(self._offsets, self._seg_len)]
        )

    # -- evaluation -------------------------------------------------------
    def point_at(self, frac: float) -> np.ndarray:
        """Point at fractional arclength in [0, 1]."""
        return self._eval(np.atleast_1d(frac) * self.length)[0][0]

    def normal_at(self, frac: float) -> np.ndarray:
        """Unit normal (tangent rotated +90 deg) at fractional arclength."""
        t = self._eval(np.atleast_1d(frac) * self.length)[1][0]
        return np.array([-t[1], t[0]])

    def _eval(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s = np.asarray(s, dtype=float)
        pts = np.zeros((len(s), 2))
        tan = np.zeros((len(s), 2))
        for k, sv in enumerate(s):
            sv = np.clip(sv, 0.0, self.length - 1e-9)
            i = np.searchsorted(self._offsets, sv, side="right") - 1
            local = sv - self._offsets[i]
            L, seg = self._seg_len[i], self.segments[i]
            j = np.clip(np.searchsorted(L, local, side="right") - 1, 0, len(seg) - 2)
            u = (local - L[j]) / max(L[j + 1] - L[j], 1e-12)
            pts[k] = (1 - u) * seg[j] + u * seg[j + 1]
            d = seg[j + 1] - seg[j]
            tan[k] = d / max(np.linalg.norm(d), 1e-12)
        return pts, tan

    def distance_to_path(self, xy: np.ndarray) -> np.ndarray:
        """Distance from points (n,2) to the nearest dense path sample."""
        xy = np.atleast_2d(xy)
        d = np.linalg.norm(xy[:, None, :] - self.dense_xy[None, :, :], axis=2)
        return d.min(axis=1)


def _rounded_square(radius: float, half: float = SCALE) -> ShapePath:
    """Square of outer half-side `half` with corner radius `radius` (0 = sharp), CCW."""
    r, h = float(radius), half
    assert 0.0 <= r < h, "corner radius must be in [0, half)"
    if r == 0:
        verts = np.array([[h, -h], [h, h], [-h, h], [-h, -h]])
    else:
        # (arc centre, start angle) for BR, TR, TL, BL; chords between arcs are the edges
        corners = [(np.array([h - r, -h + r]), -np.pi / 2), (np.array([h - r, h - r]), 0.0),
                   (np.array([-h + r, h - r]), np.pi / 2), (np.array([-h + r, -h + r]), np.pi)]
        arcs = []
        for c, a0 in corners:
            ang = np.linspace(a0, a0 + np.pi / 2, 60)
            arcs.append(c + r * np.c_[np.cos(ang), np.sin(ang)])
        verts = np.vstack(arcs)
    verts = np.vstack([verts, verts[:1]])  # close the loop
    dense = []
    for a, b in zip(verts[:-1], verts[1:]):
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.005)))
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        dense.append((1 - t) * a + t * b)
    dense.append(verts[:1])
    return ShapePath([np.vstack(dense)], closed=True, name=f"rounded_square_r{radius:g}")


def _figure_eight(a: float = SCALE, b: float = SCALE / 2, n: int = 6000) -> ShapePath:
    """Lemniscate of Gerono: crossing at the origin, one lobe left, one right."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    xy = np.c_[a * np.sin(t), b * np.sin(2 * t)]
    return ShapePath([xy], closed=True, name="figure_eight")


def _y_junction(stem: float = 3.0, branch: float = 3.0, half_angle_deg: float = 40.0,
                n: int = 1500) -> ShapePath:
    """Vertical stem that splits at the origin into two branches (open path)."""
    ang = np.deg2rad(half_angle_deg)
    t = np.linspace(0, 1, n)[:, None]
    stem_pts = (1 - t) * np.array([0.0, -stem]) + t * np.array([0.0, 0.0])
    tip_l = branch * np.array([-np.sin(ang), np.cos(ang)])
    tip_r = branch * np.array([np.sin(ang), np.cos(ang)])
    left = (1 - t) * np.zeros(2) + t * tip_l
    right = (1 - t) * np.zeros(2) + t * tip_r
    return ShapePath([stem_pts, left, right], closed=False, name="y_junction")


# --------------------------------------------------------------------------
# Distributions (uniform / non-uniform)
# --------------------------------------------------------------------------


@dataclass
class DistributionSpec:
    """Where waypoints are denser / sparser, in xy space (on the path)."""
    name: str
    dense_centers: List[np.ndarray] = field(default_factory=list)
    gap_centers: List[np.ndarray] = field(default_factory=list)
    sigma: float = 0.8       # radius of each dense / sparse region
    dense_amp: float = 4.0   # density multiplier is (1 + dense_amp) at a dense centre
    gap_depth: float = 0.92  # density is (1 - gap_depth) of normal at a gap centre
    # random-skip mode (used by the "nonuniform" preset): start from a fine uniform
    # set of waypoints and randomly skip points. Keep-probability is 1 in dense regions,
    # ~0 in sparse regions and random in (else_low, else_high) everywhere else.
    random_skip: bool = False
    base_factor: int = 4       # fine uniform set has base_factor * N points
    sparse_keep: float = 0.03
    else_low: float = 0.15
    else_high: float = 0.60

    def bumps(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        def b(centers):
            out = np.zeros(len(xy))
            for c in centers:
                out = np.maximum(out, np.exp(-np.sum((xy - c) ** 2, 1) / (2 * self.sigma**2)))
            return out
        return b(self.dense_centers), b(self.gap_centers)

    def weight(self, xy: np.ndarray) -> np.ndarray:
        w = np.ones(len(xy))
        dense = np.zeros(len(xy))
        for c in self.dense_centers:
            dense = np.maximum(dense, np.exp(-np.sum((xy - c) ** 2, 1) / (2 * self.sigma**2)))
        gap = np.zeros(len(xy))
        for c in self.gap_centers:
            gap = np.maximum(gap, np.exp(-np.sum((xy - c) ** 2, 1) / (2 * self.sigma**2)))
        return w * (1 + self.dense_amp * dense) * (1 - self.gap_depth * gap)


@dataclass
class Shape:
    """A path + its named distribution presets + its fixed agent start positions."""
    path: ShapePath
    presets: Dict[str, DistributionSpec]
    critical_points: List[np.ndarray]   # corners / crossing / junction (for analysis)


def _build_shape(path: ShapePath, critical: List[np.ndarray]) -> Shape:
    # two dense regions and two (almost) empty regions along the path; the first of each
    # is what get_start_positions() uses for its "dense_region"/"sparse_region" starts
    dense_cs = [path.point_at(0.10), path.point_at(0.55)]
    gap_cs = [path.point_at(0.35), path.point_at(0.80)]
    presets = {
        "uniform": DistributionSpec("uniform"),
        # dense in some places, very sparse in others, randomly thinned everywhere else
        "nonuniform": DistributionSpec(
            "nonuniform", dense_centers=dense_cs, gap_centers=gap_cs,
            sigma=0.7, random_skip=True),
        # sparse exactly where the field is hardest: corners / crossing / junction
        "critical_sparse": DistributionSpec(
            "critical_sparse", gap_centers=list(critical), sigma=0.6),
    }
    return Shape(path=path, presets=presets, critical_points=critical)


SHAPE_NAMES = ["rounded_square_r0.5", "rounded_square_r1.0", "figure_eight", "y_junction"]


def make_shape(name: str) -> Shape:
    if name.startswith("rounded_square_r"):
        r = float(name.split("_r")[-1])
        h = SCALE
        # place critical points ON the path (arc midpoint), not at the outer corner
        off = r * (1 - np.sqrt(0.5))
        crit = [np.array([sx * (h - off), sy * (h - off)]) for sx, sy in
                [(1, -1), (1, 1), (-1, 1), (-1, -1)]]
        return _build_shape(_rounded_square(r), crit)
    if name == "figure_eight":
        return _build_shape(_figure_eight(), [np.zeros(2)])
    if name == "y_junction":
        return _build_shape(_y_junction(), [np.zeros(2)])
    raise ValueError(f"unknown shape '{name}', choose from {SHAPE_NAMES}")


def sample_waypoints(shape: Shape, preset: str = "uniform", num_waypoints: int = 1000,
                     noise_std: float = 0.0, jitter: bool = False,
                     seed: Optional[int] = 0) -> np.ndarray:
    """
    Return (num_waypoints, 2) waypoints for `shape` under distribution `preset`.

    Waypoints are quantiles of the normalised cumulative weight along the path, so
    `uniform` is exactly evenly spaced in arclength and every preset has the same N.
    jitter=True randomises each quantile inside its own stratum (still stratified).
    """
    if preset not in shape.presets:
        raise ValueError(f"preset '{preset}' not in {list(shape.presets)}")
    path, spec = shape.path, shape.presets[preset]
    rng = np.random.default_rng(seed)

    if spec.random_skip:
        # 1) the "actual" evenly spaced waypoints, base_factor x denser than the output
        base = sample_waypoints(shape, "uniform", spec.base_factor * num_waypoints)
        dense, gap = spec.bumps(base)
        p_else = rng.uniform(spec.else_low, spec.else_high, len(base))  # random per point
        keep_p = p_else * (1 - dense) + 1.0 * dense
        keep_p = keep_p * (1 - (1 - spec.sparse_keep) * gap) + 0.0
        keep_p = np.maximum(keep_p, 1e-6)
        # 2) randomly skip points until exactly num_waypoints remain (weighted, no repeats)
        idx = rng.choice(len(base), size=num_waypoints, replace=False, p=keep_p / keep_p.sum())
        pts = base[np.sort(idx)]
        if noise_std > 0:
            pts = pts + rng.normal(scale=noise_std, size=pts.shape)
        return pts

    # per-sample arclength increments (0 across the jump between polylines)
    ds = np.diff(path.dense_s, prepend=path.dense_s[0])
    seg_start = np.cumsum([0] + [len(s) for s in path.segments])[:-1]
    ds[seg_start] = 0.0
    w = spec.weight(path.dense_xy)
    density = 0.5 * (w + np.r_[w[0], w[:-1]])
    cdf = np.cumsum(density * ds)
    cdf = cdf / cdf[-1]

    k = np.arange(num_waypoints)
    q = (k + (rng.random(num_waypoints) if jitter else 0.5)) / num_waypoints
    # np.interp needs strictly increasing xp; flat cdf runs (segment jumps) are fine
    # because we interpolate s -> xy on the dense samples via index lookup
    idx = np.clip(np.searchsorted(cdf, q), 0, len(cdf) - 1)
    # linear refinement between neighbouring dense samples (skip across segment jumps)
    lo = np.clip(idx - 1, 0, len(cdf) - 1)
    same_seg = np.searchsorted(seg_start, idx, side="right") == np.searchsorted(seg_start, lo, side="right")
    span = np.maximum(cdf[idx] - cdf[lo], 1e-15)
    u = np.where(same_seg, np.clip((q - cdf[lo]) / span, 0, 1), 1.0)[:, None]
    pts = (1 - u) * path.dense_xy[lo] + u * path.dense_xy[idx]
    if noise_std > 0:
        pts = pts + rng.normal(scale=noise_std, size=pts.shape)
    return pts


# --------------------------------------------------------------------------
# Agent starting positions (fixed per shape, identical across distributions)
# --------------------------------------------------------------------------

# categories -> used for colours / grouping in plots and per-category success rates
CATEGORIES = ["on_path", "near", "mid", "far", "center", "critical", "dense_region", "sparse_region"]


@dataclass
class StartPos:
    label: str
    xy: np.ndarray
    category: str
    dist_to_path: float = 0.0


def get_start_positions(shape: Shape, name: str, full: bool = False) -> List[StartPos]:
    """
    Starting positions chosen to probe different things; the same set is used for
    every waypoint distribution of a shape so results are directly comparable.

      on_path        2 starts exactly on the path     -> pure tangent following
      near           offset 0.3 from path (in/out)    -> score refines, tangent leads
      mid            offset 1.0 from path             -> score must pull it in
      far            ~2+ away (beyond the data)       -> far-field score behaviour
      center         shape centre / between branches  -> weak-score region
      critical       0.5 from a corner/crossing/junction -> hardest tangent decisions
      dense_region   0.4 off the *dense* part of the non-uniform preset
      sparse_region  0.4 off the *sparse gap* of the non-uniform preset

    By default only 5 are returned (first of on_path, near, far, critical, sparse_region).
    """
    p = shape.path
    pts: List[StartPos] = []

    def add(label, xy, cat):
        xy = np.asarray(xy, dtype=float)
        pts.append(StartPos(label, xy, cat, float(p.distance_to_path(xy[None])[0])))

    def off(frac, d):
        return p.point_at(frac) + d * p.normal_at(frac)

    # path fractions for (on A, on B, near in, near out, mid in, mid out); chosen per shape
    # so markers do not collide with each other or sit on the junction/crossing
    if name == "y_junction":
        f = (0.85, 0.28, 0.50, 0.92, 0.58, 0.97)
    elif name == "figure_eight":
        f = (0.67, 0.85, 0.22, 0.80, 0.20, 0.70)
    else:
        f = (0.67, 0.85, 0.22, 0.80, 0.45, 0.95)
    add("on-path A", p.point_at(f[0]), "on_path")
    add("on-path B", p.point_at(f[1]), "on_path")
    add("near in", off(f[2], +0.3), "near")
    add("near out", off(f[3], -0.3), "near")
    add("mid in", off(f[4], +1.0), "mid")
    add("mid out", off(f[5], -1.0), "mid")

    # shape-specific: far / centre / critical
    if name.startswith("rounded_square"):
        add("far corner", (4.6, 4.6), "far")
        add("far side", (-4.8, 0.5), "far")
        add("centre", (0.0, 0.0), "center")
        add("off-centre", (1.5, -1.0), "center")
        for i, c in enumerate(shape.critical_points[:2]):
            add(f"corner {i + 1}", c + 0.5 * c / np.linalg.norm(c), "critical")
    elif name == "figure_eight":
        add("far above", (0.0, 3.4), "far")
        add("far corner", (4.5, -3.0), "far")
        add("crossing", (0.0, 0.0), "center")
        add("left lobe in", (-1.5, 0.0), "center")
        add("right lobe in", (1.5, 0.0), "center")
        add("near crossing", (0.0, 0.5), "critical")
    elif name == "y_junction":
        add("far left", (-4.0, -2.5), "far")
        add("far right", (4.0, -2.5), "far")
        add("between branches", (0.0, 2.6), "center")
        add("below stem", (0.0, -4.2), "far")
        add("near junction", (0.5, 0.0), "critical")
        add("at junction", (0.0, 0.0), "critical")

    dense_c = shape.presets["nonuniform"].dense_centers[0]
    gap_c = shape.presets["nonuniform"].gap_centers[0]
    nd = _outward_normal(p, dense_c)
    ng = _outward_normal(p, gap_c)
    add("dense region", dense_c + 0.4 * nd, "dense_region")
    add("sparse region", gap_c + 0.4 * ng, "sparse_region")
    if full:
        return pts
    # default: exactly five starts, one per most informative category (same set for every
    # shape and every waypoint distribution). Pass full=True for all 14 candidates.
    keep = ["on_path", "near", "far", "critical", "sparse_region"]
    return [next(q for q in pts if q.category == c) for c in keep]


def _outward_normal(path: ShapePath, xy: np.ndarray) -> np.ndarray:
    i = int(np.argmin(np.linalg.norm(path.dense_xy - xy, axis=1)))
    j = min(i + 1, len(path.dense_xy) - 1)
    k = max(i - 1, 0)
    t = path.dense_xy[j] - path.dense_xy[k]
    t = t / max(np.linalg.norm(t), 1e-12)
    return np.array([-t[1], t[0]])

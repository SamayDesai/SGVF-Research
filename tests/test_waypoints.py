"""Sanity tests for the waypoint distributions. Run: python -m tests.test_waypoints"""
import numpy as np

from core.waypoints import SHAPE_NAMES, get_start_positions, make_shape, sample_waypoints


def spacing_cv(pts):
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return nn.std() / nn.mean()


def count_near(pts, centre, radius):
    return int((np.linalg.norm(pts - centre, axis=1) < radius).sum())


def run(N=400):
    for name in SHAPE_NAMES:
        sh = make_shape(name)
        U = sample_waypoints(sh, "uniform", N)
        NU = sample_waypoints(sh, "nonuniform", N)
        CS = sample_waypoints(sh, "critical_sparse", N)
        # 1) same N everywhere, all waypoints lie on the path
        for P in (U, NU, CS):
            assert P.shape == (N, 2)
            assert sh.path.distance_to_path(P).max() < 0.01, name
        # 2) uniform is (nearly) evenly spaced, non-uniform clearly is not
        assert spacing_cv(U) < 0.15, (name, spacing_cv(U))
        assert spacing_cv(NU) > 3 * spacing_cv(U), (name, spacing_cv(NU), spacing_cv(U))
        # 3) dense region really holds more waypoints, gap region fewer, than uniform
        spec = sh.presets["nonuniform"]
        r = spec.sigma
        nd_u, nd_n = count_near(U, spec.dense_centers[0], r), count_near(NU, spec.dense_centers[0], r)
        ng_u, ng_n = count_near(U, spec.gap_centers[0], r), count_near(NU, spec.gap_centers[0], r)
        assert nd_n > 1.5 * nd_u and ng_n < 0.5 * ng_u, (name, nd_u, nd_n, ng_u, ng_n)
        # 4) critical_sparse is sparser than uniform at each critical point
        for c in sh.critical_points:
            assert count_near(CS, c, 0.6) < 0.5 * count_near(U, c, 0.6), name
        # 5) start positions: finite, unique, categories present, deterministic
        S = get_start_positions(sh, name)
        xy = np.array([s.xy for s in S])
        assert np.isfinite(xy).all() and len({tuple(np.round(p, 3)) for p in xy}) == len(xy), name
        assert len(S) == 5 and {"on_path", "near", "far", "critical", "sparse_region"} == {s.category for s in S}
        assert np.allclose(sample_waypoints(sh, "nonuniform", N, seed=1),
                           sample_waypoints(sh, "nonuniform", N, seed=1))
        print(f"OK  {name:22s} CV uniform={spacing_cv(U):.2f}  nonuniform={spacing_cv(NU):.2f}  "
              f"dense {nd_u}->{nd_n}, gap {ng_u}->{ng_n}, starts={len(S)}")


if __name__ == "__main__":
    run()

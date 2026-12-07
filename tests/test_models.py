# Sanity checks: each test compares the simulation against something we can work out by hand
# (these are the same results derived in Section 3 of the report).
import math
import numpy as np
import pytest

from sim import params as P
from sim.models import (Drone, rot_body, cam_rotation, fov_test, pixel_coords, glare, specular_point, facet_tilt,
                        detection_prob, range_factor, blur_factor, wave_visibility, current, Swimmers)
from sim.belief import Belief
from sim.episode import run_episode, METHODS

ENV = P.default_env()


class NoGustRng:
    """rng stand-in that returns zeros so wind is exactly constant."""
    def normal(self, size=None):
        return np.zeros(size)


# ---------------- drone ----------------
def test_hover_equilibrium_no_wind():
    d = Drone([50, 50], 0.0, NoGustRng())
    ref = d.p.copy()
    for _ in range(400):
        d.step(ref)
    assert np.linalg.norm(d.p - ref) < 1e-6
    assert abs(d.phi) < 1e-9 and abs(d.th) < 1e-9


@pytest.mark.parametrize("U", [4.0, 8.0, 12.0])
def test_steady_tilt_and_offset_in_wind(U):
    d = Drone([50, 50], U, NoGustRng())
    ref = d.p.copy()
    for _ in range(int(60 / P.DT)):
        d.step(ref)
    # wind blows toward -y, so the drone leans into +y with roll phi < 0 (y'' = -sin(phi) u1/m)
    phi_pred = -math.atan(P.DRAG * U / (P.MASS * P.GRAV))
    assert d.phi == pytest.approx(phi_pred, abs=2e-3)
    # PD outer loop leaves a steady offset e = c U / (m kp kv) downwind
    e_pred = P.DRAG * U / (P.MASS * P.KP_POS * P.KV_VEL)
    assert ref[1] - d.p[1] == pytest.approx(e_pred, rel=0.02)
    assert abs(d.p[2] - ref[2]) < 0.05


def test_rotation_is_orthonormal():
    R = rot_body(0.2, -0.1, 0.7)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    # third column is the thrust direction used in the slide-31 equations
    phi, th, psi = 0.2, -0.1, 0.7
    col = [math.sin(psi) * math.sin(phi) + math.cos(psi) * math.sin(th) * math.cos(phi),
           -math.cos(psi) * math.sin(phi) + math.sin(psi) * math.sin(th) * math.cos(phi),
           math.cos(th) * math.cos(phi)]
    assert np.allclose(R[:, 2], col)


# ---------------- camera ----------------
def test_nadir_footprint_size():
    h = 30.0
    cam = np.array([0.0, 0.0, h])
    R = cam_rotation(0.0, math.pi / 2)
    half_w = h * math.tan(P.HFOV / 2)
    half_h = h * math.tan(P.VFOV / 2)
    # wide image axis is along y when pan = 0 and looking down
    inside, _ = fov_test(np.array([[0, half_w * 0.98], [half_h * 0.98, 0], [0, half_w * 1.02], [half_h * 1.02, 0]]), cam, R)
    assert inside.tolist() == [True, True, False, False]


def test_oblique_footprint_near_far_edges():
    h, dep = 30.0, math.radians(35)
    cam = np.array([0.0, 0.0, h])
    R = cam_rotation(math.pi / 2, dep)
    near = h / math.tan(dep + P.VFOV / 2)
    far = h / math.tan(dep - P.VFOV / 2)
    pts = np.array([[0, near * 1.02], [0, near * 0.98], [0, far * 0.98], [0, far * 1.02]])
    inside, _ = fov_test(pts, cam, R)
    assert inside.tolist() == [True, False, True, False]


def test_principal_point_and_behind_camera():
    cam = np.array([10.0, 20.0, 30.0])
    R = cam_rotation(math.radians(90), math.radians(45))
    on_axis = np.array([10.0, 50.0])       # 30 m ahead at 45 deg depression
    u, v = pixel_coords(on_axis, cam, R)
    assert u == pytest.approx(P.IMG_W / 2) and v == pytest.approx(P.IMG_H / 2)
    inside, _ = fov_test(np.array([[10.0, -10.0]]), cam, R)   # behind the camera
    assert not inside[0]


# ---------------- environment ----------------
@pytest.mark.parametrize("el_deg", [20, 35, 60])
def test_glare_peak_is_at_specular_point(el_deg):
    env = dict(ENV, sun_el=math.radians(el_deg))
    cam = np.array([100.0, 0.0, 30.0])
    ys = np.linspace(0.5, 200, 4000)
    pts = np.column_stack([np.full_like(ys, 100.0), ys])
    tan2, _ = facet_tilt(pts, cam, env)
    sp = specular_point(cam, env)
    # the flat-sea mirror point needs a facet tilt of zero
    assert ys[np.argmin(tan2)] == pytest.approx(sp[1], abs=0.1)
    assert tan2.min() < 1e-6
    assert abs(sp[1] - 30.0 / math.tan(math.radians(el_deg))) < 1e-9
    # and the glare there is basically saturated
    assert glare(sp, cam, env) > 0.99


def test_glare_spreads_with_wind():
    cam = np.array([100.0, 0.0, 30.0])
    xs = np.linspace(0, 200, 2001)
    widths = []
    for U in [2.0, 6.0, 10.0]:
        env = dict(ENV, wind=U)
        sp = specular_point(cam, env)
        G = glare(np.column_stack([xs, np.full_like(xs, sp[1])]), cam, env)
        widths.append((G > 0.2).sum())
    assert widths[0] < widths[1] < widths[2]


def test_pd_monotonic():
    r = np.linspace(31, 130, 50)
    assert np.all(np.diff(range_factor(r, 0.3)) < 0)          # farther = fewer pixels
    v = np.linspace(0, 10, 50)
    assert np.all(np.diff(blur_factor(v, 40.0)) < 0)          # faster = more blur
    d = np.linspace(0, 100, 50)
    assert np.all(np.diff(wave_visibility(d, 30.0, 0.8, 0.15)) < 0)   # lower grazing angle = more occlusion
    assert wave_visibility(40.0, 30.0, 1.5, 0.15) < wave_visibility(40.0, 30.0, 0.3, 0.15)
    assert wave_visibility(40.0, 30.0, 0.8, 0.15) < wave_visibility(40.0, 30.0, 0.8, 0.30)   # distressed is harder


def test_pd_is_low_in_glare():
    cam = np.array([100.0, 0.0, 30.0])
    sp = specular_point(cam, ENV)
    pd_glare = detection_prob(sp, cam, ENV, 0.0, 0.3, 0.15)
    # same distance but on the other side of the drone (sun behind the camera)
    away = np.array([100.0, -sp[1]])
    pd_clear = detection_prob(away, cam, ENV, 0.0, 0.3, 0.15)
    assert pd_glare < 0.05 < pd_clear


def test_rip_current():
    u = current(np.array([[P.RIP_X, 50.0], [20.0, 50.0], [P.RIP_X, -5.0]]))
    assert u[0, 1] == pytest.approx(P.RIP_V)
    assert u[1, 1] < 1e-3
    assert np.allclose(u[2], 0)


# ---------------- belief ----------------
def test_belief_update_negative_information():
    b = Belief()
    for _ in range(30):
        b.predict()
    before = b.p.copy().ravel()
    p0_before = b.p0
    n = len(before)
    in_fov = np.zeros(n, bool)
    in_fov[: n // 2] = True
    pd = np.full(n, 0.6)
    pfa = np.full(n, 1e-3)
    b.update(in_fov, pd, pfa, np.zeros(n, bool))
    after = b.p.ravel()
    assert b.total() == pytest.approx(1.0)
    # relative to an unobserved cell, an observed one dropped by exactly (1 - pd)
    j_out = np.flatnonzero(~in_fov & (before > 0))[0]
    j_in = np.flatnonzero(in_fov & (before > 0))[0]
    ratio = (after[j_in] / after[j_out]) / (before[j_in] / before[j_out])
    assert ratio == pytest.approx(0.4)
    assert b.p0 > p0_before    # "nobody in trouble yet" became more likely


def test_belief_hit_increases_mass():
    b = Belief()
    for _ in range(30):
        b.predict()
    n = b.cells.shape[0]
    j = np.flatnonzero(b.p.ravel() > 0)[100]
    in_fov = np.zeros(n, bool)
    in_fov[j] = True
    z = np.zeros(n, bool)
    z[j] = True
    before = b.p.ravel()[j]
    b.update(in_fov, np.full(n, 0.6), np.full(n, 1e-3), z)
    assert b.p.ravel()[j] > 50 * before


def test_belief_prediction_follows_current():
    b = Belief()
    b.p0 = 0.0
    b.p[:] = 0
    iy, ix = 8, int(P.RIP_X // P.CELL)   # inside the rip, y ~ 51 m
    b.p[iy, ix] = 1.0
    y0 = (b.p * b.Y).sum()
    for _ in range(20):
        b.predict()
    b.p0 = 0.0
    y1 = (b.p * b.Y).sum() / b.p.sum()
    # moved offshore by roughly v_rip * 20 s (a bit less since the blob spreads out of the jet core)
    assert 0.5 * P.RIP_V * 20 < y1 - y0 < 1.2 * P.RIP_V * 20


# ---------------- whole episodes ----------------
@pytest.mark.parametrize("method", METHODS)
def test_episode_runs(method):
    r = run_episode(method, ENV, seed=3)
    assert set(["success", "ttd", "n_fa"]).issubset(r)
    if r["success"]:
        assert r["ttd"] >= 0

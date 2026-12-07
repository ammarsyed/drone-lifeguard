# Runs one mission per method with the real simulator and packs the recorded frames
# into small JSON for the browser. Used by web/server.py (each method runs in its own process).
import base64
import csv
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from sim import params as P
from sim.episode import METHODS, NAMES, run_episode
from sim.params import default_env


def make_env(sun_el_deg, sun_az_deg, wind, hs):
    env = default_env()                       # angles in radians, wind in m/s, hs in m
    env.update(sun_el=math.radians(sun_el_deg), sun_az=math.radians(sun_az_deg),
               wind=float(wind), hs=float(hs))
    return env


def pack_belief(p):
    """log10(p) in [-5, -1] -> 1..255 (0 = below 1e-5), base64 of a row-major (ny, nx) uint8 grid."""
    p = np.asarray(p, dtype=float)
    q = np.clip((np.log10(np.maximum(p, 1e-12)) + 5.0) / 4.0 * 254.0 + 1.0, 1, 255)
    q[p < 1e-5] = 0
    return base64.b64encode(q.astype(np.uint8).tobytes()).decode("ascii")


def r1(a):
    return [round(float(v), 1) for v in np.ravel(a)]


def run_method(method, params):
    """params = (seed, sun_el_deg, sun_az_deg, wind, hs). Returns a JSON-ready dict."""
    seed, el, az, wind, hs = params
    env = make_env(el, az, wind, hs)
    r = run_episode(method, env, int(seed), record=True)
    frames, events = [], []
    last = len(r["frames"]) - 1
    for i, f in enumerate(r["frames"]):
        # the recorded belief is after the update and before the declaration check, so we can
        # replay the 3x3 rule to find when (and where) a false declaration happened
        b = f["belief"].astype(float)
        m = uniform_filter(b, size=3, mode="constant") * 9.0
        k = int(np.argmax(m))
        if m.flat[k] >= P.DECLARE:
            iy, ix = np.unravel_index(k, b.shape)
            ok = i == last and r["success"]
            events.append(dict(t=round(float(f["t"]), 2), x=round(float((ix + 0.5) * P.CELL), 1),
                               y=round(float((iy + 0.5) * P.CELL), 1), ok=bool(ok)))
        fp = np.asarray(f["fp"])[::2]          # 80 -> 40 polygon points is plenty to draw
        frames.append(dict(
            t=round(f["t"], 2),
            d=r1(f["drone"]),
            fp=r1(fp),
            s=r1(f["swimmers"]),
            k=int(f["distress"]),
            z=[int(j) for j in f["z"]],
            b=pack_belief(f["belief"]),
            p0=round(float(f["p0"]), 4),
            pan=round(math.degrees(f["pan"]), 1),
            dep=round(math.degrees(f["dep"]), 1),
            att=[round(math.degrees(a), 2) for a in f["att"]],
        ))
    n_fa_replayed = sum(1 for e in events if not e["ok"])
    return dict(
        method=method, name=NAMES[method], success=bool(r["success"]),
        ttd=None if not r["success"] else round(float(r["ttd"]), 1),
        n_fa=int(r["n_fa"]), fa_replay_ok=n_fa_replayed == int(r["n_fa"]),
        onset=round(float(r["onset"]), 2), t_end=frames[-1]["t"] if frames else 0.0,
        events=events, frames=frames,
    )


def scene_info(params):
    seed, el, az, wind, hs = params
    ny = int(round(P.Y_MAX / P.CELL))
    nx = int(round(P.X_MAX / P.CELL))
    return dict(
        params=dict(seed=int(seed), sun_el=el, sun_az=az, wind=wind, hs=hs),
        grid=dict(nx=nx, ny=ny, cell=P.CELL, x_max=P.X_MAX, y_max=P.Y_MAX),
        swim_zone=list(P.SWIM_ZONE), tower=r1(P.TOWER), hover=r1(P.HOVER_POS), alt=P.ALT,
        rip=dict(x=P.RIP_X, w=P.RIP_W, v=P.RIP_V, end=P.RIP_END, decay=P.RIP_DECAY,
                 longshore=P.LONGSHORE),
        declare=P.DECLARE, hit_tol=P.HIT_TOL, t_limit=P.T_LIMIT,
        methods=METHODS, names=NAMES, study=study_match(el, az, wind, hs),
    )


_STUDY = None


def study_table():
    """The 100-mission results per scenario (results/stats.csv) next to each scenario's conditions."""
    global _STUDY
    if _STUDY is None:
        from run_experiments import scenarios
        S = scenarios()
        rows = []
        path = Path(__file__).resolve().parent.parent / "results" / "stats.csv"
        if path.exists():
            with open(path) as f:
                for row in csv.DictReader(f):
                    env = S.get(row["scenario"])
                    if env is None:
                        continue
                    rows.append(dict(
                        scenario=row["scenario"], sun_el=round(math.degrees(env["sun_el"]), 1),
                        sun_az=round(math.degrees(env["sun_az"]), 1), wind=float(env["wind"]), hs=float(env["hs"]),
                        mean={m: round(float(row[f"{m}_mean"]), 1) for m in METHODS},
                        p60={m: round(float(row[f"{m}_p60"]), 2) for m in METHODS},
                        p_vs_noglare=float(row["p_vs_noglare"])))
        _STUDY = rows
    return _STUDY


def study_match(el, az, wind, hs):
    """The study scenario with exactly these conditions, or None."""
    for r in study_table():
        if (abs(r["sun_el"] - el) < 0.01 and abs(r["sun_az"] - az) < 0.01 and abs(r["wind"] - wind) < 0.01
                and abs(r["hs"] - hs) < 0.001):
            return r
    return None


def warmup(_=None):
    """Imported in each worker at pool start so the first real run doesn't pay for numpy/scipy imports."""
    return True

# One simulated search mission.
import math
import numpy as np
from . import params as P
from .models import (Drone, Swimmers, cam_rotation, fov_test, detection_prob,
                     false_alarm_prob, glare, footprint)
from .belief import Belief
from .planners import GreedyPlanner, FixedHover, Lawnmower

METHODS = ["hover", "lawnmower", "planner_noglare", "planner"]
NAMES = {"hover": "Fixed hover", "lawnmower": "Lawnmower",
         "planner_noglare": "Planner (no glare model)", "planner": "Planner (ours)"}


def make_policy(method):
    if method == "hover":
        return FixedHover()
    if method == "lawnmower":
        return Lawnmower()
    if method == "planner_noglare":
        return GreedyPlanner(use_glare=False)
    if method == "planner":
        return GreedyPlanner(use_glare=True)
    raise ValueError(method)


def measure(belief, in_fov, cam, R, env, speed, swimmers, rng):
    """Simulate one camera look. Returns flat bool array z over cells, plus bookkeeping."""
    cells = belief.cells
    z = np.zeros(len(cells), dtype=bool)
    G = glare(cells, cam, env)
    pfa_true = false_alarm_prob(G, env, use_glare=True)
    z[in_fov] = rng.random(in_fov.sum()) < pfa_true[in_fov]

    info = dict(target_in_fov=False, target_seen=False, target_glare=np.nan)
    for i in range(len(swimmers.pos)):
        pos = swimmers.pos[i]
        inside, _ = fov_test(pos[None, :], cam, R)
        if not inside[0]:
            continue
        if i == swimmers.distress:
            pd, parts = detection_prob(pos, cam, env, speed, P.SIZE_DISTRESS, P.FREEBOARD_DISTRESS,
                                       use_glare=True, return_parts=True)
            seen = rng.random() < pd
            info.update(target_in_fov=True, target_seen=bool(seen), target_glare=float(parts["glare"]))
        else:
            # a normal swimmer can get flagged as "in distress" by mistake
            pd = detection_prob(pos, cam, env, speed, P.SIZE_NORMAL, P.FREEBOARD_NORMAL, use_glare=True)
            seen = rng.random() < pd * P.P_MISCLASS
        if seen:
            ix = min(int(pos[0] // P.CELL), belief.shape[1] - 1)
            iy = min(int(pos[1] // P.CELL), belief.shape[0] - 1)
            if ix >= 0 and iy >= 0:
                z[iy * belief.shape[1] + ix] = True
    return z, info


def run_episode(method, env, seed, record=False, t_max_total=None, shadow=False):
    """shadow=True also runs a second filter with the opposite glare model on the same data
    (used to check which filter is better calibrated)."""
    rng_world = np.random.default_rng(seed)            # swimmers (same across methods)
    rng_wind = np.random.default_rng(seed + 10_000)     # gusts
    rng_meas = np.random.default_rng(seed + 20_000)     # detections

    swimmers = Swimmers(rng_world)
    drone = Drone(P.TOWER, env["wind"], rng_wind)
    belief = Belief()
    policy = make_policy(method)
    use_glare_model = method != "planner_noglare"
    shadow_belief = Belief() if shadow else None
    calib = []

    t = 0.0
    next_plan, next_look = 0.0, P.LOOK_DT
    p_ref = drone.p.copy()
    pan, dep = P.HOVER_PAN, P.HOVER_DEP
    n_fa, n_infov, n_miss = 0, 0, 0
    pans_used, glare_on_target = [], []
    frames = []
    result = None
    t_end = t_max_total if t_max_total else P.ONSET_CAP + P.T_LIMIT + 5

    while t < t_end:
        if t >= next_plan - 1e-9:
            ref, (pan, dep) = policy.plan(drone, belief, env)
            if ref is not None:
                p_ref = ref
            next_plan += P.PLAN_DT
        if method == "lawnmower":
            p_ref = policy.ref(t, drone)

        drone.step(p_ref, P.DT)
        t += P.DT

        if t >= next_look - 1e-9:
            next_look += P.LOOK_DT
            swimmers.step(t, P.LOOK_DT)
            belief.predict(P.LOOK_DT)

            cam = drone.p.copy()
            R = cam_rotation(pan, dep, drone.phi, drone.th)
            in_fov, _ = fov_test(belief.cells, cam, R)
            spd = drone.speed()
            z, info = measure(belief, in_fov, cam, R, env, spd, swimmers, rng_meas)
            in_fov = in_fov | z

            # the filter uses its own model of Pd (glare-aware or not)
            pd_m, parts = detection_prob(belief.cells, cam, env, spd, P.SIZE_DISTRESS,
                                         P.FREEBOARD_DISTRESS, use_glare=use_glare_model, return_parts=True)
            pfa_m = false_alarm_prob(parts["glare"], env, use_glare=use_glare_model)
            belief.update(in_fov, pd_m, pfa_m, z)
            if shadow:
                shadow_belief.predict(P.LOOK_DT)
                pd_s, parts_s = detection_prob(belief.cells, cam, env, spd, P.SIZE_DISTRESS,
                                               P.FREEBOARD_DISTRESS, use_glare=not use_glare_model, return_parts=True)
                pfa_s = false_alarm_prob(parts_s["glare"], env, use_glare=not use_glare_model)
                shadow_belief.update(in_fov, pd_s, pfa_s, z)
                if swimmers.distress >= 0:
                    tgt = swimmers.pos[swimmers.distress]
                    near = np.linalg.norm(belief.cells - tgt, axis=1) <= P.HIT_TOL
                    a, b = belief.p.ravel()[near].sum(), shadow_belief.p.ravel()[near].sum()
                    if not use_glare_model:
                        a, b = b, a
                    calib.append((t - swimmers.onset, a, b))   # (glare-aware, glare-blind)

            if info["target_in_fov"]:
                n_infov += 1
                n_miss += not info["target_seen"]
                glare_on_target.append(info["target_glare"])
            if dep < np.deg2rad(89):
                pans_used.append(pan)

            if record:
                frames.append(dict(t=t, drone=cam, att=(drone.phi, drone.th), pan=pan, dep=dep,
                                   fp=footprint(cam, R), swimmers=swimmers.pos.copy(),
                                   distress=swimmers.distress, belief=belief.p.astype(np.float32).copy(),
                                   p0=belief.p0, z=np.flatnonzero(z), wind=drone.w.copy()))

            where, idx = belief.check_declare()
            if where is not None:
                ok = (swimmers.distress >= 0 and
                      np.linalg.norm(where - swimmers.pos[swimmers.distress]) <= P.HIT_TOL)
                if ok:
                    result = dict(success=True, ttd=t - swimmers.onset)
                    break
                n_fa += 1
                belief.reject(idx)

            if swimmers.distress >= 0 and t - swimmers.onset > P.T_LIMIT:
                result = dict(success=False, ttd=np.nan)
                break

    if result is None:
        result = dict(success=False, ttd=np.nan)
    result.update(method=method, seed=seed, onset=swimmers.onset, n_fa=n_fa, n_infov=n_infov,
                  n_miss=n_miss, t_end=t, pans=pans_used, glare_on_target=glare_on_target)
    if shadow:
        result["calib"] = calib
    if record:
        result["frames"] = frames
        result["env"] = env
    return result

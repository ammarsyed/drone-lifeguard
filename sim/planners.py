# Sensor planning / control policies.
#   GreedyPlanner - our active perception method (pick waypoint + pan/tilt that maximizes
#                   the probability of detecting the swimmer on the next look)
#   FixedHover    - "virtual lifeguard tower": hover at the shoreline and stare offshore
#   Lawnmower     - back-and-forth sweep over the swim zone, camera straight down
import math
import numpy as np
from . import params as P
from .models import cam_rotation, detection_prob

TH, TV = math.tan(P.HFOV / 2), math.tan(P.VFOV / 2)


def orientation_set():
    """All discrete (pan, depression) pairs we let the gimbal choose from."""
    out = []
    for dep in P.DEPRESSIONS:
        if dep > np.deg2rad(89):
            out.append((0.0, dep))           # straight down, pan doesn't matter much
        else:
            for pan in P.PANS:
                out.append((pan, dep))
    return out


class GreedyPlanner:
    def __init__(self, use_glare=True):
        self.use_glare = use_glare
        self.orients = orientation_set()
        self.Rs = np.stack([cam_rotation(pan, dep) for pan, dep in self.orients])   # (O,3,3)
        k = np.arange(-2, 3) * P.STEP_GRID
        ox, oy = np.meshgrid(k, k)
        self.offsets = np.column_stack([ox.ravel(), oy.ravel()])                     # (25,2)
        self.last_J = None

    def candidates(self, xy):
        c = xy + self.offsets
        x0, x1, y0, y1 = P.FLY_BOX
        c[:, 0] = np.clip(c[:, 0], x0, x1)
        c[:, 1] = np.clip(c[:, 1], y0, y1)
        return c

    def plan(self, drone, belief, env):
        cells = belief.cells
        b = belief.p.ravel()
        cand = self.candidates(drone.p[:2])
        cams = np.column_stack([cand, np.full(len(cand), P.ALT)])                 # (C,3)

        # predicted speed if we fly to that waypoint over the next planning interval
        spd = np.linalg.norm(cand - drone.p[:2], axis=1) / P.PLAN_DT
        spd = np.minimum(spd, P.V_MAX)

        # only bother with cells that actually have probability mass
        keep = b > 1e-7 * max(b.max(), 1e-12)
        if keep.sum() == 0:
            return np.array([*drone.p[:2], P.ALT]), self.orients[0]
        cs, bs = cells[keep], b[keep]

        # detection quality for each (candidate, cell), ignoring the FOV for now
        pd = detection_prob(cs[None, :, :], cams[:, None, :], env, spd[:, None],
                            P.SIZE_DISTRESS, P.FREEBOARD_DISTRESS, use_glare=self.use_glare)  # (C,N)

        # FOV membership for each (candidate, orientation, cell), assuming level flight
        d = np.empty((len(cams), len(cs), 3))
        d[:, :, 0] = cs[None, :, 0] - cams[:, None, 0]
        d[:, :, 1] = cs[None, :, 1] - cams[:, None, 1]
        d[:, :, 2] = -P.ALT
        dc = np.einsum("cnk,okj->conj", d, self.Rs)                                 # (C,O,N,3)
        zc = dc[..., 2]
        rng = np.linalg.norm(d, axis=2)[:, None, :]
        inside = (zc > 1e-6) & (np.abs(dc[..., 0]) <= TH * zc) & (np.abs(dc[..., 1]) <= TV * zc) & (rng <= P.R_MAX)

        # J = sum_j b_j * Pd_j  = probability of detection on the next look
        J = np.einsum("con,cn->co", inside.astype(float), pd * bs[None, :])
        # tiny tie-breaker so it doesn't wander when everything is ~0
        J = J - 1e-12 * np.linalg.norm(cand - drone.p[:2], axis=1)[:, None]
        ci, oi = np.unravel_index(np.argmax(J), J.shape)
        self.last_J = J[ci, oi]
        return cams[ci], self.orients[oi]


class FixedHover:
    def plan(self, drone, belief, env):
        return np.array([*P.HOVER_POS, P.ALT]), (P.HOVER_PAN, P.HOVER_DEP)


class Lawnmower:
    """Boustrophedon over the swim zone. The reference point slides along the path at MOWER_SPEED."""

    def __init__(self):
        x0, x1 = P.SWIM_ZONE[0], P.SWIM_ZONE[1]
        pts = []
        for i, y in enumerate(P.MOWER_LANES):
            pts += [(x0, y), (x1, y)] if i % 2 == 0 else [(x1, y), (x0, y)]
        pts = pts + pts[::-1][1:]          # go up the lanes then back down
        pts = np.array(pts, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.pts, self.cum = pts, np.concatenate([[0], np.cumsum(seg)])
        self.s = 0.0
        self.started = False

    def ref(self, t, drone):
        # first fly to the start of the path, then follow it
        if not self.started:
            if np.linalg.norm(drone.p[:2] - self.pts[0]) < 5.0:
                self.started = True
                self.t0 = t
            return np.array([*self.pts[0], P.ALT])
        s = (P.MOWER_SPEED * (t - self.t0)) % self.cum[-1]
        k = np.searchsorted(self.cum, s) - 1
        k = min(max(k, 0), len(self.pts) - 2)
        f = (s - self.cum[k]) / (self.cum[k + 1] - self.cum[k])
        xy = self.pts[k] + f * (self.pts[k + 1] - self.pts[k])
        return np.array([*xy, P.ALT])

    def plan(self, drone, belief, env):
        # camera straight down, wide image axis across the lanes
        return None, (0.0, np.deg2rad(90.0))

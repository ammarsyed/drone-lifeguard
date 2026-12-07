# Robot, sensor, environment and target models.
#   Drone     - quadcopter translational dynamics (L2 slide 31) + wind gusts
#   camera    - pan/tilt pinhole camera, FOV test, footprint on the water
#   env       - sun glint (Cox-Munk), wave occlusion, whitecaps, currents
#   Swimmers  - Markov motion swimmers, one goes into distress at a random time
#   detection - probability of detection / false alarm for one look
import math
import numpy as np
from . import params as P


# ======================================================================
# Quadcopter
# ======================================================================
def rot_body(phi, theta, psi=0.0):
    """Body -> inertial rotation, Z-Y-X Euler angles. Its transpose is H_I^B from class."""
    cf, sf = math.cos(phi), math.sin(phi)
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(psi), math.sin(psi)
    Rz = np.array([[cp, -sp, 0], [sp, cp, 0], [0, 0, 1]])
    Ry = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    Rx = np.array([[1, 0, 0], [0, cf, -sf], [0, sf, cf]])
    return Rz @ Ry @ Rx


class Drone:
    """Point-mass quadcopter with thrust u1 and roll/pitch, yaw held at 0.

    Translational dynamics (z up), from the inertial-frame equations in lecture:
        x'' = (sin th cos phi) u1/m - (c/m)(vx - wx)
        y'' = (-sin phi)        u1/m - (c/m)(vy - wy)
        z'' = (cos th cos phi)  u1/m - g - (c/m) vz
    The attitude loop is assumed fast so phi, th just lag their commands.
    """

    def __init__(self, xy, wind_speed, rng, alt=P.ALT):
        self.p = np.array([xy[0], xy[1], alt], dtype=float)
        self.v = np.zeros(3)
        self.phi = 0.0
        self.th = 0.0
        self.rng = rng
        self.U = wind_speed
        # wind "off the ocean" blows toward the beach (-y)
        self.w_mean = np.array([0.0, -wind_speed])
        self.w = self.w_mean.copy()

    def step(self, p_ref, dt=P.DT):
        # wind gusts, Gauss-Markov
        a = math.exp(-dt / P.GUST_TAU)
        sig = P.GUST_FRAC * self.U
        self.w = self.w_mean + (self.w - self.w_mean) * a + sig * math.sqrt(1 - a * a) * self.rng.normal(size=2)

        # outer loop: position -> velocity command -> acceleration command
        e = p_ref - self.p
        v_cmd = P.KP_POS * e
        vh = math.hypot(v_cmd[0], v_cmd[1])
        if vh > P.V_MAX:
            v_cmd[:2] *= P.V_MAX / vh
        v_cmd[2] = max(-3.0, min(3.0, v_cmd[2]))
        a_cmd = P.KV_VEL * (v_cmd - self.v)
        ah = math.hypot(a_cmd[0], a_cmd[1])
        if ah > P.A_MAX:
            a_cmd[:2] *= P.A_MAX / ah

        # invert the thrust direction equations (psi = 0) to get u1, phi_c, theta_c
        fx, fy, fz = a_cmd[0], a_cmd[1], a_cmd[2] + P.GRAV
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        u1 = P.MASS * fn
        phi_c = math.asin(max(-1.0, min(1.0, -fy / fn)))
        th_c = math.atan2(fx, fz)

        # inner loop (first order lag)
        self.phi += dt / P.TAU_ATT * (phi_c - self.phi)
        self.th += dt / P.TAU_ATT * (th_c - self.th)

        cf, sf = math.cos(self.phi), math.sin(self.phi)
        ct, st = math.cos(self.th), math.sin(self.th)
        k = u1 / P.MASS
        c = P.DRAG / P.MASS
        acc = np.array([
            st * cf * k - c * (self.v[0] - self.w[0]),
            -sf * k - c * (self.v[1] - self.w[1]),
            ct * cf * k - P.GRAV - c * self.v[2],
        ])
        self.v = self.v + acc * dt
        self.p = self.p + self.v * dt

    def speed(self):
        return float(np.linalg.norm(self.v))


# ======================================================================
# Pan-tilt camera
# ======================================================================
def cam_rotation(pan, dep, phi=0.0, th=0.0):
    """Columns = camera axes (image right, image down, optical axis) in the world frame.

    pan = azimuth of the optical axis (from +x, CCW), dep = depression below horizontal.
    The gimbal cancels most of the body tilt; GIMBAL_RESID of it leaks through.
    """
    a = np.array([math.cos(dep) * math.cos(pan), math.cos(dep) * math.sin(pan), -math.sin(dep)])
    xr = np.array([math.sin(pan), -math.cos(pan), 0.0])
    yd = np.cross(a, xr)
    R = np.column_stack([xr, yd, a])
    if phi != 0.0 or th != 0.0:
        R = rot_body(P.GIMBAL_RESID * phi, P.GIMBAL_RESID * th) @ R
    return R


def fov_test(pts, cam, R):
    """Which water points (N,2) are inside the image and within range. Returns (mask, slant range)."""
    d = np.empty((len(pts), 3))
    d[:, 0] = pts[:, 0] - cam[0]
    d[:, 1] = pts[:, 1] - cam[1]
    d[:, 2] = -cam[2]
    dc = d @ R                      # = R^T d, point in camera coordinates
    rng = np.linalg.norm(d, axis=1)
    zc = dc[:, 2]
    th, tv = math.tan(P.HFOV / 2), math.tan(P.VFOV / 2)
    mask = (zc > 1e-6) & (np.abs(dc[:, 0]) <= th * zc) & (np.abs(dc[:, 1]) <= tv * zc) & (rng <= P.R_MAX)
    return mask, rng


def pixel_coords(pt, cam, R):
    """Pinhole projection of one water point to pixel coordinates (u, v)."""
    d = np.array([pt[0] - cam[0], pt[1] - cam[1], -cam[2]])
    dc = R.T @ d
    u = P.F_PX * dc[0] / dc[2] + P.IMG_W / 2
    v = P.F_PX * dc[1] / dc[2] + P.IMG_H / 2
    return u, v


def footprint(cam, R, n=20):
    """Polygon of the FOV on the water (for plotting). Rays that miss or go past R_MAX get clipped."""
    th, tv = math.tan(P.HFOV / 2), math.tan(P.VFOV / 2)
    s = np.linspace(-1, 1, n)
    edge = np.concatenate([
        np.column_stack([s * th, -tv * np.ones(n)]),
        np.column_stack([th * np.ones(n), s * tv]),
        np.column_stack([s[::-1] * th, tv * np.ones(n)]),
        np.column_stack([-th * np.ones(n), s[::-1] * tv]),
    ])
    rays = np.column_stack([edge, np.ones(len(edge))]) @ R.T   # world directions
    rh = math.sqrt(max(P.R_MAX ** 2 - cam[2] ** 2, 1.0))
    out = []
    for r in rays:
        if r[2] < -1e-6:
            t = -cam[2] / r[2]
            q = cam[:2] + t * r[:2]
            dist = np.linalg.norm(q - cam[:2])
            if dist > rh:
                q = cam[:2] + (q - cam[:2]) * rh / dist
        else:
            hz = np.linalg.norm(r[:2]) + 1e-9
            q = cam[:2] + r[:2] / hz * rh
        out.append(q)
    return np.array(out)


# ======================================================================
# Environment
# ======================================================================
def sun_vec(env):
    e, a = env["sun_el"], env["sun_az"]
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def slope_var(wind):
    """Cox & Munk (1954) mean square wave slope vs wind speed."""
    return 0.003 + 0.00512 * wind


def glare(pts, cam, env):
    """Sun glint level in [0, 1] at water points pts (...,2) seen from camera cam (...,3).

    A facet reflects the sun into the camera if its normal is the half vector h between
    the sun direction and the view direction. Cox-Munk says slopes are Gaussian with
    variance sigma^2, so the glint radiance ~ exp(-tan^2(beta)/sigma^2) / (sigma^2 cos^4 beta)
    where beta is the tilt of h. We squash that through a saturation curve.
    Works with broadcasting: pts (N,2) with cam (3,), or pts (1,N,2) with cam (P,1,3).
    """
    tan2, hz = facet_tilt(pts, cam, env)
    s2 = slope_var(env["wind"])
    L = np.exp(-tan2 / s2) / (s2 * np.maximum(hz, 1e-3) ** 4)
    return 1.0 - np.exp(-L / P.GLARE_L0)


def facet_tilt(pts, cam, env):
    """tan^2(beta) of the wave facet needed to bounce the sun into the camera, and cos(beta)."""
    s = sun_vec(env)
    vx = cam[..., 0] - pts[..., 0]
    vy = cam[..., 1] - pts[..., 1]
    vz = np.broadcast_to(cam[..., 2], vx.shape)
    n = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    hx, hy, hz = vx / n + s[0], vy / n + s[1], vz / n + s[2]
    hn = np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)
    hx, hy, hz = hx / hn, hy / hn, hz / hn
    tan2 = (hx ** 2 + hy ** 2) / np.maximum(hz ** 2, 1e-9)
    return tan2, hz


def specular_point(cam, env):
    """Where a flat sea would mirror the sun into the camera (center of the glare blob)."""
    d = cam[2] / math.tan(env["sun_el"])
    return np.array([cam[0] + d * math.cos(env["sun_az"]), cam[1] + d * math.sin(env["sun_az"])])


def wave_visibility(dist_h, cam_alt, hs, freeboard):
    """Prob. the swimmer is not hidden behind a wave crest.

    Grazing angle gamma has tan(gamma) = alt / horizontal distance, so
    p_vis = exp(-c Hs / (f tan gamma)) = exp(-c Hs d / (f h)).
    """
    return np.exp(-P.WAVE_C * hs * dist_h / (freeboard * cam_alt))


def whitecap_fraction(wind):
    """Monahan & O'Muircheartaigh (1980) whitecap coverage."""
    return 3.84e-6 * wind ** 3.41


def current(xy):
    """Surface current (m/s) at points (N,2): longshore drift plus a rip current at RIP_X."""
    x, y = xy[..., 0], xy[..., 1]
    u = np.full(x.shape, P.LONGSHORE)
    prof = np.exp(-((x - P.RIP_X) ** 2) / (2 * P.RIP_W ** 2))
    fade = np.where(y < P.RIP_END, 1.0, np.exp(-(y - P.RIP_END) / P.RIP_DECAY))
    v = P.RIP_V * prof * fade
    u = np.where(y < 0, 0.0, u)
    v = np.where(y < 0, 0.0, v)
    return np.stack([u, v], axis=-1)


# ======================================================================
# Detection model (one look)
# ======================================================================
def range_factor(r, size):
    """Pixels on target from the pinhole model, n = f*s/r, through a logistic curve."""
    n = P.F_PX * size / np.maximum(r, 1e-3)
    return 1.0 / (1.0 + np.exp(-(n - P.N50) / P.N_SLOPE))


def blur_factor(speed, r):
    """Motion blur from the optical flow eqn (image speed ~ f v / Z) over one exposure."""
    blur = P.T_EXP * P.F_PX * speed / np.maximum(r, 1e-3)
    return np.exp(-(blur / P.BLUR_PX0) ** 2)


def detection_prob(pts, cam, env, speed, size, freeboard, use_glare=True, return_parts=False):
    """P(detect | target at pts, target inside FOV) for camera at cam. Broadcasts like glare()."""
    dx = pts[..., 0] - cam[..., 0]
    dy = pts[..., 1] - cam[..., 1]
    dh = np.sqrt(dx ** 2 + dy ** 2)
    r = np.sqrt(dh ** 2 + cam[..., 2] ** 2)
    f_r = range_factor(r, size)
    f_b = blur_factor(speed, r)
    f_w = wave_visibility(dh, cam[..., 2], env["hs"], freeboard)
    G = glare(pts, cam, env) if use_glare else np.zeros_like(r)
    pd = P.P_MAX * f_r * f_b * (1.0 - G) * f_w
    if return_parts:
        return pd, dict(range=f_r, blur=f_b, waves=f_w, glare=G, r=r)
    return pd


def false_alarm_prob(G, env, use_glare=True):
    pfa = np.full(np.shape(G), P.PFA_BASE + P.PFA_WHITECAP * whitecap_fraction(env["wind"]))
    if use_glare:
        pfa = pfa + P.PFA_GLARE * G
    return pfa


# ======================================================================
# Swimmers (targets)
# ======================================================================
class Swimmers:
    def __init__(self, rng, n=P.N_SWIMMERS):
        self.rng = rng
        x0, x1, y0, y1 = P.SWIM_ZONE
        self.pos = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
        self.head = rng.uniform(0, 2 * np.pi, n)
        self.spd = rng.uniform(*P.SWIM_SPEED, n)
        self.t_switch = rng.uniform(*P.SWIM_LEG, n)
        self.onset = min(rng.exponential(P.ONSET_MEAN), P.ONSET_CAP)
        self.distress = -1          # index of the swimmer in trouble (-1 = nobody yet)

    def step(self, t, dt):
        rng = self.rng
        if self.distress < 0 and t >= self.onset:
            self.distress = int(rng.integers(len(self.pos)))
        # Markov motion: piecewise constant heading and speed
        new_leg = t >= self.t_switch
        k = int(new_leg.sum())
        if k:
            self.head[new_leg] = rng.uniform(0, 2 * np.pi, k)
            self.spd[new_leg] = rng.uniform(*P.SWIM_SPEED, k)
            self.t_switch[new_leg] = t + rng.uniform(*P.SWIM_LEG, k)
        vel = np.column_stack([np.cos(self.head), np.sin(self.head)]) * self.spd[:, None]
        if self.distress >= 0:
            # the person in trouble stops swimming and just drifts
            vel[self.distress] = current(self.pos[self.distress])
        self.pos = self.pos + vel * dt
        if self.distress >= 0:
            self.pos[self.distress] += math.sqrt(2 * P.DIFFUSION * dt) * rng.normal(size=2)
        # normal swimmers stay inside the flags (reflect off the edges)
        x0, x1, y0, y1 = P.SWIM_ZONE
        for i in range(len(self.pos)):
            if i == self.distress:
                continue
            if self.pos[i, 0] < x0 or self.pos[i, 0] > x1:
                self.pos[i, 0] = np.clip(self.pos[i, 0], x0, x1)
                self.head[i] = np.pi - self.head[i]
            if self.pos[i, 1] < y0 or self.pos[i, 1] > y1:
                self.pos[i, 1] = np.clip(self.pos[i, 1], y0, y1)
                self.head[i] = -self.head[i]

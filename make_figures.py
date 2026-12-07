# Makes every figure in the report from the models + results/runs.csv.
#   python make_figures.py
import json
import math
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from scipy.stats import mannwhitneyu

from sim import params as P
from sim.models import (Drone, cam_rotation, footprint, glare, specular_point, detection_prob,
                        range_factor, blur_factor, wave_visibility, current)
from sim.belief import Belief
from sim.episode import run_episode, METHODS, NAMES

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})

# one color per method, fixed order (validated palette), plus line style / marker as backup encoding
ORDER = ["planner", "planner_noglare", "lawnmower", "hover"]
COL = {"planner": "#257de0", "planner_noglare": "#f47230", "lawnmower": "#00b894", "hover": "#f2a600"}
LS = {"planner": "-", "planner_noglare": "--", "lawnmower": "-.", "hover": ":"}
MK = {"planner": "o", "planner_noglare": "s", "lawnmower": "^", "hover": "D"}
ENV = P.default_env()
FIG = "figures/"


def water_axes(ax, title=None):
    ax.add_patch(Rectangle((0, -20), P.X_MAX, 20, color="#efe3c2", zorder=0, lw=0))
    ax.add_patch(Rectangle((0, 0), P.X_MAX, P.Y_MAX, color="#e3eef8", zorder=0, lw=0))
    x0, x1, y0, y1 = P.SWIM_ZONE
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=0.8, ec="#555555", zorder=2))
    ax.set_xlim(0, P.X_MAX)
    ax.set_ylim(-20, P.Y_MAX)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x, along shore (m)")
    ax.set_ylabel("y, offshore (m)")
    if title:
        ax.set_title(title)


def glare_grid(cam, env, n=160):
    xs = np.linspace(0, P.X_MAX, n)
    ys = np.linspace(0, P.Y_MAX, n)
    X, Y = np.meshgrid(xs, ys)
    G = glare(np.stack([X, Y], -1), cam, env)
    return X, Y, G


def sun_arrow(ax, env, xy=(18, 140), L=16):
    a = env["sun_az"]
    ax.annotate("", xy=(xy[0] + L * math.cos(a), xy[1] + L * math.sin(a)), xytext=xy,
                arrowprops=dict(arrowstyle="->", color="#b36b00", lw=1.4))
    ax.text(xy[0] + 3, xy[1] - 10, f"to sun\n(el {np.rad2deg(env['sun_el']):.0f}°)", fontsize=7, color="#b36b00")


# ----------------------------------------------------------------------------------------
def fig_sensor_model():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    r = np.linspace(30, 130, 200)
    ax = axs[0, 0]
    ax.plot(r, range_factor(r, P.SIZE_NORMAL), color="#666666", ls="--", label="normal swimmer (0.45 m)")
    ax.plot(r, range_factor(r, P.SIZE_DISTRESS), color="#257de0", label="distressed (0.30 m)")
    r50 = P.F_PX * P.SIZE_DISTRESS / P.N50
    ax.axvline(r50, color="#999999", lw=0.8)
    ax.text(r50 + 2, 0.9, f"$r_{{50}}$ = {r50:.0f} m", fontsize=7.5)
    ax.set(xlabel="slant range r (m)", ylabel="$f_r$", title="(a) Range: pixels on target $n=\\lambda s/r$")
    ax.legend(frameon=False, loc="lower left")

    ax = axs[0, 1]
    d = np.linspace(0, 120, 200)
    for hs, c in zip([0.3, 0.8, 1.5], ["#9ec5f0", "#257de0", "#0b3d7a"]):
        ax.plot(d, wave_visibility(d, P.ALT, hs, P.FREEBOARD_DISTRESS), color=c, label=f"$H_s$ = {hs} m")
    ax.plot(d, wave_visibility(d, P.ALT, 0.8, P.FREEBOARD_NORMAL), color="#666666", ls="--", label="normal, $H_s$ = 0.8")
    ax.set(xlabel="horizontal distance from drone (m)", ylabel="$f_w$", title="(b) Wave occlusion (h = 30 m)")
    ax.legend(frameon=False)

    ax = axs[1, 0]
    v = np.linspace(0, 10, 200)
    for rr, c in zip([35, 70], ["#257de0", "#0b3d7a"]):
        ax.plot(v, blur_factor(v, rr), color=c, label=f"r = {rr} m")
    ax.set(xlabel="drone speed (m/s)", ylabel="$f_b$", title="(c) Motion blur (optical flow over $T_{exp}$)")
    ax.legend(frameon=False)

    ax = axs[1, 1]
    cam = np.array([120.0, 40.0, P.ALT])
    xs = np.linspace(0, P.X_MAX, 200)
    ys = np.linspace(0, P.Y_MAX, 140)
    X, Y = np.meshgrid(xs, ys)
    pd = detection_prob(np.stack([X, Y], -1), cam, ENV, 0.0, P.SIZE_DISTRESS, P.FREEBOARD_DISTRESS)
    pd[np.sqrt((X - cam[0]) ** 2 + (Y - cam[1]) ** 2 + cam[2] ** 2) > P.R_MAX] = np.nan
    im = ax.pcolormesh(X, Y, pd, cmap="Blues", vmin=0, vmax=0.9, shading="auto")
    ax.plot(*cam[:2], "k^", ms=6)
    sp = specular_point(cam, ENV)
    ax.plot(*sp, "x", color="#b36b00", ms=7, mew=2)
    ax.text(sp[0] + 5, sp[1] + 4, "specular\npoint", fontsize=7, color="#b36b00")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set(xlabel="x (m)", ylabel="y (m)", title="(d) $P_D$ if the target were here (baseline)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="$P_D$")
    fig.tight_layout()
    fig.savefig(FIG + "fig_sensor_model.png")
    plt.close(fig)


def fig_glare_maps():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.5), sharex=True, sharey=True, layout="constrained")
    cam = np.array([120.0, 20.0, P.ALT])
    for i, U in enumerate([2.0, 10.0]):
        for j, el in enumerate([15, 35, 60]):
            env = dict(ENV, wind=U, sun_el=np.deg2rad(el))
            X, Y, G = glare_grid(cam, env)
            ax = axs[i, j]
            im = ax.pcolormesh(X, Y, G, cmap="Oranges", vmin=0, vmax=1, shading="auto")
            ax.contour(X, Y, G, [0.5], colors="#7a3b00", linewidths=0.8)
            ax.plot(*cam[:2], "k^", ms=5)
            sp = specular_point(cam, env)
            if sp[1] < P.Y_MAX:
                ax.plot(*sp, "kx", ms=6, mew=1.5)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xlim(0, P.X_MAX)
            ax.set_ylim(0, P.Y_MAX)
            ax.set_title(f"sun el {el}°, wind {U:.0f} m/s", fontsize=8.5)
            if i == 1:
                ax.set_xlabel("x (m)")
            if j == 0:
                ax.set_ylabel("y (m)")
    fig.colorbar(im, ax=axs, shrink=0.85, label="glare level G")
    fig.savefig(FIG + "fig_glare_maps.png")
    plt.close(fig)


class _NoGust:
    def normal(self, size=None):
        return np.zeros(size)


def fig_drone_validation():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2))
    # (a) step response in gusty wind
    rng = np.random.default_rng(4)
    d = Drone([50, 50], 6.0, rng)
    ref0 = d.p.copy()
    ts, ex, ey, rolls = [], [], [], []
    for k in range(int(30 / P.DT)):
        t = k * P.DT
        ref = ref0 + (np.array([20.0, 0, 0]) if t >= 2 else 0)
        d.step(ref)
        ts.append(t)
        ex.append(d.p[0] - ref0[0])
        ey.append(d.p[1] - ref0[1])
        rolls.append(np.rad2deg(d.phi))
    ax = axs[0, 0]
    ax.plot(ts, ex, color="#257de0", label="x (step of 20 m at t = 2 s)")
    ax.plot(ts, ey, color="#f47230", ls="--", label="y (wind 6 m/s toward −y)")
    e_ss = P.DRAG * 6 / (P.MASS * P.KP_POS * P.KV_VEL)
    ax.axhline(-e_ss, color="#999999", lw=0.8)
    ax.text(14, -e_ss + 1.0, f"predicted y offset −{e_ss:.2f} m", fontsize=7)
    ax.set(xlabel="time (s)", ylabel="position change (m)", title="(a) Waypoint step with gusts")
    ax.legend(frameon=False, loc="center right")

    # (b,c) steady tilt and offset vs wind, sim vs closed form
    Us = np.arange(0, 13, 2.0)
    phis, offs = [], []
    for U in Us:
        d = Drone([50, 50], U, _NoGust())
        ref = d.p.copy()
        for _ in range(int(60 / P.DT)):
            d.step(ref)
        phis.append(-np.rad2deg(d.phi))
        offs.append(ref[1] - d.p[1])
    Uf = np.linspace(0, 12, 100)
    ax = axs[0, 1]
    ax.plot(Uf, np.rad2deg(np.arctan(P.DRAG * Uf / (P.MASS * P.GRAV))), color="#257de0", label="closed form")
    ax.plot(Us, phis, "o", color="#0b3d7a", ms=5, mfc="white", label="simulation")
    ax.set(xlabel="mean wind U (m/s)", ylabel="lean angle |φ| (deg)", title="(b) Hover tilt into the wind")
    ax.legend(frameon=False)
    ax = axs[1, 0]
    ax.plot(Uf, P.DRAG * Uf / (P.MASS * P.KP_POS * P.KV_VEL), color="#257de0", label="closed form")
    ax.plot(Us, offs, "o", color="#0b3d7a", ms=5, mfc="white", label="simulation")
    ax.set(xlabel="mean wind U (m/s)", ylabel="downwind offset (m)", title="(c) Steady position error (PD loop)")
    ax.legend(frameon=False)

    # (d) aim point scatter on the water vs wind (gusty), camera at 35 deg depression looking offshore
    ax = axs[1, 1]
    for U, c in zip([2.0, 6.0, 10.0], ["#9ec5f0", "#257de0", "#0b3d7a"]):
        d = Drone([120, 20], U, np.random.default_rng(7))
        ref = d.p.copy()
        pts = []
        for k in range(int(120 / P.DT)):
            d.step(ref)
            if k * P.DT > 20 and k % 4 == 0:
                R = cam_rotation(P.HOVER_PAN, P.HOVER_DEP, d.phi, d.th)
                a = R[:, 2]
                t = -d.p[2] / a[2]
                pts.append(d.p[:2] + t * a[:2])
        pts = np.array(pts)
        ax.scatter(pts[:, 0], pts[:, 1], s=3, color=c, alpha=0.5, label=f"U = {U:.0f} m/s", lw=0)
    aim0 = np.array([120.0, 20 + P.ALT / math.tan(P.HOVER_DEP)])
    ax.plot(*aim0, "k+", ms=10, mew=1.5, label="planned aim point")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="(d) Where the optical axis hits the water")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(104, 136)
    ax.legend(frameon=False, markerscale=2, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG + "fig_drone_validation.png")
    plt.close(fig)


def fig_footprints():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
    cam = np.array([120.0, 20.0, P.ALT])
    ax = axs[0]
    water_axes(ax, "(a) FOV footprint vs gimbal angles")
    for (pan, dep), c, ls in zip([(90, 35), (90, 55), (0, 90), (200, 35)],
                                 ["#257de0", "#0b3d7a", "#00b894", "#f47230"], ["-", "--", "-.", ":"]):
        fp = footprint(cam, cam_rotation(np.deg2rad(pan), np.deg2rad(dep)))
        ax.add_patch(Polygon(fp, closed=True, fill=False, ec=c, lw=1.4, ls=ls, label=f"pan {pan}°, dep {dep}°"))
    ax.plot(*cam[:2], "k^", ms=6)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax = axs[1]
    water_axes(ax, "(b) Same command, level vs leaning in 10 m/s wind")
    phi = -math.atan(P.DRAG * 10 / (P.MASS * P.GRAV))
    for pan in [90, 0]:
        R0 = cam_rotation(np.deg2rad(pan), np.deg2rad(35))
        R1 = cam_rotation(np.deg2rad(pan), np.deg2rad(35), phi=phi)
        ax.add_patch(Polygon(footprint(cam, R0), fill=False, ec="#257de0", lw=1.4,
                             label="level" if pan == 90 else None))
        ax.add_patch(Polygon(footprint(cam, R1), fill=False, ec="#f47230", lw=1.4, ls="--",
                             label=f"roll {np.rad2deg(phi):.0f}° (gimbal leaves 25%)" if pan == 90 else None))
    ax.plot(*cam[:2], "k^", ms=6)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG + "fig_footprints.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def draw_frame(ax, fr, env, title, path=None, show_belief=True):
    water_axes(ax, title)
    b = Belief()
    if show_belief:
        B = fr["belief"]
        from matplotlib.colors import LogNorm
        ax.pcolormesh(b.X, b.Y, np.ma.masked_less(B, 1e-6), cmap="Purples", shading="auto",
                      norm=LogNorm(1e-5, 1e-1), alpha=0.9, zorder=1)
    X, Y, G = glare_grid(fr["drone"], env, n=120)
    if not show_belief:
        ax.contourf(X, Y, G, [0.5, 1.01], colors=["#ffffff"], alpha=0.75, zorder=1.5)
    ax.contour(X, Y, G, [0.5], colors="#c08a00", linewidths=0.8, linestyles="--", zorder=1.6)
    if path is not None:
        ax.plot(path[:, 0], path[:, 1], color="#333333", lw=0.8, zorder=3)
    ax.add_patch(Polygon(fr["fp"], closed=True, fc="#257de0", alpha=0.18, ec="#257de0", lw=1.2, zorder=3))
    sw = fr["swimmers"]
    mask = np.ones(len(sw), bool)
    if fr["distress"] >= 0:
        mask[fr["distress"]] = False
        ax.plot(*sw[fr["distress"]], "o", color="#ec4647", ms=6, mec="k", mew=0.6, zorder=5)
    ax.plot(sw[mask, 0], sw[mask, 1], "o", color="#777777", ms=4, zorder=4)
    ax.plot(*fr["drone"][:2], "^", color="#0b3d7a", ms=7, mec="white", zorder=6)


def record_run(method, seed, env=ENV):
    return run_episode(method, env, seed, record=True)


def pick_seed(env=ENV):
    """A baseline seed where the planner takes a bit of time (more interesting to show)."""
    for s in range(1000, 1100):
        r = run_episode("planner", env, s)
        if r["success"] and 15 < r["ttd"] < 40 and r["onset"] > 25:
            return s
    return 1000


def fig_scene_and_belief(seed):
    r = record_run("planner", seed)
    frames = r["frames"]
    onset = r["onset"]
    path = np.array([f["drone"][:2] for f in frames])

    # scene overview: a frame shortly after onset
    k = min(range(len(frames)), key=lambda i: abs(frames[i]["t"] - (onset + 6)))
    fr = frames[k]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    draw_frame(ax, fr, ENV, None, path=None, show_belief=False)
    gx, gy = np.meshgrid(np.arange(10, P.X_MAX, 16), np.arange(6, P.Y_MAX, 14))
    u = current(np.stack([gx, gy], -1))
    sp_ = np.hypot(u[..., 0], u[..., 1])
    ax.quiver(gx, gy, u[..., 0], u[..., 1], color="#5b8db8", scale=8, width=0.003, alpha=np.clip(sp_ / 0.5, 0.25, 1))
    ax.plot(*P.TOWER, "s", color="#8a5a00", ms=7)
    ax.text(P.TOWER[0] + 4, P.TOWER[1] - 6, "lifeguard tower", fontsize=7)
    ax.text(P.SWIM_ZONE[0] + 2, P.SWIM_ZONE[3] + 3, "swim zone (flags)", fontsize=7, color="#444444")
    ax.text(P.RIP_X + 4, 115, "rip current", fontsize=7, color="#3d6f99")
    ax.text(fr["drone"][0] + 4, fr["drone"][1] + 4, "drone", fontsize=7, color="#0b3d7a")
    sun_arrow(ax, ENV)
    ax.set_title(f"Simulated beach at t = {fr['t']:.0f} s")
    fig.savefig(FIG + "fig_scene.png")
    plt.close(fig)

    # belief snapshots
    t_end = frames[-1]["t"]
    times = [8.0, onset + 2, onset + 0.5 * (t_end - onset), t_end]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4))
    for ax, tt in zip(axs.ravel(), times):
        k = min(range(len(frames)), key=lambda i: abs(frames[i]["t"] - tt))
        fr = frames[k]
        lab = f"t = {fr['t']:.0f} s"
        lab += " (before onset)" if fr["distress"] < 0 else f" ({fr['t'] - onset:.0f} s after onset)"
        if k == len(frames) - 1:
            lab += ", declared"
        draw_frame(ax, fr, ENV, lab, path=path[: k + 1])
        ax.text(4, P.Y_MAX - 12, f"P(nobody yet) = {fr['p0']:.2f}", fontsize=7)
    fig.tight_layout()
    from matplotlib.colors import LogNorm
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=LogNorm(1e-5, 1e-1), cmap="Purples"), ax=axs, shrink=0.6,
                 label="cell probability $p_j$ (log scale)")
    fig.savefig(FIG + "fig_belief_snapshots.png")
    plt.close(fig)
    return r


def fig_trajectories(seed):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4))
    for ax, m in zip(axs.ravel(), ORDER):
        r = record_run(m, seed)
        fr = r["frames"]
        path = np.array([f["drone"][:2] for f in fr])
        water_axes(ax, f"{NAMES[m]}: " + (f"found in {r['ttd']:.0f} s" if r["success"] else "not found"))
        ax.plot(path[:, 0], path[:, 1], color=COL[m], lw=1.1)
        # where the camera was pointing every 3rd look
        for f in fr[::3]:
            c = f["fp"].mean(axis=0)
            ax.plot([f["drone"][0], c[0]], [f["drone"][1], c[1]], color="#888888", lw=0.4, alpha=0.6)
        if fr[-1]["distress"] >= 0:
            ax.plot(*fr[-1]["swimmers"][fr[-1]["distress"]], "o", color="#ec4647", ms=6, mec="k", mew=0.6)
        sun_arrow(ax, ENV)
    fig.tight_layout()
    fig.savefig(FIG + "fig_trajectories.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------
def censored_ttd(df):
    return np.where(df.success, df.ttd, P.T_LIMIT)


def fig_cdf(df):
    base = df[df.scenario == "baseline"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    t = np.linspace(0, P.T_LIMIT, 481)
    for m in ORDER:
        d = base[base.method == m]
        ttd = censored_ttd(d)
        cdf = [(ttd[d.success.values] <= x).sum() / len(d) for x in t]
        ax.plot(t, cdf, color=COL[m], ls=LS[m], lw=1.8, label=NAMES[m])
    ax.axvline(60, color="#999999", lw=0.8)
    ax.text(62, 0.04, "60 s", fontsize=7)
    ax.set(xlabel="time since distress onset (s)", ylabel="fraction of missions detected",
           title="Baseline scenario, 100 missions per method", xlim=(0, P.T_LIMIT), ylim=(0, 1.02))
    ax.legend(frameon=False, loc="center right")
    fig.savefig(FIG + "fig_cdf.png")
    plt.close(fig)


SCEN_LABEL = {"baseline": "baseline (sun 35°, over water)", "sun_el_15": "sun elevation 15°",
              "sun_el_60": "sun elevation 60°", "sun_el_75": "sun elevation 75°",
              "sun_behind_beach": "sun behind beach", "waves_0.3": "waves Hs = 0.3 m",
              "waves_1.5": "waves Hs = 1.5 m", "wind_2": "wind 2 m/s", "wind_10": "wind 10 m/s"}
SCEN_ORDER = ["baseline", "sun_el_15", "sun_el_60", "sun_el_75", "sun_behind_beach",
              "waves_0.3", "waves_1.5", "wind_2", "wind_10"]


def fig_sweeps(df):
    g = df.assign(within60=(df.success & (df.ttd <= 60)), tc=censored_ttd(df))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.6), sharey=True)
    yy = np.arange(len(SCEN_ORDER))[::-1]
    off = {m: o for m, o in zip(ORDER, [0.24, 0.08, -0.08, -0.24])}
    metrics = [("within60", "P(detect within 60 s)"), ("tc", "mean time to detect (s)\n(misses counted as 240 s)"),
               ("n_fa", "false alarms per mission")]
    for ax, (col, lab) in zip(axs, metrics):
        for m in ORDER:
            vals = [g[(g.scenario == s) & (g.method == m)][col].mean() for s in SCEN_ORDER]
            ax.plot(vals, yy + off[m], MK[m], color=COL[m], ms=5, label=NAMES[m], mec="white", mew=0.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(yy)
    axs[0].set_yticklabels([SCEN_LABEL[s] for s in SCEN_ORDER])
    axs[0].set_xlim(-0.02, 1.02)
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(1.6, 1.16), ncol=4, fontsize=7.5)
    fig.savefig(FIG + "fig_sweeps.png")
    plt.close(fig)


def fig_sun_pointing():
    rows = json.load(open("results/baseline_pans.json"))
    fig, axs = plt.subplots(1, 2, subplot_kw=dict(projection="polar"), figsize=(6.2, 3.2))
    bins = np.deg2rad(np.arange(-180, 181, 30)) - np.deg2rad(15)
    for ax, m in zip(axs, ["planner", "planner_noglare"]):
        rel = np.concatenate([np.array(r["pans"]) for r in rows if r["method"] == m]) - ENV["sun_az"]
        rel = (rel + np.pi) % (2 * np.pi) - np.pi
        h, e = np.histogram(rel, bins=np.deg2rad(np.arange(-195, 196, 30)))
        ax.bar(e[:-1] + np.deg2rad(15), h / h.sum(), width=np.deg2rad(28), color=COL[m], alpha=0.85)
        ax.set_theta_zero_location("N")
        ax.set_title(f"{NAMES[m]}\n(0° = looking toward the sun)", fontsize=8.5)
        ax.set_yticklabels([])
        toward = np.mean(np.abs(rel) < np.deg2rad(45))
        ax.text(0.5, -0.22, f"{100 * toward:.0f}% of oblique looks within ±45° of the sun",
                transform=ax.transAxes, ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG + "fig_sun_pointing.png")
    plt.close(fig)


def _calib_job(args):
    scen, m, seed = args
    env = dict(ENV)
    if scen == "sun_el_60":
        env["sun_el"] = np.deg2rad(60)
    r = run_episode(m, env, seed, shadow=True)
    return scen, m, r["calib"]


def fig_calibration():
    jobs = [("baseline", m, 2000 + k) for m in ["hover", "planner_noglare"] for k in range(100)]
    with Pool(10) as pool:
        out = pool.map(_calib_job, jobs)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    stats = {}
    for ax, meth in zip(axs, ["hover", "planner_noglare"]):
        rows = [np.array(c) for s, m, c in out if m == meth and len(c)]
        T = 60
        aware = np.full((len(rows), T), np.nan)
        blind = np.full((len(rows), T), np.nan)
        for i, c in enumerate(rows):
            k = np.floor(c[:, 0]).astype(int)
            ok = k < T
            aware[i, k[ok]] = c[ok, 1]
            blind[i, k[ok]] = c[ok, 2]
        la, lb = np.log10(aware + 1e-6), np.log10(blind + 1e-6)
        ax.plot(np.arange(T), np.nanmean(la, 0), color=COL["planner"], label="filter with glare model")
        ax.plot(np.arange(T), np.nanmean(lb, 0), color=COL["planner_noglare"], ls="--", label="filter without glare model")
        ax.set(xlabel="time since onset (s)", title=f"same looks, flown by: {NAMES[meth]}")
        all_a = np.concatenate([c[:, 1] for c in rows])
        all_b = np.concatenate([c[:, 2] for c in rows])
        stats[meth] = (np.mean(all_a), np.mean(all_b), np.mean(np.log(all_a + 1e-12)), np.mean(np.log(all_b + 1e-12)))
    axs[0].set_ylabel("mean log$_{10}$ of belief mass\nwithin 12 m of the real swimmer")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG + "fig_calibration.png")
    plt.close(fig)
    return stats


def stats_tables(df):
    rows = []
    for s in SCEN_ORDER:
        d = df[df.scenario == s]
        rec = {"scenario": s}
        for m in ORDER:
            dm = d[d.method == m]
            tc = censored_ttd(dm)
            boot = [np.mean(np.random.default_rng(k).choice(tc, len(tc))) for k in range(1000)]
            rec[f"{m}_mean"] = tc.mean()
            rec[f"{m}_lo"], rec[f"{m}_hi"] = np.percentile(boot, [2.5, 97.5])
            rec[f"{m}_p60"] = np.mean(dm.success & (dm.ttd <= 60))
        a = censored_ttd(d[d.method == "planner"])
        b = censored_ttd(d[d.method == "planner_noglare"])
        c = censored_ttd(d[d.method == "lawnmower"])
        rec["p_vs_noglare"] = mannwhitneyu(a, b, alternative="less").pvalue
        rec["p_vs_lawnmower"] = mannwhitneyu(a, c, alternative="less").pvalue
        rows.append(rec)
    st = pd.DataFrame(rows)
    st.to_csv("results/stats.csv", index=False)

    base = df[df.scenario == "baseline"]
    tab = []
    for m in ORDER:
        d = base[base.method == m]
        q = d.ttd[d.success].quantile([0.25, 0.5, 0.75]).values
        tab.append(dict(method=NAMES[m], success=d.success.mean(), within60=np.mean(d.success & (d.ttd <= 60)),
                        median=q[1], q1=q[0], q3=q[2], mean_censored=censored_ttd(d).mean(),
                        fa=d.n_fa.mean(), miss_rate=d.n_miss.sum() / max(d.n_infov.sum(), 1),
                        in_glare=d.frac_target_in_glare.mean()))
    tab = pd.DataFrame(tab)
    tab.to_csv("results/table_baseline.csv", index=False)
    return st, tab


if __name__ == "__main__":
    df = pd.read_csv("results/runs.csv")
    print("model figures...")
    fig_sensor_model()
    fig_glare_maps()
    fig_drone_validation()
    fig_footprints()
    print("episode figures...")
    seed = pick_seed()
    print("  using seed", seed)
    fig_scene_and_belief(seed)
    fig_trajectories(seed)
    print("result figures...")
    fig_cdf(df)
    fig_sweeps(df)
    fig_sun_pointing()
    cal = fig_calibration()
    st, tab = stats_tables(df)
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(tab.round(3))
        print(st[["scenario", "planner_mean", "planner_noglare_mean", "lawnmower_mean", "hover_mean",
                  "p_vs_noglare", "p_vs_lawnmower"]].round(4))
    print("calibration (mean mass aware, blind, mean log aware, blind):", {k: np.round(v, 3) for k, v in cal.items()})
    json.dump({"seed": seed, "calib": {k: list(map(float, v)) for k, v in cal.items()}}, open("results/fig_meta.json", "w"))

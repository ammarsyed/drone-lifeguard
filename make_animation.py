# Side-by-side animation of the 4 methods on the same mission (same swimmers, same onset).
#   python make_animation.py   -> media/search_4methods.gif and .mp4
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import imageio_ffmpeg

from sim import params as P
from sim.episode import run_episode, NAMES
from make_figures import draw_frame, sun_arrow, ORDER, ENV

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def main(seed, out="media/search_4methods"):
    runs = {m: run_episode(m, ENV, seed, record=True) for m in ORDER}
    onset = runs["planner"]["onset"]
    t_stop = min(max(r["frames"][-1]["t"] for r in runs.values()), runs["planner"]["frames"][-1]["t"] + 25)
    n = int(t_stop)

    fig, axs = plt.subplots(2, 2, figsize=(9, 7.2))
    paths = {m: np.array([f["drone"][:2] for f in r["frames"]]) for m, r in runs.items()}

    def frame_at(m, k):
        fr = runs[m]["frames"]
        return min(k, len(fr) - 1)

    def update(k):
        for ax, m in zip(axs.ravel(), ORDER):
            ax.clear()
            i = frame_at(m, k)
            fr = runs[m]["frames"][i]
            r = runs[m]
            done = i == len(r["frames"]) - 1 and r["success"]
            status = f"FOUND {r['ttd']:.0f} s after onset" if done else "searching..."
            draw_frame(ax, fr, ENV, f"{NAMES[m]}  |  {status}", path=paths[m][: i + 1])
            sun_arrow(ax, ENV)
            ax.set_xlabel("")
            ax.set_ylabel("")
        t = k + 1
        when = "nobody in trouble yet" if t < onset else f"swimmer in distress for {t - onset:.0f} s"
        fig.suptitle(f"t = {t:3d} s   ({when})   red = distressed, purple = belief, blue = camera FOV, dashed = glare edge",
                     fontsize=9)
        return []

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ani = animation.FuncAnimation(fig, update, frames=n, interval=200, blit=False)
    ani.save(out + ".mp4", writer=animation.FFMpegWriter(fps=5, bitrate=2400), dpi=110)
    ani.save(out + ".gif", writer=animation.PillowWriter(fps=5), dpi=70)
    plt.close(fig)
    print("saved", out, "frames:", n)


if __name__ == "__main__":
    seed = json.load(open("results/fig_meta.json"))["seed"]
    main(seed)

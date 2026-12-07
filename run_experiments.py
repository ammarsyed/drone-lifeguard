# Monte Carlo comparison of the 4 methods over a set of environment scenarios.
# Same seeds across methods so every method sees the same swimmers / onset time.
#   python run_experiments.py            (100 runs per method per scenario, ~3 min on 10 cores)
#   python run_experiments.py --runs 20  (quick)
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from sim import params as P
from sim.episode import run_episode, METHODS


def scenarios():
    base = P.default_env()
    S = {"baseline": base}
    for el in [15, 60, 75]:
        S[f"sun_el_{el}"] = dict(base, sun_el=np.deg2rad(el))
    S["sun_behind_beach"] = dict(base, sun_az=np.deg2rad(270))
    for hs in [0.3, 1.5]:
        S[f"waves_{hs}"] = dict(base, hs=hs)
    for U in [2.0, 10.0]:
        S[f"wind_{int(U)}"] = dict(base, wind=U)
    return S


def job(args):
    name, env, method, seed = args
    r = run_episode(method, env, seed)
    g = np.array(r["glare_on_target"])
    row = dict(scenario=name, method=method, seed=seed, success=r["success"], ttd=r["ttd"],
               onset=r["onset"], n_fa=r["n_fa"], n_infov=r["n_infov"], n_miss=r["n_miss"],
               frac_target_in_glare=float(np.mean(g > 0.5)) if len(g) else np.nan,
               sun_el=np.rad2deg(env["sun_el"]), sun_az=np.rad2deg(env["sun_az"]), wind=env["wind"], hs=env["hs"])
    extra = None
    if name == "baseline":
        extra = dict(method=method, seed=seed, pans=[float(p) for p in r["pans"]])
    return row, extra


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--procs", type=int, default=10)
    args = ap.parse_args()

    S = scenarios()
    jobs = [(name, env, m, 1000 + s) for name, env in S.items() for m in METHODS for s in range(args.runs)]
    print(f"{len(jobs)} episodes...")
    t0 = time.time()
    with Pool(args.procs) as pool:
        out = pool.map(job, jobs, chunksize=4)
    print(f"done in {time.time() - t0:.0f} s")

    df = pd.DataFrame([o[0] for o in out])
    df.to_csv("results/runs.csv", index=False)
    with open("results/baseline_pans.json", "w") as f:
        json.dump([o[1] for o in out if o[1] is not None], f)

    summ = df.groupby(["scenario", "method"]).agg(
        success=("success", "mean"), ttd_median=("ttd", "median"), ttd_mean=("ttd", "mean"),
        fa_per_run=("n_fa", "mean"), looks_in_fov=("n_infov", "sum"), misses=("n_miss", "sum"),
        target_in_glare=("frac_target_in_glare", "mean"))
    summ["miss_rate_per_look"] = summ.misses / summ.looks_in_fov
    summ = summ.drop(columns=["looks_in_fov", "misses"])
    summ.to_csv("results/summary.csv")
    with pd.option_context("display.width", 160):
        print(summ.round(2))

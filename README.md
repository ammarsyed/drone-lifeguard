# Drone Lifeguard: Finding a Swimmer in Distress Through Sun Glare

CEE 5810 / ECE 5240 Robot Perception, final project. Ammar Syed and Gal Alon.

A quadcopter with a pan–tilt camera searches a beach for a swimmer who has started to drown. Sun glint on the water blinds the camera at some angles, waves hide a low head, and wind pushes the drone around. The drone keeps a Bayesian probability map of where the swimmer could be, and every 2 s it picks where to fly and where to point the camera. We compare it to a lawnmower sweep, a drone hovering at the lifeguard tower, and the same planner without the glare model.

Everything is a Python simulation (NumPy). The write-up is in our reports.

## Running it

Python 3.10 or newer. From the repo root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest -q          # 22 tests, about 2 s
.venv/bin/python web/server.py         # live demo at http://localhost:8000
```

On Windows use `.venv\Scripts\python`.

The website has two tabs:
- **Live demo:** set the sun, wind, waves and seed, press *Run mission*, and watch all four methods search for the same swimmer side by side. Each run calls the simulator in `sim/`.
- **Results:** the figures and numbers from the Monte Carlo study.

`media/demo_walkthrough.mp4` is a 2-minute recording of the demo in case you don't want to run it.

## Reproducing the results

| Step | Command | Output |
|---|---|---|
| Monte Carlo (9 scenarios × 4 methods × 100 missions) | `.venv/bin/python run_experiments.py` | `results/runs.csv`, `summary.csv`, `stats.csv` |
| Figures and statistics | `.venv/bin/python make_figures.py` | `figures/*.png`, `results/stats.csv` |
| Side-by-side animation | `.venv/bin/python make_animation.py` | `media/search_4methods.mp4` |

The Monte Carlo takes about 3.5 minutes on 10 cores (`--procs N` to set the core count, `--runs 20` for a quick check). Seeds are fixed, so rerunning gives the same numbers. Seed *i* gives every method the same swimmers, onset time and wind.

## What's in the simulation

- **Drone** (`sim/models.py`, `Drone`): quadcopter translational dynamics with drag against the wind, Gauss–Markov gusts, a cascaded PD position controller and a 0.2 s attitude lag. It leans into the wind, and 25% of that tilt gets through the gimbal to the camera.
- **Camera** (`cam_rotation`, `fov_test`, `footprint`): 1920×1080 pinhole camera, 60° horizontal FOV, on a pan–tilt gimbal, projected onto the water.
- **Detection** (`detection_prob`): P_D = P_max · f_r (pixels on target) · f_b (motion blur) · (1 − G) (glare) · f_w (waves hiding the head). False alarms come from clutter, whitecaps and glint sparkle.
- **Glare** (`glare`, `specular_point`): Cox–Munk sun-glint statistics. The glint is centered h·cot(sun elevation) from the drone toward the sun.
- **Swimmers and current** (`Swimmers`, `current`): 8 swimmers with Markov motion. At a random time one goes into distress and drifts with a rip current.
- **Belief** (`sim/belief.py`): 1,080-cell grid filter plus a "nobody in distress yet" state. It predicts with the current, updates with negative information, and declares when a 3×3 block holds 95% of the probability.
- **Planner** (`sim/planners.py`, `GreedyPlanner`): every 2 s it scores 25 waypoints × 25 gimbal settings and picks the one with the highest probability of detecting the swimmer on the next look. The glare-blind version is the same code with the glare term set to zero.
- **Baselines** (`Lawnmower`, `FixedHover`): a back-and-forth sweep with the camera pointing straight down, and a fixed hover at the shoreline.
- **One mission** (`sim/episode.py`, `run_episode`): runs a method in a scenario for one seed.

All constants are in `sim/params.py`. `tests/test_models.py` checks each model against its closed-form result (hover tilt and offset in wind, rotations, footprint edges, pixel projection, glint location, belief update, and so on).

## Main results (baseline, 100 missions per method)

| Method | Found | Found within 60 s | Median time to detect | False alarms per mission |
|---|---|---|---|---|
| Planner (ours) | 100% | 91% | 15.6 s | 0.35 |
| Planner, no glare model | 97% | 84% | 19.7 s | 0.39 |
| Lawnmower | 84% | 33% | 78.4 s | 0.08 |
| Fixed hover | 30% | 20% | 30.0 s (of the 30% found) | 0.08 |

The planner beat the lawnmower and the hover in all nine scenarios (sun 15°–75°, sun behind the beach, waves 0.3–1.5 m, wind 2–10 m/s). The glare model always kept the camera out of the sun, but it only made the planner significantly faster with the sun at 60° (p = 0.03) and on a calm sea (p = 0.004). Full numbers are in `results/stats.csv` and `results/summary.csv`.

## Layout

```
sim/            simulator: params, models, belief filter, planners, one episode
tests/          unit tests against closed-form results
run_experiments.py, make_figures.py, make_animation.py
results/        Monte Carlo output and statistics (CSV)
figures/        figures used in the reports
web/            local website: live demo and results (server.py, standard library only)
media/          demo video
```

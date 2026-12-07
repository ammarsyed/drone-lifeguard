# All the numbers for the drone lifeguard sim live here so they're easy to find.
# Units are SI (m, s, kg, rad) unless the name says otherwise.
import numpy as np

# ---------------- workspace ----------------
# x runs along the shore, y points offshore, z is up. Shoreline is y = 0.
X_MAX = 240.0
Y_MAX = 160.0
CELL = 6.0                      # belief grid resolution
SWIM_ZONE = (40.0, 200.0, 10.0, 80.0)   # xmin, xmax, ymin, ymax where people swim
TOWER = np.array([120.0, -10.0])        # lifeguard tower / launch point on the sand

# ---------------- quadcopter ----------------
MASS = 1.2          # kg
GRAV = 9.81
DRAG = 0.35         # linear drag coeff, N/(m/s)
TAU_ATT = 0.2       # attitude loop time constant (s), inner loop assumed fast
KP_POS = 0.8        # outer loop position gain (1/s)
KV_VEL = 2.0        # velocity gain (1/s)
V_MAX = 10.0        # m/s
A_MAX = 4.5         # m/s^2  (~25 deg tilt limit)
ALT = 30.0          # hover altitude (m)
DT = 0.05           # integration step (s)

# wind gusts: first order Gauss-Markov around the mean, per axis
GUST_TAU = 4.0
GUST_FRAC = 0.2     # gust std = GUST_FRAC * mean wind speed

# ---------------- camera ----------------
IMG_W, IMG_H = 1920, 1080
HFOV = np.deg2rad(60.0)
F_PX = (IMG_W / 2) / np.tan(HFOV / 2)            # focal length in pixels (~1663)
VFOV = 2 * np.arctan((IMG_H / 2) / F_PX)         # ~36 deg
R_MAX = 130.0        # beyond this slant range we don't even try
T_EXP = 1 / 200.0    # exposure time (s), sets motion blur
BLUR_PX0 = 2.5       # blur (px) where detection drops to 1/e
N50 = 6.0            # pixels on target for 50% detection
N_SLOPE = 1.5
P_MAX = 0.95         # best case detection prob for one look
GIMBAL_RESID = 0.25  # fraction of body roll/pitch the gimbal does NOT cancel

# ---------------- environment ----------------
GLARE_L0 = 1.0       # glint radiance that saturates the camera (normalized units). glints are ~1e4x brighter than a swimmer so this is small
WAVE_C = 0.09        # wave occlusion constant
PFA_BASE = 2e-4      # false alarm prob per cell per look (clutter)
PFA_WHITECAP = 0.05  # scales whitecap coverage into false alarms
PFA_GLARE = 0.004    # extra false alarms from glitter sparkle (times glare level)

# ---------------- swimmers / targets ----------------
N_SWIMMERS = 8
SIZE_NORMAL, FREEBOARD_NORMAL = 0.45, 0.30     # visible size and height above water (m)
SIZE_DISTRESS, FREEBOARD_DISTRESS = 0.30, 0.15  # distressed: low in the water, head back
P_MISCLASS = 0.03    # chance a seen normal swimmer gets flagged as "distressed"
SWIM_SPEED = (0.1, 0.4)
SWIM_LEG = (5.0, 15.0)  # seconds between heading changes (Markov motion)
ONSET_MEAN = 60.0    # mean time until someone gets in trouble (s), exponential
ONSET_CAP = 150.0
DIFFUSION = 0.05     # random motion of the distressed swimmer (m^2/s)

# currents: weak longshore drift + one rip current
LONGSHORE = 0.10
RIP_X, RIP_W, RIP_V = 150.0, 12.0, 0.5
RIP_END, RIP_DECAY = 100.0, 20.0

# ---------------- belief + planning ----------------
LOOK_DT = 1.0        # detector runs at 1 Hz
PLAN_DT = 2.0        # new waypoint + camera angles every 2 s
HAZARD = 1.0 / ONSET_MEAN
D_MODEL = 0.5        # diffusion used inside the filter (a bit bigger than truth)
DECLARE = 0.95       # declare "swimmer in distress here" when 3x3 mass > this
HIT_TOL = 12.0       # declared spot must be within this of the real swimmer
T_LIMIT = 240.0      # give up this long after onset (counted as a miss)

STEP_GRID = 10.0     # candidate waypoint spacing (5x5 grid around the drone)
PANS = np.deg2rad(np.arange(0, 360, 30))
DEPRESSIONS = np.deg2rad([35.0, 55.0, 90.0])
FLY_BOX = (0.0, X_MAX, -20.0, Y_MAX)   # where the drone is allowed to go

# ---------------- baselines ----------------
HOVER_POS = np.array([120.0, 0.0])
HOVER_PAN, HOVER_DEP = np.deg2rad(90.0), np.deg2rad(35.0)
MOWER_LANES = [15.0, 45.0, 75.0]
MOWER_SPEED = 5.0


def default_env():
    """Baseline scenario: afternoon sun out over the water (worst case for a tower)."""
    return dict(sun_el=np.deg2rad(35.0), sun_az=np.deg2rad(90.0), wind=6.0, hs=0.8)

# Bayesian grid filter for "where is the swimmer in distress".
#
# State: p[j] = P(someone is in distress AND they are in cell j)
#        p0   = P(nobody is in distress yet)
# Predict: some of p0 "is born" into the swim zone (constant hazard), then the cell
#          mass is moved by the known current and spread a little (Markov motion).
# Update:  every look gives a binary detection z_j for each cell j in the FOV.
#          If nothing is seen, cells in view get multiplied by (1 - Pd)  -> negative info.
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, uniform_filter
from . import params as P
from .models import current


class Belief:
    def __init__(self):
        xs = np.arange(P.CELL / 2, P.X_MAX, P.CELL)
        ys = np.arange(P.CELL / 2, P.Y_MAX, P.CELL)
        self.xs, self.ys = xs, ys
        self.X, self.Y = np.meshgrid(xs, ys)          # shape (ny, nx)
        self.shape = self.X.shape
        self.cells = np.column_stack([self.X.ravel(), self.Y.ravel()])

        x0, x1, y0, y1 = P.SWIM_ZONE
        inside = (self.X >= x0) & (self.X <= x1) & (self.Y >= y0) & (self.Y <= y1)
        self.prior = inside / inside.sum()             # where a distress can start
        self.p = np.zeros(self.shape)
        self.p0 = 1.0

        # departure points for semi-Lagrangian advection over one look interval
        u = current(self.cells)
        dep = self.cells - u * P.LOOK_DT
        self.dep_idx = np.array([(dep[:, 1] - ys[0]) / P.CELL, (dep[:, 0] - xs[0]) / P.CELL])
        self.blur_sigma = np.sqrt(2 * P.D_MODEL * P.LOOK_DT) / P.CELL

    def total(self):
        return self.p0 + self.p.sum()

    def normalize(self):
        s = self.total()
        self.p /= s
        self.p0 /= s

    def predict(self, dt=P.LOOK_DT):
        # move existing mass with the current, then diffuse
        if self.p.sum() > 0:
            moved = map_coordinates(self.p, self.dep_idx, order=1, mode="constant", cval=0.0)
            self.p = gaussian_filter(moved.reshape(self.shape), self.blur_sigma, mode="constant")
        # births: someone starts struggling somewhere in the swim zone
        born = self.p0 * (1 - np.exp(-P.HAZARD * dt))
        self.p0 -= born
        self.p += born * self.prior
        self.normalize()

    def update(self, in_fov, pd, pfa, z):
        """Bayes update. in_fov, pd, pfa, z are flat arrays over cells.

        Likelihood ratio for target-in-cell-i vs not (everything else cancels):
            z_i = 0  ->  (1 - pd_i)
            z_i = 1  ->  (1 - (1-pd_i)(1-pfa_i)) / pfa_i
        Cells outside the FOV and p0 get ratio 1.
        """
        ratio = np.ones(len(pd))
        miss = in_fov & ~z
        hit = in_fov & z
        ratio[miss] = 1.0 - pd[miss]
        ratio[hit] = (1.0 - (1.0 - pd[hit]) * (1.0 - pfa[hit])) / pfa[hit]
        self.p = self.p * ratio.reshape(self.shape)
        self.normalize()

    def neighborhood_mass(self):
        return uniform_filter(self.p, size=3, mode="constant") * 9.0

    def check_declare(self):
        """If some 3x3 block holds > DECLARE of the probability, return its center."""
        m = self.neighborhood_mass()
        k = np.argmax(m)
        if m.flat[k] >= P.DECLARE:
            iy, ix = np.unravel_index(k, self.shape)
            return np.array([self.xs[ix], self.ys[iy]]), (iy, ix)
        return None, None

    def reject(self, idx):
        """Lifeguard checked the spot and nobody's there: knock that block down."""
        iy, ix = idx
        self.p[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2] *= 0.02
        self.normalize()

    def entropy(self):
        q = np.append(self.p.ravel(), self.p0)
        q = q[q > 1e-15]
        return float(-(q * np.log2(q)).sum())

# Flat film (sheet) die with a coat-hanger distributor: design equations and steady, generalized Newtonian flow in its planform.
#
# Half of the die by symmetry: x across the width, from the centre (x = 0, where the melt enters) to the edge (x = b); z against the
# machine direction, from the exit of the lips (z = 0) up to the manifold. From the exit: lip land, relaxation chamber (both of
# constant length), preland of length y(x) and the manifold, a channel of circular section of radius R(x) along the upper boundary.
#
# Model: Hele-Shaw flow in the slits (q = S(h, |grad p|) |grad p| per unit width, Source/Physics/HeleShaw.GapFluidity) in the 2D
# planform, plus one-dimensional circular tubes (Source/Physics/Runners.TubeFluidity) on the manifold edges, which share the nodes of
# the planform. p = 0 on the exit; the reactions there are the flow distribution. Both fluidities scale with the wall stress,
#
#     slit of gap h:      q / h^2 = f_s(tau),   tau = h |grad p| / 2
#     tube of radius R:   Q / R^3 = f_t(tau),   tau = R |dp/ds| / 2
#
# so one table of each serves every gap and radius. A temperature that varies across the width enters through the time-temperature
# superposition of the law, tau(gamma_dot, T) = tau_ref(a_T gamma_dot): q(tau, T) = q_ref(tau) / a_T (exact for Arrhenius, Cross-WLF).
#
# Not included: the finite width of the manifold in the planform (it is a line), its non-circular sections, viscoelasticity, the
# temperature field of the melt (see Applications.SlitDie for a section of the lips) and the deflection of the die. SI units, T in °C.

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from Source.Pre_processing.Mesh import Mesh
from Source.Simulation.Discretization import Discretization
from Source.Physics.HeleShaw import GapFluidity
from Source.Physics.Runners import TubeFluidity
import Source.Simulation.Operators as ops


# ----- design -----

class CoatHanger:

    """Coat-hanger distributor with a uniform wall shear rate (Winter and Fritz 1986) for a half width b [m], a preland of gap h [m] and
    the power-law index n of the melt at the design shear rate. ratio = manifold / preland wall shear rate: 1 is the classic design,
    whose land y(x) does not depend on the viscosity or the flow rate; ratio < 1 gives a wider manifold and a shorter die, whose
    balance then depends on n. With c = (3n + 1) / (2 pi (2n + 1)) and t = R / (h ratio^n),

        R(x) = [c (b - x) h^2 / ratio]^(1/3),    y(x) = y_min + 3 h ratio^(1 + 3n) / (2 c) [t sqrt(t^2 - 1) + ln(t + sqrt(t^2 - 1))]

    R is not allowed below R_min (default 0.75 h) near the edge; where t <= 1 the land is y_min (> 0)."""

    def __init__(self, half_width, gap, n, ratio=1.0, y_min=0.01, R_min=None):
        self.b, self.h, self.n, self.ratio, self.y_min = float(half_width), float(gap), float(n), float(ratio), float(y_min)
        if not (self.b > 0 and self.h > 0 and 0 < self.n <= 1 and self.ratio > 0 and self.y_min > 0):
            raise ValueError("CoatHanger: se requiere half_width > 0, gap > 0, 0 < n <= 1, ratio > 0 e y_min > 0.")
        self.R_min = 0.75 * self.h if R_min is None else float(R_min)
        self.c = (3 * self.n + 1) / (2 * np.pi * (2 * self.n + 1))

    def _ideal_radius(self, x):
        return np.cbrt(self.c * np.maximum(self.b - np.asarray(x, dtype=float), 0.0) * self.h ** 2 / self.ratio)

    def radius(self, x):
        return np.maximum(self._ideal_radius(x), self.R_min)

    def land(self, x):
        t = np.maximum(self._ideal_radius(x) / (self.h * self.ratio ** self.n), 1.0)
        root = np.sqrt(t ** 2 - 1.0)
        return self.y_min + 1.5 * self.h * self.ratio ** (1 + 3 * self.n) / self.c * (t * root + np.log(t + root))


def local_index(law, gamma_dot, T):

    """Local power-law index n = 1 + d ln(eta) / d ln(gamma_dot) of a viscosity law at gamma_dot [1/s] and T [°C]."""

    g = np.array([0.99, 1.01]) * gamma_dot
    eta = law.viscosity(g, T)
    return float(1.0 + np.log(eta[1] / eta[0]) / np.log(g[1] / g[0]))


def slit_wall_shear_rate(q, h, n):

    """Wall shear rate [1/s] of a power-law melt, flow rate per unit width q [m2/s], gap h [m]."""

    return 2.0 * q * (2 * n + 1) / (n * h ** 2)


# ----- master curves -----

class _MasterCurve:

    """log of the reduced flow rate against log of the wall stress, and its slope m = d ln q / d ln tau (1 / n of a power law)."""

    def __init__(self, reduced_flow, tau_min=1e-1, tau_max=1e7, points=801):
        self.log_tau = np.linspace(np.log(tau_min), np.log(tau_max), points)
        self.log_q = np.log(reduced_flow(np.exp(self.log_tau)))
        self.slope = np.diff(self.log_q) / np.diff(self.log_tau)

    def __call__(self, tau):

        """Reduced flow rate and slope at the wall stresses tau; below the table the melt is at its Newtonian plateau (slope 1)."""

        lt = np.log(np.maximum(tau, 1e-300))
        inside = np.clip(lt, self.log_tau[0], self.log_tau[-1])
        i = np.clip(np.searchsorted(self.log_tau, inside) - 1, 0, len(self.slope) - 1)
        lq = self.log_q[i] + self.slope[i] * (inside - self.log_tau[i])
        m = np.where(lt < self.log_tau[0], 1.0, self.slope[i])
        lq = lq + m * (lt - inside)
        return np.exp(lq), m


def _shift_factor(law, T, T_ref):

    for name in ('shift', 'zero_shear'):                     # Arrhenius; Cross-WLF
        if hasattr(law, name):
            f = getattr(law, name)
            return np.asarray(f(np.asarray(T, dtype=float)), dtype=float) / float(f(T_ref))
    raise ValueError("Una temperatura variable a lo ancho necesita una ley Arrhenius o Cross-WLF (superposicion tiempo-temperatura).")


# ----- flow -----

@dataclass
class DieFlow:

    x: np.ndarray                # exit nodes [m]
    q: np.ndarray                # flow rate per unit width at the exit [m2/s]
    q_mean: float
    inlet_pressure: float        # [Pa]
    separating_force: float      # integral of the pressure over the planform of the whole die [N]
    p: np.ndarray                # nodal pressure [Pa]
    x_tube: np.ndarray           # middle of each manifold element [m]
    Q_tube: np.ndarray           # manifold flow rate towards the edge [m3/s]
    tau_tube: np.ndarray         # manifold wall stress [Pa]
    rate_tube: np.ndarray        # manifold wall shear rate [1/s]
    x_column: np.ndarray         # middle of each element column [m]
    tau_slit: np.ndarray         # wall stress of each slit element, (columns, rows from the exit) [Pa]
    rate_slit: np.ndarray        # wall shear rate, the same shape [1/s]
    residence_time: np.ndarray   # mean time from the inlet to the exit along the manifold and then each column [s]
    manifold_volume: float       # of the whole die [m3]
    melt_volume: float           # slits and manifold of the whole die [m3]
    iterations: int

    @property
    def deviation(self):

        """q / q_mean - 1 along the exit."""

        return self.q / self.q_mean - 1.0

    def uniformity(self, edge=0.0):

        """(q_max - q_min) / (2 q_mean), leaving out the strip of width `edge` [m] at the end of the die."""

        keep = self.x <= self.x[-1] - edge + 1e-12
        return float(np.ptp(self.q[keep]) / (2.0 * self.q_mean))


class FlatDie:

    """Steady flow in the half planform of a flat die.

        design = CoatHanger(half_width=0.5, gap=2e-3, n=0.4)
        die = FlatDie(law, 230.0, 0.5, design.radius, design.land, preland_gap=2e-3,
                      relaxation=(0.015, 4e-3), lip=(0.025, 8e-4))
        flow = die.solve(Q)                                    # Q [m3/s] of the whole die

    law: a viscosity law of Source.Physics.Rheology, evaluated at T [°C]. radius(x), land(x): manifold radius and preland length [m].
    preland_gap, and the gaps of relaxation=(length, gap) and lip=(length, gap): numbers or functions of x. relaxation=None: no chamber.
    temperature: None, or a function of x [°C] (die temperature that varies across the width, Arrhenius or Cross-WLF laws).
    nx elements across the half width (refined towards the edge), rows = (preland, relaxation, lip) elements along z."""

    def __init__(self, law, T, half_width, radius, land, preland_gap, lip, relaxation=None, temperature=None, nx=80,
                 rows=(24, 4, 8), edge_refinement=1.3):

        self.law, self.T, self.b = law, float(T), float(half_width)
        s = np.linspace(0.0, 1.0, nx + 1)
        x = self.x = self.b * (1.0 - (1.0 - s) ** edge_refinement)
        xc = self.xc = 0.5 * (x[1:] + x[:-1])
        n_pre, n_rel, n_lip = rows

        L_lip = float(lip[0])
        L_rel = 0.0 if relaxation is None else float(relaxation[0])
        y = np.broadcast_to(np.asarray(land(x), dtype=float), x.shape)
        if np.any(y <= 0) or L_lip <= 0:
            raise ValueError("La longitud del prerrestrictor y la del labio deben ser positivas.")

        levels = [L_lip * np.linspace(0.0, 1.0, n_lip + 1)[:, None] * np.ones(nx + 1)]
        gaps = [(lip[1], n_lip)]
        if L_rel > 0:
            levels.append(L_lip + L_rel * np.linspace(0.0, 1.0, n_rel + 1)[1:, None] * np.ones(nx + 1))
            gaps.append((relaxation[1], n_rel))
        levels.append(L_lip + L_rel + np.linspace(0.0, 1.0, n_pre + 1)[1:, None] * y)
        gaps.append((preland_gap, n_pre))
        Z = np.vstack(levels)                                              # (rows + 1, nx + 1)
        nr = self.n_rows = Z.shape[0] - 1

        h = []
        for gap, count in gaps:
            value = np.asarray(gap(xc) if callable(gap) else gap, dtype=float)
            h += [np.broadcast_to(value, xc.shape)] * count
        self.h = np.array(h).ravel()                                       # per element, rows from the exit
        if np.any(self.h <= 0):
            raise ValueError("Las aberturas deben ser positivas.")

        coords = np.column_stack([np.tile(x, nr + 1), Z.ravel()])
        node = np.arange(coords.shape[0]).reshape(nr + 1, nx + 1)
        conn = np.stack([node[:-1, :-1], node[:-1, 1:], node[1:, 1:], node[1:, :-1]], axis=-1).reshape(-1, 4)
        self.mesh = Mesh.from_arrays(coords, conn, 'quad4')
        self.disc = Discretization(self.mesh)
        self.Z, self.node = Z, node
        self.exit, top = node[0], node[-1]
        self.tube = np.column_stack([top[:-1], top[1:]])
        self.tube_length = np.hypot(np.diff(x), np.diff(Z[-1]))
        self.R = np.broadcast_to(np.asarray(radius(xc), dtype=float), xc.shape).copy()
        if np.any(self.R <= 0):
            raise ValueError("El radio del colector debe ser positivo.")

        if temperature is None:
            self.a_slit, self.a_tube = np.ones(len(self.h)), np.ones(nx)
        else:
            a = _shift_factor(law, temperature(xc), self.T)
            self.a_slit, self.a_tube = np.tile(a, nr), a

        gap_flow = GapFluidity(law, self.T, layers=32)
        tube_flow = TubeFluidity(law, self.T, layers=32)
        self._gap_flow = gap_flow
        b_ref = 0.5e-3                                                     # any size: the reduced curves do not depend on it
        self.slit_curve = _MasterCurve(lambda tau: gap_flow(np.full_like(tau, b_ref), tau / b_ref) * (tau / b_ref) / (2 * b_ref) ** 2)
        self.tube_curve = _MasterCurve(lambda tau: tube_flow(np.full_like(tau, b_ref), 2 * tau / b_ref) * (2 * tau / b_ref) / b_ref ** 3)

    # conductances: slit q = S G, tube Q = C dp, with the slope m = d ln q / d ln G of the tangent

    def _slit(self, G):
        h = self.h[:, None]
        G = np.maximum(G, 1e-3)
        q, m = self.slit_curve(0.5 * h * G)
        return h ** 2 * q / (self.a_slit[:, None] * G), m

    def _tube(self, dp):
        G = np.maximum(np.abs(dp) / self.tube_length, 1e-3)
        Q, m = self.tube_curve(0.5 * self.R * G)
        return self.R ** 3 * Q / (self.a_tube * G * self.tube_length), m

    def _tube_matrix(self, C):
        i, j = self.tube[:, 0], self.tube[:, 1]
        n = self.mesh.getNoN()
        return sp.csr_matrix((np.concatenate([C, C, -C, -C]), (np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i]))),
                             shape=(n, n))

    def _assemble(self, p):

        """Matrix A(p) with the secant conductances, tangent J, and the data of the flow."""

        disc = self.disc
        grad = disc.gradient(p)
        G = np.linalg.norm(grad, axis=-1)
        S, m = self._slit(G)
        normal = grad / np.maximum(G, 1e-300)[..., None]
        D = S[..., None, None] * (np.eye(2) + (m - 1.0)[..., None, None] * normal[..., :, None] * normal[..., None, :])
        C, mt = self._tube(p[self.tube[:, 0]] - p[self.tube[:, 1]])
        conn = disc.conn
        nn = conn.shape[1]
        rows, cols = np.repeat(conn, nn, axis=1).ravel(), np.tile(conn, (1, nn)).ravel()
        n = len(p)

        def scatter(Ke):
            return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))

        A = scatter(ops.diffusion(disc, S)) + self._tube_matrix(C)
        J = scatter(ops.diffusion_tensor(disc, D)) + self._tube_matrix(C * mt)
        return A, J, (grad, G, S, C)

    def solve(self, Q, tol=1e-9, max_iterations=60):

        """Flow at the total flow rate Q [m3/s] of the whole die (Q / 2 enters the half at the centre of the manifold). Newton with the
        full tangent and backtracking. Returns a DieFlow."""

        n = self.mesh.getNoN()
        F = np.zeros(n)
        F[self.tube[0, 0]] = 0.5 * Q
        free = np.setdiff1d(np.arange(n), self.exit)

        def linear(A):
            p = np.zeros(n)
            p[free] = spla.spsolve(A[free][:, free].tocsc(), F[free])
            return p

        # start: conductances at a typical gradient, then a few damped secant (Picard) steps
        S, _ = self._slit(np.full_like(self.disc.detJw, 1e8))
        C, _ = self._tube(1e8 * self.tube_length)
        nn = self.disc.conn.shape[1]
        rows, cols = np.repeat(self.disc.conn, nn, axis=1).ravel(), np.tile(self.disc.conn, (1, nn)).ravel()
        p = linear(sp.csr_matrix((ops.diffusion(self.disc, S).ravel(), (rows, cols)), shape=(n, n)) + self._tube_matrix(C))
        for _ in range(8):
            p = 0.5 * (p + linear(self._assemble(p)[0]))

        A, J, data = self._assemble(p)
        residual = A @ p - F
        norm = np.linalg.norm(residual[free])
        for k in range(1, max_iterations + 1):
            dp = np.zeros(n)
            dp[free] = spla.spsolve(J[free][:, free].tocsc(), -residual[free])
            alpha = 1.0
            while True:
                A1, J1, data1 = self._assemble(p + alpha * dp)
                r1 = A1 @ (p + alpha * dp) - F
                if np.linalg.norm(r1[free]) <= norm or alpha < 1e-4:
                    break
                alpha *= 0.5
            p, A, J, data, residual = p + alpha * dp, A1, J1, data1, r1
            norm = np.linalg.norm(residual[free])
            if np.max(np.abs(alpha * dp)) <= tol * np.max(np.abs(p)) or norm <= 1e-11 * np.linalg.norm(F):
                break
        else:
            raise RuntimeError("FlatDie: Newton no converge.")

        return self._results(Q, p, A, data, k)

    def _results(self, Q, p, A, data, iterations):

        disc, x, xc = self.disc, self.x, self.xc
        grad, G, S, C = data
        nx, nr = len(xc), self.n_rows

        outflow = -(A @ p)[self.exit]
        width = np.zeros(nx + 1)
        width[:-1] += 0.5 * np.diff(x)
        width[1:] += 0.5 * np.diff(x)
        q = outflow / width

        w = disc.detJw
        area = w.sum(axis=1)
        G_e = np.sum(w * G, axis=1) / area
        tau_slit = 0.5 * self.h * G_e
        rate_slit = self._gap_flow.shear_rate(tau_slit / self.a_slit) / self.a_slit
        flux_z = np.abs(np.sum(w * S * grad[..., 1], axis=1) / area)            # mean flow towards the exit per unit width

        dp = p[self.tube[:, 0]] - p[self.tube[:, 1]]
        Q_tube = C * dp
        tau_tube = 0.5 * self.R * np.abs(dp) / self.tube_length
        rate_tube = self._gap_flow.shear_rate(tau_tube / self.a_tube) / self.a_tube

        # residence time: along the manifold to the middle of each column, then down the column
        dt = np.pi * self.R ** 2 * self.tube_length / np.maximum(np.abs(Q_tube), 1e-300)
        along = np.cumsum(dt) - 0.5 * dt
        dz = np.diff(0.5 * (self.Z[:, 1:] + self.Z[:, :-1]), axis=0)            # (rows, columns)
        down = np.sum(dz * self.h.reshape(nr, nx) / np.maximum(flux_z.reshape(nr, nx), 1e-300), axis=0)

        # force that opens the die: pressure on the planform, plus the half of the manifold above its axis, times the two halves
        pe = p[disc.conn] @ disc.N.T
        p_tube = 0.5 * (p[self.tube[:, 0]] + p[self.tube[:, 1]])
        force = 2.0 * (np.sum(w * pe) + np.sum(p_tube * self.R * np.diff(x)))

        manifold = 2.0 * np.sum(np.pi * self.R ** 2 * self.tube_length)
        return DieFlow(x=x.copy(), q=q, q_mean=0.5 * Q / self.b, inlet_pressure=float(p[self.tube[0, 0]]), separating_force=float(force),
                       p=p, x_tube=xc.copy(), Q_tube=Q_tube, tau_tube=tau_tube, rate_tube=rate_tube, x_column=xc.copy(),
                       tau_slit=tau_slit.reshape(nr, nx).T, rate_slit=rate_slit.reshape(nr, nx).T, residence_time=along + down,
                       manifold_volume=float(manifold), melt_volume=float(manifold + 2.0 * np.sum(w * self.h[:, None])), iterations=iterations)

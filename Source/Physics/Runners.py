# The feed system of a mold for the Hele-Shaw filling: sprue, runners and gates as a network of circular tubes (1D elements) that carry
# the melt from the machine nozzle to the cavities. The flow rate of a tube of radius R at the pressure gradient G is q = S(R, G) G with
#
#     S = (pi / 2) integral_0^R r^3 / eta(gamma_dot(r)) dr,     gamma_dot(r) eta(gamma_dot(r)) = r G / 2
#
# (the shear stress grows linearly with r; Newtonian S = pi R^4 / (8 mu), power law q = pi n / (3n + 1) R^3 (R G / (2K))^(1/n)).
# HeleShawFilling.addRunners solves the pressure of the network and of the cavity together: each tube element is a conductance S / L
# between its two nodes, with the exact tangent of q(G) (tabulated in log q, log G as the gap fluidity), and the nodes of the network
# fill by the same control volumes as the cavity (V = pi R^2 L / 2 to each end), so the front runs along the runners first and enters
# the cavities through the gates. A gate is a short tube (its own diameter and land length) from a node of the network to the cavity node
# nearest to a point (a pin gate), without volume. The inlet node (the nozzle) starts filled and takes the flow rate of the machine.
#
# The melt in the network is at the injection temperature (the law at T_melt, or at the fixed T of an isothermal filling): a hot runner,
# or a runner whose cooling is neglected. With addRunners(system, cold=True) the runner is cold: every tube (runner elements and gates)
# carries a temperature T(r) in cells across its radius (refined towards the wall), cooled by conduction to the wall (T_wall through
# htc), heated by the viscous dissipation, and carried along the tube with the melt: the cell flows come from the velocity profile of
# the tube (a cell colder than T_noflow does not flow, so the frozen layer narrows the bore: S and the tangent are those of the cells
# that flow). The node where tubes meet gives each cell of the tubes that leave it the cell-wise mix of those that arrive (for tubes of
# one diameter in series the profile passes unchanged; where the flows of the cells of the arriving and the leaving tubes differ, the
# enthalpy is not kept exactly). The melt that enters the cavity through a gate has the mixing-cup temperature of the gate. The packing
# through the network is not done here. SI units.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class TubeFluidity:

    """S(R, G) of a circular tube for a viscosity law, with `layers` Gauss-Legendre points across the radius; the local shear rate from
    gamma_dot eta(gamma_dot) = r G / 2 by Newton (the solver of GapFluidity)."""

    def __init__(self, viscosity, T=None, layers=24):
        from Source.Physics.HeleShaw import GapFluidity
        self._gap = GapFluidity(viscosity, T, layers)
        self.s, self.ws = self._gap.s, self._gap.ws

    def __call__(self, R, G):
        R, G = np.broadcast_arrays(np.asarray(R, dtype=float), np.asarray(G, dtype=float))
        r = R[..., None] * self.s
        gamma = self._gap.shear_rate(0.5 * r * G[..., None])
        return 0.5 * np.pi * R * np.sum(self.ws * r ** 3 / self._gap.eta(gamma ** 2), axis=-1)

    def table(self, R, G_min=1e-3, G_max=1e12, points=1201):

        """log G and log q_m(G) = log(S(R, G) G) on a log grid: q_m grows monotonically with G."""

        logG = np.linspace(np.log(G_min), np.log(G_max), points)
        G = np.exp(logG)
        return logG, np.log(self(np.full_like(G, R), G) * G)


def _tube_kernel(law, edges, T_noflow):

    """A jitted f(R, G, Tc) -> q, dq/dG, the flow of each cell, the heating of each cell (mean tau gamma_dot), for tubes of radius R
    (nt,), pressure gradient G (nt,) and cell temperatures Tc (nt, ncells); edges: the cell edges on (0, 1) of r / R (the axis at 0). The
    cells colder than T_noflow do not flow (gamma_dot = 0 there: the velocity is u(r) = integral of gamma_dot from r to R). q = S G with
    S = (pi / 2) integral r^3 / eta dr over the cells that flow (exact at 2 points per cell for a polynomial of degree 3)."""

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    x, w = np.polynomial.legendre.leggauss(2)
    lo, d = edges[:-1], np.diff(edges)
    zq = lo[:, None] + d[:, None] * 0.5 * (x + 1.0)                       # (ncells, 2) on (0, 1)
    wq = d[:, None] * 0.5 * w
    frozen_below = -np.inf if T_noflow is None else float(T_noflow)

    def kernel(R, G, Tc):
        r = R[:, None, None] * zq
        wr = R[:, None, None] * wq
        T = jnp.broadcast_to(Tc[:, :, None], r.shape)
        tau = 0.5 * r * G[:, None, None]
        melt = T >= frozen_below
        Ts = jnp.where(melt, T, jnp.maximum(frozen_below, -1e300))
        tau_s = jnp.maximum(tau, 1e-300)

        def stress(g):
            return g * law(g ** 2, Ts)

        g0 = tau_s / law(jnp.zeros_like(tau), Ts)

        def newton(state):
            g, _, i = state
            s, ds = jax.jvp(stress, (g,), (g,))
            step = jnp.where(tau > 0, jnp.log(s / tau_s) * s / ds, 0.0)
            return g * jnp.exp(-jnp.clip(step, -5.0, 5.0)), jnp.max(jnp.abs(step)), i + 1

        g, _, _ = jax.lax.while_loop(lambda s: (s[1] > 1e-13) & (s[2] < 60), newton, (g0, jnp.inf, 0))
        g = jnp.where((tau > 0) & melt, g, 0.0)
        eta, deta = jax.jvp(lambda gg: law(gg ** 2, Ts), (g,), (jnp.ones_like(g),))
        slope = eta + g * deta                                                   # dtau / dgamma_dot
        S = 0.5 * jnp.pi * jnp.sum(jnp.where(melt, wr * r ** 3 / eta, 0.0), axis=(1, 2))
        dq = 0.5 * jnp.pi * jnp.sum(jnp.where(melt, wr * r ** 3 / slope, 0.0), axis=(1, 2))
        through = jnp.sum(wr * g, axis=2)                                         # integral of gamma_dot over each cell
        above = jnp.cumsum(through[:, ::-1], axis=1)[:, ::-1] - through           # u at the outer edge of each cell (u = 0 at the wall)
        r_in, r_out = R[:, None] * lo, R[:, None] * (lo + d)
        flow = jnp.pi * (above * (r_out ** 2 - r_in ** 2) + jnp.sum(wr * g * (r ** 2 - r_in[:, :, None] ** 2), axis=2))
        heat = jnp.sum(wr * r * tau * g, axis=2) / (0.5 * (r_out ** 2 - r_in ** 2))
        return S * G, dq, flow, heat

    return jax.jit(kernel)


class RunnerSystem:

    """The network: nodes in space, tubes between them, the inlet and the gates. Build it, then HeleShawFilling.addRunners(system).

        system = RunnerSystem()
        a = system.addNode((x, y, z))
        b = system.addSegment(a, (x2, y2, z2), diameter, divisions=4)      # returns the end node
        system.setInlet(a, Q)
        system.addGate(b, (xg, yg[, zg]), diameter, length)               # to the cavity node nearest to the point"""

    def __init__(self):
        self.xyz = []
        self.elements = []                                   # (node a, node b, diameter)
        self.gates = []                                      # (node, cavity point, diameter, length)
        self.inlet = None

    def addNode(self, xyz):
        self.xyz.append(tuple(float(c) for c in xyz) + (0.0,) * (3 - len(xyz)))
        return len(self.xyz) - 1

    def addSegment(self, start, end, diameter, divisions=1):

        """A straight tube from node `start` to the point (or node) `end`, divided in `divisions` elements; returns the end node."""

        a = np.array(self.xyz[start])
        if np.ndim(end) == 0:
            stop = int(end)
            b = np.array(self.xyz[stop])
        else:
            b = np.array(tuple(float(c) for c in end) + (0.0,) * (3 - len(end)))
            stop = None
        previous = start
        for k in range(1, divisions + 1):
            node = stop if (k == divisions and stop is not None) else self.addNode(a + (b - a) * k / divisions)
            self.elements.append((previous, node, float(diameter)))
            previous = node
        return previous

    def setInlet(self, node, Q):
        self.inlet = (int(node), float(Q))

    def addGate(self, node, point, diameter, length):
        self.gates.append((int(node), tuple(float(c) for c in point), float(diameter), float(length)))

    # ----- bound to a cavity (HeleShawFilling.addRunners) -----

    def bind(self, cavity_xy, fluidity, cold=None):

        """Arrays for the solver: the cavity node of each gate, the volumes of the nodes, the tables of q(G) per diameter. cold: None (hot
        runner) or a dict(law, T_melt, T_wall, htc, rho, cp, k, T_noflow, edges, heating) for the temperature across the radius."""

        if self.inlet is None:
            raise ValueError("La red de alimentacion necesita su entrada: setInlet(nodo, Q).")
        self.n = len(self.xyz)
        X = np.array(self.xyz)
        a, b, d = (np.array([e[k] for e in self.elements]) for k in range(3))
        self.length_run = np.linalg.norm(X[b] - X[a], axis=1)
        self.volume = np.zeros(self.n)
        np.add.at(self.volume, a, 0.5 * np.pi * (d / 2) ** 2 * self.length_run)
        np.add.at(self.volume, b, 0.5 * np.pi * (d / 2) ** 2 * self.length_run)
        cav = np.asarray(cavity_xy, dtype=float)
        gate_cavity = []
        for node, point, _, _ in self.gates:
            pt = np.array(point[:cav.shape[1]])
            gate_cavity.append(int(np.argmin(np.linalg.norm(cav - pt, axis=1))))
        self.gate_cavity = np.array(gate_cavity, dtype=int)
        # all the tubes: runner elements (network a, b) and gates (network node, cavity node); diameters and lengths
        self.tube_a = np.concatenate([a, [g[0] for g in self.gates]]).astype(int)            # in the network
        self.tube_b = np.concatenate([b, self.gate_cavity]).astype(int)                      # network node, or cavity node for a gate
        self.tube_gate = np.concatenate([np.zeros(len(a), bool), np.ones(len(self.gates), bool)])
        self.tube_d = np.concatenate([d, [g[2] for g in self.gates]])
        self.tube_L = np.concatenate([self.length_run, [g[3] for g in self.gates]])
        keys = np.round(self.tube_d, 12)
        unique, self._table_index = np.unique(keys, return_inverse=True)
        self.cold = cold
        if cold is None:
            self._tables = [fluidity.table(0.5 * float(D)) for D in unique]
        else:
            edges = np.asarray(cold['edges'], dtype=float)
            self._tables = [(np.array([np.log(1e-3)]), None)]                  # only the lower end of the gradients (the floor of assemble)
            self.edges, self.dz = edges, np.diff(edges)
            self.dz_area = edges[1:] ** 2 - edges[:-1] ** 2                 # share of the cross-section of each cell
            self._radius = 0.5 * self.tube_d
            self._kernel = _tube_kernel(cold['law'], edges, cold['T_noflow'])
            self.T = np.full((len(self.tube_d), len(self.dz)), float(cold['T_melt']))       # (tubes, cells across the radius)
            self.cell_flow = np.zeros_like(self.T)
            self.cell_heat = np.zeros_like(self.T)
            self.tube_q = np.zeros(len(self.tube_d))
        self.fill_factor = np.zeros(self.n)
        self.fill_factor[self.inlet[0]] = 1.0
        self.fill_time = np.full(self.n, np.nan)
        self.fill_time[self.inlet[0]] = 0.0
        self.p = np.zeros(self.n)

    def flow(self, G):

        """q_m(G) [m3/s] and dq_m/dG of each tube at the gradients G > 0, interpolated in log q, log G; beyond the table, its end slopes
        (a power law: a Picard iterate from rest can land far outside, and Newton needs a derivative there)."""

        if self.cold is not None:                                          # the temperature across the radius: no table
            q, dq, flow, heat = (np.asarray(v) for v in self._kernel(self._radius, G, self.T))
            self._kernel_out = (q, flow, heat)
            return q, dq
        q, dq = np.empty_like(G), np.empty_like(G)
        logG = np.log(np.maximum(G, 1e-300))
        for k, (lg, lq) in enumerate(self._tables):
            m = self._table_index == k
            x = logG[m]
            i = np.clip(np.searchsorted(lg, x) - 1, 0, len(lg) - 2)
            slope = (lq[i + 1] - lq[i]) / (lg[i + 1] - lg[i])
            log_q = lq[i] + slope * (x - lg[i])                     # linear in log-log, also past both ends
            q[m] = np.exp(log_q)
            dq[m] = q[m] / np.exp(x) * slope
        return q, dq

    def assemble(self, p_cavity, p_network, n_cavity, filled_cavity, filled_network):

        """Stiffness and tangent of the tubes in the joint numbering (cavity nodes first, then the network): the flow of a tube from a to b
        is q_m(|dp| / L) sign(dp); K holds q / dp (the secant), J dq / ddp. Only tubes with a filled end carry melt. Returns K, J (csr)
        and the flow of each tube (a to b)."""

        pa = p_network[self.tube_a]
        pb = np.where(self.tube_gate, p_cavity[self.tube_b], p_network[np.where(self.tube_gate, 0, self.tube_b)])
        fa = filled_network[self.tube_a]
        fb = np.where(self.tube_gate, filled_cavity[self.tube_b], filled_network[np.where(self.tube_gate, 0, self.tube_b)])
        carry = fa | fb
        if self.cold is not None and self.cold['T_noflow'] is not None:       # a tube frozen across its bore carries nothing
            carry = carry & ~np.all(self.T < self.cold['T_noflow'], axis=1)
        dp = pa - pb
        G = np.abs(dp) / self.tube_L
        # a tube at rest (both ends at one pressure: a node just filled) of a shear-thinning melt has S -> 0: it is evaluated at a
        # millionth of the largest gradient of the network, so that it conducts and the tangent is not singular
        floor = 1e-6 * np.max(G[carry]) if np.any(carry & (G > 0)) else np.exp(self._tables[0][0][0])
        Ge = np.maximum(G, floor)
        q, dq = self.flow(Ge)
        k = q / (Ge * self.tube_L)                                                            # secant conductance q / dp
        q_kernel = q
        q = np.where(G >= floor, q, k * G * self.tube_L)
        if self.cold is not None:                                                             # the flows of the cells, as the tube flow
            _, flow, heat = self._kernel_out
            scale = np.where(q_kernel > 0, q / np.maximum(q_kernel, 1e-300), 0.0)
            self.cell_flow = flow * scale[:, None]
            self.cell_heat = heat * (G >= floor)[:, None]
            self.tube_carry, self.tube_q = carry, np.where(carry, np.sign(dp) * q, 0.0)
        k = np.where(carry, k, 0.0)
        kt = np.where(carry, dq / self.tube_L, 0.0)                                           # tangent dq / ddp
        ia = n_cavity + self.tube_a
        ib = np.where(self.tube_gate, self.tube_b, n_cavity + np.where(self.tube_gate, 0, self.tube_b))
        N = n_cavity + self.n
        rows = np.concatenate([ia, ia, ib, ib])
        cols = np.concatenate([ia, ib, ia, ib])
        K = sp.csr_matrix((np.concatenate([k, -k, -k, k]), (rows, cols)), shape=(N, N))
        J = sp.csr_matrix((np.concatenate([kt, -kt, -kt, kt]), (rows, cols)), shape=(N, N))
        return K, J, np.where(carry, np.sign(dp) * q, 0.0)

    # ----- the temperature across the radius (cold runner) -----

    def advance_temperature(self, dt, q=None, cell_flow=None, cell_heat=None, carry=None):

        """One step of the temperature of the tubes over dt: conduction across the radius to the wall with the viscous heating (implicit),
        then the melt carried along (implicit upwind, cell by cell, with the mix at the nodes; last, so that the temperature that leaves
        a tube is the one kept and the enthalpy of a steady tube is exact). The flows are those of the last
        assemble (the tube flows, those of their cells, the heating and the tubes that carry melt) unless given. A tube with melt but
        no flow only conducts; a tube without melt keeps the injection temperature."""

        from Source.Physics.HeleShaw import _tridiagonal
        cd = self.cold
        q = self.tube_q if q is None else q
        cell_flow = self.cell_flow if cell_flow is None else cell_flow
        cell_heat = self.cell_heat if cell_heat is None else cell_heat
        carry = self.tube_carry if carry is None else carry
        nt, nc = self.T.shape
        T_melt = cd['T_melt']
        R, L = self._radius, self.tube_L
        area = np.pi * R[:, None] ** 2 * self.dz_area                                   # (nt, nc) cross-section of each cell
        vol = area * L[:, None]

        T0 = self.T.copy()
        # --- conduction across the radius, with the heating, in the tubes with melt
        m = carry
        if np.any(m):
            e_in = self.edges[:-1]; e_out = self.edges[1:]
            rm = 0.5 * (e_in + e_out)                                                      # cell centres, in R
            k, rc = cd['k'], cd['rhocp']
            inner = 2.0 * np.pi * k * e_out[:-1] / (rm[1:] - rm[:-1])                       # conductance between cells, per length
            half = (1.0 - rm[-1]) / (2.0 * np.pi * k)
            if cd['htc'] is None:
                wall = np.full(m.sum(), 1.0 / half)
            elif cd['htc'] == 0:
                wall = np.zeros(m.sum())
            else:
                wall = 1.0 / (half + 1.0 / (2.0 * np.pi * R[m] * cd['htc']))
            C = rc * area[m]                                                               # heat capacity per length of each cell
            lower = np.zeros_like(C); upper = np.zeros_like(C)
            lower[:, 1:] = -inner; upper[:, :-1] = -inner
            dg = C / dt
            dg[:, 1:] += inner; dg[:, :-1] += inner
            dg[:, -1] += wall
            b = C / dt * T0[m]
            b[:, -1] += wall * cd['T_wall']
            if cd['heating']:
                b += area[m] * cell_heat[m]
            T0[m] = _tridiagonal(lower, dg, upper, b)
        # --- the melt carried along: the tubes that flow (towards their end b, or towards their start a)
        forward = carry & (q > 0)
        backward = carry & (q < 0) & ~self.tube_gate                                   # a gate never carries melt back into the network
        flowing = forward | backward
        c = np.abs(cell_flow) * flowing[:, None]                                       # (nt, nc)
        up = np.where(forward, self.tube_a, self.tube_b)                              # node the melt comes from (network)
        down = np.where(forward, np.where(self.tube_gate, -1, self.tube_b), self.tube_a)   # node it goes to (-1: the cavity)
        n_cell = nt * nc
        rows, cols, vals = [], [], []
        rhs = (vol / dt * T0).ravel()
        diag = (vol / dt + c).ravel()
        inflow_of = {}
        for e in np.flatnonzero(flowing):
            if down[e] >= 0:
                inflow_of.setdefault(int(down[e]), []).append(int(e))
        for e in np.flatnonzero(flowing):
            node = int(up[e])
            sources = inflow_of.get(node, [])
            if node == self.inlet[0] or not sources:
                rhs[e * nc:(e + 1) * nc] += c[e] * T_melt                                  # the machine: the injection temperature
                continue
            tot = c[sources].sum(axis=0)                                                   # (nc,)
            mean_w = c[sources].sum(axis=1)
            for j in range(nc):
                if tot[j] > 0:
                    for f in sources:
                        rows.append(e * nc + j); cols.append(f * nc + j); vals.append(-c[e, j] * c[f, j] / tot[j])
                elif mean_w.sum() > 0:                                                     # cells without flow arriving: the mean of the node
                    for f in sources:
                        for jj in range(nc):
                            rows.append(e * nc + j); cols.append(f * nc + jj)
                            vals.append(-c[e, j] * c[f, jj] / mean_w.sum())
        A = sp.diags(diag).tocsr() + sp.csr_matrix((vals, (rows, cols)), shape=(n_cell, n_cell))
        T_new = spla.spsolve(A.tocsc(), rhs).reshape(nt, nc) if np.any(flowing) else T0.copy()
        T_new[~flowing] = T0[~flowing]

        self.T = T_new

    def gate_temperature(self, n_cavity, default):

        """The mixing-cup temperature of the melt that each cavity node receives through the gates (default where none arrives)."""

        out = np.full(n_cavity, float(default))
        if self.cold is None:
            return out
        num, den = np.zeros(n_cavity), np.zeros(n_cavity)
        for e in np.flatnonzero(self.tube_gate & self.tube_carry & (self.tube_q > 0)):
            c = np.abs(self.cell_flow[e])
            if c.sum() > 0:
                num[self.tube_b[e]] += float(c @ self.T[e])
                den[self.tube_b[e]] += c.sum()
        got = den > 0
        out[got] = num[got] / den[got]
        return out

# The mold of the injection cycle: transient heat conduction in a solid block (linear elements, any dimension: hex8/tet4 of a 3D block, quad4/tri3
# of a section) with constant properties,
#
#     rho cp dT/dt = div(k grad T),
#
# heat that enters from the cavity at the nodes of an interface (the nodal power Q [W] of HeleShawFilling.setMold: the wall flux of each column
# of the cavity times the plan area it covers), and convection to a fluid on the other faces: cooling channels and the outside of the block
# (h [W/m2K], T_ext [C]). Backward Euler over steps of any size (conjugate gradients with the diagonal of M / dt + K: for the steps of the
# filling the matrix is dominated by the mass, and for those of the cooling it converges in some tens of iterations; a sparse LU for a fixed
# step with direct=True). The step is conservative: the energy that the interface gives (and the heat that the convection takes away) is the
# change of the content `energy()` to round-off. T in the units of the viscosity law (C). SI units.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from Source.Simulation.Discretization import Discretization
import Source.Simulation.Operators as ops


def _scatter_facets(M, nodes, n):
    nn = nodes.shape[1]
    rows = np.repeat(nodes, nn, axis=1).ravel()
    cols = np.tile(nodes, (1, nn)).ravel()
    return sp.csr_matrix((M.ravel(), (rows, cols)), shape=(n, n))


class Mold:

    def __init__(self, mesh, rho, cp, k, T0=25.0):
        from Source.Physics.HeleShaw import _scatter, _scatter_vector
        self.mesh = mesh
        self.disc = Discretization(mesh)
        disc = self.disc
        self.n = disc.n_nodes
        self.rhocp = float(rho) * float(cp)
        self.k = float(k)
        self.K = _scatter(disc, ops.diffusion(disc, self.k))
        self.M = _scatter(disc, ops.mass(disc, self.rhocp))
        self.Kr = sp.csr_matrix((self.n, self.n))
        self.b_r = np.zeros(self.n)
        self._scatter_vector = _scatter_vector
        self.T = np.full(self.n, float(T0))
        self.interface_nodes = np.zeros(0, dtype=int)
        self.time = 0.0
        self.heat_in = 0.0                                                 # J given by the interface so far
        self.heat_out = 0.0                                                # J taken away by the convection so far
        self.heat_open = 0.0                                               # J lost by the interface to the air while the mold is open
        self._lu = None
        self.channels = []
        self.coupling_iterations = 12                                      # coolant against wall, per step
        self.coupling_tolerance = 1e-7                                     # C

    # ----- the boundaries -----

    def addConvection(self, faces, h, T_ext):

        """Convection h [W/m2K] to a fluid at T_ext on the boundary facets `faces` (node tuples: mesh.boundary_faces(selector))."""

        facets = self.disc.facets(faces)
        self.Kr = self.Kr + _scatter_facets(ops.facet_mass(facets, float(h)), facets.nodes, self.n)
        self.b_r = self.b_r + self._scatter_vector(self.disc, ops.facet_source(facets, float(h) * float(T_ext)), facets.nodes)
        self._lu = None
        return self

    def addChannel(self, channel, faces):

        """A cooling circuit (Source/Physics/Cooling.py, a Channel) on the faces of its hole: the convection coefficient of the pipe and the coolant
        temperature that warms along the channel, in every step. heat_out counts what the coolant takes."""

        channel.bind(self, faces)
        self.channels.append(channel)
        self.Kr = self.Kr + channel.Kr
        self._lu = None
        return self

    def setInterface(self, faces):

        """The faces of the cavity: the heat of the cavity enters at their nodes. Sets interface_nodes (sorted) and
        interface_xy (their coordinates), and interface_area (the area of the faces that each one carries)."""

        facets = self.disc.facets(faces)
        self._facets = facets
        self._open = None
        self.interface_nodes = np.unique(facets.nodes.ravel())
        self.interface_xy = np.asarray(self.mesh.coords)[self.interface_nodes]
        area = self._scatter_vector(self.disc, ops.facet_source(facets, 1.0), facets.nodes)
        self.interface_area = area[self.interface_nodes]
        return self

    # ----- the step -----

    def _matrix(self, dt):
        return (self.M / dt + self.K + self.Kr).tocsr()

    def step(self, dt, Q=None, interface=True, extra=None):

        """Advances the temperature over dt with the power Q [W] at the interface nodes (an array over interface_nodes, or over all the
        nodes with interface=False; None: no heat from the cavity). Backward Euler. Returns the temperature of the interface nodes."""

        if dt <= 0.0:
            return self.T[self.interface_nodes]
        load = np.zeros(self.n)
        if Q is not None:
            if interface:
                load[self.interface_nodes] = Q
            else:
                load = np.asarray(Q, dtype=float).copy()
        base = self.M @ self.T / dt + load + self.b_r
        A = self._matrix(dt)
        if extra is not None:                                                # convection on the interface (the mold open): (matrix, load)
            A = (A + extra[0]).tocsr()
            base = base + extra[1]
        d = A.diagonal()
        if getattr(self, 'direct', False):
            key = round(dt, 14)
            tag = None if extra is None else id(extra[0])
            if self._lu is None or self._lu[0] != key or self._lu[2] != tag:
                self._lu = (key, spla.splu(A.tocsc()), tag)
            solve = lambda rhs, x0: self._lu[1].solve(rhs)
        else:
            def solve(rhs, x0):
                T, info = spla.cg(A, rhs, x0=x0, rtol=1e-13, atol=0.0, M=sp.diags(1.0 / d), maxiter=5000)
                return T if info == 0 else spla.spsolve(A.tocsc(), rhs)

        b_channels = np.zeros(self.n)
        if not self.channels:
            T = solve(base, self.T)
        else:                                                                # the coolant warms with the wall: iterate the two until it stops changing
            T = self.T
            for iteration in range(self.coupling_iterations):
                previous = [c.T_eff.copy() for c in self.channels]
                b_channels = sum(c.update(T) for c in self.channels)
                T = solve(base + b_channels, T)
                for c in self.channels:                                    # the coolant for the new temperature, to compare
                    c.march(c.W @ T)
                if max(float(np.max(np.abs(c.T_eff - p))) for c, p in zip(self.channels, previous)) < self.coupling_tolerance:
                    break
            for c in self.channels:
                c.heat += float(np.sum(c.q)) * dt
        self.heat_in += float(load.sum()) * dt
        self.heat_out += float(np.sum(self.Kr @ T) - self.b_r.sum() - b_channels.sum()) * dt
        if extra is not None:
            self.heat_open += float(np.sum(extra[0] @ T) - extra[1].sum()) * dt
        self.T = T
        self.time += dt
        return T[self.interface_nodes]

    def rest(self, duration, dt, h=15.0, T_air=25.0):

        """The mold open (the part ejected, the cavity empty): `duration` s in steps of at most dt with convection h to the air at T_air on the
        interface faces besides the others; what the interface loses is heat_open."""

        if self._open is None or self._open[0] != (h, T_air):
            f = self._facets
            Kx = _scatter_facets(ops.facet_mass(f, float(h)), f.nodes, self.n)
            bx = self._scatter_vector(self.disc, ops.facet_source(f, float(h) * float(T_air)), f.nodes)
            self._open = ((h, T_air), Kx, bx)
        t = 0.0
        while t < duration * (1.0 - 1e-12):
            d = min(dt, duration - t)
            self.step(d, None, extra=(self._open[1], self._open[2]))
            t += d

    def energy(self):

        """Heat content rho cp integral of T dV [J] (above 0 C), for the balance: its change is heat_in - heat_out."""

        return float(np.sum(self.M @ self.T))

    def interface_temperature(self):
        return self.T[self.interface_nodes]

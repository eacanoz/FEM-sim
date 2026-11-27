# Axisymmetric membrane under an inner pressure: the inflation of a parison into a mold (stages S1, S2 and S3 of docs/PLAN_SOPLADO.md).
# The wall is a membrane (no bending stiffness), described by its meridian in the r-z plane: line elements of 2 or 3
# nodes whose unknowns are the current positions (r, z) of the nodes, in a total Lagrangian form over the reference meridian (R, Z) with
# reference thickness H. At a point of the meridian the principal stretches are
#
#     lambda_1 = |dx/dxi| / |dX/dxi|  (meridian),     lambda_2 = r / R  (hoop),     lambda_3 = 1 / (lambda_1 lambda_2)  (thickness, incompressible),
#
# so the current thickness is h = H lambda_3, and the stored energy and the enclosed volume are
#
#     Pi(x) = 2 pi integral of W(lambda_1, lambda_2) H R dS,       V(x) = pi integral of r^2 dz,
#
# W the strain energy per unit reference volume (plane stress: lambda_3 already eliminated). With plane=True the same meridian is the section
# of a sheet in plane strain (per unit depth): lambda_2 = 1, Pi = integral of W H dS and V = integral of r dz (the area between the section and
# the line r = 0). The pressure p does the work p dV, so the equilibrium is dPi/dx = p dV/dx (the follower load of the pressure, exact: dV/dx
# is the normal times the area). The inflation is driven by the volume, not by the pressure: V(x) = V_target is an equation and p its Lagrange
# multiplier, so the solve goes through the pressure maximum of a free inflation (a sphere, a long tube) where a prescribed pressure has no
# nearby solution. Newton on the bordered system
#
#     [ K       -dV/dx ] [dx]     [ dPi/dx - p dV/dx ]
#     [ -dV/dx^T   0   ] [dp] = - [ -(V - V_target)  ],      K = d2Pi/dx2 - p d2V/dx2,
#
# with the gradients and Hessians of each element by automatic differentiation (JAX). The volume is that of the solid of revolution between the
# meridian, the axis and the horizontal planes through its two ends: exact for a meridian closed on the axis (both ends at r = 0) and for one
# whose ends are held in z (the flat end caps do no work). Order the nodes so that the volume of the reference is positive (z growing along the
# meridian with the inside towards the axis); otherwise the sign is flipped (or give `sign` when the reference encloses no volume, a flat
# sheet). Gauss points are inside the elements, so R > 0 there even when a node is on the axis (held at r = 0 with fix).
#
# Contact with the mold (inflate_into): the mold is a rigid polyline of the r-z plane (MoldProfile) and the wall sticks where it touches it,
# the usual assumption of blow molding (the hot melt does not slide on the cold mold). The volume is raised in steps; when a step takes free
# nodes through the mold, the volume of the first contact is found by regula falsi (Illinois) on the largest penetration, restarted from the
# last state inside, and the nodes within `tol` of the wall are projected onto it and held there for the rest of the inflation. The order of
# the contacts, which decides the thickness, does not depend on the size of the steps.
#
# Compression: a membrane cannot carry it (it wrinkles). TensionField(law) relaxes the energy (Pipkin): where one principal tension would be
# negative the energy is that of the uniaxial state in the other direction (its natural width: lambda = lambda_other^(-1/2) for every
# isotropic incompressible law), and where both would be negative it is zero, plus a small fraction of the unrelaxed energy so that the
# Newton matrix keeps some stiffness. The relaxed energy is continuous with its first derivatives but its second ones jump between states, so
# the Newton steps are globalized with a line search on the augmented Lagrangian of the volume constraint (the energy at the given volume)
# rather than on the residual alone.
#
# Limit: a hyperelastic wall that passes its pressure maximum where no neighbouring equilibrium exists (the necks of a tube held at both ends,
# once the middle has touched the mold, jump outwards) cannot be followed by a quasi-static solve; inflate_into stops there with an error.
#
# Stage S3, the melt (ViscoelasticMembrane.blow): a multimode differential viscoelastic law (ViscoelasticLaw: upper-convected Maxwell or
# Giesekus modes and a solvent, in the principal frame of the membrane, shifted with the temperature), marched in time by backward Euler
# (first order) with the pressure, the volume or the gas of the blow line (GasSupply: ideal gas fed through a restriction) as the driver;
# the time of each contact with the mold located by regula falsi on the step. The viscosity gives the jumps of the hyperelastic wall a time
# scale, so the tube held at both ends is blown to the end. Heat (WallThermal): a Lagrangian column of layers at every node, conduction across
# the current thickness, blow air inside, outside air or the mold (contact conductance) outside; every layer of every Gauss point has its own
# conformation and temperature. Not here yet: the crystallization and its latent heat (only a no-flow temperature), the conduction of the
# mold, the viscous heating. SI units, T in C.

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Pre_processing.Elements import ELEMENTS


class NeoHookean:

    """Incompressible neo-Hookean solid, shear modulus mu [Pa]: W = mu / 2 (l1^2 + l2^2 + l3^2 - 3), l3 = 1 / (l1 l2)."""

    def __init__(self, mu):
        self.mu = float(mu)

    def W(self, l1, l2):
        return 0.5 * self.mu * (l1 ** 2 + l2 ** 2 + 1.0 / (l1 * l2) ** 2 - 3.0)


class MooneyRivlin:

    """Incompressible Mooney-Rivlin solid: W = C1 (I1 - 3) + C2 (I2 - 3) [Pa]; C2 = 0 is neo-Hookean with mu = 2 C1."""

    def __init__(self, C1, C2):
        self.C1, self.C2 = float(C1), float(C2)

    def W(self, l1, l2):
        l3 = 1.0 / (l1 * l2)
        I1 = l1 ** 2 + l2 ** 2 + l3 ** 2
        I2 = 1.0 / l1 ** 2 + 1.0 / l2 ** 2 + 1.0 / l3 ** 2
        return self.C1 * (I1 - 3.0) + self.C2 * (I2 - 3.0)


class TensionField:

    """The relaxed energy of `law` (isotropic, incompressible): taut where both tensions are >= 0 (l1^2 l2 >= 1 and l2^2 l1 >= 1), wrinkled
    across 1 (l1 < l2^(-1/2), l2 > 1: the uniaxial state W(l2^(-1/2), l2)), wrinkled across 2 (the same with 1 and 2 swapped) and slack
    (zero) otherwise; plus `residual` times the unrelaxed energy, so that the slack parts keep a little stiffness."""

    def __init__(self, law, residual=1e-4):
        self.law = law
        self.residual = float(residual)

    TAUT, WRINKLED_1, WRINKLED_2, SLACK = 0, 1, 2, 3

    @staticmethod
    def classify(l1, l2):

        """The state of each point (TAUT, WRINKLED_1, WRINKLED_2, SLACK) from its stretches (works with numpy and jax.numpy)."""

        a, b = l1 * l1 * l2 - 1.0, l2 * l2 * l1 - 1.0                     # signs of the two tensions of the unrelaxed state
        return jnp.where((a >= 0.0) & (b >= 0.0), TensionField.TAUT,
                         jnp.where((l2 > 1.0) & (a < 0.0), TensionField.WRINKLED_1,
                                   jnp.where((l1 > 1.0) & (b < 0.0), TensionField.WRINKLED_2, TensionField.SLACK)))

    def W(self, l1, l2):

        """The relaxed energy (continuous with its first derivatives across the states; the second ones jump)."""

        W = self.law.W
        mode = self.classify(l1, l2)
        relaxed = jnp.where(mode == self.TAUT, W(l1, l2), jnp.where(mode == self.WRINKLED_1, W(l2 ** -0.5, l2),
                            jnp.where(mode == self.WRINKLED_2, W(l1, l1 ** -0.5), 0.0)))
        return (1.0 - self.residual) * relaxed + self.residual * W(l1, l2)


def meridian(points, order=1):

    """Reference meridian from its nodes in order, points (n, 2) of (R, Z): consecutive pairs (order 1) or triples (order 2, the middle node
    of each element between its ends) share their end nodes. Returns R, Z and the connectivity (nel, order + 1)."""

    P = np.asarray(points, dtype=float)
    if (len(P) - 1) % order:
        raise ValueError("Con orden 2 el número de nodos debe ser impar.")
    nel = (len(P) - 1) // order
    conn = np.array([np.arange(order * e, order * e + order + 1) for e in range(nel)], dtype=int)
    return P[:, 0].copy(), P[:, 1].copy(), conn


def arc_meridian(radius, theta0, theta1, n, order=1, center=(0.0, 0.0)):

    """A circular arc of n elements: R = c_r + a sin(theta), Z = c_z - a cos(theta), theta from theta0 to theta1 (0 is the south pole on the
    axis below the centre, pi the north pole). The middle nodes of order 2 are on the arc."""

    t = np.linspace(theta0, theta1, order * n + 1)
    return meridian(np.column_stack([center[0] + radius * np.sin(t), center[1] - radius * np.cos(t)]), order)


def line_meridian(p0, p1, n, order=1):

    """A straight meridian of n equal elements from p0 = (R, Z) to p1."""

    s = np.linspace(0.0, 1.0, order * n + 1)[:, None]
    return meridian((1.0 - s) * np.asarray(p0, dtype=float) + s * np.asarray(p1, dtype=float), order)


class MoldProfile:

    """The wall of a rigid mold: a polyline of points (m, 2) in the r-z plane, ordered with the cavity on its left (the same orientation as
    a meridian: from the bottom towards the top, the inside towards the axis). signed_distance gives, for points (k, 2), the distance to the
    polyline, positive in the cavity, and the closest points; the sign comes from the normal of the closest segment, or from the mean normal
    of the two segments at a vertex (exact for any polyline)."""

    def __init__(self, points):
        self.P = np.asarray(points, dtype=float)
        e = np.diff(self.P, axis=0)
        self.length = np.linalg.norm(e, axis=1)
        if np.any(self.length <= 0):
            raise ValueError("El perfil del molde tiene segmentos de longitud nula.")
        self.e = e
        self.normal = np.column_stack([-e[:, 1], e[:, 0]]) / self.length[:, None]          # left normal: into the cavity
        vn = np.zeros((len(self.P), 2))
        vn[:-1] += self.normal
        vn[1:] += self.normal
        self.vertex_normal = vn / np.linalg.norm(vn, axis=1)[:, None]
        self.size = float(np.max(np.ptp(self.P, axis=0)))

    def signed_distance(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        d = x[:, None, :] - self.P[None, :-1, :]                                            # (k, m - 1, 2)
        t = np.clip(np.einsum('ksd,sd->ks', d, self.e) / self.length ** 2, 0.0, 1.0)
        c = self.P[None, :-1, :] + t[..., None] * self.e[None]
        dist = np.linalg.norm(x[:, None, :] - c, axis=2)
        s = np.argmin(dist, axis=1)
        k = np.arange(len(x))
        ts, cs = t[k, s], c[k, s]
        n = self.normal[s].copy()
        n[ts <= 0.0] = self.vertex_normal[s[ts <= 0.0]]
        n[ts >= 1.0] = self.vertex_normal[s[ts >= 1.0] + 1]
        sign = np.where(np.einsum('kd,kd->k', x - cs, n) >= 0.0, 1.0, -1.0)
        return sign * dist[k, s], cs


class AxisymmetricMembrane:

    """Membrane on the reference meridian (R, Z, conn) with thickness H [m] (a number or one per node) and a hyperelastic `law` (an object with
    W(l1, l2) written with jax.numpy). fix(nodes, components) holds r (0) and z (1) of nodes; solve_volume / inflate drive the volume and
    inflate_into blows it into a mold. plane=True: a section of a sheet in plane strain instead of a meridian."""

    conservative = True                                                        # the internal forces derive from an energy
    nd = 2                                                                     # components of a node: r, z
    stall_factor = 1e3                                                         # a residual that stalls below stall_factor * tol is converged

    def __init__(self, R, Z, conn, H, law, quadrature=None, plane=False, sign=None):
        self.X = np.column_stack([np.asarray(R, dtype=float), np.asarray(Z, dtype=float)])
        self.conn = np.asarray(conn, dtype=int)
        self.n = len(self.X)
        nne = self.conn.shape[1]
        self.element = ELEMENTS[{2: 'line2', 3: 'line3'}[nne]]
        self.H = np.broadcast_to(np.asarray(H, dtype=float), (self.n,)).copy()
        self.law = law
        self.plane = bool(plane)
        nq = quadrature if quadrature is not None else nne + 1
        xi, self.w = self.element.quadrature(nq)
        N, dN = self.element.shape(xi)
        self.N, self.dN = N, dN[:, :, 0]                                       # (ng, nne)
        if not self.plane and np.any(self.N @ self.X[self.conn][..., 0].T <= 0.0):
            raise ValueError("El meridiano de referencia debe tener R > 0 en los puntos de Gauss.")
        self.dofs = (self.nd * self.conn[:, :, None] + np.arange(self.nd)).reshape(len(self.conn), -1)
        self.fixed = np.zeros(self.nd * self.n, dtype=bool)
        self.stuck = np.zeros(self.n, dtype=bool)                              # nodes held by the mold
        self.stuck_volume = np.full(self.n, np.nan)                            # the volume at which each one touched it
        self.x = self.X.copy()
        self.p = 0.0
        self.iterations = []
        self._build()
        self.sign = 1.0
        V = self.volume(self.X)
        if sign is not None:
            self.sign = float(np.sign(sign))
        elif V != 0.0:
            self.sign = 1.0 if V > 0 else -1.0
        else:
            raise ValueError("La referencia no encierra volumen: indique `sign` (+1 o -1).")
        self.V0 = self.volume(self.X)

    # ----- element kernels (JAX) -----

    def _build(self):
        N, dN, w = jnp.asarray(self.N), jnp.asarray(self.dN), jnp.asarray(self.w)
        plane = self.plane

        def stretches(xe, Xe):
            dX, dx = dN @ Xe, dN @ xe
            LX = jnp.sqrt(jnp.sum(dX ** 2, axis=1))
            l1 = jnp.sqrt(jnp.sum(dx ** 2, axis=1)) / LX
            l2 = jnp.ones_like(l1) if plane else (N @ xe[:, 0]) / (N @ Xe[:, 0])
            return l1, l2, LX

        def weight(Xe):
            return 1.0 if plane else 2.0 * jnp.pi * (N @ Xe[:, 0])

        def volume(xf):
            xe = xf.reshape(-1, 2)
            r = N @ xe[:, 0]
            return jnp.sum(w * (r if plane else jnp.pi * r ** 2) * (dN @ xe[:, 1]))

        self._stretches_fn, self._weight_fn = stretches, weight
        self._stretch = jax.jit(jax.vmap(lambda xe, Xe: stretches(xe, Xe)[:2]))
        self._volume = jax.jit(jax.vmap(volume))
        self._dvolume = jax.jit(jax.vmap(jax.grad(volume)))
        self._d2volume = jax.jit(jax.vmap(jax.hessian(volume)))
        if not hasattr(self.law, 'W'):
            return
        W = self.law.W

        def energy(xf, Xe, He):
            xe = xf.reshape(-1, 2)
            l1, l2, LX = stretches(xe, Xe)
            return jnp.sum(w * weight(Xe) * (N @ He) * W(l1, l2) * LX)

        def stresses(xe, Xe):
            l1, l2, _ = stretches(xe, Xe)
            dW1 = jax.vmap(jax.grad(W, argnums=0))(l1, l2)
            dW2 = jax.vmap(jax.grad(W, argnums=1))(l1, l2)
            return l1 * dW1, l2 * dW2

        self._energy = jax.jit(jax.vmap(energy))
        self._denergy = jax.jit(jax.vmap(jax.grad(energy)))
        self._d2energy = jax.jit(jax.vmap(jax.hessian(energy)))
        self._stresses = jax.jit(jax.vmap(stresses))

    def _elements(self, x):
        return np.asarray(x, dtype=float)[self.conn].reshape(len(self.conn), -1)

    def _vector(self, ve):
        out = np.zeros(self.nd * self.n)
        np.add.at(out, self.dofs, np.asarray(ve))
        return out

    def _pattern(self):
        if not hasattr(self, '_rows'):
            k = self.dofs.shape[1]
            self._rows = np.repeat(self.dofs, k, axis=1).ravel()
            self._cols = np.tile(self.dofs, (1, k)).ravel()
        return self._rows, self._cols

    def _matrix(self, ke):
        rows, cols = self._pattern()
        return sp.csr_matrix((np.asarray(ke).reshape(len(self.conn), -1).ravel(), (rows, cols)), shape=(self.nd * self.n, self.nd * self.n))

    def _matrix_free(self, ke, free):

        """The matrix of the element matrices ke restricted to the free degrees of freedom, assembled once (no slicing of the full one)."""

        rows, cols = self._pattern()
        index = np.cumsum(free) - 1
        keep = free[rows] & free[cols]
        n = int(free.sum())
        return sp.csr_matrix((np.asarray(ke).reshape(-1)[keep], (index[rows[keep]], index[cols[keep]])), shape=(n, n))

    def _valid(self, xf):

        """Whether a trial state has positive stretches everywhere (for the line search)."""

        l1, l2, _ = self.stretches(xf.reshape(-1, self.nd))
        return bool(np.all(l1 > 0) and np.all(l2 > 0))

    def _internal(self, xf):

        """Internal nodal forces and the size of the element forces that make them (for the tolerance)."""

        ge = np.asarray(self._denergy(self._elements(xf.reshape(-1, self.nd)), self.X[self.conn], self.H[self.conn]))
        return self._vector(ge), self._vector(np.abs(ge))

    def _internal_elements(self, xf):

        """Element tangents of the internal forces (nel, k, k)."""

        return np.asarray(self._d2energy(self._elements(xf.reshape(-1, self.nd)), self.X[self.conn], self.H[self.conn]))

    def _internal_matrix(self, xf):
        return self._matrix(self._internal_elements(xf))

    # ----- quantities -----

    def energy(self, x=None):
        x = self.x if x is None else x
        return float(np.sum(self._energy(self._elements(x), self.X[self.conn], self.H[self.conn])))

    def volume(self, x=None):

        """Enclosed volume [m3] (plane: area per unit depth [m2]) of the current (or the given) positions."""

        x = self.x if x is None else x
        return self.sign * float(np.sum(self._volume(self._elements(x))))

    def stretches(self, x=None):

        """Meridian, hoop and thickness stretches at the Gauss points, each (nel, ng)."""

        l1, l2 = self._stretch(np.asarray(self.x if x is None else x, dtype=float)[self.conn], self.X[self.conn])
        l1, l2 = np.asarray(l1), np.asarray(l2)
        return l1, l2, 1.0 / (l1 * l2)

    def stresses(self, x=None):

        """Cauchy stresses [Pa] in the meridian and hoop directions at the Gauss points (sigma_3 = 0 through the thickness): sigma_i = l_i dW/dl_i."""

        s1, s2 = self._stresses(np.asarray(self.x if x is None else x, dtype=float)[self.conn], self.X[self.conn])
        return np.asarray(s1), np.asarray(s2)

    def thickness(self, x=None):

        """Current thickness at the nodes, h = H / (l1 l2), the mean of the elements that share the node. On the axis, where r / R is 0 / 0, the
        hoop stretch is its limit dr / dR."""

        x = np.asarray(self.x if x is None else x, dtype=float)
        N, dN = self.element.shape(self.element.nodes)
        dN = dN[:, :, 0]
        h = np.zeros(self.n)
        count = np.zeros(self.n)
        for e, nodes in enumerate(self.conn):
            Xe, xe = self.X[nodes], x[nodes]
            dX, dx = dN @ Xe, dN @ xe
            l1 = np.linalg.norm(dx, axis=1) / np.linalg.norm(dX, axis=1)
            if self.plane:
                l2 = np.ones_like(l1)
            else:
                Re, re = Xe[:, 0], xe[:, 0]
                axis = Re <= 1e-12 * np.max(np.abs(self.X[:, 0]))
                l2 = np.empty_like(Re)
                l2[~axis] = re[~axis] / Re[~axis]
                l2[axis] = dx[axis, 0] / dX[axis, 0]
            h[nodes] += self.H[nodes] / (l1 * l2)
            count[nodes] += 1
        return h / count

    def polymer_volume(self, x=None):

        """Volume of the wall material, 2 pi integral of h r ds (plane: integral of h ds): that of the reference, to round-off (incompressible)."""

        l1, l2, l3 = self.stretches(x)
        X = self.X[self.conn]
        LX = np.linalg.norm(np.einsum('gk,ekd->egd', self.dN, X), axis=2)
        weight = 1.0 if self.plane else 2.0 * np.pi * np.einsum('gk,ek->eg', self.N, X[..., 0])
        Hg = np.einsum('gk,ek->eg', self.N, self.H[self.conn])
        return float(np.sum(self.w * Hg * l3 * l1 * l2 * weight * LX))

    # ----- constraints and solution -----

    def fix(self, nodes, components=None, value=None):

        """Hold components (0 = r, 1 = z; in 3D 0, 1, 2 = x, y, z; default: all) of nodes at `value` (default: their current position)."""

        nodes = np.atleast_1d(np.asarray(nodes, dtype=int))
        for c in np.atleast_1d(range(self.nd) if components is None else components):
            self.fixed[self.nd * nodes + c] = True
            if value is not None:
                self.x[nodes, c] = value

    def fix_where(self, selector, components=None, value=None):

        """fix() on the nodes where selector(R, Z) is True (reference coordinates)."""

        self.fix(np.flatnonzero(selector(self.X[:, 0], self.X[:, 1])), components, value)

    def solve_volume(self, V_target, tol=1e-10, max_iterations=40, verbose=False):

        """Equilibrium at the enclosed volume V_target [m3] from the current state; returns the pressure [Pa]. The positions are in self.x."""

        self._newton(VolumeControl(V_target), tol, max_iterations, verbose)
        return self.p

    def solve_pressure(self, p, tol=1e-10, max_iterations=40, verbose=False):

        """Equilibrium at the pressure p [Pa] from the current state (a hyperelastic wall past a pressure maximum has no solution near it)."""

        self._newton(PressureControl(p), tol, max_iterations, verbose)
        return self.p

    def _newton(self, control, tol, max_iterations, verbose=False):

        """Newton on the equilibrium f_int(x) = p dV/dx and the equation of the control (VolumeControl, PressureControl or the gas of a
        GasControl), bordered with the pressure as unknown unless it is prescribed."""

        free = ~self.fixed
        if not np.any(free):
            raise RuntimeError("La membrana no tiene grados de libertad libres.")
        xf = self.x.reshape(-1).copy()
        fixed_p = isinstance(control, PressureControl)
        p = control.p if fixed_p else self.p

        def residual(xt, pt):
            f, size = self._internal(xt)
            xe = self._elements(xt.reshape(-1, self.nd))
            gV = self.sign * self._vector(self._dvolume(xe))
            V = self.sign * float(np.sum(self._volume(xe)))
            G = 0.0 if fixed_p else control.residual(V, pt)
            return size, gV, V, f - pt * gV, G

        def measure(size, gV, V, F1, G, pt):
            # forces against the element forces (not their sum: in a taut, nearly flat sheet the nodal sums are much smaller than the tensions)
            scale_F = max(np.linalg.norm(size[free]), np.linalg.norm(pt * gV[free]), 1e-300)
            norm = np.linalg.norm(F1[free]) / scale_F
            return norm if fixed_p else max(norm, abs(G) / control.scale(V, pt, self.V0))

        previous = np.inf
        for it in range(max_iterations):
            size, gV, V, F1, G = residual(xf, p)
            norm = measure(size, gV, V, F1, G, p)
            if verbose:
                print(f"      Newton {it}: residuo {norm:.3e}, p = {p:.6g}", flush=True)
            # converged; or stalled at the round-off of the residual (it no longer falls) within stall_factor of tol
            if it > 0 and (norm < tol or (norm < self.stall_factor * tol and norm > 0.5 * previous)):
                break
            previous = norm
            xe = self._elements(xf.reshape(-1, self.nd))
            K = self._matrix_free(self._internal_elements(xf) - p * self.sign * np.asarray(self._d2volume(xe)), free)
            if fixed_p:
                dx, dp = spla.spsolve(K.tocsc(), -F1[free]), 0.0
            else:
                a, b = control.derivatives(V, p)
                g = gV[free][:, None]
                A = sp.bmat([[K, -g], [a * g.T, np.array([[b]])]], format='csc')
                delta = spla.spsolve(A, -np.concatenate([F1[free], [G]]))
                dx, dp = delta[:-1], delta[-1]
            # Line search. For an energy, on the energy at the given volume or pressure: the augmented Lagrangian
            # phi = Pi - p_new (V - V_target) + c/2 (V - V_target)^2 (p_new the multiplier of the step), whose slope along the step is
            # -dx K dx - c (V - V_target)^2, negative when K is positive on the step or c is large enough; with a prescribed pressure
            # phi = Pi - p V. It is continuous with its first derivatives also where TensionField changes state (where the Newton matrix jumps
            # and a line search on the residual stalls). Otherwise, and without a slope of descent, on the residual.
            q = float(dx @ (K @ dx))
            phi0, merit = None, None
            if self.conservative and isinstance(control, (VolumeControl, PressureControl)):
                F2 = 0.0 if fixed_p else G
                c = 2.0 * max(0.0, -q) / F2 ** 2 if F2 != 0.0 else 0.0
                slope = -q - c * F2 ** 2
                if slope < 0.0:
                    p_new = p + dp
                    V_t = None if fixed_p else control.V

                    def merit(xt):
                        Vx = self.volume(xt.reshape(-1, self.nd))
                        if fixed_p:
                            return self.energy(xt.reshape(-1, self.nd)) - p * Vx
                        return self.energy(xt.reshape(-1, self.nd)) - p_new * (Vx - V_t) + 0.5 * c * (Vx - V_t) ** 2

                    phi0 = merit(xf)
            step = 1.0
            for _ in range(30):                                                # backtracking: stretches stay positive, the merit falls
                trial = xf.copy()
                trial[free] += step * dx
                p_trial = p + step * dp
                if self._valid(trial):
                    # the residual is also accepted when it falls: near the solution the change of the merit is below its round-off
                    s_t, gV_t, V_t2, F1_t, G_t = residual(trial, p_trial)
                    norm_t = measure(s_t, gV_t, V_t2, F1_t, G_t, p_trial)
                    if np.isfinite(norm_t) and norm_t < (1.0 - 1e-4 * step) * norm:
                        break
                    if phi0 is not None:
                        phi = merit(trial)
                        if np.isfinite(phi) and phi <= phi0 + 1e-4 * step * slope:
                            break
                    elif np.isfinite(norm_t) and (it == 0 or step < 1e-3):
                        break
                step *= 0.5
            if verbose:
                print(f"         paso {step:.3g} (q = {q:.3e})", flush=True)
            xf, p = trial, p_trial
        else:
            raise RuntimeError(f"La membrana no convergió en {max_iterations} iteraciones (residuo {norm:.2e}).")
        self.x = xf.reshape(-1, self.nd)
        self.p = float(p)
        self.iterations.append(it)

    def inflate(self, volumes, tol=1e-10, max_iterations=40, on_step=None):

        """solve_volume over the volumes in order. Returns the pressures (one per volume); on_step(membrane) after each."""

        pressures = []
        for V in volumes:
            pressures.append(self.solve_volume(V, tol, max_iterations))
            if on_step is not None:
                on_step(self)
        return np.array(pressures)

    # ----- contact with the mold -----

    def _candidates(self):
        held = self.fixed.reshape(-1, self.nd).all(axis=1)
        return ~held & ~self.stuck

    def penetration(self, mold):

        """Largest depth [m] of the free nodes beyond the mold wall (negative: the gap of the closest one)."""

        c = self._candidates()
        if not np.any(c):
            return -np.inf
        d, _ = mold.signed_distance(self.x[c])
        return float(np.max(-d))

    def _stick(self, mold, tol, V):

        """Project the free nodes within tol of the wall (or beyond it) onto it and hold them there. Returns the nodes."""

        c = np.flatnonzero(self._candidates())
        if not len(c):
            return c
        d, closest = mold.signed_distance(self.x[c])
        touch = d <= tol
        nodes = c[touch]
        if len(nodes):
            self.x[nodes] = closest[touch]
            self.fix(nodes)
            self.stuck[nodes] = True
            self.stuck_volume[nodes] = V
        return nodes

    def _state(self):
        return self.x.copy(), self.p

    def _restore(self, state):
        self.x, self.p = state[0].copy(), state[1]

    def inflate_into(self, mold, V_end, dV, tol=None, max_iterations=40, max_search=60, min_fraction=1.0 / 64.0, on_step=None):

        """Blow the membrane into `mold` (MoldProfile) from the current state up to the volume V_end in steps of at most dV, sticking the nodes
        where they touch the wall (contact located to `tol` [m], by default 1e-9 of the size of the mold). A step whose Newton solve fails is
        halved, down to min_fraction of dV; below that there is no equilibrium near the current one (a part of the wall past its pressure maximum
        would jump outwards: the necks of a tube held at both ends, for example) and it stops with an error. A hyperelastic wall has no time
        scale to follow such a jump; ViscoelasticMembrane.blow does. Stops early when no node is free. Returns the history: arrays of the
        volumes, the pressures and the number of stuck nodes after each accepted step."""

        tol = 1e-9 * mold.size if tol is None else float(tol)
        d0, _ = mold.signed_distance(self.x[self._candidates()])
        if np.any(d0 < -tol):
            raise ValueError("Hay nodos libres fuera del molde en el estado inicial.")
        volumes, pressures, counts = [], [], []
        V = self.volume()
        step = dV
        while V < V_end * (1.0 - 1e-12) and np.any(self._candidates()):
            below = self._state()
            g_lo, V_lo = self.penetration(mold), V
            V_hi = min(V + step, V_end)
            try:
                self.solve_volume(V_hi, max_iterations=max_iterations)
            except RuntimeError:
                self._restore(below)
                if step > min_fraction * dV:
                    step *= 0.5
                    continue
                raise RuntimeError(f"Sin equilibrio cerca de V = {V:.6g} (paso {step:.3g}): una parte de la pared pasa su máximo de presión y "
                                   "saltaría hacia fuera; una ley hiperelástica no puede seguir ese salto.") from None
            g_hi = self.penetration(mold)
            V_new = V_hi
            if g_hi > tol:                                                     # a contact inside the step: regula falsi (Illinois) for its volume

                def evaluate(Vm):
                    self._restore(below)
                    self.solve_volume(Vm, max_iterations=max_iterations)
                    return self.penetration(mold)

                V_new = _regula_falsi(evaluate, V_lo, g_lo, V_hi, g_hi, tol, max_search)
            self._stick(mold, tol, V_new)
            step = min(2.0 * step, dV)
            V = self.volume()
            volumes.append(V)
            pressures.append(self.p)
            counts.append(int(self.stuck.sum()))
            if on_step is not None:
                on_step(self)
        return np.array(volumes), np.array(pressures), np.array(counts)


def _regula_falsi(evaluate, a, ga, b, gb, tol, max_search):

    """The root of g in (a, b] with g(a) <= tol < g(b) by regula falsi (Illinois); evaluate(s) leaves the membrane solved at s and returns g(s).
    Returns s with |g(s)| <= tol (the membrane is left solved there)."""

    side = 0
    width = b - a
    for _ in range(max_search):
        s = b - gb * (b - a) / (gb - ga)
        s = min(max(s, a + 1e-6 * (b - a)), b - 1e-6 * (b - a))
        gs = evaluate(s)
        # located: to tol, or the bracket is a negligible part of the first one (a kink of the largest penetration, where it jumps from one
        # node or one facet of the mold to another; the small penetration left is projected away by the sticking)
        if abs(gs) <= tol or (b - a) < 1e-9 * width:
            return s
        if gs > 0:
            b, gb = s, gs
            if side == -1:
                ga *= 0.5
            side = -1
        else:
            a, ga = s, gs
            if side == 1:
                gb *= 0.5
            side = 1
    raise RuntimeError("No se localizó el contacto con el molde.")


# ----- controls of the inflation -----

class VolumeControl:

    """The enclosed volume is prescribed: V(x) - V = 0, the pressure its multiplier."""

    def __init__(self, V):
        self.V = float(V)

    def residual(self, V, p):
        return V - self.V

    def derivatives(self, V, p):
        return 1.0, 0.0

    def scale(self, V, p, V0):
        return max(abs(self.V), abs(V0))


class PressureControl:

    """The pressure is prescribed (gauge, [Pa])."""

    def __init__(self, p):
        self.p = float(p)


R_GAS = 8.314462618


class GasSupply:

    """Blow air from a line at the gauge pressure p_line [Pa] (a number or a function of t) through a restriction of conductance C
    [mol / (s Pa)] into the volume of the parison plus a dead volume V_dead [m3] (the blow pin, the line): an ideal gas at T_gas [C],

        (p + p_atm) (V + V_dead) = N R T,       dN/dt = C (p_line - p),

    p the gauge pressure on the wall. The amount N starts at that of the initial volume at the initial pressure (atmospheric by default)."""

    def __init__(self, p_line, C, T_gas=25.0, V_dead=0.0, p_atm=101325.0):
        self.p_line = p_line if callable(p_line) else (lambda t, v=float(p_line): v)
        self.C, self.T, self.V_dead, self.p_atm = float(C), float(T_gas) + 273.15, float(V_dead), float(p_atm)

    def moles(self, V, p):
        return (p + self.p_atm) * (V + self.V_dead) / (R_GAS * self.T)


class GasControl:

    """One backward Euler step of the gas of a GasSupply from N_n over dt to the time t."""

    def __init__(self, supply, N_n, dt, t):
        self.s, self.N_n, self.dt, self.t = supply, float(N_n), float(dt), float(t)

    def moles(self, p):
        return self.N_n + self.dt * self.s.C * (self.s.p_line(self.t) - p)

    def residual(self, V, p):
        s = self.s
        return (p + s.p_atm) * (V + s.V_dead) - R_GAS * s.T * self.moles(p)

    def derivatives(self, V, p):
        s = self.s
        return p + s.p_atm, V + s.V_dead + R_GAS * s.T * self.dt * s.C

    def scale(self, V, p, V0):
        s = self.s
        return max((abs(p) + s.p_atm) * (V + s.V_dead), 1e-300)


# ----- viscoelastic wall, time and heat (stage S3) -----

class ViscoelasticLaw:

    """Multimode differential viscoelastic melt for the membrane: modes of modulus G_m [Pa] and relaxation time lam_m [s], each upper-convected
    Maxwell (alpha_m = 0) or Giesekus (0 < alpha_m <= 1/2), plus a Newtonian solvent eta_s [Pa s]; the times and eta_s shifted by
    a_T = shift(T) (T in C, numpy and jax.numpy: Rheology.wlf_shift or arrhenius_shift, for example; None: isothermal). In the principal frame
    of the membrane (meridian, hoop, thickness: no shear in an axisymmetric membrane, so the conformation of each mode stays diagonal),
    with the stretch rates D_i = d ln(lambda_i)/dt,

        dc_i/dt = 2 D_i c_i - ((c_i - 1) + alpha (c_i - 1)^2) / (a_T lam),     sigma_i = sum_m G_m (c_mi - c_m3) + 2 a_T eta_s (D_i - D_3),

    i = 1, 2 (sigma_3 = 0: the pressure is eliminated). A time step with the stretch ratios r_i = lambda_i^(n+1) / lambda_i^n: the exact affine
    stretch b = r_i^2 c_i^n followed by backward Euler of the relaxation, a quadratic in e = c - 1 with its positive root (c stays positive for
    any step); D_i = ln(r_i) / dt. With lam -> infinity and eta_s = 0, c_i = lambda_i^2 and sigma_i = G (lambda_i^2 - lambda_3^2): neo-Hookean.
    Below T_noflow [C] (if given) a_T is `frozen` (1e12): the layer stops relaxing and flowing, a crude solidification (an Arrhenius or WLF
    shift alone does not freeze a semicrystalline melt; the crystallization kinetics are not coupled yet)."""

    def __init__(self, G, lam, eta_s=0.0, alpha=0.0, shift=None, T_noflow=None, frozen=1e12):
        self.T_noflow, self.frozen = (None if T_noflow is None else float(T_noflow)), float(frozen)
        self.G = np.atleast_1d(np.asarray(G, dtype=float))
        self.lam = np.broadcast_to(np.asarray(lam, dtype=float), self.G.shape).copy()
        self.alpha = np.broadcast_to(np.asarray(alpha, dtype=float), self.G.shape).copy()
        self.eta_s = float(eta_s)
        self.shift = shift
        self.modes = len(self.G)

    def a_T(self, T):
        T = np.asarray(T, dtype=float)
        a = np.ones_like(T) if self.shift is None else np.asarray(self.shift(T), dtype=float)
        return a if self.T_noflow is None else np.where(T < self.T_noflow, self.frozen, a)

    def update(self, c_n, r, dt, aT):

        """Conformation after the step: c_n (..., modes, 3), r (..., 3), aT (...)."""

        k = dt / (jnp.asarray(self.lam) * aT[..., None])                       # (..., modes)
        k3 = k[..., None]
        q = (r ** 2)[..., None, :] * c_n - 1.0                                 # affine stretch, minus 1
        a = jnp.asarray(self.alpha)[:, None]
        e = 2.0 * q / ((1.0 + k3) + jnp.sqrt((1.0 + k3) ** 2 + 4.0 * a * k3 * q))
        return 1.0 + e

    def stress(self, c, r, dt, aT):

        """Membrane stresses (..., 2) [Pa] of the conformations c (..., modes, 3) and the stretch ratios r (..., 3) of the step."""

        tau = jnp.sum(jnp.asarray(self.G)[:, None] * (c[..., :2] - c[..., 2:3]), axis=-2)
        D = jnp.log(r) / dt
        return tau + 2.0 * self.eta_s * aT[..., None] * (D[..., :2] - D[..., 2:3])


class WallThermal:

    """Heat through the wall: a column of `cells` equal layers at every node, from the inner face (cell 0, the blow air) to the outer one (the
    side that touches the mold). Lagrangian across the thickness: a layer keeps its material and its temperature when the wall thins, and its
    thickness is h / cells with h the current thickness of the node. Backward Euler per step,

        rho cp (h/m) dT_j/dt = k (T_j+1 - 2 T_j + T_j-1) / (h/m),

    with a conductance 1 / (1/h_face + (h/m)/(2k)) from each face cell to its fluid: the blow air (h_inside, T_inside), the outside air
    (h_outside, T_outside) where the node is free, and the mold (h_contact, T_mold) where it is stuck. The mold is at a fixed temperature here
    (its conduction, Source/Physics/Mold.py, is not coupled yet). No viscous heating.

    kinetics (a Crystallization.NakamuraHoffman): every cell carries its Nakamura time tau (d tau = K(T) dt, with the temperature at the start
    of the step) and its relative crystallinity X = 1 - exp(-tau^n); latent [J/kg] (the heat of fusion times the maximum crystallinity) is then
    released as rho latent dX/dt, a source at the start of the step (explicit: it lags one step). T in C, SI units."""

    def __init__(self, membrane, T0, rho, cp, k, cells=10, h_inside=20.0, T_inside=25.0, h_outside=10.0, T_outside=25.0, h_contact=2000.0,
                 T_mold=20.0, kinetics=None, latent=0.0):
        self.membrane = membrane
        self.cells = int(cells)
        self.T = np.broadcast_to(np.asarray(T0, dtype=float)[..., None] if np.ndim(T0) else float(T0), (membrane.n, self.cells)).copy()
        self.rho, self.cp, self.k = float(rho), float(cp), float(k)
        self.h_inside, self.T_inside, self.h_outside, self.T_outside = float(h_inside), float(T_inside), float(h_outside), float(T_outside)
        self.h_contact, self.T_mold = float(h_contact), float(T_mold)
        self.kinetics, self.latent = kinetics, float(latent)
        self.tau = np.zeros_like(self.T)
        self.X = None if kinetics is None else np.zeros_like(self.T)
        self.time = 0.0

    def step(self, dt, thickness=None, contact=None):

        """One backward Euler step of dt [s] with the current thickness at the nodes (default: the membrane's) and the nodes in contact with
        the mold (default: the stuck ones). Returns the heat flux into the mold at the nodes [W/m2] (0 where free)."""

        mb = self.membrane
        h = mb.thickness() if thickness is None else np.asarray(thickness, dtype=float)
        contact = mb.stuck if contact is None else np.asarray(contact, dtype=bool)
        m, n = self.cells, len(h)
        dz = h / m
        cap = self.rho * self.cp * dz / dt
        g = self.k / dz                                                        # between neighbouring cells
        U_in = 1.0 / (1.0 / self.h_inside + 0.5 * dz / self.k)
        h_out = np.where(contact, self.h_contact, self.h_outside)
        T_out = np.where(contact, self.T_mold, self.T_outside)
        U_out = 1.0 / (1.0 / h_out + 0.5 * dz / self.k)
        lower = np.repeat(-g[:, None], m, axis=1)
        upper = lower.copy()
        diag = np.repeat((cap + 2.0 * g)[:, None], m, axis=1)
        rhs = cap[:, None] * self.T
        if self.kinetics is not None:
            self.tau = self.tau + self.kinetics.rate(self.T) * dt
            X = self.kinetics.crystallinity(self.tau)
            rhs += self.rho * self.latent * dz[:, None] * (X - self.X) / dt
            self.X = X
        self.time += dt
        if m == 1:
            diag[:, 0] = cap + U_in + U_out
        else:
            diag[:, 0] = cap + g + U_in
            diag[:, -1] = cap + g + U_out
        rhs[:, 0] += U_in * self.T_inside
        rhs[:, -1] += U_out * T_out
        lower[:, 0] = 0.0
        upper[:, -1] = 0.0
        # Thomas algorithm, vectorized over the nodes
        c = np.zeros((n, m))
        d = np.zeros((n, m))
        c[:, 0] = upper[:, 0] / diag[:, 0]
        d[:, 0] = rhs[:, 0] / diag[:, 0]
        for j in range(1, m):
            den = diag[:, j] - lower[:, j] * c[:, j - 1]
            c[:, j] = upper[:, j] / den
            d[:, j] = (rhs[:, j] - lower[:, j] * d[:, j - 1]) / den
        T = np.zeros((n, m))
        T[:, -1] = d[:, -1]
        for j in range(m - 2, -1, -1):
            T[:, j] = d[:, j] - c[:, j] * T[:, j + 1]
        self.T = T
        return np.where(contact, U_out * (T[:, -1] - self.T_mold), 0.0)

    def mean(self):
        return self.T.mean(axis=1)

    def at_gauss(self, layers):

        """Temperatures of the layers at the Gauss points, (nel, ng, layers): the columns interpolated along the meridian; one layer: the mean."""

        mb = self.membrane
        T = self.T if layers == self.cells else self.T.mean(axis=1, keepdims=True)
        if layers not in (1, self.cells):
            raise ValueError("Las capas de la membrana deben ser 1 o las celdas de la columna térmica.")
        return np.einsum('gk,ekl->egl', mb.N, T[mb.conn])


class ViscoelasticMembrane(AxisymmetricMembrane):

    """The membrane of AxisymmetricMembrane with a ViscoelasticLaw, marched in time (blow). Every Gauss point carries `layers` layers across the
    thickness, each with its conformation (and, with a WallThermal of as many cells, its temperature); the wall stress is their mean. The internal
    forces of a step are f = integral of H (sigma_1 / lambda_1 dlambda_1/dx + sigma_2 / lambda_2 dlambda_2/dx) weight dS (the virtual work of the
    Cauchy stresses), their tangent by automatic differentiation through the update of the conformation. wrinkle=eps [Pa]: a membrane cannot
    carry compression; each wall stress s is replaced by (s + sqrt(s^2 + eps^2))/2 - eps/2 (s where s >> eps, about 0 where s << -eps, smooth
    for Newton), a simple tension field for the melt (the conformation goes on with the kinematics; stresses() keeps the unrelaxed ones)."""

    conservative = False

    def __init__(self, R, Z, conn, H, law, layers=1, quadrature=None, plane=False, sign=None, wrinkle=None):
        self.layers = int(layers)
        self.wrinkle = None if wrinkle is None else float(wrinkle)
        super().__init__(R, Z, conn, H, law, quadrature, plane, sign)
        nel, ng = len(self.conn), len(self.w)
        self.c = np.ones((nel, ng, self.layers, law.modes, 3))                 # conformations at the start of the step
        self.lam_n = np.ones((nel, ng, 2))                                      # stretches at the start of the step
        self.aT = np.ones((nel, ng, self.layers))
        self.sigma = np.zeros((nel, ng, 2))
        self.t = 0.0
        self.dt = None
        self.stuck_time = np.full(self.n, np.nan)
        self.thermal = None

    def _build(self):
        super()._build()
        N, dN, w, law = jnp.asarray(self.N), jnp.asarray(self.dN), jnp.asarray(self.w), self.law
        stretches, weight = self._stretches_fn, self._weight_fn

        def lam_fn(xf, Xe):
            l1, l2, _ = stretches(xf.reshape(-1, 2), Xe)
            return jnp.stack([l1, l2])                                          # (2, ng)

        def step(xf, Xe, c_n, lam_n, aT, dt):
            lam = lam_fn(xf, Xe)
            r = lam.T / lam_n                                                   # (ng, 2)
            r = jnp.concatenate([r, 1.0 / (r[:, :1] * r[:, 1:2])], axis=1)      # (ng, 3)
            r = jnp.broadcast_to(r[:, None, :], aT.shape + (3,))                # (ng, layers, 3)
            c = law.update(c_n, r, dt, aT)
            return lam, c, jnp.mean(law.stress(c, r, dt, aT), axis=1)

        eps = self.wrinkle

        def force(xf, Xe, He, c_n, lam_n, aT, dt):
            lam, _, s = step(xf, Xe, c_n, lam_n, aT, dt)
            if eps is not None:                                                 # wrinkles: no compression, smoothly
                s = 0.5 * (s + jnp.sqrt(s * s + eps * eps)) - 0.5 * eps
            J = jax.jacfwd(lam_fn)(xf, Xe)                                      # (2, ng, ndof)
            LX = jnp.sqrt(jnp.sum((dN @ Xe) ** 2, axis=1))
            coef = w * weight(Xe) * (N @ He) * LX
            return jnp.einsum('gi,igk->k', coef[:, None] * s / lam.T, J)

        axes = (0, 0, 0, 0, 0, 0, None)
        self._vforce = jax.jit(jax.vmap(force, in_axes=axes))
        self._vtangent = jax.jit(jax.vmap(jax.jacfwd(force), in_axes=axes))
        self._vstep = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, 0, 0, None)))

    def _args(self, xf):
        return (self._elements(xf.reshape(-1, self.nd)), self.X[self.conn], self.H[self.conn], self.c, self.lam_n, self.aT, self.dt)

    def _internal(self, xf):
        fe = np.asarray(self._vforce(*self._args(xf)))
        return self._vector(fe), self._vector(np.abs(fe))

    def _internal_elements(self, xf):
        return np.asarray(self._vtangent(*self._args(xf)))

    def stresses(self, x=None):

        """Wall stresses (meridian, hoop) at the Gauss points [Pa] at the end of the last step (the mean over the layers)."""

        return self.sigma[..., 0].copy(), self.sigma[..., 1].copy()

    def _state(self):
        return self.x.copy(), self.p

    def _sync(self):

        """The stretches of the start of the step from the current positions (after a small projection onto the mold), the melt unchanged."""

        l1, l2, _ = self.stretches()
        self.lam_n = np.stack([l1, l2], axis=-1)

    def _accept(self):
        xe = self._elements(self.x)
        lam, c, s = self._vstep(xe, self.X[self.conn], self.c, self.lam_n, self.aT, self.dt)
        self.lam_n = np.asarray(lam).transpose(0, 2, 1).copy()
        self.c, self.sigma = np.asarray(c).copy(), np.asarray(s).copy()

    def prescribe(self, nodes, path):

        """Move nodes along path(t) -> positions (k, nd) during blow (held: their positions at the end of every step come from the path). For
        the closing of the mold: the bottom end of the parison taken to the seam of the pinch."""

        nodes = np.atleast_1d(np.asarray(nodes, dtype=int))
        self.fix(nodes)
        if not hasattr(self, 'paths'):
            self.paths = []
        self.paths.append((nodes, path))

    def _solve_step(self, t, dt, control_of, max_iterations, newton_tol):
        self.dt = float(dt)
        self.x_n = self.x.copy()                                               # the start of the step (Membrane3D._valid)
        for nodes, path in getattr(self, 'paths', []):
            self.x[nodes] = np.asarray(path(t), dtype=float).reshape(len(nodes), -1)
        self._newton(control_of(t, dt), newton_tol, max_iterations)

    def blow(self, t_end, dt, pressure=None, volume=None, gas=None, mold=None, thermal=None, tol=None, max_iterations=40, max_search=60,
             min_fraction=1.0 / 256.0, newton_tol=1e-8, contact_band=1e-5, on_step=None):

        """March from self.t to t_end in steps of at most dt [s], driven by exactly one of: pressure(t) [Pa, gauge], volume(t) [m3] or a
        GasSupply. With a mold, the nodes that reach it stick there, the time of each contact located by regula falsi on the step (from the
        state at the start of the step). A free node closer to the wall than contact_band times the size of the mold at the start of a step
        is stuck there (a node that creeps towards the wall would otherwise call for steps so short that the viscous matrix, eta / dt, stalls
        Newton at round-off); the reference state of the melt follows that small projection (_sync). With a WallThermal (whose `cells` equal the layers, or one layer), the heat is marched after each step
        with the thickness and contacts of its end, and the shift factors of the next step come from its temperatures (sequential coupling).
        once no node is free it goes on cooling (and relaxing the stresses in place) up to t_end, which gives the time to eject.
        A step whose Newton solve fails is halved down to min_fraction of dt. newton_tol: the relative residual of each step (far below the
        error of the time step, which is of first order). Returns the history: times, volumes, pressures, stuck nodes."""

        if sum(v is not None for v in (pressure, volume, gas)) != 1:
            raise ValueError("Indique una sola de pressure, volume o gas.")
        if mold is not None:
            tol = 1e-9 * mold.size if tol is None else float(tol)
            d0, _ = mold.signed_distance(self.x[self._candidates()])
            if np.any(d0 < -tol):
                raise ValueError("Hay nodos libres fuera del molde en el estado inicial.")
        self.thermal = thermal
        if gas is not None and not hasattr(self, 'gas_N'):
            self.gas_N = gas.moles(self.volume(), self.p)

        def control_of(t, step):
            if pressure is not None:
                return PressureControl(pressure(t))
            if volume is not None:
                return VolumeControl(volume(t))
            return GasControl(gas, self.gas_N, step, t)

        if thermal is not None:
            self.aT = self.law.a_T(thermal.at_gauss(self.layers))
        times, volumes, pressures, counts = [], [], [], []
        step = dt
        while self.t < t_end * (1.0 - 1e-12) and (np.any(~self.fixed) or thermal is not None):
            if mold is not None and np.any(self._candidates()):
                near = self._stick(mold, max(tol, contact_band * mold.size), self.volume())
                if len(near):
                    self.stuck_time[near] = self.t
                    self._sync()
            tau = min(step, t_end - self.t)
            if not np.any(~self.fixed):                                        # all of the wall on the mold: it cools (and relaxes) in place
                if thermal is None:                                            # (the band may have stuck the last free nodes)
                    break
                self.dt = tau
                self._accept()
                self.t += tau
                thermal.step(tau)
                self.aT = self.law.a_T(thermal.at_gauss(self.layers))
                times.append(self.t)
                volumes.append(self.volume())
                pressures.append(self.p)
                counts.append(int(self.stuck.sum()))
                if on_step is not None:
                    on_step(self)
                continue
            start = self._state()
            try:
                self._solve_step(self.t + tau, tau, control_of, max_iterations, newton_tol)
            except RuntimeError:
                self._restore(start)
                if step > min_fraction * dt:
                    step *= 0.5
                    continue
                raise
            if mold is not None:
                g_hi = self.penetration(mold)
                if g_hi > tol:
                    self._restore(start)
                    g_lo = self.penetration(mold)

                    def evaluate(s):
                        self._restore(start)
                        self._solve_step(self.t + s, s, control_of, max_iterations, newton_tol)
                        return self.penetration(mold)

                    tau = _regula_falsi(evaluate, 0.0, g_lo, tau, g_hi, tol, max_search)
            if gas is not None:
                self.gas_N = GasControl(gas, self.gas_N, tau, self.t + tau).moles(self.p)
            self.t += tau
            if mold is not None:                                               # before the update: the stored state is that of the
                new = self._stick(mold, tol, self.volume())                    # projected nodes, so the next step sees no jump
                self.stuck_time[new] = self.t
            self._accept()
            if thermal is not None:
                thermal.step(tau)
                self.aT = self.law.a_T(thermal.at_gauss(self.layers))
            step = min(2.0 * step, dt)
            times.append(self.t)
            volumes.append(self.volume())
            pressures.append(self.p)
            counts.append(int(self.stuck.sum()))
            if on_step is not None:
                on_step(self)
        return np.array(times), np.array(volumes), np.array(pressures), np.array(counts)

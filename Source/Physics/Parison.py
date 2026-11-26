# The parison of extrusion blow molding while it hangs from the die (stage S4 of docs/PLAN_SOPLADO.md): extrusion with a programmed die gap,
# swell at the lips, sag under its own weight, and the hand-over to the membrane that is blown (Source/Physics/Membrane.py).
#
# A thin tube in a Lagrangian description along its axis: the material leaves the die in slices, one per time step, each with its reference
# section after the swell, A0 = 2 pi r0 h0 (r0 = B_r R_die the mean radius, h0 = B_h gap(t) the thickness; B_r and B_h the swells of the mean
# radius and of the thickness, from AnnularFreeSurface or measured), and its volume Q(t) dt. A slice carries the weight of everything that
# left the die before it (below it) plus half its own, F = rho g V_below, so its axial stress is sigma = F / A with A = A0 / lambda: uniaxial
# extension of an incompressible tube, whose radius and thickness both shrink by lambda^(-1/2) (no stress across the wall nor around it).
# The melt is a ViscoelasticLaw (Membrane.py) in the principal frame (axial, hoop, thickness), stretch ratios (r, r^-1/2, r^-1/2) over a step;
# every step solves, slice by slice, sigma_axial(r) = F lambda_n r / A0 for r (Newton on ln r, vectorized). A Newtonian melt of viscosity eta
# (ViscoelasticLaw with eta_s = eta and no modulus) gives the exact sag of a slice under its constant load F:
#
#     d lambda / dt = lambda^2 F / (3 eta A0)   ->   lambda(t) = 1 / (1 - F (t - t_0) / (3 eta A0)),
#
# the Trouton viscosity 3 eta, and the parison breaks (lambda -> infinity) where F (t - t_0) reaches 3 eta A0. Temperature: the shift a_T of
# the law at T(age) (a function of the time since the slice left the die; constant by default). The die is at z = 0 and the parison hangs
# towards -z; the swell is taken as instantaneous at the lips, the sag of the swelling region is left out. SI units.

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Physics.Membrane import ViscoelasticMembrane, meridian


class Parison:

    """Extrusion of a parison from a die of mean radius R_die [m] with the gap `gap` [m] (a number or a function of t: the programming of the
    wall thickness) at the volumetric flow rate Q [m3/s] (a number or a function of t), swells (B_r, B_h), melt density rho [kg/m3] and
    ViscoelasticLaw `law`; T_of_age(age) [C] for its shift factor. extrude(t_end, dt) advances; state at the end in the arrays of the slices."""

    def __init__(self, R_die, gap, Q, law, rho, swell=(1.0, 1.0), g=9.81, T_of_age=None):
        self.R_die = float(R_die)
        self.gap = gap if callable(gap) else (lambda t, v=float(gap): v)
        self.Q = Q if callable(Q) else (lambda t, v=float(Q): v)
        self.law, self.rho, self.g = law, float(rho), float(g)
        self.B_r, self.B_h = float(swell[0]), float(swell[1])
        self.T_of_age = T_of_age
        self.t = 0.0
        m = law.modes
        self.born = np.zeros(0)                    # time at which each slice left the die (oldest first: the bottom)
        self.A0 = np.zeros(0)                      # reference section after the swell [m2]
        self.r0 = np.zeros(0)                      # reference mean radius [m]
        self.h0 = np.zeros(0)                      # reference thickness [m]
        self.vol = np.zeros(0)                     # volume of each slice [m3]
        self.lam = np.zeros(0)                     # axial stretch since it left the die
        self.c = np.zeros((0, m, 3))               # conformation of each mode (axial, hoop, thickness)
        self._compile()

    def _compile(self):
        law = self.law

        def residual(lnr, c_n, aT, lam_n, load, dt):
            r = jnp.exp(lnr)
            rv = jnp.stack([r, r ** -0.5, r ** -0.5])
            c = law.update(c_n, rv, dt, aT)
            sigma = law.stress(c, rv, dt, aT)[0]
            return sigma - load * lam_n * r                                    # load = F / A0

        self._res = jax.jit(jax.vmap(residual, in_axes=(0, 0, 0, 0, 0, None)))
        self._dres = jax.jit(jax.vmap(jax.grad(residual), in_axes=(0, 0, 0, 0, 0, None)))
        self._upd = jax.jit(jax.vmap(lambda lnr, c_n, aT, dt: law.update(c_n, jnp.stack([jnp.exp(lnr), jnp.exp(-0.5 * lnr), jnp.exp(-0.5 * lnr)]),
                                                                          dt, aT), in_axes=(0, 0, 0, None)))

    # ----- state -----

    def length(self):

        """Length of the parison along its wall (the material length, the sum of the slices) [m]."""

        return float(np.sum(self.vol / self.A0 * self.lam))

    def radius(self):
        return self.r0 * self.lam ** -0.5

    def thickness(self):
        return self.h0 * self.lam ** -0.5

    def _profile(self):

        """Arc length s from the bottom end and height z of the bottom end, the slice centres and the die, with the radius there: the slices
        have their length along the wall, so dz = sqrt(ds^2 - dr^2) between neighbouring centres (the radius is that of the end slices at the
        two ends). The die is at z = 0."""

        dl = self.vol / self.A0 * self.lam
        r = self.radius()
        s = np.concatenate([[0.0], np.cumsum(dl) - 0.5 * dl, [np.sum(dl)]])
        rs = np.concatenate([[r[0]], r, [r[-1]]])
        dz = np.sqrt(np.maximum(np.diff(s) ** 2 - np.diff(rs) ** 2, 0.0))
        z = np.concatenate([[0.0], np.cumsum(dz)])
        return s, z - z[-1], rs

    def z(self):

        """Height of the centre of every slice (oldest first), the die at z = 0 and the parison towards -z."""

        return self._profile()[1][1:-1]

    def height(self):

        """How far the parison hangs below the die [m] (vertical; length() is along the wall)."""

        return float(-self._profile()[1][0])

    def volume(self):
        return float(np.sum(self.vol))

    def loads(self):

        """Axial force on every slice [N]: the weight of the older ones and half its own."""

        V_below = np.cumsum(self.vol) - 0.5 * self.vol
        return self.rho * self.g * V_below

    # ----- march -----

    def extrude(self, t_end, dt, tol=1e-12, max_iterations=50):

        """Advance to t_end in steps of dt: the slices already out sag over the step (backward Euler of the law), then a new slice leaves the
        die with the flow of the step (the gap and Q at the middle of the step)."""

        while self.t < t_end * (1.0 - 1e-12):
            tau = min(dt, t_end - self.t)
            if len(self.vol):
                self._sag(tau, tol, max_iterations)
            tm = self.t + 0.5 * tau
            h0 = self.B_h * self.gap(tm)
            r0 = self.B_r * self.R_die
            A0 = 2.0 * np.pi * r0 * h0
            # the new slice: its centre left the die at the middle of the step, so it has sagged for half a step under half its weight; leave it
            self.born = np.append(self.born, tm)
            self.r0, self.h0, self.A0 = np.append(self.r0, r0), np.append(self.h0, h0), np.append(self.A0, A0)
            self.vol = np.append(self.vol, self.Q(tm) * tau)
            self.lam = np.append(self.lam, 1.0)
            self.c = np.concatenate([self.c, np.ones((1, self.law.modes, 3))])
            self.t += tau
        return self

    def _sag(self, dt, tol, max_iterations):
        n = len(self.lam)
        cap = 1 << max(int(np.ceil(np.log2(n))), 4)                            # padded to a power of 2: few shapes for jit
        pad = cap - n
        age = self.t + dt - self.born
        aT = np.ones(n) if self.T_of_age is None else self.law.a_T(np.asarray(self.T_of_age(age), dtype=float))
        load = np.concatenate([self.loads() / self.A0, np.zeros(pad)])        # padded slices carry nothing: r = 1
        aT = np.concatenate([aT, np.ones(pad)])
        lam = np.concatenate([self.lam, np.ones(pad)])
        c = np.concatenate([self.c, np.ones((pad,) + self.c.shape[1:])])
        lnr = np.zeros(cap)
        for _ in range(max_iterations):
            f = np.asarray(self._res(lnr, c, aT, lam, load, dt))
            df = np.asarray(self._dres(lnr, c, aT, lam, load, dt))
            step = -f / df
            lnr += step
            if not np.all(np.isfinite(lnr)):
                break
            if np.max(np.abs(step)) < tol:
                break
        else:
            raise RuntimeError("El descuelgue del parison no convergió: alguna rebanada se rompe (lambda -> infinito).")
        if not np.all(np.isfinite(lnr)):
            raise RuntimeError("El descuelgue del parison no convergió: alguna rebanada se rompe (lambda -> infinito).")
        self.c = np.asarray(self._upd(lnr, c, aT, dt))[:n]
        self.lam = self.lam * np.exp(lnr[:n])

    # ----- hand-over to the membrane -----

    def to_membrane(self, n, order=2, law=None, layers=1, bottom=None, **kwargs):

        """A ViscoelasticMembrane on the parison as it hangs now: the meridian from the bottom end (oldest material) up to the die, n elements
        of equal length along the wall, mean radius and thickness interpolated from the slices, and the conformation of every Gauss point
        (axial -> meridian, hoop, thickness) from the slice it falls in, so the melt remembers the sag. mb.parison_time: the time at which the
        material of each node left the die (to correct the programming of the gap). The reference of the membrane is this state (stretches 1).
        bottom: the height [m] (below the die, negative) where the mold pinches the parison; what hangs below is the flash and is left out
        (default: the whole parison). Returns the membrane; hold its ends (the pinch at the bottom, the blow pin at the die) with fix."""

        s_k, z_k, r_k = self._profile()
        h = self.thickness()
        h_k = np.concatenate([[h[0]], h, [h[-1]]])
        dl = self.vol / self.A0 * self.lam
        s_start = 0.0
        if bottom is not None:
            if bottom < z_k[0]:
                raise ValueError("El parison no llega a la altura del pellizco.")
            s_start = float(np.interp(bottom, z_k, s_k))
        s_nodes = np.linspace(s_start, s_k[-1], order * n + 1)                # equal lengths along the wall
        R = np.interp(s_nodes, s_k, r_k)
        H = np.interp(s_nodes, s_k, h_k)
        Z = np.interp(s_nodes, s_k, z_k)
        Rm, Zm, conn = meridian(np.column_stack([R, Z]), order)
        mb = ViscoelasticMembrane(Rm, Zm, conn, H, self.law if law is None else law, layers=layers, **kwargs)
        # conformation at the Gauss points: the slice that contains each one
        sg = np.einsum('gk,ek->eg', mb.N, s_nodes[conn])                       # arc length of the Gauss points
        k = np.clip(np.searchsorted(np.cumsum(dl), sg), 0, len(dl) - 1)
        c = self.c[k]                                                          # (nel, ng, modes, 3)
        mb.c = np.broadcast_to(c[:, :, None], mb.c.shape).copy()
        mb.parison_time = np.interp(s_nodes, np.cumsum(dl) - 0.5 * dl, self.born)   # when the material of every node left the die
        return mb

    def to_membrane3d(self, n, n_theta, order=2, theta0=0.0, theta1=2.0 * np.pi, law=None, layers=1, bottom=None, **kwargs):

        """The same hand-over as to_membrane, revolved into a Membrane3D: the meridian (n elements along the wall) turned from theta0 to theta1
        in n_theta elements (Source/Pre_processing/MembraneMesh.py revolve; a sector needs its symmetry planes held). The thickness of every
        node and the conformation of every Gauss point come from the slices (axial along the meridian, hoop around, thickness), so the melt
        remembers the sag; mb.parison_time as in to_membrane. Hold the pinch and the blow pin with fix_where."""

        from Source.Physics.Membrane3D import Membrane3D
        from Source.Pre_processing.MembraneMesh import revolve

        flat = self.to_membrane(n, order, law=law, layers=layers, bottom=bottom)
        R, Z, H = flat.X[:, 0], flat.X[:, 1], flat.H
        X, T = revolve(R, Z, n_theta, order, theta0, theta1)
        m = X.shape[0] // len(R)
        mb = Membrane3D(X, T, np.repeat(H, m), self.law if law is None else law, layers=layers, **kwargs)
        mb.parison_time = np.repeat(flat.parison_time, m)
        # conformation at the Gauss points from the slice at the arc length of each one
        dl = self.vol / self.A0 * self.lam
        s_k, z_k, _ = self._profile()
        s0 = 0.0 if bottom is None else float(np.interp(bottom, z_k, s_k))
        s_nodes = np.repeat(np.linspace(s0, s_k[-1], order * n + 1), m)
        sg = np.einsum('gk,ek->eg', mb.N, s_nodes[mb.conn])
        k = np.clip(np.searchsorted(np.cumsum(dl), sg), 0, len(dl) - 1)
        c = self.c[k][:, :, None]                                             # (nel, ng, 1, modes, 3): axial, hoop, thickness
        pg = np.einsum('gk,ekd->egd', mb.N, X[mb.conn])
        hoop = np.stack([-pg[..., 1], pg[..., 0], np.zeros_like(pg[..., 0])], axis=-1)
        hoop /= np.linalg.norm(hoop, axis=-1)[..., None]
        axial = np.cross(hoop, mb.n_ref)                                      # tangent, orthogonal to the hoop direction
        axial /= np.linalg.norm(axial, axis=-1)[..., None]
        mb.set_conformation(c, axial)
        return mb

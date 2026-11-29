# Viscoelastic flow: polymer modes on top of the flow physics (Oldroyd-B, Giesekus, Phan-Thien-Tanner), on Taylor-Hood elements.
#
#     sigma = -p I + 2 mu_s eps(u) + sum_m tau_m,     tau_m = (mu_m / lam_m) (c_m - I)
#     dc/dt + u . grad c = L c + c L^T + f(c),     L_ab = du_a / dx_b
#
# with mu_s the viscosity of the flow physics (the solvent) and, with E = c - I and alpha the parameter of the mode:
#
#     'giesekus'     f = -(E + alpha E^2) / lam                      alpha = 0 is Oldroyd-B; 0 < alpha <= 1/2
#     'ptt-linear'   f = -(1 + alpha tr E) E / lam                   alpha (epsilon) of order 0.01 to 0.5
#     'ptt-exp'      f = -exp(alpha tr E) E / lam
#
# tr E is that of the 3D tensor: the out-of-plane component is 1 in plane flow and c_t in axisymmetric flow.
#
# The unknown of each mode is the symmetric square root of the conformation, c = b b (Balci, Thomases, Renardy & Doering
# 2011), which keeps c positive definite without eigenvalues, so it stays differentiable at rest (c = I):
#
#     db/dt + u . grad b = L b + b a + (1/2) f(c) b^-1,   a = (b L^T - L b) / tr(b)
#
# a is the antisymmetric matrix that keeps b symmetric (a closed form in the plane). Axisymmetric: the (r, z) block is the
# same, and the hoop component is db_t/dt + u . grad b_t = (u_r / r) b_t + (1/2) f(c_t) / b_t.
# In 3D (6 components xx, xy, xz, yy, yz, zz) a = [w]x solves b a + a b = b L^T - L b; with the identity b [w]x + [w]x b =
# [(tr b I - b) w]x it is the 3 x 3 system (tr b I - b) w = axial(b L^T - L b), whose matrix has the eigenvalues l_i + l_j > 0. A plane
# flow (b_zz = 1, b_xz = b_yz = 0) gives back w_z = (b L^T - L b)_yx / (b_xx + b_yy), the closed form of the plane.
#
# b is equal to a linear function in each element (System.restrict_to_linear_subspace), with SUPG on its equation:
#
#     R_b = integral (N + tau_s u . grad N) (u . grad b - rhs(b, L)) + tau_s (u . grad N) db/dt [+ M db/dt, by the solver]
#     R_u += integral tau : grad v  [+ integral (tau_tt / r) v_r, axisymmetric]
#
# Without a solvent the momentum equation loses its elliptic term. DEVSS-G (setDEVSS) restores it consistently: a continuous
# projection G of the velocity gradient, linear in each element, replaces grad u in the equation of b, and
#
#     integral psi : (G - grad u) = 0,      R_u += integral mu_a (grad u + grad u^T - G - G^T) : grad v
#
# The added term vanishes as G -> grad u, so it does not change the solution in the limit of a fine mesh.
#
# At high Wi the equation of b has no diffusion and sharp layers form next to a reentrant corner. setDiffusion adds a small
# artificial one (Sureshkumar & Beris 1995), R_b += integral kappa grad N . grad b, with kappa = c h^2 (1 / lam + gamma_dot) frozen in each
# iteration: it scales with the mesh, so it vanishes at second order. It changes the solution, so it is better kept to where it is
# needed (a function of the coordinates, 1 near the corner and 0 away from it): check it against c = 0 where possible.
#
# An indefinite b also squares to a conformation, and it is a spurious solution: the solvers reject any state whose b is not
# positive definite (System.require_admissible). Checking the nodes is enough: the cone is convex and b is linear in an element.
#
# Non-isothermal flow (setTemperatureShift, setViscousHeating), by time-temperature superposition: lam(T) = a_T(T) lam and
# mu(T) = a_T(T) mu, so the modulus G = mu / lam and the stress G (c - I) of a given b do not change; only the relaxation of the
# equation of b does. T is an input of the law, and the tangent has d/dT. The heating is fraction * tau : grad u [+ tau_tt u_r / r]
# into the temperature: fraction = 1 when the elasticity is entropic (all the work of the polymer stress becomes heat, Peters &
# Baaijens 1997), 0 when the stored part is energy and not heat. The solvent has its own heating, flow.setViscousHeating, and its
# own viscosity law in T.
#
# The equation of b is hyperbolic: it takes values only at the inflow (addBC_InflowEdges). Its tangent is automatic, with
# tau_s frozen. An outlet of the flow physics fixes the total normal traction; addBC_OutletEdges of this physics takes the
# polymer stress out of it, so that the given pressure is the pressure of a developed flow.

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Physics.Physics import physics
from Source.Physics.Rheology import ViscosityLaw
from Source.Primals.Vector import vectorField
from Source.Simulation.PointwiseLaw import PointwiseLaw, cached_law
from Source.Simulation.System import GradientLawTerm
import Source.Simulation.Operators as ops
from Source.enums import ShapeFunctionType


def _plane(b):
    return jnp.array([[b[0], b[1]], [b[1], b[2]]])


_SYM3 = ((0, 1, 2), (1, 3, 4), (2, 4, 5))         # the 3 x 3 symmetric matrix of the 6 components xx, xy, xz, yy, yz, zz
REST = {3: np.array([1.0, 0.0, 1.0]), 4: np.array([1.0, 0.0, 1.0, 1.0]), 6: np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])}


def _matrix(b):

    """The (plane, or 3D) symmetric matrix of the components of b: 2 x 2 for 3 or 4 components, 3 x 3 for 6."""

    if b.shape[0] == 6:
        return jnp.stack([jnp.stack([b[i] for i in row]) for row in _SYM3])
    return _plane(b)


def _components(M):

    """The 6 components of the symmetric part of a 3 x 3 matrix."""

    return jnp.array([M[0, 0], 0.5 * (M[0, 1] + M[1, 0]), 0.5 * (M[0, 2] + M[2, 0]), M[1, 1], 0.5 * (M[1, 2] + M[2, 1]), M[2, 2]])


def nodal_matrices(b):

    """b (..., nc) as numpy matrices (..., d, d): 2 x 2 (the plane block) for 3 or 4 components, 3 x 3 for 6."""

    b = np.asarray(b, dtype=float)
    if b.shape[-1] == 6:
        return b[..., np.array(_SYM3)]
    return np.stack([np.stack([b[..., 0], b[..., 1]], axis=-1), np.stack([b[..., 1], b[..., 2]], axis=-1)], axis=-2)


def _conformation_rate_3d(b, L, lam, alpha, constitutive):

    B = _matrix(b)
    I = jnp.eye(3)
    S = B @ L.T - L @ B                                                   # antisymmetric
    w = jnp.linalg.solve(jnp.trace(B) * I - B, jnp.array([S[2, 1], S[0, 2], S[1, 0]]))
    a = jnp.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    E = B @ B - I
    if constitutive == 'giesekus':
        relaxation = E + alpha * E @ E
    else:
        relaxation = _ptt_factor(jnp.trace(E), alpha, constitutive) * E
    rate = L @ B + B @ a - 0.5 / lam * relaxation @ jnp.linalg.inv(B)
    return _components(rate)


CONSTITUTIVE = ('giesekus', 'ptt-linear', 'ptt-exp')


def _ptt_factor(trace, alpha, constitutive):
    return 1.0 + alpha * trace if constitutive == 'ptt-linear' else jnp.exp(alpha * trace)


def conformation_rate(b, L, hoop, lam, alpha, constitutive='giesekus'):

    """The right-hand side of the equation of b: (xx, xy, yy) plus (tt) if b has four components, L 2 x 2 and hoop = u_r / r; in 3D
    (6 components) L is 3 x 3 and hoop is not used."""

    if b.shape[0] == 6:
        return _conformation_rate_3d(b, L, lam, alpha, constitutive)

    B = _plane(b)
    I = jnp.eye(2)
    det = b[0] * b[2] - b[1] * b[1]
    inverse = jnp.array([[b[2], -b[1]], [-b[1], b[0]]]) / det

    a = (B @ L.T - L @ B) / (b[0] + b[2])
    E = B @ B - I
    e = b[3] * b[3] - 1.0 if b.shape[0] == 4 else 0.0

    if constitutive == 'giesekus':
        relaxation, relaxation_t = E + alpha * E @ E, e + alpha * e * e
    else:
        factor = _ptt_factor(E[0, 0] + E[1, 1] + e, alpha, constitutive)
        relaxation, relaxation_t = factor * E, factor * e

    rate = L @ B + B @ a - 0.5 / lam * relaxation @ inverse
    plane = jnp.array([rate[0, 0], 0.5 * (rate[0, 1] + rate[1, 0]), rate[1, 1]])

    if b.shape[0] == 3:
        return plane

    return jnp.concatenate([plane, jnp.array([hoop * b[3] - 0.5 / lam * relaxation_t / b[3]])])


def conformation_law(mu, lam, alpha, nc, devss=False, constitutive='giesekus', shift=None, heating=0.0, ale=False):

    """Pointwise law of a mode for GradientLawTerm.

    Inputs: b (nc), grad b (nc x d), u (d), grad u (d^2), with DEVSS-G also G (d^2) and grad G (d^3), with a temperature shift (or
    heating) T (1) and grad T (d), then the data at the Gauss points: tau_s, db/dt (nc), r, kappa, a given source s (nc). Outputs: for b
    a source (nc) and a flux (nc x d), for u a source (d) and a flux (d^2), with heating for T a source (1) and a flux (d).
    d = 3 for nc = 6 (3D), 2 otherwise. shift: a_T(T) multiplying lam; heating: the fraction of tau : grad u that goes into T.
    ale: the data end with the velocity of the mesh w (d): b is carried at u - w (the hoop strain and the heating keep the velocity of the fluid).
    """

    d = 3 if nc == 6 else 2
    thermal = shift is not None or heating
    i_u = nc + nc * d                       # u
    i_L = i_u + d                           # grad u
    i_G = i_L + d * d                       # G (DEVSS-G)
    T_at = i_G + ((d * d + d ** 3) if devss else 0)
    data = T_at + ((1 + d) if thermal else 0)

    def law(w):
        b, grad_b = w[:nc], w[nc:i_u].reshape(nc, d)
        u, L = w[i_u:i_L], w[i_L:i_G].reshape(d, d)
        if devss:
            L = w[i_G:i_G + d * d].reshape(d, d)
        tau_s, b_t, r, kappa = w[data], w[data + 1:data + 1 + nc], w[data + 1 + nc], w[data + 2 + nc]
        source = w[data + 3 + nc:data + 3 + 2 * nc]
        lam_T = lam * shift(w[T_at]) if shift is not None else lam

        carrier = u - w[data + 3 + 2 * nc:data + 3 + 2 * nc + d] if ale else u
        residual = grad_b @ carrier - conformation_rate(b, L, u[0] / r, lam_T, alpha, constitutive) - source
        supg = tau_s * jnp.outer(residual + b_t, carrier) + kappa * grad_b

        B = _matrix(b)
        stress = mu / lam * (B @ B - jnp.eye(d))                    # G (c - I): G = mu / lam does not shift
        hoop_force = mu / lam * (b[3] * b[3] - 1.0) / r if nc == 4 else 0.0
        force = jnp.zeros(d).at[0].set(hoop_force)
        out = [residual, supg.ravel(), force, stress.ravel()]

        if heating:
            grad_u = w[i_L:i_G].reshape(d, d)                        # the velocity gradient itself, also with DEVSS-G
            power = jnp.sum(stress * grad_u) + (mu / lam * (b[3] * b[3] - 1.0) * u[0] / r if nc == 4 else 0.0)
            out += [jnp.array([-heating * power]), jnp.zeros(d)]     # R_T -= integral N fraction tau : grad u

        return jnp.concatenate(out)

    return law


class SpectrumViscosity(ViscosityLaw):

    """The steady shear viscosity of a spectrum of modes plus a solvent, as an inelastic law: the same flow curve without elasticity.
    Closed form of Giesekus (Bird, Armstrong & Hassager), with its limit eta = mu for Oldroyd-B, written without the differences
    sqrt(1 + 2 s) - 1 and 1 - chi: at low rates they vanish by round-off, and the derivative of the law would be infinite.
    PTT: eta = mu / Y, with the factor Y of simple shear from Newton (Y^3 - Y^2 = 2 alpha Wi^2, linear; Y^2 ln Y = 2 alpha Wi^2, exponential)."""

    def __init__(self, modes, solvent=0.0, constitutive='giesekus'):
        self.modes, self.solvent, self.constitutive = list(modes), float(solvent), constitutive

    def __call__(self, gamma2, T):
        eta = self.solvent
        for mu, lam, alpha in self.modes:
            if alpha == 0.0:
                eta = eta + mu
                continue
            if self.constitutive != 'giesekus':
                wi2 = lam * lam * gamma2
                y = jnp.cbrt(1.0 + 2.0 * alpha * wi2) + 0.5 * (self.constitutive == 'ptt-linear')
                for _ in range(30):
                    if self.constitutive == 'ptt-linear':
                        g, dg = y ** 3 - y ** 2 - 2.0 * alpha * wi2, 3.0 * y ** 2 - 2.0 * y
                    else:
                        g, dg = y ** 2 * jnp.log(y) - 2.0 * alpha * wi2, y * (2.0 * jnp.log(y) + 1.0)
                    y = y - g / dg
                eta = eta + mu / y
                continue
            s = 8.0 * alpha * (1.0 - alpha) * lam * lam * gamma2
            root = jnp.sqrt(1.0 + 2.0 * s)
            chi = jnp.sqrt(2.0 / (1.0 + root))
            f = 2.0 * s / (1.0 + root) ** 2 / (1.0 + chi) / (1.0 + (1.0 - 2.0 * alpha) * chi)
            eta = eta + mu * (1.0 - f) ** 2 / (1.0 + (1.0 - 2.0 * alpha) * f)
        return eta


class ConformationTerm(GradientLawTerm):

    """The equation of b of one mode and its stress in the momentum equation, all through its pointwise law."""

    def __init__(self, system, law, field, nc, lam, devss=False, diffusion=0.0, where=None, source=None, temperature=None,
                 heating=False, shift=None, mesh_velocity=None):
        inputs = [field, 'u', 'G'] if devss else [field, 'u']
        self.mesh_velocity = None if mesh_velocity is None else np.asarray(mesh_velocity, dtype=float)    # nodal w of an ALE step
        super().__init__(system, law, inputs + ([temperature] if temperature else []), [field, 'u'] + ([temperature] if heating else []))
        self.field, self.nc, self.lam, self.diffusion = field, nc, lam, diffusion
        self.temperature, self.shift = temperature, shift
        self._where = 1.0 if where is None else ops.at_gauss(system.disc, where)
        disc = system.disc
        self._source = (np.zeros(disc.detJw.shape + (nc,)) if source is None else
                        np.stack(np.broadcast_arrays(*source(*[disc.x_gp[..., a] for a in range(disc.dim)])), axis=-1))
        self.tau_state = None        # evaluate tau_s at this state instead of x (to test the tangent)
        self._h = 0.5 * ops.element_size(system.disc)[:, None]               # the spacing of the nodes of the element

    def contribution(self, x, tangent=True):

        system, disc, layout = self.system, self.system.disc, self.system.layout
        nel, ngp, nne, _ = disc.B.shape
        nc = self.nc

        time = system.time
        if time is not None and not time.get('old_level', False) and time['theta'] < 1.0:
            raise ValueError("El flujo viscoelastico no admite Crank-Nicolson: use timeScheme='BDF2' o Euler implicito.")

        fields = layout.split(x)
        u = disc.interpolate(np.asarray(fields['u'], dtype=float))
        speed_field = fields['u'] if self.tau_state is None else layout.split(self.tau_state)['u']
        speed_u = disc.interpolate(np.asarray(speed_field, dtype=float))
        w_mesh = None if self.mesh_velocity is None else np.matmul(disc.N, self.mesh_velocity[disc.conn])     # ALE: b is carried at u - w
        if w_mesh is not None:
            speed_u = speed_u - w_mesh
        lam = self.lam
        if self.shift is not None:                                   # tau_s with the local relaxation time, frozen like |u|
            state = fields if self.tau_state is None else layout.split(self.tau_state)
            lam = self.lam * np.asarray(self.shift(jnp.asarray(disc.interpolate(np.asarray(state[self.temperature], dtype=float)))))
        tau_s = 1.0 / np.sqrt((2.0 * np.linalg.norm(speed_u, axis=-1) / self._h) ** 2 + (2.0 / lam) ** 2)

        b_t = np.zeros((nel, ngp, nc))
        if time is not None:
            b_t = disc.interpolate(np.asarray(layout.split(time['alpha'] * x + time['beta'])[self.field], dtype=float))

        r = disc.radius if disc.axisymmetric else np.ones(disc.detJw.shape)

        kappa = np.zeros(disc.detJw.shape)
        if self.diffusion:
            G = disc.gradient(np.asarray(speed_field, dtype=float))
            E = 0.5 * (G + np.swapaxes(G, -1, -2))
            kappa = self.diffusion * self._where * self._h ** 2 * (1.0 / self.lam + np.sqrt(2.0 * np.einsum('egab,egab->eg', E, E)))

        data = [tau_s[..., None], b_t, r[..., None], kappa[..., None], self._source] + ([] if w_mesh is None else [w_mesh])
        self.gauss_inputs = np.concatenate(data, axis=-1)

        R, J = super().contribution(x, tangent)

        if tangent and time is not None:
            # db/dt in the SUPG flux: tau_s (u . grad N_i) alpha N_j, on each component
            K = np.einsum('eg,egib,egb,gj->eij', disc.detJw * tau_s * time['alpha'], disc.B, u if w_mesh is None else u - w_mesh, disc.N)
            K = np.einsum('eij,ac->eiajc', K, np.eye(nc)).reshape(nel, nne * nc, nne * nc)
            rows = layout.element_dofs(disc.conn, self.field)
            J = J + layout.scatter_matrix(K, rows, rows)

        return R, J


class PolymerTractionTerm:

    """R_u -= boundary integral of (tau . n) . v: takes the polymer stress out of the natural traction of an outlet."""

    def __init__(self, system, facets, field, mu, lam):
        self.system, self.facets, self.field = system, facets, field

        d = system.disc.dim

        def traction(w):
            b, normal = w[:-d], w[-d:]
            B = _matrix(b)
            return mu / lam * (B @ B - jnp.eye(d)) @ normal

        self.law = cached_law(('polymer traction', mu, lam, d), lambda: PointwiseLaw(traction))

    def contribution(self, x, tangent=True):

        layout, fs = self.system.layout, self.facets
        nc = layout.spec(self.field).ncomp
        nq, nnf = fs.N.shape
        d = fs.normals.shape[-1]

        values = np.einsum('qk,fkc->fqc', fs.N, layout.split(x)[self.field][fs.nodes])
        data = np.concatenate([values, fs.normals], axis=-1).reshape(-1, nc + d)
        ru = layout.element_dofs(fs.nodes, 'u')

        if not tangent:
            t = self.law.values(data).reshape(len(fs.nodes), nq, d)
            return layout.scatter_vector(-np.einsum('fq,qi,fqa->fia', fs.detJw, fs.N, t).reshape(len(fs.nodes), -1), ru), None

        t, dt = self.law(data)
        t = t.reshape(len(fs.nodes), nq, d)
        dt = dt.reshape(len(fs.nodes), nq, d, nc + d)[..., :nc]
        R = layout.scatter_vector(-np.einsum('fq,qi,fqa->fia', fs.detJw, fs.N, t).reshape(len(fs.nodes), -1), ru)
        K = -np.einsum('fq,qi,fqac,qj->fiajc', fs.detJw, fs.N, dt, fs.N).reshape(len(fs.nodes), nnf * d, nnf * nc)

        return R, layout.scatter_matrix(K, ru, layout.element_dofs(fs.nodes, self.field))


class ve(physics):

    part_name = 'viscoelastic'
    ConstRel = 'Dc/Dt = L c + c L^T - (c - I)/lam - (alpha/lam) (c - I)^2'

    def __init__(self, model):
        super().__init__(model)

        self.physics_description = 'Viscoelastic polymer modes'
        self.axisymmetric = bool(getattr(model, 'axisymmetric', False))
        self.dim = model._PD
        self.nc = 6 if self.dim == 3 else 4 if self.axisymmetric else 3
        self.modes = []
        self.outlets = []
        self.inflows = []
        self.devss = 0.0
        self.diffusion = 0.0
        self.diffusion_where = None
        self.sources = {}
        self.shift = None                # a_T(T) of the relaxation times (setTemperatureShift)
        self.temperature = None          # the field T read by the shift or heated (setTemperatureShift, setViscousHeating)
        self.heating = 0.0               # fraction of tau : grad u into T (setViscousHeating)
        self.constitutive = 'giesekus'
        self._rest = REST[self.nc]

    def setModes(self, modes, constitutive='giesekus'):

        """Polymer modes [(mu, lam, alpha), ...]: viscosity, relaxation time and the parameter of the model: 'giesekus' (0: Oldroyd-B),
        'ptt-linear' or 'ptt-exp' (epsilon). Their unknowns, 'b0', 'b1', ..., start at rest. The solvent is the viscosity of the flow
        physics, which may be zero."""

        if constitutive not in CONSTITUTIVE:
            raise ValueError(f"Modelo desconocido: {constitutive!r} (use uno de {CONSTITUTIVE}).")

        for mu, lam, alpha in modes:
            if not (mu >= 0.0 and lam > 0.0):
                raise ValueError(f"Un modo necesita mu >= 0 y lam > 0; se dio ({mu}, {lam}).")
            if constitutive == 'giesekus' and not 0.0 <= alpha <= 0.5:
                warnings.warn(f"Giesekus con alpha = {alpha}: el modelo solo es fisicamente aceptable en 0 <= alpha <= 1/2 (la elongacion y la cortadura "
                              "dejan de ser monotonas fuera de ese intervalo).", stacklevel=2)
            if constitutive != 'giesekus' and alpha < 0.0:
                warnings.warn(f"PTT con epsilon = {alpha}: debe ser positivo (0 es Oldroyd-B).", stacklevel=2)

        self.constitutive = constitutive
        self.modes = [(float(mu), float(lam), float(alpha)) for mu, lam, alpha in modes]
        self._set_fields()

    def setDEVSS(self, mu_a):

        """Stabilization DEVSS-G with the viscosity mu_a, of the order of the polymer viscosity; 0 removes it. Necessary with
        little or no solvent."""

        self.devss = float(mu_a)
        self._set_fields()

    def setDiffusion(self, c, where=None):

        """Artificial diffusion in the equation of b, kappa = c h^2 (1 / lam + gamma_dot), of order c ~ 0.01 to 1. See the header.
        where: optional function of the coordinates that multiplies it, to keep it next to a corner."""

        self.diffusion = float(c)
        self.diffusion_where = where

    def setTemperatureShift(self, shift, field='T'):

        """Time-temperature superposition: lam(T) = a_T(T) lam and mu(T) = a_T(T) mu for every mode, with the temperature field
        `field` of the same model (Model(psc=[ff, ht, ve])). shift: a_T(T) with jax.numpy, T in °C, e.g. Rheology.wlf_shift(C1, C2,
        T_ref) or Rheology.arrhenius_shift(E_R, T_ref) (the modes are then those at T_ref). None removes it. The values at the
        inflows use the temperature given to addBC_InflowEdges, or the current T field there."""

        self.shift = shift
        self.temperature = field if shift is not None or self.heating else None
        for edges, gradient, temperature in self.inflows:
            self._set_inflow(edges, gradient, temperature)

    def setViscousHeating(self, on=True, field='T', fraction=1.0):

        """The work of the polymer stress, fraction * tau : grad u [W/m3], as a heat source of `field`. fraction = 1: entropic
        elasticity, all of it becomes heat; less than 1 when part of it is stored as energy. The solvent: flow.setViscousHeating."""

        self.heating = float(fraction) if on else 0.0
        self.temperature = field if self.shift is not None or self.heating else None

    def setSource(self, f, mode=0):

        """A given source in the equation of b of a mode, Db/Dt = rhs(b, grad u) + f: f(x, y) -> its nc components. It is for
        manufactured solutions; a physical model has none. None removes it."""

        if f is None:
            self.sources.pop(mode, None)
        else:
            self.sources[mode] = f

    def _set_fields(self):

        mesh = self.modelRef.mesh
        self.var = {}

        for m in range(len(self.modes)):
            self.var[f'b{m}'] = vectorField(f'b{m}', 'Square root of the conformation', '-', ShapeFunctionType.linear, mesh,
                                            ncomp=self.nc)
            self.var[f'b{m}'].initField(self._rest)

        if self.devss:
            self.var['G'] = vectorField('G', 'Projected velocity gradient', '1/s', ShapeFunctionType.linear, mesh,
                                        ncomp=self.dim * self.dim)

        self.modelRef._layout = None

    def setWeissenberg(self, factor):

        """Multiplies the relaxation times: a continuation in Wi, keeping the state of the previous solve. The values at the
        inflows follow."""

        self.modes = [(mu, lam * factor, alpha) for mu, lam, alpha in self.modes]

        for edges, gradient, temperature in self.inflows:
            self._set_inflow(edges, gradient, temperature)

    def developed(self, L, hoop=0.0, mode=0, T=None):

        """The steady b of a homogeneous flow with velocity gradient L (2 x 2, or 3 x 3 in 3D) and hoop strain rate, from the rest
        state; at the temperature T if the relaxation times shift with it."""

        mu, lam, alpha = self.modes[mode]
        if self.shift is not None and T is not None:
            lam = lam * float(self.shift(jnp.asarray(float(T))))
        L = jnp.asarray(L, dtype=float)
        rate = jax.jit(lambda b: conformation_rate(b, L, hoop, lam, alpha, self.constitutive))
        solution = solve_ivp(lambda t, b: np.asarray(rate(jnp.asarray(b))), (0.0, 100.0 * lam), self._rest, method='LSODA',
                             rtol=1e-10, atol=1e-12)

        return solution.y[:, -1]

    def addBC_InflowEdges(self, edges, gradient=None, temperature=None, values=None):

        """Values of b at an inflow: the steady state of the velocity gradient there, gradient(x, y[, z]) -> L (2 x 2, or 3 x 3 in
        3D), that is the developed flow. On the vertices of the facets, for each mode. A function that returns zeros gives the rest state.
        With setTemperatureShift, the relaxation times are those of `temperature` (a number or a function of the coordinates; by default
        the current T field there).

        values: instead of the developed state, the b of an inflow that is not developed (a profile computed before, the rest state of a
        fresh melt): values(x, y[, z]) -> an array (nc,) for every mode, or (modes, nc), as developed() or a previous solution gives. They are
        given as they are: setWeissenberg and setTemperatureShift do not change them."""

        if values is not None:
            if gradient is not None:
                raise ValueError("Dé el gradiente (flujo desarrollado) o los valores de b, no los dos.")
            nodes, count = self.modelRef._mesh.NL, len(self.modes)
            for k in self._inflow_vertices(edges):
                b = np.asarray(values(*nodes[k].coor[:self.dim]), dtype=float)
                b = np.broadcast_to(b, (count, self.nc)) if b.ndim == 1 else b
                if b.shape != (count, self.nc):
                    raise ValueError(f"values debe dar (nc,) = ({self.nc},) o (modos, nc) = ({count}, {self.nc}); dio {b.shape}.")
                for m in range(count):
                    nodes[k].BC[f'b{m}'] = self.setDirichletBC(list(b[m]))
            return

        if gradient is None:
            raise ValueError("addBC_InflowEdges necesita el gradiente de velocidad (flujo desarrollado) o values.")

        self.inflows.append((list(edges), gradient, temperature))
        self._set_inflow(edges, gradient, temperature)

    def diffusionEffect(self, measure):

        """How much the artificial diffusion (setDiffusion) changes a result: `measure(model)` -> a number or an array (a pressure drop,
        a stress, a profile) on the current solution, and again after solving the same model with c = 0 from that state. Returns
        {'with': ..., 'without': ..., 'relative': max |with - without| / max |without|, 'converged': bool}; without c the solution may not exist (that
        is what the diffusion is for): then 'without' and 'relative' are None. The model keeps its solution with the diffusion."""

        if not self.diffusion:
            raise ValueError("No hay difusion artificial: setDiffusion(c) con c > 0.")

        model = self.modelRef
        with_c = np.array(measure(model), dtype=float)
        saved = {name: np.array(var.values, dtype=float) for name, var in model.physics.var.items()}
        saved_sol = {key: np.array(value, copy=True) for key, value in model.sol.items()}
        c, where = self.diffusion, self.diffusion_where
        self.diffusion, self.diffusion_where = 0.0, None

        try:
            model.solve()
            converged = bool(model.nonlinear_converged)
            without = np.array(measure(model), dtype=float) if converged else None
        finally:
            self.diffusion, self.diffusion_where = c, where
            for name, values in saved.items():
                model.physics.var[name].updateField(values)
            model.sol.clear()
            model.sol.update(saved_sol)
            model._system_cache = None

        relative = None if without is None else float(np.max(np.abs(with_c - without)) / max(np.max(np.abs(without)), 1e-300))

        return {'with': with_c, 'without': without, 'relative': relative, 'converged': converged}

    def _inflow_vertices(self, edges):

        """The vertices of the facets of an inflow: b is linear in each element, so the midside nodes follow them."""

        from Source.Pre_processing.Elements import ELEMENTS, element_type_of
        facet = ELEMENTS[ELEMENTS[element_type_of(self.modelRef._mesh)].facet_element]
        n_vertices = facet.n_nodes - len(facet.linear_subspace) if facet.dim > 0 else 1

        return sorted({int(n) for edge in edges for n in (list(edge)[:n_vertices] if facet.dim > 1 else (edge[0], edge[-1]))})

    def _set_inflow(self, edges, gradient, temperature=None):

        nodes = self.modelRef._mesh.NL
        vertices = self._inflow_vertices(edges)

        T_field = None
        if self.shift is not None and temperature is None:
            T_field = np.asarray(self.modelRef.physics.var[self.temperature].values, dtype=float)

        for m in range(len(self.modes)):
            for k in vertices:
                coords = nodes[k].coor[:self.dim]
                L = np.asarray(gradient(*coords), dtype=float)
                hoop = 0.0
                T = (temperature(*coords) if callable(temperature) else temperature) if T_field is None else T_field[k]
                nodes[k].BC[f'b{m}'] = self.setDirichletBC(list(self.developed(L, hoop, m, T)))

    def addBC_OutletEdges(self, edges):

        """Outlet of a developed flow: use with the outlet of the flow physics, whose pressure then excludes the polymer stress."""

        self.outlets.append(list(edges))

    def stress(self, mode=0, values=None):

        """Nodal polymer stress of a mode: (xx, xy, yy[, tt]), or (xx, xy, xz, yy, yz, zz) in 3D."""

        mu, lam, _ = self.modes[mode]
        b = self.var[f'b{mode}'].values if values is None else np.asarray(values, dtype=float)

        if self.nc == 6:
            B = nodal_matrices(b)
            C = B @ B
            c = np.stack([C[:, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))], axis=1)
            return mu / lam * (c - REST[6])

        c = np.stack([b[:, 0] ** 2 + b[:, 1] ** 2, b[:, 1] * (b[:, 0] + b[:, 2]), b[:, 1] ** 2 + b[:, 2] ** 2]
                     + ([b[:, 3] ** 2] if self.nc == 4 else []), axis=1)
        rest = np.array([1.0, 0.0, 1.0, 1.0])[:self.nc]

        return mu / lam * (c - rest)

    def inelasticEquivalent(self, solvent=0.0):

        """An inelastic law with the steady shear viscosity of these modes: flow.setViscosityLaw(polymer.inelasticEquivalent(mu_s)),
        in a flow without this physics. What differs from the viscoelastic solution is due to elasticity."""

        return SpectrumViscosity(self.modes, solvent, self.constitutive)

    def energy_balance(self, mode=0):

        """Balance of the free energy of a mode in a steady state: power of the stress = dissipation + what convection carries out.

        With psi = (mu / (2 lam)) (tr c - ln det c - n), Dpsi/Dt = tau : grad u - D, D = -(mu / (2 lam)) tr((I - c^-1) f(c)). Returns
        |power - D - flux| / |power|. An indicator of error, not a proof: it falls with the mesh and jumps at a wrong solution of a high
        Wi (Couette: from 1e-13 to 5e-5), but a good solution with 1 % of error on a coarse mesh gives the same value, so no threshold
        tells them apart. Watch it along the continuation and the refinement of the mesh."""

        mu, lam, alpha = self.modes[mode]
        disc = self.modelRef.geometry
        fields = self.modelRef.physics.var
        U = np.asarray(fields['u'].values, dtype=float)
        b = disc.interpolate(np.asarray(self.var[f'b{mode}'].values, dtype=float))
        L = disc.gradient(U)
        u = disc.interpolate(U)

        if self.nc == 6:
            return self._energy_balance_3d(mode, b, L, u, disc)

        def psi_of(xx, xy, yy, tt=None):
            det = xx * yy - xy * xy
            c_xx, c_xy, c_yy = xx * xx + xy * xy, xy * (xx + yy), xy * xy + yy * yy
            psi = c_xx + c_yy - 2.0 * np.log(det) - 2.0
            if tt is not None:
                psi = psi + tt * tt - 2.0 * np.log(tt) - 1.0
            return mu / (2.0 * lam) * psi

        B = np.stack([np.stack([b[..., 0], b[..., 1]], axis=-1), np.stack([b[..., 1], b[..., 2]], axis=-1)], axis=-2)
        C = B @ B
        I = np.eye(2)
        E = C - I
        stress = mu / lam * E
        inverse = np.linalg.inv(C)
        trace = E[..., 0, 0] + E[..., 1, 1] + (b[..., 3] ** 2 - 1.0 if self.nc == 4 else 0.0)
        if self.constitutive == 'giesekus':
            f = -(E + alpha * E @ E) / lam
        else:
            f = -np.asarray(_ptt_factor(trace, alpha, self.constitutive))[..., None, None] * E / lam
        power = np.einsum('egab,egab->eg', stress, L)
        dissipation = -mu / (2.0 * lam) * np.einsum('egab,egba->eg', I - inverse, f)

        nodal = np.asarray(self.var[f'b{mode}'].values, dtype=float)
        if self.nc == 4:
            hoop = u[..., 0] / disc.radius
            ct = b[..., 3] ** 2
            et = ct - 1.0
            power = power + mu / lam * et * hoop
            relaxation = et + alpha * et * et if self.constitutive == 'giesekus' else np.asarray(_ptt_factor(trace, alpha, self.constitutive)) * et
            dissipation = dissipation + mu / (2.0 * lam) * (1.0 - 1.0 / ct) * relaxation / lam
            psi = psi_of(nodal[:, 0], nodal[:, 1], nodal[:, 2], nodal[:, 3])
        else:
            psi = psi_of(nodal[:, 0], nodal[:, 1], nodal[:, 2])

        flux = np.einsum('ega,ega->eg', u, disc.gradient(psi))
        w = disc.detJw
        total = np.sum(w * power)

        return abs(total - np.sum(w * dissipation) - np.sum(w * flux)) / max(abs(total), 1e-30)

    def _energy_balance_3d(self, mode, b, L, u, disc):

        mu, lam, alpha = self.modes[mode]
        B = nodal_matrices(b)
        C = B @ B
        I = np.eye(3)
        E = C - I
        if self.constitutive == 'giesekus':
            f = -(E + alpha * E @ E) / lam
        else:
            f = -np.asarray(_ptt_factor(np.trace(E, axis1=-2, axis2=-1), alpha, self.constitutive))[..., None, None] * E / lam
        power = np.einsum('egab,egab->eg', mu / lam * E, L)
        dissipation = -mu / (2.0 * lam) * np.einsum('egab,egba->eg', I - np.linalg.inv(C), f)
        Bn = nodal_matrices(np.asarray(self.var[f'b{mode}'].values, dtype=float))
        psi = mu / (2.0 * lam) * (np.trace(Bn @ Bn, axis1=-2, axis2=-1) - 2.0 * np.log(np.linalg.det(Bn)) - 3.0)
        flux = np.einsum('ega,ega->eg', u, disc.gradient(psi))
        w = disc.detJw
        total = np.sum(w * power)
        return abs(total - np.sum(w * dissipation) - np.sum(w * flux)) / max(abs(total), 1e-30)

    def derived_fields(self, model):

        return {'polymer_stress': sum(self.stress(m) for m in range(len(self.modes)))} if self.modes else {}

    def _add_devss(self, system, disc, layout):

        """The linear terms of DEVSS-G: the projection and the term in the momentum equation."""

        nel, _, nne, d = disc.B.shape
        dd = d * d
        w = disc.detJw
        ru, rG = layout.element_dofs(disc.conn, 'u'), layout.element_dofs(disc.conn, 'G')

        system.restrict_to_linear_subspace('G')
        system.require_constraint(layout.dofs('G').ravel())

        # G_ab = du_a / dx_b, stored row by row
        mass = np.einsum('eg,gi,gj,ac->eiajc', w, disc.N, disc.N, np.eye(dd)).reshape(nel, nne * dd, nne * dd)
        D = np.zeros((nel, nne, dd, nne, d))                                 # integral N_i dN_j/dx_b on the row (a, b), column (j, a)
        block = np.einsum('eg,gi,egjb->eijb', w, disc.N, disc.B)
        for a in range(d):
            for b in range(d):
                D[:, :, d * a + b, :, a] = block[..., b]

        A = layout.scatter_matrix(mass, rG, rG) - layout.scatter_matrix(D.reshape(nel, nne * dd, nne * d), rG, ru)

        # mu_a (grad u + grad u^T - G - G^T) : grad v, tested by dN_i/dx_b on the component a
        K = np.einsum('eg,egib,egjb,ac->eiajc', w, disc.B, disc.B, np.eye(d)) + np.einsum('eg,egic,egja->eiajc', w, disc.B, disc.B)
        A = A + self.devss * layout.scatter_matrix(K.reshape(nel, nne * d, nne * d), ru, ru)

        C = np.zeros((nel, nne, d, nne, dd))
        cross = np.einsum('eg,egib,gj->eibj', w, disc.B, disc.N)
        for a in range(d):
            for b in range(d):
                C[:, :, a, :, d * a + b] += cross[:, :, b, :]                # G_ab tested by dv_a/dx_b
                C[:, :, b, :, d * a + b] += cross[:, :, a, :]                # G_ab tested by dv_b/dx_a (the transpose)

        system.add_matrix(A - self.devss * layout.scatter_matrix(C.reshape(nel, nne * d, nne * dd), ru, rG))

    def _positive_definite(self, layout, field):

        d = layout.dofs(field)

        def check(x):
            if self.nc == 6:                         # b positive definite: its smallest eigenvalue at every node
                return bool(np.all(np.linalg.eigvalsh(nodal_matrices(x[d])) > 0.0))
            xx, xy, yy = x[d[:, 0]], x[d[:, 1]], x[d[:, 2]]
            hoop = x[d[:, 3]] if self.nc == 4 else 1.0
            return bool(np.all(xx + yy > 0.0) and np.all(xx * yy - xy * xy > 0.0) and np.all(hoop > 0.0))

        return check

    def add_terms(self, system, model, disc, layout):

        if not self.modes:
            raise ValueError("Defina los modos: model.physics.viscoelastic.setModes([(mu, lam, alpha), ...]).")
        if not disc.element.linear_subspace:
            raise ValueError("El flujo viscoelastico necesita Taylor-Hood: una malla cuadratica (order=2).")

        if self.devss:
            self._add_devss(system, disc, layout)

        for m, (mu, lam, alpha) in enumerate(self.modes):
            field = f'b{m}'
            system.restrict_to_linear_subspace(field)
            system.require_admissible(self._positive_definite(layout, field))
            rows = layout.element_dofs(disc.conn, field)
            system.add_mass(layout.scatter_matrix(ops.vector_mass(disc, 1.0, self.nc), rows, rows))

            devss = bool(self.devss)
            if self.temperature is not None and self.temperature not in layout.names:
                raise ValueError(f"El viscoelastico no isotermo usa el campo '{self.temperature}', que no existe en el modelo "
                                 "(Model(psc=[ff, ht, ve])).")
            shift, heating = self.shift, self.heating
            ale = model.mesh_velocity is not None
            law = cached_law(('conformation', mu, lam, alpha, self.nc, devss, self.constitutive, shift, heating, ale),
                             lambda: PointwiseLaw(conformation_law(mu, lam, alpha, self.nc, devss, self.constitutive, shift, heating, ale)))
            system.add_term(ConformationTerm(system, law, field, self.nc, lam, devss, self.diffusion, self.diffusion_where,
                                             self.sources.get(m), self.temperature, bool(heating), shift,
                                             mesh_velocity=model.mesh_velocity))

            for edges in self.outlets:
                system.add_term(PolymerTractionTerm(system, disc.facets(edges), field, mu, lam))

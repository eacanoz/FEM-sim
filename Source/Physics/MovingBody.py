# Rigid parts that move through a fixed mesh of the fluid: screws, rotors of an internal mixer, impellers of a stirred tank (mesh superposition, or
# Brinkman penalization). The part is a region chi(x, t) (1 inside, 0 outside) that the motion carries over the mesh, and the flow there is
# forced to the velocity of the rigid body u_s(x, t) = V + omega x (x - c(t)) by the penalty term
#
#     R_u += integral kappa chi (u - u_s) . v,          kappa = C mu_ref / h^2  (per element, C = penalty, 100 by default)
#
# chi is evaluated at the Gauss points: a cut element whose inner Gauss points are held to the rigid velocity is held almost whole (its velocity
# is a polynomial), so a stiff penalty moves the wall of the part outwards by a fraction of an element. A soft one lets the flow into a Brinkman
# layer of thickness sqrt(mu / kappa) = h / sqrt(C). C = 100 balances the two (Couette between cylinders, Test/test_moving_body.py: torque within
# 2.5 % with 20 linear elements across the gap and 1.8 % with Taylor-Hood, converging at first order; C = 1e4 gives 16 % and 8 %). Inside the part
# the slip is about grad p h^2 / (C mu): small where the gap is resolved. Refine the mesh in the gaps.
#
# Interior. With C = 100 everywhere a part is a porous medium of permeability h^2 / C, and a thick part with a coarse mesh inside lets the melt
# through it where it builds pressure across its crests (twin-screw section: a third of the power, and it did not fall as the gaps were refined).
# The elements whose nodes all lie more than one element inside the part (phi < -h) take interior_penalty (1e4) instead of C: away from the wall
# a stiff penalty moves nothing. MovingBody.coefficient gives kappa chi with both, for the flow, the loads and the period averages.
#
# PSPG (equal order): the penalty enters the momentum residual of the stabilization, sigma (u - u_s) with sigma = sum kappa chi, and tau gets it as a
# reaction, tau_b = 1 / sqrt(tau^-2 + sigma^2) (FlowTerm; ImmersedPSPGTerm for a linear flow). Without the penalty that residual is grad p inside a
# part (the penalty balances it), and tau grad q . grad p makes the flow compressible there: in a twin-screw section -integral p div u was a third of
# the power of the torque and did not fall with h, and the power came out half of the Taylor-Hood one. With the penalty and the old tau,
# tau kappa = C / 12 dominates the continuity rows of the cut elements and the pressure loses its scale (Couette: a pressure range 1000 times the
# exact one); the reaction in tau keeps tau kappa below 1. A smoothed indicator does not help either: any tail of chi times the penalty is rigid,
# so it only thickens the part.
#
# The force of the fluid on the part is integral kappa chi (u - u_s) dV and its torque integral (x - c) x kappa chi (u - u_s) dV.
#
# Time. The term is linear in u and depends on the time: a transient study moves the part with the time of the step (System.set_time, which calls
# set_time of the terms that have it; also the old level of Crank-Nicolson), starting from flow.moving_time; a steady study places the part at
# flow.moving_time. In creeping flow (polymer melts, Re ~ 0) the flow at each instant depends only on where the parts are: quasi_steady_sweep solves
# one steady problem per position and gives a whole revolution without a time march.

import numpy as np
import scipy.sparse as sp

import Source.Simulation.Operators as ops
from Source.logger_config import sim_logger


def _rotation(axis, angle):

    """Rotation matrix about the unit axis (3D, Rodrigues) for the angles (any shape) -> (..., 3, 3)."""

    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    a = np.asarray(angle, dtype=float)[..., None, None]
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


class RigidMotion:

    """Rigid motion of a part: its reference point moves from `center` at velocity `velocity`, and it turns about that point at the angular
    velocity `omega` (rad/s; in 3D about `axis`), starting from the angle `angle0`. The shape of the part is given in its position at angle 0,
    with the reference point at `center`.

    omega and velocity may be functions of the time; then their integrals come from `angle` (t -> angle) and `displacement` (t -> vector), which
    must be given with them (a start-up ramp, an oscillating ram)."""

    def __init__(self, center, omega=0.0, velocity=None, angle0=0.0, axis=(0.0, 0.0, 1.0), angle=None, displacement=None):

        self.center = np.asarray(center, dtype=float)
        self.dim = len(self.center)
        if self.dim not in (2, 3):
            raise ValueError("El centro debe tener 2 o 3 coordenadas.")
        self.omega = omega
        self.velocity = np.zeros(self.dim) if velocity is None else velocity
        self.angle0 = float(angle0)
        self.axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        if callable(omega) and angle is None:
            raise ValueError("Con omega(t) hay que dar angle(t), su integral.")
        if callable(self.velocity) and displacement is None:
            raise ValueError("Con velocity(t) hay que dar displacement(t), su integral.")
        self._angle = angle
        self._displacement = displacement

    def omega_at(self, t):
        return float(self.omega(t)) if callable(self.omega) else float(self.omega)

    def velocity_at(self, t):
        v = self.velocity(t) if callable(self.velocity) else self.velocity
        return np.broadcast_to(np.asarray(v, dtype=float), (self.dim,))

    def angle_at(self, t):
        return self.angle0 + (float(self._angle(t)) if self._angle is not None else float(self.omega) * t)

    def center_at(self, t):
        d = self._displacement(t) if self._displacement is not None else self.velocity_at(t) * t
        return self.center + np.asarray(d, dtype=float)

    @property
    def rotates(self):
        return callable(self.omega) or self.omega != 0.0 or self.angle0 != 0.0

    def _matrix(self, angle):
        if self.dim == 2:
            c, s = np.cos(angle), np.sin(angle)
            return np.array([[c, -s], [s, c]])
        return _rotation(self.axis, angle)

    def to_reference(self, points, t):

        """The points (..., dim) of space at the time t, mapped to the placement of the part at t = 0 (where its shape is given)."""

        Q = self._matrix(self.angle_at(t))
        return (np.asarray(points, dtype=float) - self.center_at(t)) @ Q + self.center      # Q^T (x - c(t)) + c0, row-wise

    def from_reference(self, points, t):

        """Inverse of to_reference: points of the part at t = 0 -> their position at the time t."""

        Q = self._matrix(self.angle_at(t))
        return (np.asarray(points, dtype=float) - self.center) @ Q.T + self.center_at(t)

    def velocity_field(self, points, t):

        """Velocity of the rigid body at the points (..., dim): V + omega x (x - c(t))."""

        x = np.asarray(points, dtype=float)
        r = x - self.center_at(t)
        w = self.omega_at(t)
        if self.dim == 2:
            rot = w * np.stack([-r[..., 1], r[..., 0]], axis=-1)
        else:
            rot = np.cross(w * self.axis, r)
        return self.velocity_at(t) + rot


class MovingBody:

    """A rigid part in the flow: `shape` (Source/Pre_processing/Shapes.py) in its placement at t = 0, carried by `motion` (RigidMotion).

    penalty: C in kappa = C mu_ref / h^2 (see the header for the choice of 100). mu_ref: viscosity that scales the penalty (default: the
    viscosity of the flow, or mu0 of its law). Use one with the order of the viscosity in the gaps: a much larger one stiffens the part and moves
    its wall outwards, a much smaller one lets the flow through it. interior_penalty: C in the elements that lie whole inside the part (all their
    nodes more than one element inside), where a stiff penalty does not move the wall: it keeps the melt from seeping through the part, whose permeability is
    h^2 / C (a coarse mesh inside a screw that builds pressure across its crest let 8 % of the flow of the gap through it with C = 100)."""

    def __init__(self, shape, motion, penalty=100.0, mu_ref=None, name=None, interior_penalty=1.0e4):

        if shape.dim != motion.dim:
            raise ValueError(f"La forma es {shape.dim}D y el movimiento {motion.dim}D.")
        self.shape = shape
        self.motion = motion
        self.penalty = float(penalty)
        self.interior_penalty = max(float(interior_penalty), self.penalty)
        self.mu_ref = mu_ref
        self.name = name

    def fraction(self, points, t):

        """chi at the points (..., dim) and time t."""

        return self.shape.inside(self.motion.to_reference(points, t)).astype(float)

    def nodal_fraction(self, mesh, t=0.0):

        """chi at the nodes of the mesh, to plot the part."""

        return self.fraction(np.array(mesh.coords[:, :self.motion.dim]), t)

    def reference_viscosity(self, flow):

        if self.mu_ref is not None:
            return self.mu_ref
        if flow.viscosity_law is not None:
            mu0 = getattr(flow.viscosity_law, 'mu0', None)
            if mu0 is None:
                raise ValueError("Con esta ley de viscosidad el cuerpo movil necesita mu_ref (la viscosidad que escala la penalizacion).")
            return float(mu0)
        return flow.mu

    def kappa(self, disc, flow):

        """Penalty coefficient at the Gauss points (nel, ngp)."""

        h = ops.element_size(disc)[:, None]
        return self.penalty * ops.at_gauss(disc, self.reference_viscosity(flow)) / h ** 2

    def coefficient(self, disc, kappa, t):

        """kappa chi at the Gauss points (nel, ngp) at the time t, with kappa (from self.kappa) raised to interior_penalty / penalty in the
        elements that lie deep inside the part: all their nodes at least one element size inside its boundary (phi < -h), so that the band
        of elements next to the wall keeps the penalty that places it."""

        chi = self.fraction(disc.x_gp, t)
        if self.interior_penalty > self.penalty:
            phi = self.shape(self.motion.to_reference(disc.node_xy[disc.conn], t))              # (nel, nne)
            deep = phi.max(axis=1) < -ops.element_size(disc)
            kappa = np.where(deep[:, None], kappa * (self.interior_penalty / self.penalty), kappa)
        return kappa * chi

class ImmersedBodyTerm:

    """The penalty of one MovingBody in the flow equations (linear in u, rebuilt when the time changes)."""

    def __init__(self, system, flow, body):

        disc, layout = system.disc, system.layout
        if disc.axisymmetric and body.motion.rotates:
            raise ValueError("En axisimetria el cuerpo movil solo puede trasladarse a lo largo del eje (sin giro).")
        if disc.dim != body.motion.dim:
            raise ValueError(f"El cuerpo movil es {body.motion.dim}D y la malla {disc.dim}D.")
        self.system = system
        self.body = body
        self.start = float(flow.moving_time)
        self.ru = layout.element_dofs(disc.conn, 'u')
        self.kappa = body.kappa(disc, flow)
        heating = flow.heating_field
        if heating is not None and heating not in layout.names:
            raise ValueError(f"El calentamiento viscoso va al campo '{heating}', que no existe en el modelo.")
        self.rT = None if heating is None else layout.element_dofs(disc.conn, heating)
        self.t = None
        self.set_time(0.0)

    def set_time(self, t):

        t = self.start + float(t)
        if t == self.t:
            return
        self.t = t
        disc, layout = self.system.disc, self.system.layout
        c = self.body.coefficient(disc, self.kappa, t)                                     # (nel, ngp)
        us = self.body.motion.velocity_field(disc.x_gp, t)                                 # (nel, ngp, dim)
        self.c, self.us = c, us
        self.K = layout.scatter_matrix(ops.vector_mass(disc, c), self.ru, self.ru)
        self.F = layout.scatter_vector(ops.vector_source(disc, c[..., None] * us), self.ru)

    def contribution(self, x, tangent=True):

        R, J = self.K @ x - self.F, self.K
        if self.rT is not None:
            R, J = self._heating(np.asarray(x, dtype=float), R, J, tangent)
        return R, (J if tangent else None)

    def _heating(self, x, R, J, tangent):

        """With viscous heating, the power of the penalty kappa chi |u - u_s|^2 is a heat source too: the shear of the layer of fluid that the
        penalty holds next to the part. Then the heat equals the power of the torque, (u_s . force) = integral (mu gamma_dot^2 + kappa chi
        |u - u_s|^2) by the energy identity of the discrete Stokes problem (the dissipation alone misses this part, first order in h)."""

        system, disc, layout = self.system, self.system.disc, self.system.layout
        nel, ngp, nne, dim = disc.B.shape
        U = x[self.ru].reshape(nel, nne, dim)
        slip = np.einsum('gi,eia->ega', disc.N, U) - self.us                               # u - u_s at the Gauss points
        w = disc.detJw * self.c
        R = R - layout.scatter_vector(np.einsum('eg,gi,eg->ei', w, disc.N, np.einsum('ega,ega->eg', slip, slip)), self.rT)
        if tangent:
            Ke = -2.0 * np.einsum('eg,gi,gj,ega->eija', w, disc.N, disc.N, slip).reshape(nel, nne, nne * dim)
            J = J + layout.scatter_matrix(Ke, self.rT, self.ru)
        return R, J


class ImmersedPSPGTerm:

    """The parts in the PSPG of a linear flow (constant viscosity, equal order). The momentum residual of PSPG gets the penalty of every part,
    sigma (u - u_s) with sigma = sum kappa chi, and tau the reaction: tau_b = 1 / sqrt(tau^-2 + sigma^2) (the stabilization of a Brinkman
    term). Added as the difference to the PSPG that the flow already has:

        R_p += integral (tau_b - tau) grad q . (grad p - div sigma~ - f)  +  integral tau_b grad q . sigma (u - u_s)

    Without it the residual of PSPG inside a part is grad p (the penalty balances it), and tau grad q . grad p makes the flow compressible there
    (twin screw: -integral p div u = a third of the power of the torque)."""

    def __init__(self, system, flow, terms):

        disc, layout = system.disc, system.layout
        self.system, self.flow, self.terms = system, flow, terms
        self.ru = layout.element_dofs(disc.conn, 'u')
        self.rp = layout.element_dofs(disc.conn, 'p')
        self.tau = ops.pspg_tau(disc, flow.mu, flow.rho)
        self.V = ops.recovered_stress_divergence(disc, flow.mu) if flow.viscous_projection else None
        self.f = None if flow.body_force is None else ops._velocity(disc, flow.body_force)
        self.rho = ops.at_gauss(disc, flow.rho)
        self.t = None
        self.set_time(0.0)

    def set_time(self, t):

        if t == self.t:
            return
        self.t = t
        system, disc, layout = self.system, self.system.disc, self.system.layout
        for term in self.terms:
            term.set_time(t)
        sigma = sum(term.c for term in self.terms)
        force = sum(term.c[..., None] * term.us for term in self.terms)                    # sigma u_s
        tau_b = 1.0 / np.sqrt(self.tau ** -2 + sigma ** 2)
        dtau = tau_b - self.tau
        A = layout.scatter_matrix(ops.diffusion(disc, dtau), self.rp, self.rp)
        A = A + layout.scatter_matrix(ops.pspg_mass(disc, tau_b * sigma), self.rp, self.ru)
        b = layout.scatter_vector(ops.gradient_source(disc, tau_b[..., None] * force), self.rp)
        if self.f is not None:
            b = b + layout.scatter_vector(ops.gradient_source(disc, dtau[..., None] * self.f), self.rp)
        if self.V is not None:
            S = (ops.pspg_weight(disc, dtau) @ self.V).tocoo()
            p_dofs, u_dofs = layout.dofs('p')[:, 0], layout.dofs('u').ravel()
            A = A - sp.coo_matrix((S.data, (p_dofs[S.row], u_dofs[S.col])), shape=(layout.ndof, layout.ndof)).tocsr()
        self.A, self.b = A.tocsr(), b
        self.Mt = layout.scatter_matrix(ops.pspg_mass(disc, dtau * self.rho), self.rp, self.ru) if np.any(self.rho > 0) else None

    def contribution(self, x, tangent=True):

        x = np.asarray(x, dtype=float)
        R, J = self.A @ x - self.b, self.A
        time = self.system.time
        if self.Mt is not None and time is not None and not time.get('old_level', False):
            # rho du/dt of the step in R_M (the rows of p are algebraic: full weight, at the new level only)
            R = R + self.Mt @ (time['alpha'] * x + time['beta'])
            J = J + time['alpha'] * self.Mt
        return R, (J if tangent else None)


class SolidBody:

    """The material of a MovingBody in the heat equation (ht.addSolidBody): the conductivity k [W/(m K)] and the volumetric heat capacity
    rho_cp [J/(m3 K)] of the part (steel: about 40 and 3.8e6), and optionally a fixed temperature (a screw kept at a temperature by a
    tempering fluid; a number, or a function of the time) on the whole part or on its `core` (a Shape in the placement of the part at t = 0, a
    bore, say). penalty: C in kappa_T = C k / h^2, the coefficient that holds the temperature."""

    def __init__(self, body, k, rho_cp, temperature=None, core=None, penalty=100.0):

        if k <= 0.0 or rho_cp < 0.0:
            raise ValueError("La pieza necesita k > 0 y rho_cp >= 0.")
        if core is not None and temperature is None:
            raise ValueError("Un nucleo de la pieza necesita una temperatura.")
        if core is not None and core.dim != body.motion.dim:
            raise ValueError(f"El nucleo es {core.dim}D y la pieza {body.motion.dim}D.")
        self.body = body
        self.k = float(k)
        self.rho_cp = float(rho_cp)
        self.temperature = temperature
        self.core = core
        self.penalty = float(penalty)

    @property
    def name(self):
        return self.body.name

    def temperature_at(self, t):
        return float(self.temperature(t)) if callable(self.temperature) else float(self.temperature)

    def held(self, points, t):

        """Fraction of the points where the temperature is held (the core, or the whole part)."""

        if self.temperature is None:
            return np.zeros(np.shape(points)[:-1])
        if self.core is None:
            return self.body.fraction(points, t)
        return self.core.inside(self.body.motion.to_reference(points, t)).astype(float)


class ImmersedHeatTerm:

    """A SolidBody in the heat equation. Inside chi the material is that of the part, and its heat moves with the rigid velocity u_s:

        R_T += integral chi [ (k_s - k_f) grad T . grad v + (rhoCp_s - rhoCp_f) dT/dt v + a . grad T v ]  +  integral kappa_T chi_c (T - T_s) v

    with a = chi (rhoCp_s - rhoCp_f) u_s when the heat is carried by the computed flow (inside the part that flow is already u_s, held by the
    penalty of the flow, so rhoCp_f u . grad T is already there), a = chi (rhoCp_s u_s - rhoCp_f v) with a given convection velocity v, and
    a = chi rhoCp_s u_s without convection (a part turning in a solid, or heat alone). Linear in T; rebuilt when the time changes. The rate
    dT/dt is that of the step (system.time); its weight is divided by theta, so that with the theta weighting of the step it is a mass of
    full weight (Crank-Nicolson too), and it is left out at the old level."""

    def __init__(self, system, heat, solid, start):

        disc, layout = system.disc, system.layout
        body = solid.body
        if disc.axisymmetric and body.motion.rotates:
            raise ValueError("En axisimetria la pieza solo puede trasladarse a lo largo del eje (sin giro).")
        if disc.dim != body.motion.dim:
            raise ValueError(f"La pieza es {body.motion.dim}D y la malla {disc.dim}D.")
        if heat.conductivity_law is not None or heat.heat_capacity_law is not None:
            raise NotImplementedError("Una pieza en la ecuacion de calor necesita la conductividad y la capacidad constantes del fluido.")
        self.system, self.heat, self.solid = system, heat, solid
        self.start = float(start)
        self.rows = layout.element_dofs(disc.conn, 'T')
        self.k_f = ops.at_gauss(disc, heat.K_const)
        self.c_f = ops.at_gauss(disc, heat.M_const)
        if not heat.Convection:
            self.mode, self.v = 'none', None
        elif isinstance(heat.vel, str):
            self.mode, self.v = 'field', None
        else:
            self.mode, self.v = 'given', np.broadcast_to(ops._velocity(disc, heat.vel), disc.detJw.shape + (disc.dim,))
        self.kappa = solid.penalty * solid.k / ops.element_size(disc)[:, None] ** 2
        self.average = heat.period_average
        if self.average is not None:
            self.average.check(disc)
        self.t = None
        self.set_time(0.0)

    def _held(self, t):
        if self.average is not None:
            return self.average.held(self.solid)
        return self.solid.held(self.system.disc.x_gp, t)

    def set_time(self, t):

        t = self.start + float(t)
        if t == self.t or (self.average is not None and self.t is not None):
            return
        self.t = t
        system, disc, layout = self.system, self.system.disc, self.system.layout
        solid, x = self.solid, disc.x_gp
        if self.average is not None:
            chi, us = self.average.fraction(solid.body), None
        else:
            chi, us = solid.body.fraction(x, t), solid.body.motion.velocity_field(x, t)
        dc = chi * (solid.rho_cp - self.c_f)
        if self.average is not None:
            a = np.zeros(chi.shape + (disc.dim,))              # in the mean flux of the heat physics (PeriodAverage.heat_flux)
        elif self.mode == 'field':
            a = dc[..., None] * us
        elif self.mode == 'given':
            a = chi[..., None] * (solid.rho_cp * us - self.c_f[..., None] * self.v)
        else:
            a = (chi * solid.rho_cp)[..., None] * us
        held = self.kappa * self._held(t)
        Ke = ops.diffusion(disc, chi * (solid.k - self.k_f)) + ops.convection(disc, 1.0, a) + ops.mass(disc, held)
        self.A = layout.scatter_matrix(Ke, self.rows, self.rows)
        self.M = layout.scatter_matrix(ops.mass(disc, dc), self.rows, self.rows)
        self.F = np.zeros(layout.ndof) if solid.temperature is None else \
            layout.scatter_vector(ops.source(disc, held * solid.temperature_at(t)), self.rows)
        self.held = held

    def contribution(self, x, tangent=True):

        x = np.asarray(x, dtype=float)
        R = self.A @ x - self.F
        J = self.A
        time = self.system.time
        if time is not None and not time.get('old_level', False):
            w = 1.0 / time['theta']
            R = R + w * (self.M @ (time['alpha'] * x + time['beta']))
            J = J + (w * time['alpha']) * self.M
        return R, (J if tangent else None)


class PeriodAverage:

    """Means over one period of a quasi-steady sweep, for the heat of parts that turn (ht.setPeriodAverage).

    A screw turns in a fraction of a second, and the heat needs seconds to cross a gap of melt (rho Cp delta^2 / k: 9 s for 1 mm) and tens of
    seconds to cross the steel of the screw (40 s). The temperature then hardly changes within a period and sees the means over it:

        mean velocity <u>, mean dissipation <mu gamma_dot^2 + kappa chi |u - u_s|^2>, fraction of time each point is inside each part
        X = <chi>, and the heat that the part carries, <chi u_s>.

    The averaged heat equation is that of a still material with the mean properties, convected by the mean flux of heat capacity:

        -div((k_f + (k_s - k_f) X) grad T) + (rhoCp_f <u> + (rhoCp_s - rhoCp_f) <chi u_s>) . grad T = <Phi>

    A steady solve at each angle instead freezes the profile at that angle while its steel moves with u_s: on its faces the steel takes the
    place of the melt and that exchange of heat capacity becomes a false source (twin screw: the heat out differs from the power by +-20 %
    from one angle to the next, and the mean temperature of the screws by 35 K). In the means, <chi u_s> of a part that turns about a fixed
    axis is a rotation with a magnitude that depends only on the radius (X is taken from `samples` positions in the period, not only from
    the angles of the sweep), so it is free of divergence and the heat balance is exact: heat out = mean power of the torques.

    model: the flow model of the sweep (its parts and its flow term give the dissipation); sweep: quasi_steady_sweep at uniform times over
    one period; period: its length. Attributes (at the Gauss points of the mesh): velocity (nel, ngp, dim), dissipation (nel, ngp); power:
    the mean power of the parts [W, per unit depth in 2D], and power_per_time."""

    def __init__(self, model, sweep, period, samples=180):

        from Source.Physics.FluidFlow import FlowTerm

        flow = _flow_of(model)
        system = model._system()
        disc, layout = system.disc, system.layout
        terms = [term for term in system._terms if isinstance(term, FlowTerm)]
        term = terms[0] if terms else None                     # the nonlinear flow term: it has the viscosity law
        if term is None and flow.viscosity_law is not None:
            raise ValueError("El modelo no tiene el termino del flujo (FlowTerm) para su ley de viscosidad.")
        times = np.asarray(sweep['times'], dtype=float)
        if len(times) == 0:
            raise ValueError("El barrido esta vacio.")
        self.period = float(period)
        self.start = float(times[0])
        if len(times) > 1:
            step = np.diff(times)
            if np.ptp(step) > 1e-9 * self.period or abs(len(times) * step[0] - self.period) > 1e-6 * self.period:
                raise ValueError("El promedio necesita un barrido a tiempos uniformes que cubra un periodo sin repetir el final "
                                 "(np.linspace(0, T, n + 1)[:-1]).")
        self.shape = disc.detJw.shape
        self.dim = disc.dim
        self.samples = int(samples)
        self.x = disc.x_gp
        self.bodies = list(flow.moving_bodies)

        velocity = np.zeros(self.shape + (disc.dim,))
        dissipation = np.zeros(self.shape)
        power = []
        kappas = [body.kappa(disc, flow) for body in self.bodies]
        for k, t in enumerate(times):
            x = layout.join({name: sweep['fields'][name][k] for name in layout.names})
            U = np.asarray(sweep['fields']['u'][k], dtype=float)[disc.conn]                  # (nel, nne, dim)
            u = np.matmul(disc.N, U)
            G = np.matmul(U.transpose(0, 2, 1)[:, None], disc.B)                             # G_ab = du_a/dx_b
            eps = 0.5 * (G + np.swapaxes(G, -1, -2))
            hoop = u[..., 0] / disc.radius if disc.axisymmetric else 0.0
            g2 = 2.0 * (np.einsum('egab,egab->eg', eps, eps) + hoop ** 2)
            mu = ops.at_gauss(disc, flow.mu) if term is None else term.viscosity(x, False)[0]
            phi = mu * g2
            p = 0.0
            for body, kappa in zip(self.bodies, kappas):
                c = body.coefficient(disc, kappa, t)
                us = body.motion.velocity_field(disc.x_gp, t)
                slip = u - us
                phi = phi + c * np.einsum('ega,ega->eg', slip, slip)
                p -= float(np.sum(disc.detJw * c * np.einsum('ega,ega->eg', slip, us)))
            velocity += u
            dissipation += phi
            power.append(p)
        self.velocity = velocity / len(times)
        self.dissipation = dissipation / len(times)
        self.power_per_time = np.array(power)
        self.power = float(np.mean(power))
        self._cache = {}

    def check(self, disc):
        if disc.detJw.shape != self.shape or disc.dim != self.dim or not np.allclose(disc.x_gp, self.x):
            raise ValueError("El promedio del periodo es de otra malla: el modelo de calor debe usar la malla del barrido.")

    def _times(self):
        return self.start + self.period * np.arange(self.samples) / self.samples

    def fraction(self, body):

        """<chi> of a part at the Gauss points (nel, ngp)."""

        key = ('chi', id(body))
        if key not in self._cache:
            self._cache[key] = sum(body.fraction(self.x, t) for t in self._times()) / self.samples
        return self._cache[key]

    def flux(self, body):

        """<chi u_s> of a part at the Gauss points (nel, ngp, dim)."""

        key = ('flux', id(body))
        if key not in self._cache:
            self._cache[key] = sum(body.fraction(self.x, t)[..., None] * body.motion.velocity_field(self.x, t)
                                   for t in self._times()) / self.samples
        return self._cache[key]

    def heat_flux(self, disc, rho_cp, solids):

        """The mean flux of heat capacity at the Gauss points (nel, ngp, dim): rhoCp_f <u> + sum (rhoCp_s - rhoCp_f) <chi u_s> over the
        SolidBody list, minus the gradient that makes it free of divergence in the space of the temperature:

            a_c = a - grad phi,    integral grad phi . grad v = integral a . grad v  for every v   (phi fixed at one node)

        so that integral a_c . grad v = 0 for every test function v. Then the columns of the convection matrix add up to zero: what the flux
        carries in at one node it carries out at the others, and the heat out equals the heat generated whatever T is. Without it the
        discrete <u> is free of divergence only against linear pressures (Taylor-Hood) or not at all (PSPG), and the convection of a melt
        with a Peclet number of 1e3 turns that into a few per cent of false heat (twin screw: 6 %). The correction is of the size of that
        error (the mean flux is free of divergence in the continuum)."""

        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        self.check(disc)
        a = ops.at_gauss(disc, rho_cp)[..., None] * self.velocity
        for solid in solids:
            a = a + (solid.rho_cp - ops.at_gauss(disc, rho_cp))[..., None] * self.flux(solid.body)
        conn = np.asarray(disc.conn)
        n = int(conn.max()) + 1
        nne = conn.shape[1]
        Ke = ops.diffusion(disc, 1.0)
        rows = np.repeat(conn, nne, axis=1).ravel()
        cols = np.tile(conn, (1, nne)).ravel()
        K = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
        b = np.bincount(conn.ravel(), weights=ops.gradient_source(disc, a).ravel(), minlength=n)
        used = np.zeros(n, dtype=bool)
        used[conn.ravel()] = True
        free = np.flatnonzero(used)[1:]                       # phi = 0 at one node: Neumann problem, compatible (sum of b = 0)
        phi = np.zeros(n)
        phi[free] = spla.spsolve(K[free][:, free].tocsc(), b[free])
        grad = np.einsum('egia,ei->ega', disc.B, phi[conn])
        return a - grad

    def held(self, solid):

        """<chi_c> of the held core of a SolidBody (zero without a held temperature)."""

        if solid.temperature is None:
            return np.zeros(self.shape)
        key = ('held', id(solid))
        if key not in self._cache:
            self._cache[key] = sum(solid.held(self.x, t) for t in self._times()) / self.samples
        return self._cache[key]


def body_temperature(model, solid, t=None):

    """Temperature of a SolidBody (ht.addSolidBody) from the current solution at the time t (default: the time of the parts in a steady solve):
    {'mean', 'min', 'max' (over the Gauss points inside the part), 'heat' [W; per unit depth in 2D]: the heat that the held temperature takes
    out of the part (positive: the tempering removes heat; 0 without a held temperature)}."""

    disc, layout = model.geometry, model.layout
    t = _moving_time(model) if t is None else float(t)
    T = np.asarray(layout.split(np.array(model._state()))['T'], dtype=float)
    Tg = T[disc.conn] @ disc.N.T
    average = _heat_of(model).period_average
    chi = solid.body.fraction(disc.x_gp, t) if average is None else average.fraction(solid.body)
    w = disc.detJw * chi
    inside = Tg[chi > 0.5]
    out = {'mean': float(np.sum(w * Tg) / max(np.sum(w), 1e-300)),
           'min': float(inside.min()) if inside.size else np.nan, 'max': float(inside.max()) if inside.size else np.nan, 'heat': 0.0}
    if solid.temperature is not None:
        kappa = solid.penalty * solid.k / ops.element_size(disc)[:, None] ** 2
        held = solid.held(disc.x_gp, t) if average is None else average.held(solid)
        out['heat'] = float(np.sum(disc.detJw * kappa * held * (Tg - solid.temperature_at(t))))
    return out


def _heat_of(model):
    physics = model.physics
    for p in physics.__dict__.get('parts', {}).values() or [physics]:
        if hasattr(p, 'solid_bodies'):
            return p
    raise ValueError("El modelo no tiene fisica de calor.")


def _moving_time(model):

    """Time of the parts in a steady solve: that of the flow when there is one (quasi_steady_sweep moves it), else that of the heat."""

    try:
        return float(_flow_of(model).moving_time)
    except ValueError:
        return float(_heat_of(model).moving_time)


def body_loads(model, body, t=None):

    """Force and torque of the fluid on the part at the time t (default: flow.moving_time, the time of a steady solve) from the current solution:
    {'force' (dim,), 'torque' (a number in 2D, about the out-of-plane axis; (3,) in 3D), 'center'}. The torque is about the reference point of
    the part at that time. Per unit depth in 2D."""

    flow = _flow_of(model)
    disc, layout = model.geometry, model.layout
    t = flow.moving_time if t is None else float(t)
    U = np.asarray(layout.split(np.array(model._state()))['u'], dtype=float)
    u = np.matmul(disc.N, U[disc.conn])
    f = body.coefficient(disc, body.kappa(disc, flow), t)[..., None] * (u - body.motion.velocity_field(disc.x_gp, t))
    w = disc.detJw[..., None]
    c = body.motion.center_at(t)
    r = disc.x_gp - c
    if disc.dim == 2:
        torque = float(np.sum(disc.detJw * (r[..., 0] * f[..., 1] - r[..., 1] * f[..., 0])))
    else:
        torque = np.sum(w * np.cross(r, f), axis=(0, 1))
    return {'force': np.sum(w * f, axis=(0, 1)), 'torque': torque, 'center': c}


def _flow_of(model):
    physics = model.physics
    for p in physics.__dict__.get('parts', {}).values() or [physics]:
        if hasattr(p, 'moving_bodies'):
            return p
    raise ValueError("El modelo no tiene fisica de flujo.")


def _timed_parts(model):
    physics = model.physics
    parts = list(physics.__dict__.get('parts', {}).values()) or [physics]
    found = [p for p in parts if hasattr(p, 'moving_bodies') or hasattr(p, 'solid_bodies')]
    if not found:
        raise ValueError("El modelo no tiene piezas moviles (ni de flujo ni de calor).")
    return found


def quasi_steady_sweep(model, times, on_step=None, staged=None):

    """Creeping flow with moving parts as a sequence of steady solves, one per time (the parts at their position of that time): in Stokes flow
    the velocity depends only on the geometry of the instant. on_step(k, t, model) after each solve (a True return stops). The model must be
    configured for a steady study. Returns {'times', 'fields': {name: (n, ...)}, 'loads': [[body_loads per body] per time]}.

    staged: solve first without the viscous heating, then with it from that state (default: when the flow heats a field). The SUPG of the
    heat takes its parameter from the velocity without its derivative, so a Newton that starts from a velocity far from the solution creeps
    (twin screw: 2 s staged against minutes); with the velocity already there it converges in a few iterations.

    Heat: a steady solve with a SolidBody is right for a round part (a cylinder looks the same at every angle). A profile that turns, frozen
    at one angle while its steel moves with u_s, exchanges heat capacity with the melt on its faces, a false source of heat (twin screw:
    +-20 % of the power from one angle to the next). For screws and rotors use the means of the sweep (PeriodAverage and
    ht.setPeriodAverage), or a transient march."""

    parts = _timed_parts(model)
    saved = [p.moving_time for p in parts]
    flow = next((p for p in parts if hasattr(p, 'moving_bodies')), None)
    layout = model.layout
    out_times, fields, loads = [], [], []
    try:
        for k, t in enumerate(times):
            for p in parts:
                p.moving_time = float(t)
            field = None if flow is None else flow.heating_field
            if field is not None and (staged is None or staged):
                flow.heating_field = None
                try:
                    model.solve()
                finally:
                    flow.heating_field = field
            model.solve()
            out_times.append(float(t))
            fields.append({name: np.array(v) for name, v in layout.split(np.array(model._state())).items()})
            loads.append([] if flow is None else [body_loads(model, body, t) for body in flow.moving_bodies])
            sim_logger.info(f"Barrido cuasi-estacionario: t = {t:.6g} ({k + 1}/{len(times)}).")
            if on_step is not None and on_step(k, float(t), model):
                break
    finally:
        for p, s in zip(parts, saved):
            p.moving_time = s
    return {'times': np.array(out_times), 'fields': {name: np.array([f[name] for f in fields]) for name in fields[0]} if fields else {},
            'loads': loads}

# +++++++++++++++++++++++++++++++++++++++++++++++
# Author: Edgar Alejandro Cano Zapata
# E-mail: edgara.cano@outlook.com
# Blog: ---
# +++++++++++++++++++++++++++++++++++++++++++++++

# Incompressible viscous flow: velocity u (vector) and pressure p on the same nodes (Q1/P1 equal order), or Taylor-Hood
# on a quadratic mesh (Q9, T6): quadratic velocity and linear pressure, inf-sup stable (see below).
#
#     rho (du/dt + (u . grad) u) - div(2 mu eps(u)) + grad p = f,      div u = 0,      eps(u) = (grad u + grad u^T) / 2
#
# Creeping flow (Stokes, default) leaves out the inertia (u . grad) u; setInertia(True) solves Navier-Stokes.
# Equal-order elements do not satisfy the inf-sup condition, so the continuity equation carries the
# pressure-stabilizing Petrov-Galerkin term (PSPG, Hughes-Franca-Balestra / Tezduyar), with the momentum residual
# R_M = rho (du/dt + (u . grad) u) + grad p - f - div(sigma~):
#
#     R_u = integral 2 mu eps(u):eps(v) - integral p div v + integral rho (du/dt + (u . grad) u) . v - integral f . v
#           - boundary integral t . v  [+ integral tau rho (u . grad v) . R_M + integral tau_c div u div v]
#     R_p = integral q div u + integral tau grad(q) . R_M
#
# The bracket (SUPG and grad-div/LSIC) is added only with inertia. div(2 mu eps(u_h)) vanishes inside a linear
# element, so R_M uses a recovered continuous stress sigma~ (viscous_projection, default) to stay consistent.
# tau = 1 / sqrt((2 rho |u| / h)^2 + (12 mu / h^2)^2) (Operators.pspg_tau, without the time step): h^2 / (12 mu) for
# creeping flow. A constant q gives integral div u = 0 exactly: the discrete flow rate is conserved globally.
# Transient studies: rho du/dt of the step enters R_M at the new time level (system.time, set by the solver).
#
# Generalized Newtonian fluids (setViscosityLaw): mu(gamma_dot, T) from Source.Physics.Rheology, gamma_dot = sqrt(2 eps:eps),
# with the Newton tangent through dmu/dgamma_dot and dmu/dT. Viscous heating (setViscousHeating): the dissipation
# Phi = mu gamma_dot^2 is a source of the heat equation. Combined with the heat physics, Model(psc=[ff, ht]) and
# heat.setVelocity('u'), velocity, pressure and temperature are solved together (monolithic coupling).
#
# Taylor-Hood (Q2/Q1, P2/P1), chosen by the mesh: Galerkin without PSPG, SUPG or a recovered stress, third order in u and
# second in p. The pressure keeps a value at every node, tied to the vertices (System.restrict_to_linear_subspace).
# setStabilization('SUPG') adds SUPG and PSPG (Tezduyar's SUPG/PSPG) for layers that the mesh does not resolve at high Re, with the
# exact viscous force of the quadratic element in the residual (for a law of viscosity: without it, a small inconsistency). PSPG
# is needed with it: an element with every vertex on a Dirichlet wall (corners of T6 and tet10 meshes) leaves the pressure of its
# vertex to the momentum equation of a single interior node, where the SUPG term nearly cancels the Galerkin coupling (cavity at
# Re = 5000 with T6: pressure error 0.7 at that corner; tet10: 10 on a pressure range of 6). PSPG gives each vertex its own row.
#
# Boundary conditions: velocity (any component, None leaves it free), no slip, symmetry/slip on walls aligned
# with the axes (normal component fixed), outlet (normal traction -p n, optionally fully developed: tangential
# velocity zero) and general tractions. Walls without a condition are traction free. If no boundary sets the
# pressure level (all of it has velocity conditions) the pressure is fixed at one node.


import warnings

import numpy as np
import scipy.sparse as sp

from Source.Physics.Physics import physics
from Source.Pre_processing.Elements import ELEMENTS, element_type_of
from Source.Simulation.PointwiseLaw import PointwiseLaw, cached_law
from Source.Primals.Scalar import scalarField
from Source.Primals.Vector import vectorField
import Source.Simulation.Operators as ops
from Source.enums import ShapeFunctionType
from Source.logger_config import sim_logger


class ff(physics):

    part_name = 'fluid'
    ConstRel = 'ρ ∂u/∂t - ∇.(2μ ε(u)) + ∇p == f,  ∇.u == 0'
    computes_velocity = True     # its velocity is an unknown: CoupledPhysics.setVelocity does not set it

    def __init__(self, model):
        super().__init__(model)

        dim = model._PD
        self.dim = dim

        self.var = {'u': vectorField('u', 'Velocity', 'm/s', ShapeFunctionType.linear, model.mesh, ncomp=dim),
                    'p': scalarField('p', 'Pressure', 'Pa', ShapeFunctionType.linear, model.mesh)}
        self.var['p'].initField(0.0)

        self.mu = getattr(self.mat, 'miu', 1.0)      # dynamic viscosity [Pa s]: number or f(x, y)
        self.rho = getattr(self.mat, 'rho', 0.0)     # density [kg/m3]: transient term and gravity
        self.body_force = None                       # force per unit volume [N/m3]: vector or f(x, y) -> components
        self.Stab = 'PSPG'
        self.viscous_projection = True               # PSPG with the projected viscous stress (consistent on linear elements)
        self.inertia = False                         # Navier-Stokes convection (setInertia)
        self.linearization = 'newton'                # 'newton' or 'picard'
        self.viscosity_law = None                    # generalized Newtonian mu(gamma_dot, T) (setViscosityLaw)
        self.viscosity_fields = []                   # fields read by the viscosity law (T, nut, k and omega, ...)
        self.heating_field = None                    # field that receives the viscous dissipation (setViscousHeating)
        self.buoyancy = []                           # Boussinesq terms (field, beta, reference, g) (setBoussinesq)

        self.pressure_reference = None               # (node id, value)
        self.density_law = None                      # rho(p, T) of a compressible flow (setDensityLaw)
        self.density_options = {}
        self.grad_div = None                         # gamma of the grad-div term (setGradDiv)
        self.slip_walls = []                         # (edges, tangential component, law) (addBC_SlipLawEdges)
        self.direction_walls = []                    # walls not aligned with the axes: {'edges', 'kind': 'normal' | 'tangent', 'law'}
        self.surface_tension = []                    # (edges, gamma) of the free surfaces with surface tension (addBC_FreeSurfaceEdges)
        self.surface_tension_dt = None               # time step of the semi-implicit surface tension (MovingFreeSurface sets it): None, explicit
        self.contact_lines = []                      # (nodes, gamma, angle, tangent): contact lines of a free surface with a wall (addBC_ContactLine)
        self.moving_bodies = []                      # rigid parts superposed on the mesh (addMovingBody: screws, rotors, impellers)
        self.moving_time = 0.0                       # time of the parts in a steady solve; start of their motion in a transient one
        self.pspg_bodies = True                      # the parts in the residual and tau of PSPG (ImmersedPSPGTerm)
        self.rotating_frames = []                    # zones solved in a rotating frame (addRotatingFrame: MRF / SRF)

        # A quadratic mesh means Taylor-Hood: inf-sup stable, so without PSPG or the stress it needs
        self.taylor_hood = bool(ELEMENTS[element_type_of(model.mesh)].linear_subspace)
        self.taylor_hood_supg = False
        if self.taylor_hood:
            self.Stab = None
            self.viscous_projection = False

    @property
    def physics_description(self):

        regime = 'Laminar flow (Navier-Stokes)' if self.inertia else 'Creeping flow (Stokes)'
        extras = []
        if self.viscosity_law is not None:
            extras.append(f"{type(self.viscosity_law).__name__} viscosity")
        if self.heating_field is not None:
            extras.append('viscous heating')
        if self.buoyancy:
            extras.append('Boussinesq buoyancy (' + ', '.join(b[0] for b in self.buoyancy) + ')')

        return regime + (f", {', '.join(extras)}" if extras else '')

    # ----- properties -----

    def setViscosity(self, mu):

        """Constant (Newtonian) viscosity [Pa s]: a number or a function of the coordinates. Removes a viscosity law."""

        self.mu = mu
        self.viscosity_law = None
        self.viscosity_fields = []

    def setViscosityLaw(self, law, temperature='T', fields=None):

        """Generalized Newtonian fluid: mu(gamma_dot, T) from Source.Physics.Rheology (power law, Carreau-Yasuda,
        Cross, Cross-WLF, Bingham, Herschel-Bulkley, Arrhenius shift, ...). The problem becomes nonlinear
        (ProblemType.nonlinear). A law that reads a field (uses_temperature) takes it from the scalar field named
        `temperature`: 'T' for the heat physics (Model(psc=[ff, ht])), or any other one, e.g. 'nut' for the eddy
        viscosity of a turbulence model. A law with uses_pressure (Cross-WLF with D3) also reads 'p'. A law of several
        fields, law(gamma2, f1, f2, ...), names them in `fields`
        (e.g. ('k', 'omega', 'wall_distance') for k-omega SST). Shear-thinning laws converge best starting from a
        Newtonian solution (solve with setViscosity first, then switch the law on and solve again)."""

        self.viscosity_law = law
        if fields is not None:
            self.viscosity_fields = list(fields)
        else:
            self.viscosity_fields = [temperature] if getattr(law, 'uses_temperature', False) else []
            if getattr(law, 'uses_pressure', False):
                self.viscosity_fields = self.viscosity_fields + ['p']
                warnings.warn("La ley lee la presion 'p' del flujo como presion ABSOLUTA (D3 en T* = D2 + D3 p): fije la presion de la "
                              "salida al nivel real (p. ej. 1e5 Pa), o la ley vera una presion relativa y subestimara la viscosidad.",
                              stacklevel=2)

    @property
    def temperature_field(self):

        """The field read by a one-field viscosity law (None if the law reads none or several)."""

        return self.viscosity_fields[0] if len(self.viscosity_fields) == 1 else None

    def setViscousHeating(self, on=True, field='T'):

        """Viscous dissipation Phi = mu gamma_dot^2 [W/m3] as a heat source of the field `field` (default 'T', the
        heat physics in the same model). Nonlinear (quadratic in the velocity gradient)."""

        self.heating_field = field if on else None

    def setBoussinesq(self, g, beta, reference, field='T'):

        """Boussinesq buoyancy: body force -rho0 beta (phi - reference) g, with phi the field `field` of the same model
        (default 'T': Model(psc=[ff, ht]); a concentration for solutal buoyancy). rho0 is the density of the material,
        beta the expansion coefficient [1/K or per unit of phi] and g the gravity vector, e.g. (0, -9.81). The
        hydrostatic part rho0 g is absorbed into the pressure, so p is the deviation from it. Call once per field
        (thermal and solutal buoyancy add up); setBoussinesq(..., beta=0) removes the field. Nonlinear coupling: use
        ProblemType.nonlinear."""

        self.buoyancy = [b for b in self.buoyancy if b[0] != field]
        if beta:
            self.buoyancy.append((field, float(beta), float(reference), np.asarray(g, dtype=float)))

    def setDensity(self, rho):
        self.rho = rho

    def setDensityLaw(self, law, temperature='T', ambient=1.0e5, compression_heating=False, T=None):

        """Compressible flow with the density rho(p, T) of `law` (an object with density(p, T), e.g. Rheology.TaitPVT, or a function
        rho(p, T) written with jax.numpy), p absolute [Pa] = the pressure of the model + `ambient`, T from the field `temperature`
        (Model(psc=[ff, ht])) or the fixed value T without one. Continuity in conservative form, scaled by the density of the material
        rho_ref (its order, for the conditioning): (1 / rho_ref) [d rho / dt + div(rho u)] = 0, so that the mass is balanced exactly; the
        time derivative enters through the step (BDF2 or implicit Euler), which is what makes a packing pressure. The viscous stress gets
        -2/3 mu div(u) I. compression_heating: the source beta T Dp/Dt of the temperature (beta = -d ln rho / dT, T absolute). The
        inertia and rho Cp of the heat keep the density of the material. Taylor-Hood only (the PSPG of equal order assumes div u = 0). Plane, axisymmetric
        (div u carries u_r / r and the radial equation the hoop term -2/3 mu div u / r) and 3D. None makes the flow incompressible again."""

        if law is not None and not self.taylor_hood:
            raise ValueError("El flujo compresible necesita Taylor-Hood: una malla cuadratica (order=2).")
        self.density_law = law
        self.density_options = {'temperature': temperature if T is None else None, 'ambient': float(ambient), 'T': T,
                                'heating': bool(compression_heating)}

    def addMovingBody(self, body):

        """A rigid part that moves through the fixed mesh (Source/Physics/MovingBody.py: MovingBody with a shape of Shapes.py and a
        RigidMotion): the flow is forced to its rigid velocity inside it by a penalty. Steady solves place it at self.moving_time; transient ones
        move it with the time of the step, from self.moving_time. Returns the body."""

        self.moving_bodies.append(body)
        return body

    def addRotatingFrame(self, omega, center, axis=(0.0, 0.0, 1.0), region=None, name=None):

        """A zone solved in the frame that turns at omega [rad/s] about center (about z in 2D, about `axis` in 3D): Coriolis and centrifugal
        forces in the absolute-velocity formulation (Source/Physics/RotatingFrame.py; MRF, or SRF with region=None, the whole domain).
        Needs inertia (setInertia). Velocity conditions stay absolute: a wall that turns with the zone takes frame.wall_velocity(x).
        Returns the RotatingFrame."""

        from Source.Physics.RotatingFrame import RotatingFrame
        frame = RotatingFrame(omega, center, axis=axis, region=region, name=name)
        if frame.dim != self.dim:
            raise ValueError(f"El marco rotatorio es {frame.dim}D y el flujo {self.dim}D.")
        self.rotating_frames.append(frame)
        return frame

    def setBodyForce(self, f):

        """Force per unit volume [N/m3]: a constant vector, or a function f(x, y) returning the components."""

        self.body_force = f

    def setGravity(self, g):

        """Body force rho g with the material density (a constant density)."""

        self.body_force = self.rho * np.asarray(g, dtype=float)

    def setStabilization(self, method='PSPG'):

        """'PSPG' (default of equal order) or None (only stable with inf-sup elements, not with equal order). With Taylor-Hood, no
        stabilization of the pressure is needed: None, or 'SUPG' for convection-dominated flows on coarse meshes (SUPG/PSPG on the
        momentum residual)."""

        if method not in (None, 'PSPG', 'SUPG'):
            raise ValueError(f"Estabilizacion desconocida: {method!r} (use 'PSPG', 'SUPG' o None).")
        if method == 'PSPG' and self.taylor_hood:
            raise ValueError("Taylor-Hood (malla cuadratica) es estable sin estabilizacion de la presion.")
        if method == 'SUPG' and not self.taylor_hood:
            raise ValueError("SUPG sin PSPG solo es para Taylor-Hood: con igual orden, setInertia ya lo incluye.")

        self.taylor_hood_supg = method == 'SUPG'
        self.Stab = 'PSPG' if method == 'PSPG' else None

    def setInertia(self, on=True, linearization='newton'):

        """Navier-Stokes: adds the convection rho (u . grad) u (with SUPG and grad-div stabilization). The problem
        becomes nonlinear (ProblemType.nonlinear). linearization: 'newton' (full tangent of the convection, fast near
        the solution) or 'picard' (u_old . grad u, slower but more robust). For high Reynolds numbers solve a sequence
        of increasing velocities, each starting from the previous solution."""

        if linearization not in ('newton', 'picard'):
            raise ValueError(f"Linealizacion desconocida: {linearization!r} (use 'newton' o 'picard').")
        if on and not np.all(np.asarray(self.rho) > 0):
            raise ValueError(f"Navier-Stokes necesita una densidad positiva y el flujo tiene rho = {np.asarray(self.rho).min():g} (el valor por defecto "
                             "sin dato es 0, sin inercia). Dela en el material, material('X', miu=..., rho=...), o con setDensity(rho).")

        self.inertia = bool(on)
        self.linearization = linearization

    def setVelocity(self, v):
        raise AttributeError("La velocidad de 'ff' es una incognita, no un dato: impongala con addBC_Velocity, addBC_VelocityEdges o "
                             "addBC_NoSlipEdges. Para que el calor o una especie se convecten con este flujo, ponga la velocidad en esa fisica: "
                             "model.physics.heat.setVelocity('u') (o el nombre del campo de velocidad).")

    def setGradDiv(self, gamma):

        """Adds integral of gamma div(u) div(v) [gamma in Pa s: number or f(x, y)]. It vanishes for the exact solution, so it is
        consistent, and it pulls the discrete div(u) towards zero: Taylor-Hood has div(u) = 0 only against the pressure test
        functions, and a scalar convected by such a flow gains or loses the integral of c phi div(u) (heat and species use the
        convective form). With inertia, LSIC already adds rho |u| h / 2, small near the walls; gamma is on top of it. A large gamma
        locks the velocity on meshes that cannot represent divergence-free fields: start near rho U L or the viscosity. None removes it."""

        self.grad_div = gamma

    def setPressureReference(self, point=None, value=0.0, node=None):

        """Fixes the pressure at a node (the one closest to `point`, or `node`). Needed only when every boundary
        has velocity conditions; without it the first node is used automatically in that case."""

        candidates = self._pressure_nodes()

        if node is None:
            xy = np.array([self.modelRef.mesh.NL[k].coor[:self.dim] for k in candidates], dtype=float)
            node = candidates[int(np.argmin(np.linalg.norm(xy - np.asarray(point, dtype=float), axis=1)))]
        elif int(node) not in candidates:
            raise ValueError(f"El nodo {node} no es un vertice: en Taylor-Hood la presion solo se fija en los vertices.")

        self.pressure_reference = (int(node), float(value))

    def _pressure_nodes(self):

        """Nodes where the pressure is an independent unknown: all of them, or the vertices with Taylor-Hood."""

        mesh = self.modelRef.mesh
        if not self.taylor_hood:
            return list(range(mesh.getNoN()))

        element = ELEMENTS[element_type_of(mesh)]
        n_vertices = element.n_nodes - len(element.linear_subspace)
        return np.unique(mesh.conn[:, :n_vertices]).tolist()

    # ----- weak form -----

    def _nonlinear(self):

        """True if the flow needs the nonlinear term: inertia, a viscosity law, viscous heating or buoyancy."""

        return (self.inertia or self.viscosity_law is not None or self.heating_field is not None
                or bool(self.buoyancy))

    def add_terms(self, system, model, disc, layout):

        ru = layout.element_dofs(disc.conn, 'u')
        rp = layout.element_dofs(disc.conn, 'p')

        for name in (*self.viscosity_fields, self.heating_field, *(b[0] for b in self.buoyancy)):
            if name is not None and name not in layout.names:
                raise ValueError(f"La fisica de flujo usa el campo '{name}', que no existe en el modelo "
                                 "(combine con la fisica de calor: Model(psc=[ff, ht])).")

        if self.rotating_frames:
            if not self.inertia:
                raise ValueError("El marco rotatorio necesita la inercia: flow.setInertia(True) (sin ella no hay Coriolis ni centrifuga).")
            if disc.axisymmetric:
                raise ValueError("El marco rotatorio necesita una malla plana o 3D (la axisimetria no tiene componente de giro).")

        system.require_constraint(layout.dofs('p')[:, 0])
        for edges, tangential, law in self.slip_walls:
            system.add_term(WallSlipTerm(system, disc.facets(edges), tangential, law))
        self._add_direction_walls(system, disc, layout)
        if self.taylor_hood:
            system.restrict_to_linear_subspace('p')

        D = ops.divergence(disc)
        A = layout.scatter_matrix(-np.swapaxes(D, 1, 2), ru, rp) + layout.scatter_matrix(D, rp, ru)
        if self.viscosity_law is None:
            A = A + layout.scatter_matrix(ops.viscous(disc, self.mu), ru, ru)
        if self.grad_div is not None:
            A = A + layout.scatter_matrix(ops.grad_div(disc, self.grad_div), ru, ru)
        system.add_matrix(A)

        f = None if self.body_force is None else ops._velocity(disc, self.body_force)
        if f is not None:
            system.add_vector(layout.scatter_vector(ops.vector_source(disc, f), ru))

        for edges, gamma in self.surface_tension:
            system.add_vector(self._surface_tension_force(disc, layout, edges, gamma))
            if self.surface_tension_dt is not None:
                system.add_matrix(self._surface_tension_matrix(disc, layout, edges, gamma * self.surface_tension_dt))

        for nodes, gamma, angle, tangent in self.contact_lines:
            system.add_vector(self._contact_line_force(disc, layout, nodes, gamma, angle, tangent))

        has_density = np.any(np.asarray(self.rho) > 0)
        if has_density:
            system.add_mass(layout.scatter_matrix(ops.vector_mass(disc, self.rho), ru, ru))

        if self._nonlinear():
            self._add_flow_term(system, model, disc, layout, f)
        elif self.Stab == 'PSPG':
            tau = ops.pspg_tau(disc, self.mu, self.rho)                       # no dt: see FlowTerm
            system.add_matrix(layout.scatter_matrix(ops.diffusion(disc, tau), rp, rp))
            if f is not None:
                system.add_vector(layout.scatter_vector(ops.gradient_source(disc, tau[..., None] * f), rp))
            if has_density:
                system.add_mass(layout.scatter_matrix(ops.pspg_mass(disc, tau * ops.at_gauss(disc, self.rho)), rp, ru))
            if self.viscous_projection:
                S = (ops.pspg_weight(disc, tau) @ ops.recovered_stress_divergence(disc, self.mu)).tocoo()
                p_dofs, u_dofs = layout.dofs('p')[:, 0], layout.dofs('u').ravel()
                system.add_matrix(sp.coo_matrix((-S.data, (p_dofs[S.row], u_dofs[S.col])),
                                                shape=(layout.ndof, layout.ndof)).tocsr())

        if self.density_law is not None:
            system.add_term(CompressibleTerm(system, self))

        if self.moving_bodies:
            from Source.Physics.MovingBody import ImmersedBodyTerm, ImmersedPSPGTerm
            terms = [ImmersedBodyTerm(system, self, body) for body in self.moving_bodies]
            for term in terms:
                system.add_term(term)
            if self.pspg_bodies:
                flow_term = next((t for t in system._terms if isinstance(t, FlowTerm)), None)
                if flow_term is not None:
                    flow_term.bodies = terms
                elif self.Stab == 'PSPG':
                    system.add_term(ImmersedPSPGTerm(system, self, terms))

        reference = self.pressure_reference
        if reference is None and self.density_law is None and not self._pressure_level_set(model):
            reference = (self._pressure_nodes()[0], 0.0)
            sim_logger.info(f"Ningun contorno fija la presion: p = 0 en el nodo {reference[0]} (use setPressureReference).")
        if reference is not None:
            system.set_dirichlet(layout.node_dofs('p', reference[0])[0], reference[1])

    def _add_flow_term(self, system, model, disc, layout, f):

        """Viscosity law, convection, viscous heating and the residual-based stabilization (PSPG, SUPG, LSIC) as one
        nonlinear term. In transient studies the term reads the time derivative of the step from system.time, so
        rho du/dt enters the stabilized momentum residual at the new time level (no frozen stabilized masses)."""

        V = Q = None
        if self.taylor_hood_supg and self.viscosity_law is None:
            V = ops.stress_divergence(disc, self.mu)
        elif self.viscous_projection:
            if self.viscosity_law is None:
                V = ops.recovered_stress_divergence(disc, self.mu)
            else:
                Q = ops.gauss_stress_divergence(disc)

        system.add_term(FlowTerm(system, self, f, V, Q, mesh_velocity=model.mesh_velocity))

    def schur_diagonal(self, system, x):

        """Lumped pressure mass matrix over the viscosity at the state x, per node: integral phi_i / mu, with phi_i the
        pressure basis. 1 at the non-vertex nodes of Taylor-Hood, whose rows are a relation with the vertices."""

        disc, layout = system.disc, system.layout

        term = next((t for t in system._terms if isinstance(t, FlowTerm)), None)
        mu = ops.at_gauss(disc, self.mu) if term is None else term.viscosity(x, False)[0]

        rows = layout.element_dofs(disc.conn, 'p')
        dofs = layout.dofs('p')[:, 0]
        mass = layout.scatter_vector(np.einsum('eg,gi,eg->ei', disc.detJw, disc.N, 1.0 / mu), rows)

        if system._restriction is None:
            return mass[dofs]

        mass = system._restrict(mass)[dofs]
        return np.where(mass > 0.0, mass, 1.0)

    def _pressure_level_set(self, model):

        """True if a traction, an outlet or a Dirichlet pressure fixes the level of the pressure."""

        if any(bc['type'] in ('Traction', 'NormalTraction') for bc in self.facet_bcs):
            return True

        return any(node.BC and node.BC.get('p', {}).get('type') == 'Dirichlet' for node in model.mesh.NL)

    # ----- results -----

    def flowRate(self, edges, u=None):

        """Outgoing flow rate integral of u . n over the edges; u: nodal velocity (default: current).

        Plane: per unit depth [m2/s]. Axisymmetric: the volumetric flow rate through the surface of revolution,
        2 pi integral of u . n r ds [m3/s]."""

        disc = self.modelRef.geometry
        facets = disc.facets(edges)
        U = self.var['u'].values if u is None else np.asarray(u, dtype=float)
        uq = np.einsum('qk,fka->fqa', facets.N, U[facets.nodes])
        q = float(np.sum(np.einsum('fqa,fqa->fq', uq, facets.normals) * facets.detJw))

        return 2.0 * np.pi * q if disc.axisymmetric else q

    def boundaryForce(self, edges, rate=None):

        """Force of the fluid on the boundary formed by `edges` (a wall, an obstacle) [N per unit depth; N in
        axisymmetric], from the reactions: the momentum residual at the nodes of those edges, assembled without the
        boundary conditions, is the consistent integral of sigma . n (more accurate than integrating the stress of the
        discrete solution along the boundary). Returns (F_x, F_y): drag and lift for a flow along x.

        rate: time derivative of the solution vector (transient: e.g. (x_n - x_{n-1}) / dt) to include the inertia
        rho du/dt of the elements next to the boundary. Use the current state of the model's fields.
        """

        model = self.modelRef
        system, layout = model._system(), model.layout
        x = model._state()

        saved, system.time = system.time, None
        try:
            _, R = system._assemble(x)
        finally:
            system.time = saved
        if rate is not None:
            R = R + system.mass() @ np.asarray(rate, dtype=float)

        nodes = np.unique(np.ravel(edges))
        force = -R[layout.node_dofs('u', nodes)].sum(axis=0)

        return 2.0 * np.pi * force if model.geometry.axisymmetric else force

    def boundaryTorque(self, edges, center, rate=None):

        """Torque of the fluid on the boundary formed by `edges` about `center`, from the same reactions as boundaryForce: sum of
        (x_n - c) x F_n over its nodes. Plane: the z component per unit depth [N m/m]; 3D: the vector [N m]. Power to turn a wall at
        omega: -torque . omega."""

        model = self.modelRef
        if model.geometry.axisymmetric:
            raise ValueError("En axisimetria el par sobre el eje es nulo sin componente de giro.")
        system, layout = model._system(), model.layout
        x = model._state()

        saved, system.time = system.time, None
        try:
            _, R = system._assemble(x)
        finally:
            system.time = saved
        if rate is not None:
            R = R + system.mass() @ np.asarray(rate, dtype=float)

        nodes = np.unique(np.ravel(edges))
        F = -R[layout.node_dofs('u', nodes)]
        r = np.asarray(model.mesh.coords, dtype=float)[nodes, :self.dim] - np.asarray(center, dtype=float)
        if self.dim == 2:
            return float(np.sum(r[:, 0] * F[:, 1] - r[:, 1] * F[:, 0]))
        return np.cross(r, F).sum(axis=0)

    def derived_fields(self, model):

        """Nodal shear rate gamma_dot = sqrt(2 eps:eps) and, with a viscosity law, the viscosity (both projected
        from the Gauss points)."""

        disc = model.geometry
        U = np.asarray(self.var['u'].values, dtype=float)
        G = disc.gradient(U)
        eps = 0.5 * (G + np.swapaxes(G, -1, -2))
        g2 = 2.0 * np.einsum('egab,egab->eg', eps, eps)
        if disc.axisymmetric:
            g2 = g2 + 2.0 * (disc.interpolate(U)[..., 0] / disc.radius) ** 2      # hoop strain u_r / r
        out = {'shear_rate': disc.project(np.sqrt(g2))}

        if self.viscosity_law is not None:
            F = [disc.interpolate(np.asarray(model.physics.var[name].values, dtype=float)) for name in self.viscosity_fields]
            law = _pointwise_viscosity(self.viscosity_law, len(F))
            values, _ = law(np.stack([g2] + (F or [np.zeros(g2.shape)]), axis=-1).reshape(-1, max(len(F), 1) + 1))
            out['viscosity'] = disc.project(values.reshape(g2.shape))

        return out

    # ----- boundary conditions -----

    def _set_velocity(self, node_id, values):

        """Merges a velocity condition into the node: entries that are not None replace the previous ones."""

        node = self.modelRef._mesh.NL[node_id]
        values = list(values)

        if len(values) != self.dim:
            raise ValueError(f"La velocidad tiene {self.dim} componentes; se dieron {len(values)}.")

        old = node.BC.get('u')
        merged = list(old['value']) if old and old.get('type') == 'Dirichlet' else [None] * self.dim

        for c, v in enumerate(values):
            if v is not None:
                merged[c] = float(v)

        node.BC['u'] = self.setDirichletBC(merged)
        if old and old.get('time') is not None:
            node.BC['u']['time'] = old['time']                 # a time function (setBCTime) stays

    def _edge_nodes(self, edges):
        return sorted({int(n) for edge in edges for n in edge})

    def _normal_component(self, edges):

        """Index of the axis normal to facets (edges in 2D, faces in 3D) that all lie on planes normal to one axis: the axis along
        which every node of a facet has the same coordinate."""

        xy = self.modelRef.mesh.coords[:, :self.dim]
        components = set()

        for edge in edges:
            points = xy[list(edge)]
            spread = points.max(axis=0) - points.min(axis=0)
            flat = np.flatnonzero(spread < 1e-9 * max(spread.max(), 1e-300))
            if len(flat) != 1:
                raise ValueError("La condicion de simetria/deslizamiento solo admite facetas alineadas con los ejes.")
            components.add(int(flat[0]))

        if len(components) != 1:
            raise ValueError("Las facetas de una condicion de simetria deben ser todas horizontales o todas verticales "
                             "(en 3D, normales todas al mismo eje).")

        return components.pop()

    def addBC_Velocity(self, id: int, u):

        """Velocity at a node: a sequence with one value per component (None leaves the component free)."""

        self._set_velocity(id, u)

    def addBC_VelocityEdges(self, edges, u):

        """Velocity on every node of the edges: a sequence (None = free component) or a function u(x, y) returning one.

        Corners shared with another condition keep the last value assigned to each component.
        """

        nodes = self.modelRef._mesh.NL

        for node_id in self._edge_nodes(edges):
            self._set_velocity(node_id, u(*nodes[node_id].coor[:self.dim]) if callable(u) else u)

    def addBC_NoSlipEdges(self, edges):

        """Fixed wall: u = 0."""

        self.addBC_VelocityEdges(edges, [0.0] * self.dim)

    def _aligned(self, edges):

        """The axis normal to the facets if they are all aligned with the axes, else None (a wall in any direction)."""

        try:
            return self._normal_component(edges)
        except ValueError:
            return None

    def _add_direction_walls(self, system, disc, layout):

        """Walls in any direction: u . n = 0 (symmetry, slip) or u . t = 0 (a fully developed outlet) at every node, from the normal of the
        facets averaged at the node. The constraint is one dof of the node tied to the others (System.tie_dofs): the component with
        the largest weight of the direction follows the rest. A node with as many independent directions as dimensions (a corner of two
        walls) has no velocity; one that also has components fixed by other conditions follows them."""

        if not self.direction_walls:
            return

        dim, nodes_bc = self.dim, self.modelRef._mesh.NL
        directions = {}

        for wall in self.direction_walls:
            fs = disc.facets(wall['edges'])
            accumulated = np.zeros((disc.n_nodes, dim))
            np.add.at(accumulated, fs.nodes, np.einsum('fq,qi,fqa->fia', fs.detJw, fs.N, fs.normals))

            for node in np.unique(fs.nodes):
                n = accumulated[node] / np.linalg.norm(accumulated[node])
                directions.setdefault(int(node), []).append(n if wall['kind'] == 'normal' else np.array([-n[1], n[0]]))

            if wall['law'] is not None:
                system.add_term(ObliqueSlipTerm(system, fs, wall['law']))

        ties, dofs = {}, layout.dofs('u')

        for node, vectors in directions.items():
            old = nodes_bc[node].BC.get('u')
            fixed = [c for c, v in enumerate(old['value']) if v is not None] if old and old.get('type') == 'Dirichlet' else []
            independent = [np.eye(dim)[c] for c in fixed]

            for v in vectors:
                if np.linalg.matrix_rank(np.array(independent + [v]), tol=1e-8) > len(independent):
                    independent.append(v)

            free = [c for c in range(dim) if c not in fixed]
            if not free:
                continue

            if fixed and any(old['value'][c] != 0.0 for c in fixed):
                raise ValueError(f"El nodo {node} tiene una velocidad impuesta distinta de cero en una pared no alineada con los ejes.")

            if len(independent) >= dim:
                system.set_dirichlet(dofs[node, free], 0.0)
                continue

            # fewer directions than components: the wall constraints, written on the free components, leave some of them as masters
            for pivot, masters in _eliminate(np.array(independent[len(fixed):])[:, free]):
                ties[int(dofs[node, free[pivot]])] = [(int(dofs[node, free[j]]), w) for j, w in masters]

        if ties:
            system.tie_dofs(ties)

    def addBC_SymmetryEdges(self, edges):

        """Symmetry plane or slip wall: normal velocity zero, no shear traction. With walls that are not aligned with the axes the condition
        is applied by tying the velocity components at each node (normals averaged at the nodes, exact on a straight wall)."""

        normal = self._aligned(edges)
        if normal is None:
            self.direction_walls.append({'edges': list(edges), 'kind': 'normal', 'law': None})
            return

        values = [None] * self.dim
        values[normal] = 0.0

        self.addBC_VelocityEdges(edges, values)

    addBC_SlipEdges = addBC_SymmetryEdges

    def addBC_SlipLawEdges(self, edges, law):

        """Wall that slips: no flow through it, and a shear stress given by the slip velocity (NavierSlip, PowerSlip of
        Source.Physics.Rheology). In 3D the law acts on the magnitude of the tangential velocity, along it: tau = tau(|u_s|) u_s / |u_s|.
        The wall can have any direction (see addBC_SymmetryEdges). The problem becomes nonlinear if the law is: use ProblemType.nonlinear always."""

        normal = self._aligned(edges)
        if normal is None:
            self.direction_walls.append({'edges': list(edges), 'kind': 'normal', 'law': law})
            return
        values = [None] * self.dim
        values[normal] = 0.0
        self.addBC_VelocityEdges(edges, values)
        tangential = [c for c in range(self.dim) if c != normal]        # one component in 2D, two in 3D
        self.slip_walls.append((list(edges), tangential[0] if self.dim == 2 else tuple(tangential), law))

    def addBC_OutletEdges(self, edges, p=0.0, fully_developed=True):

        """Outlet with the pressure p (normal traction -p n); p is a number or a function of the coordinates.

        fully_developed=True also fixes the tangential velocity to zero (edges aligned with the axes), which makes the
        stress form of the viscous term compatible with a fully developed (Poiseuille) profile. With False the outlet
        only prescribes the normal traction (and leaves no shear traction).
        """

        self.facet_bcs.append({'type': 'NormalTraction', 'field': 'u', 'facets': list(edges), 'pressure': p})

        if fully_developed and self._aligned(edges) is None:
            if self.dim != 2:
                raise NotImplementedError("Una salida desarrollada que no esta alineada con los ejes solo se admite en 2D.")
            self.direction_walls.append({'edges': list(edges), 'kind': 'tangent', 'law': None})
        elif fully_developed:
            normal = self._normal_component(edges)
            values = [0.0] * self.dim
            values[normal] = None
            self.addBC_VelocityEdges(edges, values)

    def addBC_FreeSurfaceEdges(self, edges, gamma=0.0, pressure=0.0):

        """A free surface: the traction on the fluid is -(pressure + gamma kappa) n, with n the outward normal, kappa = div_s n the mean curvature
        (positive for a drop: the pressure inside is higher) and pressure that of the medium outside. The pressure term is a normal traction;
        the surface tension is the force of a membrane of tension gamma (see _surface_tension_force) on the current geometry, so it must be
        assembled again when the surface moves (MovingFreeSurface does it: the system is built at every solve).

        The ends of the surface must lie on a symmetry plane or axis, or on a wall at 90 degrees: the contact line term gamma t . v of the
        weak form is left out (it vanishes there). Without surface tension (gamma = 0) it is a normal traction with pressure."""

        self.addBC_OutletEdges(edges, pressure, fully_developed=False)
        if gamma:
            self.surface_tension.append((list(edges), float(gamma)))

    def _surface_tension_force(self, disc, layout, edges, gamma):

        """Nodal force vector -gamma integral of div_s(N_i e_a) dA on the facets of the free surface, on the current geometry.

        The weak form of the jump of traction gamma kappa n uses integral kappa n . v dA = integral div_s v dA (minus the term of the ends of the
        surface), and div_s(N e_a) = e_a . grad_s N with grad_s N = J (J^T J)^-1 dN/dxi, J = dx/dxi of the facet (a line in 2D, a face in 3D); a
        surface of revolution adds the hoop stretch N delta_{a r} / r to div_s. The force is inward for a convex surface."""

        fs, Nf, grad_s = self._surface_gradients(disc, edges)

        w = fs.detJw
        force = np.einsum('fq,fqka->fka', w, grad_s)
        if disc.axisymmetric:
            r = np.maximum(fs.x[..., 0], 1e-300)
            hoop = np.einsum('fq,qk->fk', w / r, Nf)                           # N_i / r times the area element r ds
            force[:, :, 0] += hoop

        rows = layout.element_dofs(fs.nodes, 'u')
        return layout.scatter_vector(-gamma * force.reshape(len(fs.nodes), -1), rows)

    def addBC_ContactLine(self, nodes, gamma, angle, tangent):

        """The contact line where a free surface with surface tension gamma meets a wall, at the static contact angle `angle` (degrees, measured inside
        the liquid between the wall and the surface). nodes: the nodes of the surface on the wall (in 2D, the end of the surface; axisymmetric: the circle
        of that radius). tangent: the unit vector along the wall that points away from the liquid, one for all the nodes or one per node.

        Young's condition replaces the term gamma t_s . v of the end of the surface in the weak form (t_s: the conormal of the surface, which makes the
        angle of the surface with the wall) by gamma cos(angle) t_w . v, with t_w the tangent of the wall pointing outward: a force gamma cos(angle) t_w
        on the fluid at the line (times the radius if axisymmetric), outward if the angle is below 90 degrees (a liquid that wets) and inward above it.
        With 90 degrees it vanishes: the case that addBC_FreeSurfaceEdges assumes. The wall must let the liquid slide (a symmetry edge or a slip law:
        with no slip the line cannot move and the force at the line is a singularity of the flow); only the component of the force along the wall acts
        when the wall is impermeable. 2D and axisymmetric: a line of a 3D surface is not implemented."""

        if self.dim == 3:
            raise NotImplementedError("addBC_ContactLine: la linea de contacto de una superficie 3D no esta implementada.")
        nodes = [int(n) for n in np.atleast_1d(nodes)]
        tangent = np.broadcast_to(np.asarray(tangent, dtype=float), (len(nodes), self.dim))
        self.contact_lines.append((nodes, float(gamma), float(angle), tangent / np.linalg.norm(tangent, axis=1, keepdims=True)))

    def _contact_line_force(self, disc, layout, nodes, gamma, angle, tangent):

        """Nodal force vector gamma cos(angle) t_w at the contact nodes (times the radius of an axisymmetric line)."""

        force = np.zeros(layout.ndof)
        weight = disc.node_xy[nodes, 0] if disc.axisymmetric else np.ones(len(nodes))
        values = gamma * np.cos(np.radians(angle)) * weight[:, None] * tangent
        force[layout.node_dofs('u', nodes)] += values
        return force

    @staticmethod
    def _surface_gradients(disc, edges):

        """The facets of the surface, their shape functions at the quadrature points and the surface gradient of each, (nf, nq, nnf, dim)."""

        fs = disc.facets(edges)
        facet = ELEMENTS[disc.element.facet_element]
        points, _ = facet.quadrature(disc.order)
        Nf, dNf = facet.shape(points)
        coords = disc.node_xy[fs.nodes]                                        # (nf, nnf, dim)
        J = np.einsum('fka,qkb->fqab', coords, dNf)                            # (nf, nq, dim, dim_f)
        metric = np.einsum('fqab,fqac->fqbc', J, J)

        return fs, Nf, np.einsum('fqab,fqbc,qkc->fqka', J, np.linalg.inv(metric), dNf)

    def _surface_tension_matrix(self, disc, layout, edges, coefficient):

        """coefficient * integral grad_s u : grad_s v dA (plus the hoop stretch u_r v_r / r^2 of a surface of revolution) on the facets of the free
        surface: the semi-implicit surface tension of Bansch (2001) and Hysing (2007). With coefficient = gamma dt, it is the change of the force of the
        membrane while the surface moves with the velocity of the step, taken implicitly: it makes the step stable for any dt (the explicit one
        needs dt < sqrt(rho h^3 / (pi gamma))), and tends to zero with dt."""

        fs, Nf, grad_s = self._surface_gradients(disc, edges)
        nf, nq, nnf, dim = grad_s.shape
        w = fs.detJw
        K = coefficient * np.einsum('fq,fqia,fqja->fij', w, grad_s, grad_s)    # (nf, nnf, nnf), the same for every component
        full = np.zeros((nf, nnf, dim, nnf, dim))
        for c in range(dim):
            full[:, :, c, :, c] = K
        if disc.axisymmetric:
            r = np.maximum(fs.x[..., 0], 1e-300)
            full[:, :, 0, :, 0] += coefficient * np.einsum('fq,qi,qj->fij', w / r ** 2, Nf, Nf)
        rows = layout.element_dofs(fs.nodes, 'u')
        return layout.scatter_matrix(full.reshape(nf, nnf * dim, nnf * dim), rows, rows)

    def addBC_TractionEdges(self, edges, t):

        """Traction t = sigma . n [N/m2] acting on the fluid through the edges: a vector or a function t(x, y)."""

        self.facet_bcs.append({'type': 'Traction', 'field': 'u', 'facets': list(edges), 'traction': t})




def compressible_law(density, ambient, rho_ref, thermal, T_fixed, heating, dim=2, axisymmetric=False):

    """Pointwise law of the compressible terms for GradientLawTerm. Inputs: p, grad p (d), u (d), grad u (d^2) [, T, grad T (d)], then the
    data p_t, T_t, mu [, r]. Outputs: for p a source (1) and a flux (d); for u a source (d) and a flux (d^2); with heating, for T a source and a
    flux (d). d = dim (2 or 3). axisymmetric (x = r): div u = trace(grad u) + u_r / r, and the hoop stress -2/3 mu div u enters the radial
    equation as a source, -2/3 mu div u / r."""

    import jax
    import jax.numpy as jnp
    rho_of = density.density if hasattr(density, 'density') else density

    d = int(dim)
    i_u, i_L, i_T = 1 + d, 1 + 2 * d, 1 + 2 * d + d * d

    def law(w):
        p, gp, u, L = w[0], w[1:i_u], w[i_u:i_L], w[i_L:i_T].reshape(d, d)
        if thermal:
            T, gT, data = w[i_T], w[i_T + 1:i_T + 1 + d], w[i_T + 1 + d:]
        else:
            T, gT, data = T_fixed, jnp.zeros(d), w[i_T:]
        p_t, T_t, mu = data[0], data[1], data[2]
        r = data[3] if axisymmetric else 1.0
        P = p + ambient
        rho = rho_of(P, T)
        rho_p = jax.grad(rho_of, 0)(P, T)
        rho_T = jax.grad(rho_of, 1)(P, T) if thermal else 0.0
        div = jnp.trace(L) + (u[0] / r if axisymmetric else 0.0)
        source = (rho_p * (p_t + u @ gp) + rho_T * (T_t + u @ gT) + (rho - rho_ref) * div) / rho_ref
        hoop = jnp.zeros(d).at[0].set(-2.0 / 3.0 * mu * div / r) if axisymmetric else jnp.zeros(d)
        out = [jnp.array([source]), jnp.zeros(d), hoop, (-2.0 / 3.0 * mu * div * jnp.eye(d)).ravel()]
        if heating:
            beta = -rho_T / rho
            out += [jnp.array([-beta * (T + 273.15) * (p_t + u @ gp)]), jnp.zeros(d)]
        return jnp.concatenate(out)

    return law


class CompressibleTerm:

    """The compressible part of the flow (ff.setDensityLaw): continuity and -2/3 mu div u, through a pointwise law. The time derivatives
    come from the step (system.time). mu is that of the flow at the state: the law sees it as data, and the tangent adds its derivatives
    in gamma_dot^2 and in the fields of the viscosity law (T), as the flow term does: a melt that thins with n ~ 0.3 needs them, or Newton
    converges linearly."""

    def __init__(self, system, flow):
        from Source.Simulation.System import GradientLawTerm
        options = flow.density_options
        self.system, self.flow = system, flow
        self.temperature = options['temperature']
        thermal = self.temperature is not None
        if thermal and self.temperature not in system.layout.names:
            raise ValueError(f"La densidad depende del campo '{self.temperature}', que no existe en el modelo (Model(psc=[ff, ht])).")
        heating = options['heating'] and thermal
        rho_ref = float(np.mean(np.asarray(flow.rho, dtype=float)))
        if not rho_ref > 0:
            raise ValueError("El flujo compresible necesita la densidad de referencia del material (rho).")
        dim = system.disc.dim
        self.axisymmetric = system.disc.axisymmetric
        key = ('compressible', flow.density_law, options['ambient'], rho_ref, thermal, options['T'], heating, dim, self.axisymmetric)
        law = cached_law(key, lambda: PointwiseLaw(compressible_law(flow.density_law, options['ambient'], rho_ref, thermal,
                                                                    0.0 if options['T'] is None else float(options['T']), heating, dim,
                                                                    self.axisymmetric)))
        inputs = ['p', 'u'] + ([self.temperature] if thermal else [])
        outputs = ['p', 'u'] + ([self.temperature] if heating else [])
        self.term = GradientLawTerm(system, law, inputs, outputs)
        system.evolving[system.layout.dofs('p').ravel()] = True        # d rho / dt: the pressure evolves, though its rows have no mass

    def contribution(self, x, tangent=True):
        system, disc, layout = self.system, self.system.disc, self.system.layout
        time = system.time
        if time is not None and not time.get('old_level', False) and time['theta'] < 1.0:
            raise ValueError("El flujo compresible no admite Crank-Nicolson: use timeScheme='BDF2' o Euler implicito.")
        shape = disc.detJw.shape
        p_t = T_t = np.zeros(shape)
        if time is not None and not time.get('old_level', False):
            rate = layout.split(time['alpha'] * x + time['beta'])
            p_t = disc.interpolate(np.asarray(rate['p'], dtype=float)[:, 0] if np.ndim(rate['p']) == 2 else rate['p'])
            if self.temperature is not None:
                T_t = disc.interpolate(np.asarray(rate[self.temperature], dtype=float).reshape(-1))
        flow_term = next((t for t in system._terms if isinstance(t, FlowTerm)), None)
        mu = ops.at_gauss(disc, self.flow.mu) if flow_term is None else flow_term.viscosity(x, False)[0]
        data = [p_t, T_t, np.broadcast_to(mu, shape)] + ([disc.radius] if self.axisymmetric else [])
        self.term.gauss_inputs = np.stack(data, axis=-1)
        R, J = self.term.contribution(x, tangent)
        if tangent and time is not None and not time.get('old_level', False):
            J = J + self._time_tangent(x, time)
        if tangent and flow_term is not None and flow_term.law is not None:
            J = J + self._viscosity_tangent(x, flow_term)
        return R, J

    def _viscosity_tangent(self, x, flow_term):

        """d/dU of integral -2/3 mu div u div v through mu(gamma_dot^2, fields): -2/3 div u (dmu/dg2 dg2/dU_jc + dmu/df_k N_j) div N_ia."""

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, dim = disc.B.shape
        _, u, G, _ = flow_term._kinematics(x)
        _, _, _, dg2 = flow_term._strain(u, G, True)
        _, mu_g2, mu_F = flow_term.viscosity(x, True)
        div = np.einsum('egaa->eg', G)
        divN = disc.B
        if self.axisymmetric:                                # div u = ... + u_r / r, and the radial test function carries N / r
            div = div + u[..., 0] / disc.radius
            divN = disc.B.copy()
            divN[..., 0] += disc.hoop
        c = -2.0 / 3.0 * disc.detJw * div
        ru = layout.element_dofs(disc.conn, 'u')
        K = np.einsum('eg,eg,egjc,egia->eiajc', c, mu_g2, dg2, divN).reshape(nel, nne * dim, nne * dim)
        J = layout.scatter_matrix(K, ru, ru)
        for k, name in enumerate(flow_term.fields):
            KF = np.einsum('eg,eg,gj,egia->eiaj', c, mu_F[..., k], disc.N, divN).reshape(nel, nne * dim, nne)
            J = J + layout.scatter_matrix(KF, ru, layout.element_dofs(disc.conn, name))
        return J

    def _time_tangent(self, x, time):

        """d/dx of (1 / rho_ref) (rho_p p_t + rho_T T_t) through x' = alpha x + beta: alpha times the coefficients, mass-like."""

        import jax
        system, disc, layout = self.system, self.system.disc, self.system.layout
        options = self.flow.density_options
        rho_of = self.flow.density_law.density if hasattr(self.flow.density_law, 'density') else self.flow.density_law
        rho_ref = float(np.mean(np.asarray(self.flow.rho, dtype=float)))
        fields = layout.split(x)
        p = disc.interpolate(np.asarray(fields['p'], dtype=float).reshape(-1)) + options['ambient']
        T = (disc.interpolate(np.asarray(fields[self.temperature], dtype=float).reshape(-1)) if self.temperature is not None
             else np.full(p.shape, float(options['T'])))
        rho_p = np.asarray(jax.vmap(jax.grad(rho_of, 0))(p.ravel(), T.ravel())).reshape(p.shape)
        rows = layout.element_dofs(disc.conn, 'p')
        J = layout.scatter_matrix(np.einsum('eg,gi,gj->eij', disc.detJw * time['alpha'] * rho_p / rho_ref, disc.N, disc.N), rows, rows)
        if self.temperature is not None:
            rho_T = np.asarray(jax.vmap(jax.grad(rho_of, 1))(p.ravel(), T.ravel())).reshape(p.shape)
            cols = layout.element_dofs(disc.conn, self.temperature)
            J = J + layout.scatter_matrix(np.einsum('eg,gi,gj->eij', disc.detJw * time['alpha'] * rho_T / rho_ref, disc.N, disc.N), rows, cols)
            if options['heating']:
                ugp = np.einsum('egk,egk->eg', disc.interpolate(np.asarray(fields['u'], dtype=float)), disc.gradient(np.asarray(fields['p'], dtype=float).reshape(-1)))
                beta = -rho_T / np.asarray(jax.vmap(rho_of)(p.ravel(), T.ravel())).reshape(p.shape)
                J = J + layout.scatter_matrix(np.einsum('eg,gi,gj->eij', -disc.detJw * time['alpha'] * beta * (T + 273.15), disc.N, disc.N), cols, rows)
        return J


def _eliminate(C):

    """Gauss-Jordan elimination with full pivoting of the constraints C u = 0 (rows independent): [(pivot, [(column, weight)])], the
    pivot component as a combination of the others, u_pivot = sum weight u_column."""

    C = np.array(C, dtype=float)
    pivots = []

    for r in range(C.shape[0]):
        block = np.abs(C[r:, :])
        block[:, pivots] = 0.0
        i, j = np.unravel_index(np.argmax(block), block.shape)
        i += r
        C[[r, i]] = C[[i, r]]
        C[r] /= C[r, j]
        for k in range(C.shape[0]):
            if k != r:
                C[k] -= C[k, j] * C[r]
        pivots.append(j)

    return [(j, [(c, float(-C[r, c])) for c in range(C.shape[1]) if c not in pivots and abs(C[r, c]) > 1e-14])
            for r, j in enumerate(pivots)]


class ObliqueSlipTerm:

    """Wall that slips in any direction: R_u += boundary integral of tau(|u_s|) u_s / |u_s| . v, with u_s = u - (u . n) n the tangential velocity
    at the Gauss points of the facets (the normal of each facet), from a slip law (Source.Physics.Rheology). The normal component is
    constrained to zero at the nodes (FluidFlow._add_direction_walls); the traction acts along the tangential velocity, 2D or 3D."""

    def __init__(self, system, facets, law):
        self.system, self.facets = system, facets
        dim = system.disc.dim
        self.dim = dim
        self.law = cached_law(('slip-oblique', law, dim), lambda: PointwiseLaw(_oblique_slip(law, dim)))

    def contribution(self, x, tangent=True):

        layout, fs, dim = self.system.layout, self.facets, self.dim
        nf, nnf = fs.nodes.shape
        rows = layout.node_dofs('u', fs.nodes)                                       # (nf, nnf, dim)
        flat_rows = rows.reshape(nf, nnf * dim)
        u = np.einsum('qk,fkc->fqc', fs.N, x[rows])
        w = np.concatenate([u, fs.normals], axis=-1).reshape(-1, 2 * dim)

        if not tangent:
            tau = self.law.values(w).reshape(u.shape)
            return layout.scatter_vector(np.einsum('fq,qi,fqc->fic', fs.detJw, fs.N, tau).reshape(nf, -1), flat_rows), None

        tau, dtau = self.law(w)
        tau, dtau = tau.reshape(u.shape), dtau.reshape(u.shape + (2 * dim,))[..., :dim]       # the normal is data: no derivative
        R = layout.scatter_vector(np.einsum('fq,qi,fqc->fic', fs.detJw, fs.N, tau).reshape(nf, -1), flat_rows)
        K = np.einsum('fq,qi,fqcd,qj->ficjd', fs.detJw, fs.N, dtau, fs.N).reshape(nf, nnf * dim, nnf * dim)

        return R, layout.scatter_matrix(K, flat_rows, flat_rows)


def _oblique_slip(law, dim):

    """Vector slip law of a wall with normal n: tau = tau(s) u_s / s, s = |u - (u . n) n|; the input is (u, n)."""

    import jax.numpy as jnp

    def vector(w):
        u, n = w[:dim], w[dim:]
        us = u - jnp.dot(u, n) * n
        s = jnp.sqrt(jnp.dot(us, us) + 1e-300)
        return law(s) / s * us

    return vector


class WallSlipTerm:

    """Wall that slips: R_u += boundary integral of tau(u_s) v_s, with u_s the tangential velocity, tau from a slip law (Source.Physics.Rheology).
    tangential: the tangential component (2D) or the two of them (3D, isotropic in the wall: tau = tau(|u_s|) u_s / |u_s|)."""

    def __init__(self, system, facets, tangential, law):
        self.system, self.facets, self.tangential = system, facets, tangential
        if np.ndim(tangential) == 0:
            self.law = cached_law(('slip', law), lambda: PointwiseLaw(lambda w: law(w[0])))
        else:
            self.law = cached_law(('slip-3d', law), lambda: PointwiseLaw(_isotropic_slip(law)))

    def contribution(self, x, tangent=True):

        if np.ndim(self.tangential) != 0:
            return self._contribution_3d(x, tangent)

        layout, fs = self.system.layout, self.facets
        nf, nnf = fs.nodes.shape
        rows = layout.node_dofs('u', fs.nodes)[..., self.tangential]                 # (nf, nnf)
        slip = np.einsum('qk,fk->fq', fs.N, x[rows])

        if not tangent:
            tau = self.law.values(slip.reshape(-1, 1)).reshape(slip.shape)
            return layout.scatter_vector(np.einsum('fq,qi,fq->fi', fs.detJw, fs.N, tau), rows), None

        tau, dtau = self.law(slip.reshape(-1, 1))
        tau, dtau = tau.reshape(slip.shape), dtau.reshape(slip.shape)
        R = layout.scatter_vector(np.einsum('fq,qi,fq->fi', fs.detJw, fs.N, tau), rows)
        K = np.einsum('fq,qi,fq,qj->fij', fs.detJw, fs.N, dtau, fs.N)

        return R, layout.scatter_matrix(K, rows, rows)

    def _contribution_3d(self, x, tangent):

        layout, fs = self.system.layout, self.facets
        nf, nnf = fs.nodes.shape
        rows = layout.node_dofs('u', fs.nodes)[..., list(self.tangential)]           # (nf, nnf, 2)
        slip = np.einsum('qk,fkc->fqc', fs.N, x[rows])                                 # (nf, nq, 2)
        flat_rows = rows.reshape(nf, nnf * 2)

        if not tangent:
            tau = self.law.values(slip.reshape(-1, 2)).reshape(slip.shape)
            return layout.scatter_vector(np.einsum('fq,qi,fqc->fic', fs.detJw, fs.N, tau).reshape(nf, -1), flat_rows), None

        tau, dtau = self.law(slip.reshape(-1, 2))
        tau, dtau = tau.reshape(slip.shape), dtau.reshape(slip.shape + (2,))
        R = layout.scatter_vector(np.einsum('fq,qi,fqc->fic', fs.detJw, fs.N, tau).reshape(nf, -1), flat_rows)
        K = np.einsum('fq,qi,fqcd,qj->ficjd', fs.detJw, fs.N, dtau, fs.N).reshape(nf, nnf * 2, nnf * 2)

        return R, layout.scatter_matrix(K, flat_rows, flat_rows)


def _isotropic_slip(law):

    """Vector slip law of a wall in 3D from a scalar one: tau = tau(s) u_s / s with s = |u_s| (regularized by 1e-300 under the root so
    that u_s = 0 stays smooth for jax). A linear law gives beta u_s; with u_s along one direction it is the 2D law."""

    import jax.numpy as jnp

    def vector(w):
        s = jnp.sqrt(w[0] * w[0] + w[1] * w[1] + 1e-300)
        return law(s) / s * w

    return vector


def _pointwise_viscosity(law, n_fields):

    """PointwiseLaw of a viscosity law with input (gamma2, f_1, ..., f_n); with no field a dummy zero column is passed
    (one-field laws are written as law(gamma2, T))."""

    if n_fields == 0:
        return cached_law(('viscosity', law, 0), lambda: PointwiseLaw(lambda w: law(w[0], w[1])))
    return cached_law(('viscosity', law, n_fields), lambda: PointwiseLaw(lambda w: law(w[0], *[w[1 + i] for i in range(n_fields)])))


class FlowTerm:

    """Nonlinear part of the stabilized incompressible flow equations, assembled on all elements at once.

    Active pieces (by the physics settings):

        viscosity law      R_u += integral 2 mu(gamma_dot, T) eps(u) : grad v          (else the linear viscous matrix)
        inertia            R_u += integral rho ((u . grad) u) . v
                                  + integral tau rho (u . grad v) . R_M  (SUPG)  + integral tau_c div u div v  (LSIC)
        PSPG               R_p += integral tau grad(q) . R_M
        viscous heating    R_T -= integral N mu gamma_dot^2
        buoyancy           R_u -= integral f_b . v,  f_b = -rho0 beta (phi - reference) g  (Boussinesq; also in R_M)

    with the momentum residual at the Gauss points R_M = rho (u . grad) u + grad p - f - div(sigma~), sigma~ the recovered
    viscous stress (linear in u for a constant mu: V; through Q from the Gauss-point stress for a viscosity law).

    The tangent is exact except for tau and tau_c, which depend on |u| and on mu and are kept frozen (the usual
    practice); 'picard' also leaves out the derivative of the convecting velocity and of the SUPG weight.

    compiled: the residual comes from the compiled kernel of FlowKernel.py (the same expressions with jax.numpy) and the
    tangent from its automatic derivative; False keeps the numpy path below, their reference. With parts that move through the
    mesh (bodies, MovingBody.py) the numpy path is used: their penalty sigma (u - u_s) enters R_M and their reaction sigma enters
    tau, tau_b = 1 / sqrt(tau^-2 + sigma^2).
    """

    compiled = True

    def __init__(self, system, flow, f, V=None, Q=None, mesh_velocity=None):

        self.system = system
        self.mesh_velocity = None if mesh_velocity is None else np.asarray(mesh_velocity, dtype=float)    # nodal w of an ALE step
        self.mu_const = flow.mu
        self.rho = flow.rho
        self.f = f
        self.inertia = flow.inertia
        self.newton = flow.linearization == 'newton'
        self.pspg = flow.Stab == 'PSPG' or flow.taylor_hood_supg     # SUPG of Taylor-Hood carries PSPG (see the header)
        self.supg = flow.inertia and (not flow.taylor_hood or flow.taylor_hood_supg)
        self.tau_scale = 0.5 if flow.taylor_hood else 1.0            # the spacing of the nodes of a quadratic element
        self.fields = list(flow.viscosity_fields)       # fields read by the viscosity law
        self.heating = flow.heating_field
        # Boussinesq body forces f_b = c (phi - reference), c = -rho0 beta g
        self.buoyancy = [(name, -float(flow.rho) * beta * g, ref) for name, beta, ref, g in flow.buoyancy]
        self.tau_state = None        # evaluate tau (|u| and mu) at this state instead of x (to test the tangent)

        self.law = None
        self.viscosity_law = flow.viscosity_law      # the jax function itself, for the compiled residual
        if flow.viscosity_law is not None:
            self.law = _pointwise_viscosity(flow.viscosity_law, len(self.fields))
        self._compiled = None
        self.bodies = []             # ImmersedBodyTerm of the parts: their penalty in R_M and their reaction in tau (MovingBody.py)
        # rotating frames (RotatingFrame.py): u_f = Omega x (x - c) joins the convecting velocity, rho Omega x u the momentum residual
        self.frame_velocity, self.coriolis = None, None
        if flow.rotating_frames:
            disc = system.disc
            rho = ops.at_gauss(disc, flow.rho)
            nel, ngp, _, dim = disc.B.shape
            self.frame_velocity = np.zeros((nel, ngp, dim))
            self.coriolis = np.zeros((nel, ngp, dim, dim))
            for frame in flow.rotating_frames:
                uf, mask = frame.gauss(disc, flow.modelRef.mesh)
                if np.any(mask & np.any(self.coriolis != 0.0, axis=(1, 2, 3))):
                    raise ValueError("Dos marcos rotatorios comparten elementos: las zonas deben ser disjuntas.")
                self.frame_velocity += uf
                self.coriolis += (rho * mask[:, None])[..., None, None] * frame.cross_matrix()

        layout = system.layout
        self.V = None
        if V is not None:
            V = V.tocoo()
            u_dofs = layout.dofs('u').ravel()
            self.V = sp.coo_matrix((V.data, (V.row, u_dofs[V.col])), shape=(V.shape[0], layout.ndof)).tocsr()
        self.Q = Q

    # ----- kinematics and viscosity at the Gauss points -----

    def _kinematics(self, x):

        disc, layout = self.system.disc, self.system.layout
        fields = layout.split(x)
        U = np.asarray(fields['u'], dtype=float)[disc.conn]                       # (nel, nne, dim)
        # matmul, not einsum: these run in every residual, and the generic loop of einsum is 2 to 8 times slower here
        u = np.matmul(disc.N, U)                                                  # (nel, ngp, dim)
        G = np.matmul(U.transpose(0, 2, 1)[:, None], disc.B)                      # G_ab = du_a/dx_b
        F = np.stack([disc.interpolate(np.asarray(fields[name], dtype=float)) for name in self.fields], axis=-1)             if self.fields else np.zeros(disc.detJw.shape + (0,))                 # (nel, ngp, n_fields)

        return fields, u, G, F

    def _strain(self, u, G, derivative=True):

        """eps (in-plane), the hoop strain u_r / r (zero on a plane mesh), gamma2 = 2 eps:eps and d(gamma2)/dU_jc
        (None without `derivative`)."""

        disc = self.system.disc
        eps = 0.5 * (G + np.swapaxes(G, -1, -2))
        dg2 = 4.0 * np.einsum('egcb,egjb->egjc', eps, disc.B) if derivative else None
        e_hh = np.zeros(disc.detJw.shape)

        if disc.axisymmetric:
            e_hh = u[..., 0] / disc.radius
            if derivative:
                dg2[..., 0] += 4.0 * e_hh[..., None] * disc.hoop

        g2 = 2.0 * (np.einsum('egab,egab->eg', eps, eps) + e_hh ** 2)

        return eps, e_hh, g2, dg2

    def viscosity(self, x, derivatives=True, kinematics=None):

        """mu, dmu/dgamma2 (nel, ngp) and dmu/df (nel, ngp, n_fields) at the Gauss points of the state x, for the fields
        read by the viscosity law (the derivatives are zero for a constant mu, and None without `derivatives`).
        kinematics: (gamma2, F) of x when the caller has them already."""

        disc = self.system.disc
        shape = disc.detJw.shape

        if kinematics is None:
            _, u, G, F = self._kinematics(x)
            _, _, g2, _ = self._strain(u, G, derivative=False)
        else:
            g2, F = kinematics
        nf = F.shape[-1]

        if self.law is None:
            return ops.at_gauss(disc, self.mu_const), np.zeros(shape), np.zeros(shape + (nf,))

        inputs = np.concatenate([g2[..., None], F if nf else np.zeros(shape + (1,))], axis=-1)

        if not derivatives:
            return self.law.values(inputs.reshape(-1, inputs.shape[-1])).reshape(shape), None, None

        values, jacobian = self.law(inputs.reshape(-1, inputs.shape[-1]))
        return (values.reshape(shape), jacobian[:, 0, 0].reshape(shape),
                jacobian[:, 0, 1:1 + nf].reshape(shape + (nf,)))

    # ----- residual and tangent -----

    def contribution(self, x, tangent=True):

        if self.compiled and not self.bodies and self.coriolis is None:
            # Compiled residual, and its automatic derivative as the tangent (Source/Physics/FlowKernel.py)
            if self._compiled is None:
                from Source.Physics.FlowKernel import CompiledFlowResidual
                self._compiled = CompiledFlowResidual(self)
            return self._compiled.tangent(x) if tangent else (self._compiled(x), None)

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, dim = disc.B.shape
        N, B, w = disc.N, disc.B, disc.detJw
        eye = np.eye(dim)

        fields, u, G, F = self._kinematics(x)
        P = np.asarray(fields['p'], dtype=float)[disc.conn]
        gp = np.matmul(P[:, None, None, :], B)[:, :, 0]                           # grad p (nel, ngp, dim)

        eps, e_hh, g2, dg2 = self._strain(u, G, tangent)                          # dg2 = d(gamma2)/dU_jc
        mu, mu_g2, mu_F = self.viscosity(x, tangent, kinematics=(g2, F))
        axi = disc.axisymmetric
        divB = B.copy()                                                           # div of the vector test function
        if axi:
            divB[..., 0] += disc.hoop

        state = x if self.tau_state is None else self.tau_state
        mu_tau = mu if self.tau_state is None else self.viscosity(state, False)[0]
        u_tau = u if self.tau_state is None else self._kinematics(state)[1]
        w_mesh = self._mesh_velocity_at_gauss()
        if w_mesh is not None:                                                    # ALE: the fluid crosses the moving mesh at u - w
            u_tau = u_tau - w_mesh
        speed = np.linalg.norm(u_tau, axis=-1) if self.inertia else np.zeros(w.shape)
        rho = ops.at_gauss(disc, self.rho)
        time = self.system.time
        # tau without the time step (Bochev, Gunzburger & Shadid 2004): a dt-dependent tau shifts the discrete
        # steady state, spoils the temporal convergence at a fixed mesh and weakens PSPG for small steps
        tau = ops.pspg_tau(disc, mu_tau, self.rho, speed=speed, scale=self.tau_scale)
        if self.bodies:                                                           # parts: the reaction sigma = sum kappa chi
            reaction, body_force = self._penalty()
            tau = 1.0 / np.sqrt(tau ** -2 + reaction ** 2)

        ru = layout.element_dofs(disc.conn, 'u')
        rp = layout.element_dofs(disc.conn, 'p')
        rF = [layout.element_dofs(disc.conn, name) for name in self.fields]   # dofs of the viscosity fields

        R = np.zeros(layout.ndof)
        blocks = []                                                               # (Ke, rows, cols)
        Ru = np.zeros((nel, nne, dim))

        # ----- viscous stress of a viscosity law -----
        divs = np.zeros((nel, ngp, dim))
        d_divs = None                                                             # sparse (nel*ngp*dim, ndof)

        if self.law is not None:
            sigma = 2.0 * mu[..., None, None] * eps
            Ru += np.einsum('eg,egib,egab->eia', w, B, sigma)

            if tangent:
                dsig = (np.einsum('eg,egjb,ac->egabjc', mu, B, eye) + np.einsum('eg,egja,bc->egabjc', mu, B, eye)
                        + 2.0 * np.einsum('egab,eg,egjc->egabjc', eps, mu_g2, dg2))
                blocks.append((np.einsum('eg,egib,egabjc->eiajc', w, B, dsig).reshape(nel, nne * dim, nne * dim), ru, ru))

                dsigF = []                                                        # d sigma / d f_j per field
                for i, r_f in enumerate(rF):
                    dsigF.append(2.0 * np.einsum('egab,eg,gj->egabj', eps, mu_F[..., i], N))
                    blocks.append((np.einsum('eg,egib,egabj->eiaj', w, B, dsigF[-1]).reshape(nel, nne * dim, nne), ru, r_f))

            if axi:
                # hoop stress sigma_tt = 2 mu u_r / r, tested by v_r / r
                s_hh = 2.0 * mu * e_hh
                Ru[:, :, 0] += np.einsum('eg,egi,eg->ei', w, disc.hoop, s_hh)
                if tangent:
                    ds_hh = 2.0 * e_hh[..., None, None] * mu_g2[..., None, None] * dg2           # (e, g, j, c)
                    ds_hh[..., 0] += 2.0 * mu[..., None] * disc.hoop
                    Kh = np.zeros((nel, nne, dim, nne, dim))
                    Kh[:, :, 0] = np.einsum('eg,egi,egjc->eijc', w, disc.hoop, ds_hh)
                    blocks.append((Kh.reshape(nel, nne * dim, nne * dim), ru, ru))
                    ds_hhF = []
                    for i, r_f in enumerate(rF):
                        ds_hhF.append(2.0 * np.einsum('eg,eg,gj->egj', e_hh, mu_F[..., i], N))
                        KhF = np.zeros((nel, nne, dim, nne))
                        KhF[:, :, 0] = np.einsum('eg,egi,egj->eij', w, disc.hoop, ds_hhF[-1])
                        blocks.append((KhF.reshape(nel, nne * dim, nne), ru, r_f))

            if self.Q is not None:
                divs = (self.Q @ sigma.ravel()).reshape(nel, ngp, dim)
                if tangent:
                    d_divs = self.Q @ self._stress_tangent(dsig, dsigF, ru, rF)
                if axi and tangent:
                    extra, d_extra = self._hoop_divergence(sigma, s_hh, dsig, ds_hh, dsigF, ds_hhF, ru, rF)
                    divs = divs + extra
                    d_divs = d_divs + d_extra
                elif axi:
                    r = disc.radius
                    divs = divs + np.stack([(sigma[..., 0, 0] - s_hh) / r, sigma[..., 1, 0] / r], axis=-1)
        elif self.V is not None:
            divs = (self.V @ x).reshape(nel, ngp, dim)
            d_divs = self.V

        # ----- momentum residual R_M (without grad p: RM_space) and its local derivatives -----
        RM_space = -divs
        if self.f is not None:
            RM_space = RM_space - self.f

        # Boussinesq body forces f_b = c (phi - ref): Galerkin part here, stabilization through RM_space
        buoyancy_rows = []
        for name, c, ref in self.buoyancy:
            r_phi = layout.element_dofs(disc.conn, name)
            fb = (disc.interpolate(np.asarray(fields[name], dtype=float)) - ref)[..., None] * c
            RM_space = RM_space - fb
            Ru -= np.einsum('eg,gi,ega->eia', w, N, fb)
            if tangent:
                blocks.append((-np.einsum('eg,gi,a,gj->eiaj', w, N, c, N).reshape(nel, nne * dim, nne), ru, r_phi))
            buoyancy_rows.append((r_phi, c))

        dconv = None
        if self.inertia:
            u_c = u if w_mesh is None else u - w_mesh                             # convecting velocity (relative to the mesh)
            conv = rho[..., None] * np.einsum('egb,egab->ega', u_c, G)
            RM_space = RM_space + conv
            uB = np.einsum('egb,egib->egi', u_c, B)                               # (u - w) . grad N_i
            if tangent:
                dconv = np.einsum('eg,ac,egj->egajc', rho, eye, uB)                # rho u . grad N_j (Picard part)
                if self.newton:
                    dconv = dconv + np.einsum('eg,gj,egac->egajc', rho, N, G)      # rho N_j du_a/dx_c

        dpen = None
        if self.bodies:                                                           # penalty of the parts: sigma (u - u_s)
            RM_space = RM_space + reaction[..., None] * u - body_force
            if tangent:
                dpen = np.einsum('eg,ac,gj->egajc', reaction, eye, N)

        if self.coriolis is not None:                                             # rotating frame: rho Omega x u
            cor = np.einsum('egac,egc->ega', self.coriolis, u)
            RM_space = RM_space + cor
            Ru += np.matmul(N.T, w[..., None] * cor)
            if tangent:
                dcor = np.einsum('egac,gj->egajc', self.coriolis, N)
                blocks.append((np.einsum('eg,gi,egajc->eiajc', w, N, dcor).reshape(nel, nne * dim, nne * dim), ru, ru))
                dpen = dcor if dpen is None else dpen + dcor

        # The stabilization uses the time-discrete momentum residual of the step, evaluated once:
        #   R_M = rho (u - u_n)/dt-like x' + grad p + theta RM_space(x) + (1 - theta) RM_space(x_n)
        # c = (c_time, c_grad_p, c_new, c_old) weighs its parts: in the algebraic PSPG rows it enters whole; in the
        # momentum rows (weighted theta by the solver) it is divided by theta. Steady: (0, 1, 1, 0). The residual of
        # the old level (time['old_level']) leaves the SUPG out: it is already in the new level.
        old_level = time is not None and time.get('old_level', False)
        if time is None or old_level:
            c_p = c_s = (0.0, 1.0, 1.0, 0.0)
        else:
            th = time['theta']
            c_p = (1.0, 1.0, th, 1.0 - th)
            c_s = tuple(c / th for c in c_p)

        u_t = old = 0.0
        if c_p[0]:
            u_t = disc.interpolate(np.asarray(layout.split(time['alpha'] * x + time['beta'])['u'], dtype=float))
            if c_p[3]:
                old = self._old_space_residual(time)

        def residual(c):
            return c[0] * rho[..., None] * u_t + c[1] * gp + c[2] * RM_space + c[3] * old

        def local_derivative(c):
            d = None if dconv is None else c[2] * dconv
            if dpen is not None:
                d = c[2] * dpen if d is None else d + c[2] * dpen
            if c[0]:
                d_t = c[0] * np.einsum('eg,ac,gj->egajc', time['alpha'] * rho, eye, N)
                d = d_t if d is None else d + d_t
            return d

        RM_s, RM_p = residual(c_s), residual(c_p)
        if tangent:
            dRM_s, dRM_p = local_derivative(c_s), local_derivative(c_p)

        if self.inertia:
            ws = w * tau * rho * (0.0 if old_level else 1.0)                      # SUPG weight factor
            tau_c = ops.lsic_tau(disc, mu_tau, self.rho, speed)
            divu = np.einsum('egaa->eg', G) + e_hh

            Ru += np.matmul(N.T, w[..., None] * conv) + np.einsum('eg,egia->eia', w * tau_c * divu, divB)
            if self.supg:
                Ru += np.matmul((ws[..., None] * uB).transpose(0, 2, 1), RM_s)   # integral of ws (u . grad N_i) R_M

            if tangent:
                Juu = (np.einsum('eg,gi,egajc->eiajc', w, N, dconv)
                       + np.einsum('eg,egia,egjc->eiajc', w * tau_c, divB, divB))
                if self.supg:
                    Juu = Juu + np.einsum('eg,egi,egajc->eiajc', ws, uB, dRM_s)
                    if self.newton:
                        Juu = Juu + np.einsum('eg,gj,egic,ega->eiajc', ws, N, B, RM_s)   # derivative of the SUPG weight
                    blocks.append((c_s[1] * np.einsum('eg,egi,egja->eiaj', ws, uB, B).reshape(nel, nne * dim, nne), ru, rp))
                    for r_phi, c in buoyancy_rows:                                 # d(R_M)/dphi_j = -c N_j
                        blocks.append((-c_s[2] * np.einsum('eg,egi,a,gj->eiaj', ws, uB, c, N).reshape(nel, nne * dim, nne),
                                       ru, r_phi))
                blocks.append((Juu.reshape(nel, nne * dim, nne * dim), ru, ru))

        R += layout.scatter_vector(Ru.reshape(nel, -1), ru)

        # ----- PSPG -----
        if self.pspg:
            R += layout.scatter_vector(np.einsum('eg,egia,ega->ei', w * tau, B, RM_p), rp)
            if tangent:
                blocks.append((c_p[1] * np.einsum('eg,egia,egja->eij', w * tau, B, B), rp, rp))
                if dRM_p is not None:
                    blocks.append((np.einsum('eg,egia,egajc->eijc', w * tau, B, dRM_p).reshape(nel, nne, nne * dim), rp, ru))
                for r_phi, c in buoyancy_rows:
                    blocks.append((-c_p[2] * np.einsum('eg,egia,a,gj->eij', w * tau, B, c, N), rp, r_phi))

        # ----- viscous heating -----
        if self.heating is not None:
            rH = layout.element_dofs(disc.conn, self.heating)
            R -= layout.scatter_vector(np.einsum('eg,gi,eg->ei', w, N, mu * g2), rH)
            if tangent:
                dphi = np.einsum('eg,egjc->egjc', mu + g2 * mu_g2, dg2)
                blocks.append((-np.einsum('eg,gi,egjc->eijc', w, N, dphi).reshape(nel, nne, nne * dim), rH, ru))
                for i, r_f in enumerate(rF):
                    blocks.append((-np.einsum('eg,gi,eg,gj->eij', w, N, g2 * mu_F[..., i], N), rH, r_f))

        if not tangent:
            return R, None

        J = sp.csr_matrix((layout.ndof, layout.ndof))
        for Ke, rows, cols in blocks:
            J = J + layout.scatter_matrix(Ke, rows, cols)

        # ----- nonlocal part: -(SUPG and PSPG weights) @ d(div sigma~)/dx -----
        if d_divs is not None and (self.pspg or self.inertia):
            cols = np.arange(nel * ngp).reshape(nel, ngp)[:, :, None] * dim + np.arange(dim)    # (nel, ngp, dim)
            W = sp.csr_matrix((layout.ndof, nel * ngp * dim))
            if self.inertia:
                Ws = np.einsum('eg,egi,ac->egiac', c_s[2] * ws, uB, eye)                        # (e, g, i, a, a')
                rows = np.broadcast_to(ru.reshape(nel, nne, dim)[:, None, :, :, None], Ws.shape)
                W = W + sp.coo_matrix((Ws.ravel(), (rows.ravel(),
                                                    np.broadcast_to(cols[:, :, None, None, :], Ws.shape).ravel())),
                                      shape=W.shape).tocsr()
            if self.pspg:
                Wp = np.einsum('eg,egia->egia', c_p[2] * w * tau, B)
                W = W + sp.coo_matrix((Wp.ravel(), (np.broadcast_to(rp[:, None, :, None], Wp.shape).ravel(),
                                                    np.broadcast_to(cols[:, :, None, :], Wp.shape).ravel())),
                                      shape=W.shape).tocsr()
            J = J - W @ d_divs

        return R, J

    def _mesh_velocity_at_gauss(self):

        """The velocity of the frame of reference of the convection at the Gauss points (nel, ngp, dim): the mesh velocity w of ALE plus
        Omega x (x - c) in the rotating zones. None if neither."""

        w = None
        if self.mesh_velocity is not None:
            disc = self.system.disc
            w = np.matmul(disc.N, self.mesh_velocity[disc.conn])
        if self.frame_velocity is not None:
            w = self.frame_velocity if w is None else w + self.frame_velocity
        return w

    def _stress_tangent(self, dsig, dsigF, ru, rF):

        """Sparse d(sigma at the Gauss points)/dx (nel*ngp*dim*dim, ndof) from the local derivatives."""

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, dim = disc.B.shape
        dd = dim * dim

        rows = (np.arange(nel * ngp).reshape(nel, ngp)[:, :, None, None] * dd
                + np.arange(dim)[:, None] * dim + np.arange(dim)[None, :])                    # (nel, ngp, dim, dim)
        cols_u = ru.reshape(nel, nne, dim)
        D = sp.coo_matrix((dsig.ravel(), (np.broadcast_to(rows[..., None, None], dsig.shape).ravel(),
                                          np.broadcast_to(cols_u[:, None, None, None], dsig.shape).ravel())),
                          shape=(nel * ngp * dd, layout.ndof)).tocsr()
        for dsigT, rT in zip(dsigF, rF):
            D = D + sp.coo_matrix((dsigT.ravel(), (np.broadcast_to(rows[..., None], dsigT.shape).ravel(),
                                                   np.broadcast_to(rT[:, None, None, None, :], dsigT.shape).ravel())),
                                  shape=D.shape).tocsr()
        return D

    def _hoop_divergence(self, sigma, s_hh, dsig, ds_hh, dsigF, ds_hhF, ru, rF):

        """Non-derivative terms of div(sigma) in cylindrical coordinates at the Gauss points, (sigma_rr - sigma_tt) / r
        and sigma_rz / r, and their sparse derivative (nel*ngp*dim, ndof)."""

        disc, layout = self.system.disc, self.system.layout
        nel, ngp, nne, dim = disc.B.shape
        r = disc.radius

        extra = np.stack([(sigma[..., 0, 0] - s_hh) / r, sigma[..., 1, 0] / r], axis=-1)

        rows = np.arange(nel * ngp).reshape(nel, ngp)[:, :, None] * dim + np.arange(dim)       # (nel, ngp, dim)
        dU = np.stack([(dsig[:, :, 0, 0] - ds_hh) / r[..., None, None], dsig[:, :, 1, 0] / r[..., None, None]],
                      axis=2)                                                                   # (e, g, a, j, c)
        cols_u = ru.reshape(nel, nne, dim)
        D = sp.coo_matrix((dU.ravel(), (np.broadcast_to(rows[..., None, None], dU.shape).ravel(),
                                        np.broadcast_to(cols_u[:, None, None], dU.shape).ravel())),
                          shape=(nel * ngp * dim, layout.ndof)).tocsr()

        for dsigT, ds_hhT, rT in zip(dsigF, ds_hhF, rF):
            dT = np.stack([(dsigT[:, :, 0, 0] - ds_hhT) / r[..., None], dsigT[:, :, 1, 0] / r[..., None]], axis=2)
            D = D + sp.coo_matrix((dT.ravel(), (np.broadcast_to(rows[..., None], dT.shape).ravel(),
                                                np.broadcast_to(rT[:, None, None, :], dT.shape).ravel())),
                                  shape=D.shape).tocsr()

        return extra, D

    def _old_space_residual(self, time):

        """RM_space (momentum residual without grad p) at the old level time['x_old'], computed once per step."""

        x_old = time['x_old']
        cached = getattr(self, '_old_cache', None)
        if cached is not None and cached[0] is x_old:
            return cached[1]

        value = self._space_residual(x_old)
        if self.bodies:                                                           # the parts where they were at the old level
            reaction, force = self._penalty(time['dt'])
            u_old = np.matmul(self.system.disc.N, np.asarray(self.system.layout.split(x_old)['u'], dtype=float)[self.system.disc.conn])
            value = value + reaction[..., None] * u_old - force
        self._old_cache = (x_old, value)

        return value

    def _penalty(self, back=None):

        """sigma = sum kappa chi (nel, ngp) and sum kappa chi u_s (nel, ngp, dim) of the parts at their current time, or `back` earlier."""

        if back is None:
            return sum(b.c for b in self.bodies), sum(b.c[..., None] * b.us for b in self.bodies)
        x = self.system.disc.x_gp
        sigma, force = 0.0, 0.0
        for b in self.bodies:
            c = b.body.coefficient(self.system.disc, b.kappa, b.t - back)
            sigma, force = sigma + c, force + c[..., None] * b.body.motion.velocity_field(x, b.t - back)
        return sigma, force

    def _space_residual(self, x):

        """rho (u . grad) u - f - f_buoyancy - div(sigma~) at the Gauss points of the state x (no derivatives)."""

        disc = self.system.disc
        nel, ngp, nne, dim = disc.B.shape
        fields, u, G, _ = self._kinematics(x)

        if self.law is not None:
            eps, e_hh, _, _ = self._strain(u, G, derivative=False)
            mu = self.viscosity(x, False)[0]
            sigma = 2.0 * mu[..., None, None] * eps
            divs = np.zeros((nel, ngp, dim)) if self.Q is None else (self.Q @ sigma.ravel()).reshape(nel, ngp, dim)
            if self.Q is not None and disc.axisymmetric:
                r = disc.radius
                divs = divs + np.stack([(sigma[..., 0, 0] - 2.0 * mu * e_hh) / r, sigma[..., 1, 0] / r], axis=-1)
        elif self.V is not None:
            divs = (self.V @ x).reshape(nel, ngp, dim)
        else:
            divs = np.zeros((nel, ngp, dim))

        value = -divs
        if self.f is not None:
            value = value - self.f
        for name, c, ref in self.buoyancy:
            value = value - (disc.interpolate(np.asarray(fields[name], dtype=float)) - ref)[..., None] * c
        if self.inertia:
            w_mesh = self._mesh_velocity_at_gauss()
            u_c = u if w_mesh is None else u - w_mesh
            value = value + ops.at_gauss(disc, self.rho)[..., None] * np.einsum('egb,egab->ega', u_c, G)
        if self.coriolis is not None:
            value = value + np.einsum('egac,egc->ega', self.coriolis, u)

        return value

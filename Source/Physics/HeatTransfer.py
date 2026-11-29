# +++++++++++++++++++++++++++++++++++++++++++++++
# Author: Edgar Alejandro Cano Zapata
# E-mail: edgara.cano@outlook.com
# Blog: ---
# +++++++++++++++++++++++++++++++++++++++++++++++

# Class Definition for Heat transfer physics

from Source.Physics.Physics import physics, KELVIN_OFFSET
from Source.Primals.Scalar import scalarField
from Source.Simulation.PointwiseLaw import PointwiseLaw, cached_law
import Source.Simulation.Operators as ops
from Source.enums import ShapeFunctionType

import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp

import jax
jax.config.update("jax_enable_x64", True)
from jax import jit



@jit
def _calculate_radiative_heat_coef(epsilon, T_ext, T_surface):
    sigma = 5.6704e-8  # Stefan-Boltzmann constant
    h_rad = epsilon * sigma * ((T_surface)**3 + T_ext*(T_surface)**2 
                             + (T_surface)*T_ext**2 + T_ext**3)
    return h_rad


class HeatCapacityTerm:

    """Volumetric heat capacity that depends on the temperature, rho Cp(T) [J/(m3 K)]: the term
    integral N (rho Cp(T) - M_ref) dT/dt + integral N rho Cp(T) v . grad T,
    M_ref being the constant capacity that the system already has in its mass matrix (it keeps the rows of T differential). The rate dT/dt
    comes from the step (system.time, x' = alpha x + beta); in a steady study it is zero. The tangent has rho Cp'(T) (T' + v . grad T)
    and alpha (rho Cp - M_ref) on the diagonal of the mass."""

    def __init__(self, system, law, m_ref, velocity):
        self.system, self.law, self.m_ref, self.velocity = system, law, float(m_ref), velocity
        disc = system.disc
        self.rows = system.layout.element_dofs(disc.conn, 'T')
        self.v = None if velocity is None else np.broadcast_to(ops._velocity(disc, velocity), disc.detJw.shape + (disc.dim,))

    def contribution(self, x, tangent=True):

        system, disc, layout = self.system, self.system.disc, self.system.layout
        time = system.time
        x = np.asarray(x, dtype=float)

        if time is not None and time.get('old_level', False):
            return np.zeros(layout.ndof), (sp.csr_matrix((layout.ndof,) * 2) if tangent else None)

        if time is not None and time['theta'] < 1.0:
            raise ValueError("La capacidad calorifica dependiente de T no admite Crank-Nicolson: use timeScheme='BDF2' o Euler implicito.")

        T = x[self.rows]                                                       # (nel, nne)
        Tg = T @ disc.N.T                                                      # (nel, ngp)
        grad = np.einsum('egja,ej->ega', disc.B, T)
        rate = np.zeros_like(Tg) if time is None else ((time['alpha'] * x + time['beta'])[self.rows] @ disc.N.T)
        advect = np.zeros_like(Tg) if self.v is None else np.einsum('ega,ega->eg', self.v, grad)

        c, dc = self.law(Tg)
        weight = disc.detJw
        total = rate + advect

        Re = np.einsum('eg,gi,eg->ei', weight, disc.N, (c - self.m_ref * (time is not None)) * rate + c * advect)
        R = layout.scatter_vector(Re, self.rows)

        if not tangent:
            return R, None

        d_mass = (c - self.m_ref * (time is not None)) * (0.0 if time is None else time['alpha'])
        Ke = np.einsum('eg,gi,eg,gj->eij', weight, disc.N, dc * (rate + advect) + d_mass, disc.N)

        if self.v is not None:
            Ke = Ke + np.einsum('eg,gi,eg,egja,ega->eij', weight, disc.N, c, disc.B, self.v)

        return R, layout.scatter_matrix(Ke, self.rows, self.rows)


class ht(physics):

    part_name = 'heat'  # name used when this physics is combined with others (CoupledPhysics)
    ConstRel = '∇.(k * ∇T) + Q == 0'

    # Set material properties.

    def __init__(self, model):
        super().__init__(model)

        self.physics_description = 'Heat transfer'

        self.var = {'T': scalarField('T', 'Temperature', 'K', ShapeFunctionType.linear, model.mesh)}

        self.C_const = self.mat.rho * self.mat.Cp
        self.K_const = self.mat.k
        self.M_const = self.mat.rho * self.mat.Cp
        self.F_const = 0

        self.heat_capacity_law = None  # rho Cp(T), see setHeatCapacityLaw
        self.conductivity_law = None  # k(T), see setConductivityLaw
        self.conductivity_inputs = ('T',)

    def setSource(self, value):

        """Volumetric heat source [W/m3]: a number or a function of the coordinates."""

        self.F_const = value

    def setConductivityLaw(self, k_of_T, depends_on=('T',)):

        """Conductivity law k(T) [W/(m K)], T in the units of the model (°C).

        k_of_T must be written with jax.numpy (it is traced and differentiated), e.g.
        `lambda T: 1.0 + 0.002 * T` or `lambda T: 2.0 * jnp.exp(0.01 * T)`. It replaces the constant
        conductivity of the material; the problem becomes nonlinear (use ProblemType.nonlinear).
        Pass None to go back to the constant conductivity.

        depends_on: names of the fields passed to the function, in order. With a coupled model the
        conductivity can depend on a species, e.g. `setConductivityLaw(lambda T, c: 1 + 0.5 * c,
        depends_on=('T', 'A'))`.
        """

        self.conductivity_law = k_of_T
        self.conductivity_inputs = tuple(depends_on)

    def setHeatCapacityLaw(self, rho_cp_of_T):

        """Volumetric heat capacity rho Cp(T) [J/(m3 K)], T in the units of the model (°C).

        The law is written with jax.numpy and replaces the constant rho Cp of the material in the transient term and in the convection
        (the problem becomes nonlinear: use ProblemType.nonlinear). Needs a given velocity (not the field of a flow) and no SUPG;
        Crank-Nicolson is not available (use Euler or BDF2). Pass None to go back to the constant capacity.
        """

        self.heat_capacity_law = rho_cp_of_T

    def add_terms(self, system, model, disc, layout):

        """Heat conduction with convection, source and mass. The conditions (Dirichlet, Neumann, Robin,
        radiation) are added by build_system.

        K and F can be numbers or functions of the coordinates; Newton h and Neumann flux can be
        numbers or functions of the temperature (radiation).
        """

        rows = layout.element_dofs(disc.conn, 'T')

        if self.conductivity_law is None:
            system.add_matrix(layout.scatter_matrix(ops.diffusion(disc, self.K_const), rows, rows))
        else:
            fn, inputs = self.conductivity_law, list(self.conductivity_inputs)
            for name in inputs:
                if name not in layout.names:
                    raise ValueError(f"La conductividad depende del campo '{name}', que no existe en el modelo.")
            law = cached_law(('conductivity', fn, tuple(inputs)),
                             lambda fn=fn, n_in=len(inputs): PointwiseLaw(lambda u: fn(*[u[i] for i in range(n_in)])))
            system.add_diffusion_law(law, 'T', inputs)

        if self.heat_capacity_law is None:
            self.add_convection(system, layout, disc, 'T', k=self.K_const if self.conductivity_law is None else None, f=self.F_const)
        else:
            self._add_heat_capacity(system, disc)

        system.add_vector(layout.scatter_vector(ops.source(disc, self.F_const), rows))
        system.add_mass(layout.scatter_matrix(ops.mass(disc, self.M_const), rows, rows))

    def _add_heat_capacity(self, system, disc):

        if self.Convection and (isinstance(self.vel, str) or self.Stab == 'SUPG'):
            raise NotImplementedError("rho Cp(T) con conveccion necesita una velocidad dada (no un campo del flujo) y sin SUPG.")
        if self.modelRef.mesh_velocity is not None:
            raise NotImplementedError("rho Cp(T) no admite ALE.")

        fn = self.heat_capacity_law
        value_and_slope = cached_law(('heat_capacity', fn), lambda: jax.jit(jax.vmap(jax.value_and_grad(lambda T: fn(T)))))

        def law(T):
            c, dc = value_and_slope(jnp.asarray(T).reshape(-1))
            return np.asarray(c).reshape(T.shape), np.asarray(dc).reshape(T.shape)

        system.add_term(HeatCapacityTerm(system, law, self.M_const, self.vel if self.Convection else None))

## ---------- Boundary conditions ---------- ##

    def addBC_Temperature(self, id: int, T: float):

        self.modelRef._mesh.NL[id].BC['T'] = self.setDirichletBC(T)

    def addBC_Convection(self, id: int, h_c: float, T_ext: float):

        """
        Add convection boundary condition to the node with the given id.
        Parameters:
        -----------
        id (int): Node id to which the boundary condition will be applied
        h_c (float): Convection coefficient
        T_ext (float): External temperature
        """

        self.modelRef._mesh.NL[id].BC['T'] = self.setNewtonBC(h_c, T_ext)

    def addBC_HeatFlux(self, id: int, q_flux: float):

        self.modelRef._mesh.NL[id].BC['T'] = self.setNeumannBC(q_flux)

    ## ---------- Boundary conditions on facets: edges (2D) or faces (3D, mesh.boundary_faces) ---------- ##

    def addBC_TemperatureEdges(self, edges, T):

        """Dirichlet temperature on every node of the given edges (2D) or faces (3D): tuples of node ids.

        T is a number or a function T(x, y) evaluated at each node.
        """

        nodes = self.modelRef._mesh.NL

        for edge in edges:
            for node_id in edge:
                value = T(*nodes[node_id].coor) if callable(T) else T
                nodes[node_id].BC['T'] = self.setDirichletBC(value)

    def addBC_HeatFluxEdges(self, edges, q_flux: float):

        """Heat flux leaving the domain through the edges [W/m2], q = -k dT/dn with n pointing outwards.

        A positive value removes heat from the domain. Example: T = 2x + 1 on x = Lx with k = 1
        has q = -2 at that edge.
        """

        self.facet_bcs.append({'type': 'Neumann', 'field': 'T', 'facets': list(edges), 'flux': q_flux})

    def addBC_ConvectionEdges(self, edges, h_c: float, T_ext: float):

        """Convection through the edges: outgoing flux h_c (T - T_ext) [W/m2].

        h_c is a number, or a function of the temperature h_c(T) (nonlinear, solved with Newton).
        """

        self.facet_bcs.append({'type': 'Newton', 'field': 'T', 'facets': list(edges), 'h': h_c, 'var_ext': T_ext})

    @staticmethod
    def _radiation_coefficient(epsilon, T_ext):

        """h(T) of a radiating surface. Temperatures are given in °C; the Stefan-Boltzmann law needs
        Kelvin, so h(T) is evaluated with absolute temperatures. The flux is h(T)*(T - T_ext), which is
        the same in °C and K because only the difference appears."""

        T_ext_K = T_ext + KELVIN_OFFSET

        return lambda n: _calculate_radiative_heat_coef(epsilon, T_ext_K, n + KELVIN_OFFSET)

    def addBC_Radiation(self, id: int, epsilon: float, T_ext: float):

        """Radiation to the surroundings at T_ext from the node `id` (1D). See _radiation_coefficient."""

        self.modelRef._mesh.NL[id].BC['T'] = self.setNewtonBC(self._radiation_coefficient(epsilon, T_ext), T_ext)

    def addBC_RadiationEdges(self, edges, epsilon: float, T_ext: float):

        """Radiation to the surroundings at T_ext through the edges (2D) or faces (3D), nonlinear in the temperature."""

        self.addBC_ConvectionEdges(edges, self._radiation_coefficient(epsilon, T_ext), T_ext)

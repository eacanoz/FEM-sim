# Filling of a mold cavity with melt (2D plane or axisymmetric, thick sections): the melt is carried by a conservative level set (LevelSet.py) on a
# fixed mesh and the air is a "void": a fluid of tiny viscosity, mu_air = ratio * mu_melt, that leaves through the vents (outlet edges at p = 0). The
# flow is creeping (Stokes, no inertia: Re of a melt is 1e-3 or less, and the surface tension is negligible against the viscous stress), so every step is
# a quasi-static solve of the whole mesh, followed by the transport of the front:
#
#     1. Stokes with the viscosity mu(phi), the harmonic mean 1 / (phi / mu_melt(gamma_dot) + (1 - phi) / mu_air) (MeltAirViscosity);
#     2. the level set moves with that velocity (the gate keeps phi = 1) and is reinitialized.
#
# The model has the flow physics ff and the phase physics `Phase` (the field phi, held at its value at every node: nothing is solved for it), so a
# viscosity law reads phi like any other field: Model(psc=[ff, Phase]). The documents docs/PLAN_MULTIFASE.md (stage M4) and docs/fisicas/llenado_multifase.md
# have the validation and the limits. This is the "mixture" version; the "active domain" one (the air not solved) is left for when the ratio of the
# viscosities shows to be the limit.

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Physics.LevelSet import LevelSet
from Source.Physics.Physics import physics
from Source.Physics.Rheology import ViscosityLaw
from Source.Primals.Scalar import scalarField
from Source.enums import ShapeFunctionType


class Phase(physics):

    """The level set of the filling as a field of the model (part_name 'phase'). It has no equation: its values are fixed at every node
    (system.set_dirichlet), updated by MoldFilling between solves."""

    part_name = 'phase'
    ConstRel = 'phi fixed (carried by the level set)'

    def __init__(self, model):
        super().__init__(model)
        self.physics_description = 'Melt-air phase indicator'
        self.var = {'phi': scalarField('phi', 'Melt fraction', '-', ShapeFunctionType.linear, model.mesh)}
        self.var['phi'].initField(0.0)

    def add_terms(self, system, model, disc, layout):
        system.set_dirichlet(layout.dofs('phi')[:, 0], np.asarray(self.var['phi'].values, dtype=float))


class MeltAirViscosity(ViscosityLaw):

    """mu(gamma2, [fields of the melt,] phi): the harmonic mean of the melt, a number or a ViscosityLaw, and the air, mu_air = ratio * mu_melt of the
    zero shear rate (`reference`) or of the number. The last field is phi; the ones before it are passed on to the melt law, so a melt that depends on the
    temperature is set with ff.setViscosityLaw(MeltAirViscosity(CrossWLF(...), reference=mu0), fields=('T', 'phi')). The harmonic mean keeps the stress
    of a layer in series bounded by the soft phase. With a ratio of 1e-3 the tails of phi (1e-2 to 1e-3 at a few eps from the front) would already make it
    soft, so phi enters through a sharpened Heaviside, clip((phi - 1/2) k + 1/2, 0, 1), k = `sharpness`: 0 below 1/2 - 1/(2k) and 1 above 1/2 + 1/(2k)."""

    uses_temperature = True            # it reads a scalar field: phi (with temperature='phi'), or several (fields=)

    def __init__(self, melt, ratio=1e-3, reference=None, sharpness=3.0):
        self.melt = melt
        self.sharpness = float(sharpness)
        mu0 = float(melt) if not callable(melt) else float(reference)
        self.mu_air = float(ratio) * mu0

    def __call__(self, gamma2, *fields):
        phi = jnp.clip((fields[-1] - 0.5) * self.sharpness + 0.5, 0.0, 1.0)    # the tails of phi would soften the melt: the weights are 0 or 1 outside the front
        mu = self.melt if not callable(self.melt) else self.melt(gamma2, *(fields[:-1] or (0.0,)))
        return 1.0 / (phi / mu + (1.0 - phi) / self.mu_air)


class MoldFilling:

    def __init__(self, model, levelset, gate_edges, wall_edges=None, speed=1.0):

        """model: Model(psc=[ff, Phase]) with its boundary conditions (the gate as a velocity or a flow rate, walls, vents as outlet edges at p = 0), the
        MeltAirViscosity set (ff.setViscosityLaw(law, temperature='phi')) and its solver configured as a steady study. levelset: a LevelSet on the
        same mesh with its initial state (the melt that is already in). gate_edges: the boundary edges of the gate, where phi is held at 1 and whose flow rate (ff.flowRate) is what enters. wall_edges: the boundary
        edges of the no-slip walls, where the phi that the flow sees is that of the layer next to them (LevelSet.wall_average): without it the melt does not wet them."""

        self.model, self.ls = model, levelset
        self.flow, self.phase = model.physics.fluid, model.physics.phase
        self.gate_edges = [tuple(e) for e in gate_edges]
        self.gate = np.unique(np.ravel(self.gate_edges))
        self.wall = None if wall_edges is None else levelset.wall_average(wall_edges, free_nodes=self.gate)
        self.thermal = 'T' in model.layout.names
        self.speed = float(speed)                  # the speed that sets the first time step of a thermal study (afterwards the last one)
        self.t = 0.0
        self.history = []
        self._sync()

    def _sync(self):

        """The phase the flow sees: phi, with the wall nodes at the mean of their neighbors (the level set itself is not touched)."""

        phi = np.array(self.ls.phi) if self.wall is None else self.ls.apply_wall_average(self.wall, self.ls.phi)
        self.phase.var['phi'].updateField(phi)

    def seen_volume(self):

        """Volume of melt [m2, or m3 per radian if axisymmetric] that the FLOW sees: the integral of phi with the wall nodes at the mean of their
        neighbours (the phase of _sync). volume of the history is the integral of the level set itself, which is what conserves the mass (it
        follows what enters); this one is larger, by about the share of the wall nodes, h / H: the first order error of the wall (see
        LevelSet.wall_average and docs/fisicas/llenado_multifase.md)."""

        phi = np.array(self.ls.phi) if self.wall is None else self.ls.apply_wall_average(self.wall, self.ls.phi)
        return float(self.ls.volume(phi))

    def wall_excess(self, volume_in=None):

        """The relative excess of the melt that the flow sees over the one that came in, (seen - initial) / entered - 1, an estimate of the error of the wall
        (about 4 % with 10 elements across the section, 2 % with 20, 1 % with 40: first order). volume_in: what entered since the start (default: the
        integral of the flow rate of the history); the initial melt is the first volume minus what entered in the first step."""

        if not self.history:
            return 0.0
        if volume_in is None:
            t = np.r_[0.0, [h['t'] for h in self.history]]
            volume_in = float(np.sum([h['flow_in'] * dt for h, dt in zip(self.history, np.diff(t))]))
        initial = self.history[0]['volume'] - self.history[0]['flow_in'] * self.history[0]['t']
        return (self.seen_volume() - initial) / volume_in - 1.0

    def solve_flow(self):
        self._sync()
        self.model.solve()
        return np.array(self.model.sol['u']), np.array(self.model.sol['p'])

    def _flow_and_heat_step(self, dt):

        """With the heat physics in the model (Model(psc=[ff, ht, Phase]), ht.setVelocity('u'), SUPG, the flow with the law of the melt on 'T' and 'phi' and
        setViscousHeating): one step of implicit Euler of the monolithic system u, p, T from the present state, the front held at its position (phi fixed). The
        flow has no inertia, so its rows are algebraic (quasi static) and only T has a time derivative."""

        from Source.enums import StudyType
        model = self.model
        if model.solverOptions is None:
            model.solverConfiguration()
        model.solverOptions.update({'Study': StudyType.transient, 'Time Discretization': 1.0, 'Time Scheme': 'theta', 'Time Step': float(dt),
                                    'Time': float(dt), 'Adaptive Tolerance': None, 'Type': None})
        model.solverOptions['Type detected'] = True
        self._sync()
        model.solve()
        state = model.layout.split(np.array(model._state()))
        return np.array(state['u']), np.array(state['p'])

    def step(self, dt=None, cfl=0.5, reinit_steps=2):

        """One step: the flow of the present front (with the temperature, one implicit step of dt of the whole system), then the front moves dt (default:
        cfl h / |u|max, with the last speed for a thermal study). Returns dt."""

        if self.thermal:
            if dt is None:
                dt = cfl * float(self.ls.h.min()) / max(self.speed, 1e-300)
            u, p = self._flow_and_heat_step(dt)
        else:
            u, p = self.solve_flow()
        self.flow_in = -self.flow.flowRate(self.gate_edges, u) / (2.0 * np.pi if self.ls.disc.axisymmetric else 1.0)     # the flow rate is inward: negative
        speed = np.linalg.norm(u, axis=1).max()
        self.speed = float(speed)
        if dt is None:
            dt = cfl * float(self.ls.h.min()) / max(speed, 1e-300)
        self.ls.advance(u, dt, fixed=(self.gate, np.ones(len(self.gate))), conservative=True)
        self.ls.reinitialize(steps=reinit_steps)
        self.t += dt
        self.history.append({'t': self.t, 'volume': self.ls.volume(), 'p_gate': float(p[self.gate].mean()), 'speed': float(speed), 'flow_in': self.flow_in,
                             'volume_seen': self.seen_volume()})
        return dt

    def run(self, until=None, max_steps=100000, cfl=0.5, reinit_steps=2, on_step=None):

        """Steps until until(filling) is True (it receives this object) or max_steps. on_step(filling) after each step (True stops)."""

        for k in range(max_steps):
            self.step(cfl=cfl, reinit_steps=reinit_steps)
            if (until is not None and until(self)) or (on_step is not None and on_step(self)):
                break
        return self.history

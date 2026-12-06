# +++++++++++++++++++++++++++++++++++++++++++++++
# Author: Edgar Alejandro Cano Zapata
# E-mail: edgara.cano@outlook.com
# Blog: ---
# +++++++++++++++++++++++++++++++++++++++++++++

# Main Class for FEA model

import gc
import numpy as np
import matplotlib.pyplot as plt

from Source.Pre_processing.Mesh import Mesh
from Source.Material import material
from Source.Physics.Coupled import CoupledPhysics
import Source.Simulation.Solvers as Solution
from Source.enums import StudyType, ProblemType, SolverType, DirectSolvers, IterativeSolvers, Preconditioners
from Source.logger_config import sim_logger
from Source.Simulation.Discretization import Discretization
from Source.Simulation.DofLayout import DofLayout
from Source.Simulation.Monitoring import Monitor


def _as_enum(enum_class, value, aliases=None):

    """The member of enum_class named by value (a member, or its name in any case, e.g. 'Transient' or 'steady')."""

    if isinstance(value, enum_class):
        return value

    if isinstance(value, str):
        key = value.strip().lower().replace(' ', '_')
        key = (aliases or {}).get(key, key)
        for member in enum_class:
            if member.name.lower() == key:
                return member

    names = ', '.join(repr(m.name) for m in enum_class)
    raise ValueError(f"{enum_class.__name__}: valor desconocido {value!r} (use {names}).")


class Model(object):
    """
    Superclass for all FEA models 
    """

    area = 1

    def __init__(self, name: str, mtype=None, dim: int = 1, mesh: Mesh = None, mat: material = None, psc=None,
                 axisymmetric: bool = False):
        """
        Initializes the FEA model with the given parameters.

        Parameters
        -----------
        :param name:  Name of model
        :param mtype: Type of Model (Not defined)
        :param dim: Problem dimension: 1->1D; 2->2D(!); 3->3D(!)
        :param mesh Mesh (Class: Mesh)
        :param axisymmetric: 2D mesh of the meridian plane of a body of revolution (x = r, y = z, axis at x = 0)
        """

        self.axisymmetric = bool(axisymmetric)

        self._mesh = mesh  # Model mesh
        self._PD = dim  # Model dimension
        self.name = name  # Name of the model
        self.mtype = mtype  # Type of model
        self.mat = mat  # Material domain
        # Model physics: one physics class, or a list of classes solved together (CoupledPhysics)
        self.physics = CoupledPhysics(self, psc) if isinstance(psc, (list, tuple)) else psc(self)

        self.A = None
        self.b = None

        self.solverOptions = None

        self.sol = None

        self.timeVector = None

        self.probes = {}             # see addProbe
        self.probe_times = []        # results of the last solve()
        self.probe_values = {}
        self.convergence = []

        self._geometry = None      # Discretization, built on first use by the vectorized path
        self._layout = None        # DofLayout of the physics fields
        self._system_cache = None  # System, rebuilt at the start of every solve()
        self.collect_above_dofs = 10000   # a discarded System of more dofs is collected at once (see _discard_system)
        self.mesh_velocity = None  # nodal velocity of the mesh (n_nodes, dim) of an ALE step: the convection uses u - w (moveNodes with dt)
        self.periodic = []         # periodic boundaries (addPeriodic): node pairs, rotation and jumps

    @property
    def mesh(self):

        """Returns the mesh of the model."""
        return self._mesh

    def addPeriodic(self, facets, shift=None, angle=0.0, center=None, axis=(0.0, 0.0, 1.0), jumps=None):

        """Periodic boundary: the facets (a side of the mesh, as from mesh.boundary_edges / boundary_faces) are the image of another side by
        x -> R (x - center) + center + shift, a translation (`shift`), a rotation by `angle` [rad] about `center` (about `axis` in 3D), or both.
        Every field of the model is the same on both sides (the nodes must match: a periodic mesh), vectors of the dimension of the mesh turned
        by R. jumps: {field: d}, the field on the image side minus that on these facets, a constant (the rise of the pressure over one
        period: the mean pressure gradient that drives a developed flow). Call once per pair of sides; a corner shared by two pairs follows
        both. Applied to the system of every physics (System.tie_periodic)."""

        from scipy.spatial import cKDTree

        mesh = self._mesh
        dim = self._PD
        xyz = np.array(mesh.coords, dtype=float)[:, :dim]
        nodes = np.unique(np.array([n for facet in facets for n in facet], dtype=int))
        if nodes.size == 0:
            raise ValueError("addPeriodic: no hay facetas.")
        shift = np.zeros(dim) if shift is None else np.asarray(shift, dtype=float)
        center = np.zeros(dim) if center is None else np.asarray(center, dtype=float)
        if dim == 2:
            c, s_ = np.cos(angle), np.sin(angle)
            R = np.array([[c, -s_], [s_, c]])
        else:
            k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
        images = (xyz[nodes] - center) @ R.T + center + shift
        size = float(np.ptp(xyz, axis=0).max())
        distance, masters = cKDTree(xyz).query(images)
        tol = 1e-6 * size
        if np.any(distance > tol):
            bad = nodes[np.argmax(distance)]
            raise ValueError(f"addPeriodic: la imagen del nodo {bad} no es un nodo de la malla (a {distance.max():.3g}); la malla debe ser "
                             "periodica (gmsh: setPeriodic).")
        pairs = [(int(a), int(b)) for a, b in zip(nodes, masters) if a != b]
        self.periodic.append({'pairs': pairs, 'rotation': None if angle == 0.0 else R, 'jumps': dict(jumps or {}),
                              'facets': [tuple(f) for f in facets]})
        self._system_cache = None

    @property
    def physics_status(self):

        """Current description of the physics (read live: setInertia and similar calls change it)."""

        return 'Not defined' if self.physics is None else self.physics.physics_description

    def add_material(self):
        pass

    def set_physics(self, physics):
        pass

    def __str__(self):

        """String representation of the model."""


        custom_str = ("Model: " + self.name + 
                      "\nDimension: " + str(self._PD) + "D" + (" axisymmetric (r, z)" if self.axisymmetric else "") +
                      "\nNodes: " + str(self.mesh.getNoN()) + 
                      "\nElements: " + str(self.mesh.getNoE()) + 
                      "\nPhysics: " + self.physics_status)

        return custom_str

    @property
    def layout(self):

        """Degrees of freedom of the model (fields and components)."""

        if self._layout is None:
            self._layout = DofLayout(self.physics.fields(), self._mesh.getNoN())

        return self._layout

    @property
    def geometry(self):

        """Discretization of the mesh (shape functions and gradients at the Gauss points), built once."""

        if self._geometry is None:
            self._geometry = Discretization(self._mesh, axisymmetric=self.axisymmetric)

        return self._geometry

    def moveNodes(self, xy, dt=None):

        """New coordinates of the nodes (n_nodes, dim), for a domain that changes shape (FreeSurface): the topology, the boundary
        groups and the conditions stay, and the discretization is built again on the next solve. The fields keep their nodal values.

        dt: the time that the move takes, in a transient (ALE) study: the mesh velocity w = (new - old) / dt is kept in mesh_velocity,
        and the convection of the physics that supports it (the flow) uses u - w in the next solve. Without dt the mesh velocity is cleared
        (a steady move, or a mesh that is not moving)."""

        xy = np.asarray(xy, dtype=float)
        if xy.shape != (self._mesh.getNoN(), self._PD):
            raise ValueError(f"Se esperaban {self._mesh.getNoN()} x {self._PD} coordenadas.")
        if dt is not None:
            if not dt > 0:
                raise ValueError("dt debe ser positivo.")
            self.mesh_velocity = (xy - np.array(self._mesh.coords[:, :self._PD])) / float(dt)
        else:
            self.mesh_velocity = None
        for node, c in zip(self._mesh.NL, xy):
            node.coor = tuple(float(v) for v in c)
        self._geometry = None
        self._discard_system()

    def _discard_system(self):

        """Drops the System of the model. Its terms hold the system (term.system) and the system its terms: a cycle that Python frees only when
        its generational collector gets to the oldest objects, and the terms hold the big arrays (the basis of a law of the 6 components of a 3D
        conformation weighs some 840 kB per element). A surface that moves, rebuilding the system at every iteration, kept hundreds of MB to
        gigabytes of such garbage per iteration (31 GB in 27 iterations of 90 000 unknowns). A system of more than `collect_above_dofs`
        dofs is therefore collected here, at once; the small ones, whose collection costs more than they weigh, wait for the collector."""

        system, self._system_cache = self._system_cache, None

        if system is not None and system.layout.ndof > self.collect_above_dofs:
            del system
            gc.collect()

    def region_field(self, values, default=None):

        """A coefficient by region of an imported mesh, {'name': value}, for any property given at the Gauss points
        (flow.setViscosity, heat.K_const, ...): (nel, 1), broadcast to the points of each element. A coefficient that jumps
        between regions needs an interface along element edges. default: value of the elements outside the given regions."""

        field = np.full((self._mesh.getNoE(), 1), np.nan if default is None else float(default))

        for name, value in values.items():
            if name not in self._mesh.regions:
                raise KeyError(f"La region '{name}' no existe en la malla (regiones: {sorted(self._mesh.regions)}).")
            field[np.asarray(self._mesh.regions[name], dtype=int)] = float(value)

        if np.any(np.isnan(field)):
            raise ValueError("Hay elementos fuera de las regiones dadas: indique default o el resto de regiones.")

        return field

    def _system(self):

        """System of the model (built by the physics, once per solve)."""

        if self._system_cache is None:
            self._system_cache = self.physics.build_system(self, self.geometry, self.layout)

        return self._system_cache

    def dirichletDofs(self):

        """Boolean mask over all dofs: True where a Dirichlet condition fixes the dof (node conditions, single
        components of a vector field and values fixed by the physics, such as a reference pressure)."""

        return self._system().is_dirichlet.copy()

    def _state(self):

        """Solution vector with the current values of every field."""

        return self.layout.join({name: self.physics.var[name].values for name in self.layout.names})

    def assembleGlobalSystem(self, solverOptions = None):

        """Linear system A x = b of the model (Newton-linearized at the current state if the physics is nonlinear)."""

        return self._system().linear(self._state())

    def assembleGlobalSystemNonLinear(self, solverOptions = None):

        """Jacobian and residual of the model at the current state, for Newton-Raphson."""

        return self._system().residual_and_tangent(self._state())

    def assembleMassMatrix(self, solverOptions = None):

        """Global mass matrix (transient studies)."""

        return self._system().mass()

    def solverConfiguration(self, Study=StudyType.steady_state, Type=None, Method=SolverType.direct, Solver = DirectSolvers.PARDISO, 
                            timeDisc = 1, timeStep=0.05, totalTime = 3, prec = Preconditioners.iLU, tol = 1e-10, maxiter = None,
                            timeScheme='theta', globalization='newton', cfl0=10.0, relaxation=None, reuseTangent=True, adaptiveTol=None,
                            adaptiveMaxStep=None, nonlinearMaxIter=None, nonlinearTol=1e-10, cflMax=1e14):

        """Configures the solver for the model based on the provided options.

        Study, Type, Method and Solver also accept strings ('steady', 'transient'; 'linear', 'nonlinear'; 'direct', 'iterative',
        'auto'; 'PARDISO', 'UMFPACK', ...). Type=None (the default) is detected from the system when solving: nonlinear if it
        has nonlinear terms (System.is_linear). Calling solve() without configuring anything uses a steady study, the detected
        type and Method 'auto'.

        Method: SolverType.direct, .iterative or .auto (also the strings 'direct', 'iterative', 'auto'). With auto, Solver and
        prec are ignored: the linear solver is chosen from the size and kind of the system (Source/Simulation/SolverSelection.py)
        and falls back to the direct solver if an iterative one does not converge; tol and maxiter still apply.

        Transient studies: timeScheme 'theta' (timeDisc = theta: 1 implicit Euler, 0.5 Crank-Nicolson) or 'BDF2'
        (second order and L-stable: no oscillating algebraic variables such as the pressure; the first step is
        implicit Euler). Systems with nonlinear terms iterate Newton inside every step, with a modified Newton that keeps
        the tangent and its factorization while the residual falls fast (reuseTangent=False rebuilds it every iteration).
        adaptiveTol (BDF2): adaptive time steps with that local error per step, relative to each field, for example 1e-3;
        timeStep is then the first step, to be chosen small, and timeVector has variable spacing. adaptiveMaxStep limits dt:
        the control only sees what has happened, so a long step can jump over a pulse of a time function that has not started.

        Steady nonlinear studies: globalization 'newton' (line search) or 'pseudo-transient' (local pseudo-time step with
        a CFL that starts at cfl0 and grows as the residual falls, for hard problems or poor initial guesses; it reaches
        the same steady solution). relaxation = {field: factor} takes only that fraction of the update of a field.
        nonlinearMaxIter: limit of the pseudo-transient march (default 500). nonlinearTol: residual, relative to the first one, at
        which the march, or the Newton iteration, stops (default 1e-10). cflMax: upper limit of its CFL (default 1e14, practically none); a moderate one (30)
        damps the limit cycle of a march whose residual stalls while the CFL grows (k-omega SST with a boundary-layer mesh)."""

        Study = _as_enum(StudyType, Study, {'steady': 'steady_state', 'steady-state': 'steady_state', 'stationary': 'steady_state'})
        Type = None if Type is None else _as_enum(ProblemType, Type)
        Method = _as_enum(SolverType, Method)        # 'direct', 'iterative' or 'auto'
        if isinstance(Solver, str):
            Solver = _as_enum(DirectSolvers, Solver) if Solver.strip().lower() in [m.name.lower() for m in DirectSolvers] else _as_enum(IterativeSolvers, Solver)

        if timeScheme not in ('theta', 'BDF2'):
            raise ValueError(f"Esquema temporal desconocido: {timeScheme!r} (use 'theta' o 'BDF2').")

        if adaptiveTol is not None and timeScheme != 'BDF2':
            raise ValueError("El paso adaptativo necesita timeScheme='BDF2'.")

        if globalization not in ('newton', 'pseudo-transient'):
            raise ValueError(f"Globalizacion desconocida: {globalization!r} (use 'newton' o 'pseudo-transient').")

        if not (nonlinearTol > 0 and cflMax > 0):
            raise ValueError("nonlinearTol y cflMax deben ser positivos.")

        self.solverOptions = {
            'Study': Study,
            'Type': Type,
            'Method': Method,
            'Solver': Solver,
            'Preconditioner': prec,
            'Time Discretization': timeDisc,
            'Time Scheme': timeScheme,
            'Time Step': timeStep,
            'Time': totalTime,
            'Tolerance': tol,           # relative residual of the iterative solvers
            'Max Iterations': maxiter,  # iterative solvers (None: scipy default)
            'Globalization': globalization,
            'CFL0': cfl0,
            'Relaxation': relaxation,
            'Reuse Tangent': reuseTangent,
            'Adaptive Tolerance': adaptiveTol,
            'Adaptive Max Step': adaptiveMaxStep,
            'Nonlinear Max Iterations': nonlinearMaxIter,
            'Nonlinear Tolerance': nonlinearTol,
            'CFL Max': cflMax
        }


    def addProbe(self, name, field, node=None, point=None, component=None):

        """Records a value during solve(): field at a node (index) or at the node nearest to point (coordinates), one component of
        a vector field or all of them. Results after solve(): probe_times, probe_values[name] (see Source/Simulation/Monitoring.py)."""

        if (node is None) == (point is None):
            raise ValueError("Sonda: indique node o point (uno de los dos).")

        if node is None:
            coordinates = self.mesh.coords[:, :len(np.atleast_1d(point))]
            node = int(np.argmin(np.linalg.norm(coordinates - np.asarray(point, dtype=float), axis=1)))

        self.probes[name] = {'name': name, 'field': field, 'node': int(node), 'component': component}

    def solve(self, on_iteration=None, on_step=None, checkpoint=None, resume=None):

        """Solves the model based on the configured solver options.

        on_iteration(info), on_step(info): monitors called by the solvers; returning True stops the solve. checkpoint=path or
        (path, every): saves a restart file of a transient study every `every` steps (10 by default). resume=path: continues a
        transient study from that file. Details in Source/Simulation/Monitoring.py."""

        self._discard_system()  # boundary conditions and coefficients may have changed

        if self.solverOptions is None:
            self.solverConfiguration(Method=SolverType.auto)

        if self.solverOptions['Type'] is None or self.solverOptions.get('Type detected'):
            linear = self._system().is_linear
            self.solverOptions['Type'] = ProblemType.linear if linear else ProblemType.nonlinear
            self.solverOptions['Type detected'] = True      # detected again if the model changes and is solved again

        sim_logger.info("------- Starting simulation -------")
        sim_logger.info("Model: " + self.name)
        sim_logger.info("Dimension: " + str(self._PD) + "D" + (" axisymmetric (r, z)" if self.axisymmetric else ""))
        sim_logger.info("Nodes: " + str(self.mesh.getNoN()))
        sim_logger.info("Elements: " + str(self.mesh.getNoE()))
        sim_logger.info("Physics: " + self.physics_status)

        sim_logger.info("------- Solver configuration -------")
        sim_logger.info("Study: " + str(self.solverOptions['Study'].value))
        sim_logger.info("Type: " + str(self.solverOptions['Type'].value))
        sim_logger.info("Method: " + str(self.solverOptions['Method'].value))
        sim_logger.info("Solver: " + str(self.solverOptions['Solver'].value))

        if self.solverOptions['Method'] == SolverType.iterative:
            prec = self.solverOptions['Preconditioner']
            sim_logger.info("Preconditioner: " + (prec.value if prec is not None else "none"))

        if self.solverOptions['Study'] == StudyType.transient:
            sim_logger.info("Time Discretization: " + str(self.solverOptions['Time Discretization']) +
                            ", scheme: " + str(self.solverOptions.get('Time Scheme', 'theta')))
            sim_logger.info("Time Step: " + str(self.solverOptions['Time Step']))
            sim_logger.info("Total Time: " + str(self.solverOptions['Time']))


        solver = Solution.modelSolver(self)
        solver.monitor = Monitor(self, on_step=on_step, on_iteration=on_iteration, checkpoint=checkpoint, resume=resume)

        solver.solve()

        self.probe_times = solver.monitor.probe_times
        self.probe_values = solver.monitor.probe_values
        self.convergence = solver.monitor.convergence

        self.timeVector = solver.timeVector
        self.solver_iterations = solver.iterations   # Krylov iterations of every linear solve (empty with direct solvers)
        self.solver_unconverged = solver.unconverged # Krylov solves that did not reach the tolerance
        self.newton_iterations = getattr(solver, 'newton_iterations', None)   # steady nonlinear solves
        self.nonlinear_converged = getattr(solver, 'nonlinear_converged', None)   # steady nonlinear solves
        self.step_iterations = getattr(solver, 'step_iterations', None)       # Newton iterations of each time step
        self.tangent_assemblies = getattr(solver, 'tangent_assemblies', None) # tangents built in a nonlinear transient
        self.rejected_steps = getattr(solver, 'rejected_steps', None)         # steps repeated by the adaptive control

        if self.solverOptions['Study'] == StudyType.steady_state:
            self.sol.update(self.physics.derived_fields(self))

        sim_logger.info("------- Simulation finished -------")


    def exportVTK(self, base, every=1, fields=None):

        """Writes the solution for ParaView: base.vtu (steady) or base_NNNN.vtu + base.pvd (transient). Returns the files."""

        from Source.Post_processing.VTK import export_model

        return export_model(self, base, every=every, fields=fields)

    @property
    def post(self):

        """Post-processing of the solved model: model.post.plot('T'), model.post.summary(), model.post.fields (Source/Post_processing/Plot.py)."""

        from Source.Post_processing.Plot import Post

        if getattr(self, '_post', None) is None:
            self._post = Post(self)

        return self._post

    def postProcess(self):

        plt.plot(self.mesh.getXCoor(), self.sol['T'], marker='o')
        plt.xlabel("x-axis [m]")
        plt.ylabel("Temperature[°C]")
        plt.show()

    def postProcess2D(self, variable=None, levels=30, step=None, ax=None, vmin=None, vmax=None):

        """Filled contour of the nodal solution on a 2D mesh (the triangles of Mesh.plot_triangles; a Q4 is split into two triangles; T3 are drawn as they are).

        step: index of a time step of a transient solution (default: the final state). ax: draw on an
        existing axes instead of opening a figure. vmin, vmax: fixed color range (to compare steps).
        """

        variable = variable or next(iter(self.physics.var))

        triang = self._mesh.triangulation()

        values = self.physics.var[variable].values if step is None else np.asarray(self.sol[variable])[..., step]
        if np.ndim(values) == 2:
            values = np.linalg.norm(values, axis=1)   # vector field: magnitude

        own_figure = ax is None
        if own_figure:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure

        if vmin is not None and vmax is not None:
            levels = np.linspace(vmin, vmax, levels)

        contour = ax.tricontourf(triang, values, levels=levels, vmin=vmin, vmax=vmax)
        fig.colorbar(contour, ax=ax, label=variable)
        ax.set_aspect('equal')
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        if own_figure:
            plt.show()

        return contour



#@jit



# Arbitrary Lagrangian-Eulerian (ALE) time stepping of a transient study on a mesh that moves: between two steps the nodes are moved
# (Model.moveNodes(xy, dt) keeps the mesh velocity w = (xy_new - xy_old) / dt) and the step is solved on the new configuration, where the
# convection of the flow uses the velocity of the fluid relative to the mesh, u - w.
#
# The unknowns are the nodal values of the fields, which follow the nodes: their time derivative at a fixed node is the one the time scheme
# already computes (alpha x + beta), so nothing is transferred between meshes and the topology stays. The mass matrix, the stabilization
# and the boundary conditions are built on the configuration of the step (implicit Euler: everything at t_{n+1}). A field that is uniform
# gives zero residual for any mesh velocity, because the convection is written in the non-conservative form (u - w) . grad u: this is the
# geometric conservation law of this scheme, and Test/test_ale.py checks it with a flow in a mesh that moves like a rigid body (Galilean
# invariance) and with an exact solution on a mesh that deforms.
#
# The solver of the model is called once per step, as a transient study of one step of implicit Euler, from the current state of the fields
# (the BDF2 history and the time-centred schemes need the old level on the old mesh: not supported here). Physics that convects: the flow
# (FlowTerm), the convection of any field by the velocity of the flow (FieldConvectionTerm: heat, mass transfer, turbulence) and the viscoelastic
# conformation (conformation_law), all compiled or numpy; a convection by a given velocity refuses a moving mesh.

import numpy as np

from Source.enums import StudyType
from Source.Simulation.MeshMotion import MeshMotionError
from Source.logger_config import sim_logger


def ale_march(model, motion, dt, n_steps, on_step=None):

    """Advances the model n_steps of dt from its current state, moving the mesh with motion.

    motion(t, xy): the new coordinates (n_nodes, dim) of the mesh at the time t (the end of the step), given the current ones xy; for example
    MeshMotion(mesh).move(...) with the boundary displacement of that time, or a rigid translation. on_step(k, t, model): called after each step
    (a True return stops the march). The model must be configured for the physics (solverConfiguration, any study: the march sets a transient
    one of one step of implicit Euler, and restores the configuration at the end).

    If motion raises MeshMotionError (the mesh cannot follow the motion without inverting elements) the march stops before that step, with the model at
    the last step that was done, and the message is returned in 'failed' (None otherwise): the caller can remesh and go on (march_remeshing does).

    Returns {'times', 'coords' (n_steps + 1, n_nodes, dim), 'fields': {name: (n_steps + 1, ...)}, 'failed'} with the states at the times, the first the
    current state."""

    if model.solverOptions is None:
        model.solverConfiguration()
    saved = dict(model.solverOptions)
    layout = model.layout
    dim = model._PD

    def state():
        return {name: np.array(values) for name, values in layout.split(np.array(model._state())).items()}

    times, coords, fields = [0.0], [np.array(model.mesh.coords[:, :dim])], [state()]
    failed = None
    try:
        model.solverOptions.update({'Study': StudyType.transient, 'Time Discretization': 1.0, 'Time Scheme': 'theta',
                                    'Time Step': float(dt), 'Time': float(dt), 'Adaptive Tolerance': None, 'Type': None})
        t = 0.0
        for k in range(1, n_steps + 1):
            t = k * float(dt)
            try:
                new = motion(t, np.array(model.mesh.coords[:, :dim]))
            except MeshMotionError as error:
                failed = str(error)
                sim_logger.info(f"ALE: la malla no sigue el movimiento en el paso {k}, t = {t:.6g}: la marcha se detiene.")
                break
            model.moveNodes(new, dt=dt)
            model.solverOptions['Type detected'] = True
            model.solve()
            # the solve of one step leaves its end state in the fields
            times.append(t)
            coords.append(np.array(model.mesh.coords[:, :dim]))
            fields.append(state())
            if on_step is not None and on_step(k, t, model):
                sim_logger.info(f"ALE: la marcha se detuvo en el paso {k}, t = {t:.6g}.")
                break
    finally:
        model.mesh_velocity = None
        model.solverOptions.clear()
        model.solverOptions.update(saved)

    return {'times': np.array(times), 'coords': np.array(coords),
            'fields': {name: np.array([f[name] for f in fields]) for name in fields[0]}, 'failed': failed}

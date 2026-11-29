# Transient free surface of a liquid (a drop, a wave, a filling front behind a free surface): the surface is a material surface, so its nodes move with
# the normal velocity of the fluid, the dynamic condition is the traction -(p_ext + gamma kappa) n (ff.addBC_FreeSurfaceEdges: surface tension and
# the pressure of the medium outside; gravity is the body force of ff.setGravity), and the mesh follows by an ALE step (Source/Simulation/ALE.py,
# Source/Simulation/MeshMotion.py). Each step
#
#   1. moves the nodes of the surface along their normal by dt (u . n), with the velocity of the last step (explicit kinematic condition),
#   2. moves the interior with MeshMotion (pseudo-solid, in increments that keep the mesh valid), the walls held and the symmetry planes sliding,
#   3. solves the flow of the step on the new mesh with the convection u - w (implicit Euler), where w = dx / dt is the mesh velocity.
#
# The surface tension is evaluated on the geometry at the start of the step, and with semi_implicit (the default) its change while the surface moves
# during the step is taken implicitly (Bansch 2001, Hysing 2007), so the step does not need the capillary limit dt < sqrt(rho h^3 / (pi gamma))
# (Brackbill, Kothe & Zemach 1992) of the explicit one. The nodes only move along the normal: a surface
# that stretches a lot along itself needs remeshing (not done: see docs/PLAN_MALLA_MOVIL.md). The ends of the surface must lie on a symmetry plane
# or a wall at 90 degrees (no contact line model). Plane, axisymmetric (x = r, y = z) and 3D flows.

import numpy as np

from Source.Pre_processing.Elements import ELEMENTS
from Source.Simulation.ALE import ale_march
from Source.Simulation.MeshMotion import MeshMotion
from Source.logger_config import sim_logger


class MovingFreeSurface:

    def __init__(self, model, edges, motion='elastic', fixed=None, planes=(), semi_implicit=True, contact=(), **motion_options):

        """model: a flow model (ff) configured for a transient study of the drop or the liquid, with its surface edges registered by
        ff.addBC_FreeSurfaceEdges. edges: those edges (mesh.boundary_edges / boundary_faces), with their midside nodes. motion: 'elastic' or
        'laplace', or a MeshMotion on this mesh (then fixed and planes are not applied to it). fixed: selector(coords (n, dim)) -> bool of the nodes held
        in place (walls, the bottom). planes: [(axis, value)]: the nodes with that coordinate slide on the plane (a symmetry plane or axis).
        semi_implicit: the surface tension of the step takes the motion of the surface of the step implicitly (stable for any dt); False: explicit.
        contact: [(axis, value, angle, gamma)]: the wall is the plane coordinate[axis] = value (give it also in planes, or the nodes would leave it) and
        the surface meets it at the static contact angle `angle` (degrees, inside the liquid), with surface tension gamma. The nodes of the surface on the
        wall are the contact line: it receives the force of ff.addBC_ContactLine and slides along the wall with its tangential velocity. 2D and
        axisymmetric; the wall must be a free-slip (symmetry) or slip wall."""

        self.model = model
        self.edges = [tuple(e) for e in edges]
        self.nodes = np.unique(np.concatenate([np.ravel(e) for e in self.edges]))
        self.dim = model._PD
        if isinstance(motion, str):
            self.motion = MeshMotion(model.mesh, method=motion, **motion_options)
            tol = 1e-9 * max(1.0, float(np.abs(self.motion.reference).max()))
            if fixed is not None:
                self.motion.fix_where(fixed)
            for axis, value in planes:
                self.motion.fix_where(lambda x, axis=axis, value=value: np.abs(x[:, axis] - value) < tol, components=axis)
        else:
            self.motion = motion
        self.semi_implicit = bool(semi_implicit)
        self.contact_nodes, self.contact_axes = [], []
        coords = np.array(model.mesh.coords[:, :self.dim])
        tol = 1e-9 * max(1.0, float(np.abs(coords).max()))
        for axis, value, angle, gamma in contact:
            along = 1 - axis                                                      # the direction of the wall (2D)
            wall = np.flatnonzero(np.abs(coords[:, axis] - value) < tol)
            for node in self.nodes[np.abs(coords[self.nodes, axis] - value) < tol]:
                outward = 1.0 if coords[node, along] >= np.median(coords[wall, along]) else -1.0    # away from the wetted part of the wall
                tangent = np.zeros(self.dim)
                tangent[along] = outward
                getattr(model.physics, 'fluid', model.physics).addBC_ContactLine([node], gamma, angle, tangent)
                self.contact_nodes.append(int(node))
                self.contact_axes.append(along)
        self.flow = getattr(model.physics, 'fluid', model.physics)
        self.history = []                                         # (t, volume) of every step

    # ----- geometry -----

    def normals(self):

        """Outward unit normals at the nodes of the surface (n_nodes_of_the_surface, dim), from the tangents of the facets at their nodes, averaged where
        facets meet."""

        disc = self.model.geometry
        fs = disc.facets(self.edges)
        facet = ELEMENTS[disc.element.facet_element]
        _, dN = facet.shape(np.asarray(facet.nodes, dtype=float))                # at the nodes of the facet
        coords = disc.node_xy[fs.nodes]
        J = np.einsum('fka,qkb->fqab', coords, dN)                               # (nf, nnf, dim, dim_f)
        if self.dim == 2:
            n = np.stack([J[..., 1, 0], -J[..., 0, 0]], axis=-1)
        else:
            n = np.cross(J[..., 0], J[..., 1])
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        n *= np.sign(np.sum(n * fs.normals[:, :1], axis=-1, keepdims=True))      # outward, like the normal of the facet
        total = np.zeros((self.model.mesh.getNoN(), self.dim))
        np.add.at(total, fs.nodes.ravel(), n.reshape(-1, self.dim))
        out = total[self.nodes]
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def volume(self, coords=None):

        """Volume (area in 2D; per radian of the revolution if axisymmetric: multiply by 2 pi) of the liquid on the coordinates."""

        coords = np.array(self.model.mesh.coords[:, :self.dim]) if coords is None else np.asarray(coords, dtype=float)
        _, w, _ = self.motion._geometry(coords)
        if self.model.axisymmetric:
            r = np.einsum('gk,ek->eg', self.motion._N, coords[self.motion.conn][:, :, 0])
            return float(np.sum(w * r))
        return float(w.sum())

    def velocity(self):
        layout = self.model.layout
        return np.array(layout.split(np.array(self.model._state()))['u'])

    # ----- stepping -----

    def advance(self, dt):

        """The coordinates after a step dt: the surface along its normal with the normal velocity of the fluid, the interior by the mesh motion."""

        u = self.velocity()[self.nodes]
        n = self.normals()
        shift = dt * np.sum(u * n, axis=1)[:, None] * n
        for node, along in zip(self.contact_nodes, self.contact_axes):            # the contact line slides along the wall
            i = int(np.flatnonzero(self.nodes == node)[0])
            shift[i] = 0.0
            shift[i, along] = dt * u[i, along]
        held = self.motion._fixed[self.nodes]                                     # a component held at a plane or a wall does not move
        shift = np.where(held, self.motion._fixed_value[self.nodes], shift)
        xy = np.array(self.model.mesh.coords[:, :self.dim])
        self.motion.rebase(xy)
        return self.motion.move(self.nodes, shift, steps='auto')

    def march(self, dt, n_steps, on_step=None):

        """Advances n_steps of dt with ale_march. on_step(k, t, model) is called after each step (True stops). Returns the result of ale_march
        (times, coords of every step and fields); self.history has the volume at every step."""

        self.history = [(0.0, self.volume())]

        def step(k, t, model):
            self.history.append((t, self.volume()))
            return on_step is not None and on_step(k, t, model)

        self.flow.surface_tension_dt = dt if self.semi_implicit else None
        try:
            return ale_march(self.model, lambda t, xy: self.advance(dt), dt, n_steps, on_step=step)
        finally:
            self.flow.surface_tension_dt = None


def set_state(model, fields):

    """Writes the nodal fields {name: values} into the fields of the model (the initial state of its next solve)."""

    for name, values in fields.items():
        model.physics.var[name].updateField(np.asarray(values, dtype=float))


def march_remeshing(build, model, free, dt, n_steps, quality_min=0.3, size=None, scale=1.0, remesh_every=None, on_step=None, on_remesh=None):

    """MovingFreeSurface.march with remeshing (Source/Pre_processing/Remesh.py; remesh_2d, or remesh_3d for a 3D model: tetrahedra, the scaled Jacobian of
    Quality.py, whose regular element is 0.707, so quality_min ~ 0.1 there): when the smallest sin of the corner angles of the elements
    (scaled_jacobian) falls below quality_min, or every `remesh_every` steps, or when the mesh cannot follow the motion (MeshMotionError), the domain is meshed again from its current boundary (same named groups,
    the size of the old mesh around each point unless `size`, times `scale`), the fields are interpolated to the new nodes, and the march goes on.

    build(mesh) -> (model, free): sets up the model on a new mesh, with its boundary conditions by group name, the solver configuration and the
    MovingFreeSurface (with the same options), without initial fields: they are transferred. on_step(k, t, model) and on_remesh(t, old_mesh,
    new_mesh) are called with the step and time of the whole march.

    Returns {'segments': one result of ale_march per mesh (with 't0', 'mesh' and 'volumes'), 'remesh_times', 'model', 'free'}."""

    from Source.Pre_processing.Remesh import remesh_2d, remesh_3d, locate, transfer, scaled_jacobian

    segments, remesh_times = [], []
    done, t0 = 0, 0.0
    stalled = False
    while done < n_steps:
        state = {'user': False}

        def step(k, t, m):
            if on_step is not None and on_step(done + k, t0 + t, m):
                state['user'] = True
                return True
            if done + k >= n_steps:
                return False
            return bool((remesh_every and k % remesh_every == 0) or scaled_jacobian(m.mesh).min() < quality_min)

        run = free.march(dt, n_steps - done, on_step=step)
        steps = len(run['times']) - 1
        if run.get('failed') is not None and steps == 0 and stalled:
            raise RuntimeError("march_remeshing: la malla nueva tampoco sigue el movimiento (" + run['failed'] + ")")
        stalled = steps == 0
        segments.append(dict(run, t0=t0, mesh=model.mesh, volumes=list(free.history)))
        done += steps
        t0 += steps * dt
        if done >= n_steps or state['user']:
            break

        old = model.mesh
        fields = {name: np.array(v) for name, v in model.layout.split(np.array(model._state())).items()}
        dim = model._PD
        new = (remesh_3d if dim == 3 else remesh_2d)(old, size=size, scale=scale)
        located = locate(old, np.array(new.coords[:, :dim]))
        moved = transfer(old, fields, new, located)
        model, free = build(new)
        set_state(model, moved)
        remesh_times.append(t0)
        sim_logger.info(f"Remallado en t = {t0:.6g}: {old.getNoN()} -> {new.getNoN()} nodos.")
        if on_remesh is not None:
            on_remesh(t0, old, new)

    return {'segments': segments, 'remesh_times': remesh_times, 'model': model, 'free': free}

# Steady free surface of a 3D extrudate (die swell), by the streamline method of Tanner extended to a surface: the free surface is a stream
# surface with no traction on it. The flow goes along one axis s (x by default) and the die has any cross-section (rectangle, circle, ...), so
# a section of the extrudate is a closed curve in the plane (t1, t2) of the other two axes. Each iteration
#
#   1. solves the flow on the current domain (the free surface is a natural boundary: zero traction),
#   2. integrates the kinematic condition along every COLUMN of surface nodes, the nodes that share the same (t1, t2) in the straight prism of
#      the start: d(t1, t2)/ds = (u_t1, u_t2) / u_s, from the lip of the die, where the column starts at its place on the die section. The
#      surface becomes the stream surface that leaves the lip of the die. It asks for a mesh extruded along the flow (columns of nodes),
#   3. moves the nodes downstream of the lip in the plane of the section: a node at the angle theta and the distance r from the centre of the
#      section moves like the surface at that angle (the displacement of the surface columns, interpolated in theta) times r / r_surface(theta),
#      which keeps the mesh valid for moderate swell (the 3D form of t -> t h_new / h_old of the 2D code), and the discretization is built
#      again (Model.moveNodes). With motion='elastic' or 'laplace' (Source/Simulation/MeshMotion.py) the displacement of the surface is
#      instead propagated into the extrudate by a pseudo-solid or Laplace solve, which holds larger swells,
#
# with relaxation, until the surface stops changing. The section must be star-shaped around the centre. The flow physics needs nothing else:
# any fluid of the code (Newtonian, generalized Newtonian, viscoelastic, non-isothermal). No surface tension or gravity.

import time

import numpy as np

from Source.Simulation.MeshMotion import MeshMotion
from Source.logger_config import sim_logger


class FreeSurface3D:

    def __init__(self, model, faces, lip, along=0, relaxation=1.0, center=(0.0, 0.0), motion=None, motion_steps=1):

        """model: a 3D model solved by model.solve() with its own configuration. faces: the faces of the free surface (mesh.boundary_faces),
        a straight prism at the start whose nodes form columns along the flow (a mesh extruded along it). lip: the coordinate s0 of the lip of
        the die, where the surface starts. along: the axis of the flow (0 x, 1 y, 2 z). relaxation: fraction of the update of the surface.
        center: the point of the section (the other two axes, in order) that is the centre of the star-shaped section: the axis of a round
        die, or the corner of the quarter that symmetry planes leave. motion: None (nodes moved in proportion, by angle), 'elastic' or 'laplace', or
        a MeshMotion on this mesh: the interior follows the surface by that solve (the die is held; the planes through the centre and the end
        plane of the extrudate are held in their normal component only). motion_steps: increments of every move (an integer, or 'auto': MeshMotion chooses them)."""

        if getattr(model, '_PD', 3) != 3:
            raise ValueError("FreeSurface3D es para modelos 3D; en 2D use FreeSurface.")
        self.model = model
        self.along = int(along)
        self.cross = [i for i in range(3) if i != self.along]
        self.s0 = float(lip)
        self.relaxation = float(relaxation)
        self.center = np.asarray(center, dtype=float)
        self.faces = [np.asarray(f, dtype=int) for f in faces]

        xyz = self._xyz()
        self.reference = xyz.copy()                                # the mesh before any move: every move maps from it
        scale = float(np.max(np.ptp(xyz, axis=0)))
        s = xyz[:, self.along]
        t = xyz[:, self.cross] - self.center
        self.nodes = np.unique(np.concatenate([f.ravel() for f in self.faces]))

        # columns: surface nodes with the same place on the section, ordered along the flow
        key = np.round(t[self.nodes] / (1e-8 * scale)).astype(np.int64)
        _, column_of = np.unique(key, axis=0, return_inverse=True)
        column_of = np.ravel(column_of)
        self.columns = []
        for c in range(column_of.max() + 1):
            ids = self.nodes[column_of == c]
            ids = ids[np.argsort(s[ids])]
            if len(ids) < 2 or abs(s[ids[0]] - self.s0) > 1e-8 * scale:
                raise ValueError("La superficie libre debe empezar en el borde del dado (s = lip) y ser un prisma recto: una malla "
                                 "extruida a lo largo del flujo, con una columna de nodos por cada punto de la seccion.")
            self.columns.append(ids)
        self.position = {int(n): i for i, n in enumerate(self.nodes)}

        # the section of the die: its angle and radius per column, from the reference
        tc = np.array([t[ids[0]] for ids in self.columns])
        angle0 = np.arctan2(tc[:, 1], tc[:, 0])
        mean = np.array([np.cos(angle0).mean(), np.sin(angle0).mean()])
        self._phase = float(np.arctan2(mean[1], mean[0])) if np.linalg.norm(mean) > 1e-6 else 0.0
        theta = self._angle(tc)
        order = np.argsort(theta)
        self.columns = [self.columns[i] for i in order]
        self._theta, self._radius = theta[order], np.linalg.norm(tc[order], axis=1)
        self._periodic = bool(np.ptp(self._theta) > 1.5 * np.pi)
        self.H = float(self._radius.max())                         # length scale of the section (the radius of the die)
        self._outline0 = tc[order]

        # levels along the flow, shared by the nodes, and the factor of every node downstream of the lip
        level_key = np.round(s / (1e-9 * scale)).astype(np.int64)
        _, self._level_of = np.unique(level_key, return_inverse=True)
        self._level_of = np.ravel(self._level_of)
        self._level_s = np.array([s[self._level_of == k][0] for k in range(self._level_of.max() + 1)])
        down = (s > self.s0 + 1e-8 * scale)
        down[self.nodes] = False                                   # the surface is placed from its columns, exactly
        self._inner = np.flatnonzero(down)
        theta_in = self._angle(t[self._inner])
        r_in = np.linalg.norm(t[self._inner], axis=1)
        r_surface = self._interp(theta_in, self._radius)
        self._theta_in = theta_in
        self._factor = np.where(r_in > 0, r_in / np.where(r_surface > 0, r_surface, 1.0), 0.0)
        self.history = []
        self.motion = None
        self.motion_steps = motion_steps if motion_steps == 'auto' else int(motion_steps)
        if motion is not None:
            self.motion = MeshMotion(model.mesh, method=motion) if isinstance(motion, str) else motion
            ref, a, tol = self.motion.reference, self.along, 1e-8 * scale
            self.motion.fix_where(lambda x: x[:, a] <= self.s0 + tol)                                  # the die does not move
            for i, axis in enumerate(self.cross):                                                      # planes through the centre: slide in them
                self.motion.fix_where(lambda x, axis=axis, i=i: np.abs(x[:, axis] - self.center[i]) < tol, components=axis)
            self.motion.fix_where(lambda x: x[:, a] >= x[:, a].max() - tol, components=a)              # the end plane

    def _xyz(self):
        return np.array([node.coor[:3] for node in self.model.mesh.NL], dtype=float)

    def _angle(self, t):
        a = np.arctan2(t[:, 1], t[:, 0]) - getattr(self, '_phase', 0.0)
        return (a + np.pi) % (2 * np.pi) - np.pi

    def _interp(self, theta, values):

        """Linear in the angle between the surface columns (sorted by angle): periodic if they go around the centre."""

        if self._periodic:
            return np.interp(theta, self._theta, values, period=2 * np.pi)
        return np.interp(theta, self._theta, values)

    def displacement(self):

        """The displacement of every column at its nodes since the start, in the plane of the section: a list of (n_nodes_of_the_column, 2)."""

        xyz = self._xyz()
        return [(xyz[ids][:, self.cross] - self.reference[ids][:, self.cross]) for ids in self.columns]

    def outline(self, initial=False):

        """The section of the extrudate at its end: the points of the surface columns, ordered by angle, relative to the centre
        (n_columns, 2) (the die section if initial)."""

        if initial:
            return self._outline0.copy()
        xyz = self._xyz()
        return np.array([xyz[ids[-1], self.cross] - self.center for ids in self.columns])

    def profile(self, column=0):

        """s and the position on the section (relative to the centre, (n, 2)) of the nodes of a surface column, ordered along the flow: the
        column 0 is the one at the smallest angle (the first axis of the section), -1 the one at the largest."""

        xyz = self._xyz()
        ids = self.columns[column]
        return xyz[ids, self.along], xyz[ids][:, self.cross] - self.center

    @staticmethod
    def _fan_area(points):

        """Area of the fan from the origin over the polyline of points (the quarter or half sections that symmetry leaves are closed by the
        symmetry planes through the centre)."""

        a, b = points[:-1], points[1:]
        return 0.5 * float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())

    def _area(self, points):
        if self._periodic:
            points = np.vstack([points, points[:1]])
        return self._fan_area(points)

    def swell(self):

        """Swell ratio of the area: the area of the section at the end of the extrudate over that of the die. For a round die, B^2."""

        return self._area(self.outline()) / self._area(self._outline0)

    def extents(self):

        """Swell ratio of the largest distance to the centre along each axis of the section, as a pair (for the two axes of the section, in
        order): for a die with a plane of symmetry across the flow, the thickness ratio."""

        final, initial = self.outline(), self._outline0
        return tuple(float(np.abs(final[:, i]).max() / np.abs(initial[:, i]).max()) for i in range(2))

    def streamline(self):

        """The surface that leaves the lip with the current velocity: the displacement of every column of surface nodes, from d(t1, t2)/ds =
        (u_t1, u_t2) / u_s (trapezoidal rule on its nodes), as a list like displacement(); and the largest |u . n| / |u| on the faces of the
        current surface (mean velocity of the face against its normal), which is zero once it is a stream surface. The first layer is left
        out: the lip is a no-slip node."""

        u = np.asarray(self.model.sol['u'])
        s = self.reference[:, self.along]
        new = []
        for ids in self.columns:
            us = u[ids, self.along]
            ut = u[ids][:, self.cross]
            slope = np.where(np.abs(us)[:, None] > 0, ut / np.where(np.abs(us) > 0, us, 1.0)[:, None], 0.0)
            slope[0] = slope[1]                                     # the lip is a no-slip node: u = 0, its slope that of the next node
            steps = 0.5 * (slope[1:] + slope[:-1]) * np.diff(s[ids])[:, None]
            new.append(np.vstack([np.zeros((1, 2)), np.cumsum(steps, axis=0)]))

        xyz = self._xyz()
        flux = 0.0
        for f in self.faces:
            if np.any(s[f] < self.s0 + 1e-8 * max(1.0, abs(self.s0))):
                continue
            corners = xyz[f[:4]] if len(f) in (4, 8, 9) else xyz[f[:3]]
            normal = (np.cross(corners[2] - corners[0], corners[3] - corners[1]) if len(corners) == 4
                      else np.cross(corners[1] - corners[0], corners[2] - corners[0]))
            mean = u[f].mean(axis=0)
            if np.linalg.norm(mean) > 0 and np.linalg.norm(normal) > 0:
                flux = max(flux, abs(mean @ normal) / np.linalg.norm(mean) / np.linalg.norm(normal))
        return new, float(flux)

    def move(self, displacement):

        """Moves the surface columns to the given displacement from the start (a list like displacement()), and the nodes downstream of the lip
        in the plane of the section in proportion (angle interpolated, linear in the distance to the centre)."""

        if self.motion is not None:
            nodes = np.concatenate(self.columns)
            shift = np.zeros((len(nodes), 3))
            shift[:, self.cross] = np.vstack(displacement)
            self.model.moveNodes(self.motion.move(nodes, shift, steps=self.motion_steps))
            return
        xyz = self.reference.copy()
        n_columns = len(self.columns)
        levels = np.zeros((n_columns, len(self._level_s), 2))
        for c, (ids, d) in enumerate(zip(self.columns, displacement)):
            xyz[ids[:, None], np.array(self.cross)[None, :]] = self.reference[ids][:, self.cross] + d
            s = self.reference[ids, self.along]
            for i in range(2):
                levels[c, :, i] = np.interp(self._level_s, s, d[:, i])
        level_in = self._level_of[self._inner]
        shift = np.zeros((len(self._inner), 2))
        for k in np.unique(level_in):
            pick = level_in == k
            for i in range(2):
                shift[pick, i] = self._interp(self._theta_in[pick], levels[:, k, i])
        xyz[self._inner[:, None], np.array(self.cross)[None, :]] += self._factor[:, None] * shift
        self.model.moveNodes(xyz)

    def solve(self, max_iterations=50, tol=1e-6, progress=True, retries=3):

        """Iterates until the largest change of the surface is below tol * H (H: the largest radius of the section). Returns True if it
        converged; self.history keeps, for each iteration, (change of the surface / H, swell of the area, largest |u . n| / |u|, nonlinear
        iterations of the flow, seconds). retries: if the flow does not converge on the new surface, the previous surface and fields come back and
        its step is taken again with the relaxation halved, up to `retries` times (see FreeSurface.solve)."""

        from Source.Physics.FreeSurface import save_fields, restore_fields

        start = time.perf_counter()
        last = None
        for k in range(1, max_iterations + 1):
            t = time.perf_counter()
            self.model.solve()
            if getattr(self.model, 'nonlinear_converged', True) is False:
                if retries > 0 and last is not None:
                    coords, fields, before, target = last
                    self.relaxation *= 0.5
                    retries -= 1
                    sim_logger.warning(f"Superficie libre 3D: el flujo no converge en la iteracion {k}; se repite el paso anterior con "
                                       f"relajacion {self.relaxation:g}.")
                    self.model.moveNodes(coords)
                    restore_fields(self.model, fields)
                    self.move([c + self.relaxation * (n - c) for n, c in zip(target, before)])
                    continue
                sim_logger.warning(f"Superficie libre 3D: el flujo no converge en la iteracion {k}.")
                return False
            new, flux = self.streamline()
            current = self.displacement()
            change = max(float(np.max(np.linalg.norm(n - c, axis=1))) for n, c in zip(new, current)) / self.H
            last = (self._xyz().copy(), save_fields(self.model), [c.copy() for c in current], [n.copy() for n in new])
            self.move([c + self.relaxation * (n - c) for n, c in zip(new, current)])
            self.history.append((change, self.swell(), flux, getattr(self.model, 'newton_iterations', None) or 0,
                                 time.perf_counter() - t))
            if progress:
                print(f"   superficie libre {k:3d}: cambio {change:.2e} H, hinchamiento de area {self.swell():.5f}, |u.n|/|u| max "
                      f"{flux:.1e}, {self.history[-1][3]} it. del flujo, {self.history[-1][4]:.1f} s "
                      f"(total {time.perf_counter() - start:.0f} s)", flush=True)
            if change < tol:
                self.model.solve()                               # the flow on the final surface
                return True
        return False

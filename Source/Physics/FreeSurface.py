# Steady free surface of an extrudate (die swell), by the streamline method of Tanner: the free surface is a streamline with no
# traction on it. Each iteration
#
#   1. solves the flow on the current domain (the free surface is a natural boundary: zero traction),
#   2. integrates the kinematic condition dh/ds = u_t / u_s along the surface from the lip of the die, h(s0) = H, so that the
#      surface becomes the streamline that leaves the lip (s: coordinate along the flow, t: across it, from the symmetry line),
#   3. moves every node downstream of the lip across the flow, t -> t h_new(s) / h_old(s), which keeps the mesh valid for
#      moderate swell, and the discretization is built again (Model.moveNodes). With motion='elastic' or 'laplace' (Source/Simulation/MeshMotion.py)
#      the surface displacement is instead propagated into the extrudate by a pseudo-solid or Laplace solve, which holds larger swells,
#
# with relaxation, until h stops changing. The flow physics needs nothing else: any fluid of the code (Newtonian, generalized
# Newtonian, viscoelastic, non-isothermal) and plane or axisymmetric flow. No surface tension or gravity.
#
# Plane flow along x: s = x, t = y (along=0). Axisymmetric (x = r, y = z) flow along z: s = z, t = r (along=1).

import time

import numpy as np

from Source.Simulation.MeshMotion import MeshMotion
from Source.logger_config import sim_logger


def save_fields(model):

    """A copy of the nodal values of every field of the model, to come back to them (restore_fields)."""

    return {name: np.array(field.values, dtype=float) for name, field in model.physics.var.items()}


def restore_fields(model, saved):
    for name, values in saved.items():
        model.physics.var[name].updateField(values)


class FreeSurface:

    def __init__(self, model, edges, lip, along=0, relaxation=1.0, motion=None, motion_steps=1):

        """model: solved by model.solve() with its own configuration. edges: the edges of the free surface, straight at
        t = H at the start (its nodes, midsides too, define h). lip: the coordinate s0 of the lip of the die, where the surface
        starts. along: 0 if the flow goes along x (plane), 1 along y (axisymmetric, z). relaxation: fraction of the update of h.
        motion: None (nodes scaled across the flow, in proportion), 'elastic' or 'laplace', or a MeshMotion on this mesh: the interior follows
        the surface by that solve (the die, the symmetry line and the end of the extrudate are held or slide as they must).
        motion_steps: increments of every move (an integer, or 'auto': MeshMotion chooses them)."""

        self.model = model
        self.along, self.across = along, 1 - along
        self.s0 = float(lip)
        self.relaxation = float(relaxation)
        xy = self._xy()
        nodes = np.unique(np.ravel(np.asarray(edges, dtype=int)))
        self.nodes = nodes[np.argsort(xy[nodes, self.along])]
        self.H = float(xy[self.nodes[0], self.across])
        if np.ptp(xy[self.nodes, self.across]) > 1e-12 * max(1.0, abs(self.H)):
            raise ValueError("La superficie libre debe empezar recta (t = H constante).")
        if abs(xy[self.nodes[0], self.along] - self.s0) > 1e-12 * max(1.0, abs(self.s0)):
            raise ValueError("La superficie libre debe empezar en el borde del dado (s = lip).")
        self.history = []
        self.motion = None
        self.motion_steps = motion_steps if motion_steps == 'auto' else int(motion_steps)
        if motion is not None:
            self.motion = MeshMotion(model.mesh, method=motion) if isinstance(motion, str) else motion
            ref = self.motion.reference
            scale = max(1.0, float(np.abs(ref).max()))
            self.motion.fix_where(lambda x: x[:, self.along] <= self.s0 + 1e-9 * scale)               # the die does not move
            self.motion.fix_where(lambda x: np.abs(x[:, self.across]) < 1e-9 * scale, components=self.across)    # symmetry line: it slides
            self.motion.fix_where(lambda x: x[:, self.along] >= x[:, self.along].max() - 1e-9 * scale, components=self.along)  # end plane

    def _xy(self):
        return np.array(self.model.mesh.coords[:, :2])           # a copy: the caller moves the points

    def height(self):

        """s and h of the surface nodes, ordered along the flow."""

        xy = self._xy()
        return xy[self.nodes, self.along], xy[self.nodes, self.across]

    def swell(self):

        """Swell ratio h(end) / H."""

        return self.height()[1][-1] / self.H

    def streamline(self):

        """The surface that leaves the lip with the current velocity, h(s0) = H, dh/ds = u_t / u_s (trapezoidal rule on the
        nodes); and the largest |u . n| / |u| on the current surface, which is zero once it is a streamline."""

        s, h = self.height()
        u = np.asarray(self.model.sol['u'])[self.nodes]
        speed = np.where(np.abs(u[:, self.along]) > 0, u[:, self.along], 1.0)
        slope = np.where(np.abs(u[:, self.along]) > 0, u[:, self.across] / speed, 0.0)
        slope[0] = slope[1]                                       # the lip is a no-slip node: u = 0, its slope that of the next node
        new =self.H + np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(s))])
        tangent = np.gradient(h, s)[1:]                           # without the lip, where u = 0
        flux = np.abs(u[1:, self.across] - tangent * u[1:, self.along]) / np.linalg.norm(u[1:], axis=1) / np.sqrt(1 + tangent ** 2)
        return new, float(flux.max())

    def move(self, new):

        """Moves the surface to h = new and the nodes downstream of the lip across the flow in proportion."""

        if self.motion is not None:
            shift = np.zeros((len(self.nodes), 2))
            shift[:, self.across] = new - self.motion.reference[self.nodes, self.across]
            self.model.moveNodes(self.motion.move(self.nodes, shift, steps=self.motion_steps))
            return
        s, h = self.height()
        xy = self._xy()
        down = xy[:, self.along] > self.s0
        factor = np.interp(xy[down, self.along], s, new) / np.interp(xy[down, self.along], s, h)
        xy[down, self.across] *= factor
        xy[self.nodes, self.across] = new                         # exactly, also where interp would round
        self.model.moveNodes(xy)

    def solve(self, max_iterations=50, tol=1e-6, progress=True, retries=3):

        """Iterates until the largest change of h is below tol * H. Returns True if it converged; self.history keeps, for each
        iteration, (change of h / H, swell, largest |u . n| / |u|, nonlinear iterations of the flow, seconds).

        retries: if the flow does not converge on the new surface, the surface and the fields of the previous iteration come back and its step is
        taken again with the relaxation halved, up to `retries` times (self.relaxation keeps the smaller value, which the next solve starts from);
        with 0, or if it fails in the first iteration, solve returns False as before."""

        start = time.perf_counter()
        last = None                                              # the state before the last move, to come back to
        for k in range(1, max_iterations + 1):
            t = time.perf_counter()
            self.model.solve()
            if getattr(self.model, 'nonlinear_converged', True) is False:
                if retries > 0 and last is not None:
                    coords, fields, h_before, new_before = last
                    self.relaxation *= 0.5
                    retries -= 1
                    sim_logger.warning(f"Superficie libre: el flujo no converge en la iteracion {k}; se repite el paso anterior con relajacion "
                                       f"{self.relaxation:g}.")
                    self.model.moveNodes(coords)
                    restore_fields(self.model, fields)
                    self.move(h_before + self.relaxation * (new_before - h_before))
                    continue
                sim_logger.warning(f"Superficie libre: el flujo no converge en la iteracion {k}.")
                return False
            new, flux = self.streamline()
            _, h = self.height()
            change = float(np.max(np.abs(new - h))) / abs(self.H)
            last = (self._xy(), save_fields(self.model), h.copy(), new.copy())
            self.move(h + self.relaxation * (new - h))
            self.history.append((change, self.swell(), flux, getattr(self.model, 'newton_iterations', None) or 0,
                                 time.perf_counter() - t))
            if progress:
                print(f"   superficie libre {k:3d}: cambio de h {change:.2e} H, hinchamiento {self.swell():.5f}, |u.n|/|u| max "
                      f"{flux:.1e}, {self.history[-1][3]} it. del flujo, {self.history[-1][4]:.1f} s "
                      f"(total {time.perf_counter() - start:.0f} s)", flush=True)
            if change < tol:
                self.model.solve()                               # the flow on the final surface
                return True
        return False


class AnnularFreeSurface:

    """The two free surfaces of an annular extrudate (a parison), axisymmetric with the flow along z (x = r, y = z), by the same streamline
    method: each surface r_in(z), r_out(z) leaves its lip (z = lip, r = Ri and r = Ro) along the streamline dr/dz = u_r / u_z, and every node
    downstream of the lips keeps its fraction of the gap, r = r_in + f (r_out - r_in) (a valid mesh for moderate swell). Swells: of the
    thickness (r_out - r_in at the end over Ro - Ri), of the outer and inner diameters and of the mean radius. Mesh:
    Source/Pre_processing/AnnularDie.py."""

    def __init__(self, model, inner_edges, outer_edges, lip, relaxation=1.0):
        self.model = model
        self.s0 = float(lip)
        self.relaxation = float(relaxation)
        xy = self._xy()
        self.inner = self._sorted(inner_edges, xy)
        self.outer = self._sorted(outer_edges, xy)
        self.Ri, self.Ro = float(xy[self.inner[0], 0]), float(xy[self.outer[0], 0])
        for nodes, R in ((self.inner, self.Ri), (self.outer, self.Ro)):
            if np.ptp(xy[nodes, 0]) > 1e-12 * max(1.0, abs(R)):
                raise ValueError("Las superficies libres deben empezar rectas (r constante).")
            if abs(xy[nodes[0], 1] - self.s0) > 1e-12 * max(1.0, abs(self.s0)):
                raise ValueError("Las superficies libres deben empezar en el borde del dado (z = lip).")
        self.history = []

    def _xy(self):
        return np.array(self.model.mesh.coords[:, :2])

    @staticmethod
    def _sorted(edges, xy):
        nodes = np.unique(np.ravel(np.asarray(edges, dtype=int)))
        return nodes[np.argsort(xy[nodes, 1])]

    def radii(self):

        """z and r of the inner and of the outer surface nodes, ordered along the flow: (z_in, r_in, z_out, r_out)."""

        xy = self._xy()
        return xy[self.inner, 1], xy[self.inner, 0], xy[self.outer, 1], xy[self.outer, 0]

    def swell(self):

        """(thickness, outer diameter, inner diameter, mean radius) at the end over their values in the die."""

        _, ri, _, ro = self.radii()
        return ((ro[-1] - ri[-1]) / (self.Ro - self.Ri), ro[-1] / self.Ro, ri[-1] / self.Ri,
                (ro[-1] + ri[-1]) / (self.Ro + self.Ri))

    def _streamline(self, nodes, R):
        xy = self._xy()
        z = xy[nodes, 1]
        u = np.asarray(self.model.sol['u'])[nodes]
        speed = np.where(np.abs(u[:, 1]) > 0, u[:, 1], 1.0)
        slope = np.where(np.abs(u[:, 1]) > 0, u[:, 0] / speed, 0.0)
        slope[0] = slope[1]                                       # the lip is a no-slip node
        new = R + np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(z))])
        r = xy[nodes, 0]
        tangent = np.gradient(r, z)[1:]
        flux = np.abs(u[1:, 0] - tangent * u[1:, 1]) / np.linalg.norm(u[1:], axis=1) / np.sqrt(1 + tangent ** 2)
        return new, float(flux.max())

    def move(self, new_in, new_out):

        """Moves the surfaces to r_in = new_in, r_out = new_out and every node downstream of the lips to its fraction of the gap."""

        z_in, r_in, z_out, r_out = self.radii()
        xy = self._xy()
        down = xy[:, 1] > self.s0
        z = xy[down, 1]
        a0, b0 = np.interp(z, z_in, r_in), np.interp(z, z_out, r_out)
        a1, b1 = np.interp(z, z_in, new_in), np.interp(z, z_out, new_out)
        f = (xy[down, 0] - a0) / (b0 - a0)
        xy[down, 0] = a1 + f * (b1 - a1)
        xy[self.inner, 0] = new_in
        xy[self.outer, 0] = new_out
        self.model.moveNodes(xy)

    def solve(self, max_iterations=50, tol=1e-6, progress=True, retries=3):

        """Iterates until the largest change of the radii is below tol times the gap. Returns True if it converged; self.history keeps, per
        iteration, (change / gap, thickness swell, largest |u . n| / |u| on the two surfaces, seconds). retries: as in FreeSurface.solve."""

        start = time.perf_counter()
        gap = self.Ro - self.Ri
        last = None
        for k in range(1, max_iterations + 1):
            t = time.perf_counter()
            self.model.solve()
            if getattr(self.model, 'nonlinear_converged', True) is False:
                if retries > 0 and last is not None:
                    coords, fields, (r_in0, r_out0), (new_in0, new_out0) = last
                    self.relaxation *= 0.5
                    retries -= 1
                    sim_logger.warning(f"Superficie libre anular: el flujo no converge en la iteracion {k}; se repite el paso anterior con "
                                       f"relajacion {self.relaxation:g}.")
                    self.model.moveNodes(coords)
                    restore_fields(self.model, fields)
                    w = self.relaxation
                    self.move(r_in0 + w * (new_in0 - r_in0), r_out0 + w * (new_out0 - r_out0))
                    continue
                sim_logger.warning(f"Superficie libre anular: el flujo no converge en la iteracion {k}.")
                return False
            new_in, f_in = self._streamline(self.inner, self.Ri)
            new_out, f_out = self._streamline(self.outer, self.Ro)
            _, r_in, _, r_out = self.radii()
            change = max(np.max(np.abs(new_in - r_in)), np.max(np.abs(new_out - r_out))) / gap
            last = (self._xy(), save_fields(self.model), (r_in.copy(), r_out.copy()), (new_in.copy(), new_out.copy()))
            w = self.relaxation
            self.move(r_in + w * (new_in - r_in), r_out + w * (new_out - r_out))
            self.history.append((change, self.swell()[0], max(f_in, f_out), time.perf_counter() - t))
            if progress:
                print(f"   superficie anular {k:3d}: cambio {change:.2e} del hueco, hinchamiento del espesor {self.swell()[0]:.5f}, "
                      f"|u.n|/|u| max {max(f_in, f_out):.1e}, {self.history[-1][3]:.1f} s (total {time.perf_counter() - start:.0f} s)", flush=True)
            if change < tol:
                self.model.solve()
                return True
        return False

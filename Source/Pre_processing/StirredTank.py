# Mesh of a stirred tank without baffles: a flat-bottomed cylinder with a two-blade flat paddle on a shaft that comes down from the liquid surface
# (gmsh, tetrahedra; order=2 for Taylor-Hood). The paddle and the shaft are holes in the mesh: their walls take the velocity of the frame that turns
# with them (Source/Physics/RotatingFrame.py). The mesh is finer near the impeller, where the shear and the power are.

import numpy as np
import gmsh

from Source.Pre_processing.Mesh import Mesh


class PaddleTank:

    """Geometry of the tank (all lengths in m): T tank diameter, H liquid height, d paddle diameter, b blade height, thickness of the blades,
    clearance of the centre of the paddle above the bottom (default H / 2), shaft_radius (0: no shaft)."""

    def __init__(self, T=1.0, H=None, d=0.5, b=0.2, thickness=0.03, clearance=None, shaft_radius=0.025):

        self.T = float(T)
        self.H = self.T if H is None else float(H)
        self.d, self.b, self.thickness = float(d), float(b), float(thickness)
        self.clearance = self.H / 2.0 if clearance is None else float(clearance)
        self.shaft_radius = float(shaft_radius)
        if self.d >= self.T or self.clearance - self.b / 2 <= 0 or self.clearance + self.b / 2 >= self.H:
            raise ValueError("La pala no cabe en el tanque.")

    def mesh(self, fine, coarse, order=1):

        """Tetrahedra of size `fine` on the impeller growing to `coarse` 0.3 T away from it. `fine` is capped at the thickness of the
        blades (a coarser size leaves gmsh with overlapping facets on their thin faces)."""

        fine = min(float(fine), self.thickness)

        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            occ = gmsh.model.occ
            T, H, d, b, t, c = self.T, self.H, self.d, self.b, self.thickness, self.clearance
            tank = occ.addCylinder(0, 0, 0, 0, 0, H, T / 2)
            tool = [(3, occ.addBox(-d / 2, -t / 2, c - b / 2, d, t, b))]
            if self.shaft_radius > 0:
                tool = occ.fuse(tool, [(3, occ.addCylinder(0, 0, c, 0, 0, H - c, self.shaft_radius))])[0]
            occ.cut([(3, tank)], tool)
            occ.synchronize()

            impeller = [s for _, s in gmsh.model.getEntities(2) if self._on_impeller(gmsh.model.getBoundingBox(2, s))]
            field = gmsh.model.mesh.field
            field.add("Distance", 1)
            field.setNumbers(1, "SurfacesList", impeller)
            field.add("Threshold", 2)
            field.setNumber(2, "InField", 1)
            field.setNumber(2, "SizeMin", fine)
            field.setNumber(2, "SizeMax", coarse)
            field.setNumber(2, "DistMin", 0.02 * T)
            field.setNumber(2, "DistMax", 0.3 * T)
            field.setAsBackgroundMesh(2)
            for option in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
                gmsh.option.setNumber(option, 0)
            gmsh.model.mesh.generate(3)
            if order == 2:
                gmsh.model.mesh.setOrder(2)
            return Mesh.from_gmsh_model()
        finally:
            gmsh.finalize()

    def _on_impeller(self, box):
        x0, y0, z0, x1, y1, z1 = box
        tol = 1e-6 * self.T
        return max(abs(x0), abs(x1), abs(y0), abs(y1)) < self.d / 2 + tol and z0 > tol and z0 < self.H - tol

    # ----- boundaries (faces of the mesh) -----

    def _wall(self, x, y, z):
        return np.hypot(x, y) > 0.5 * self.T - 0.01 * self.T or z < 1e-6 * self.H

    def walls(self, mesh):
        """Side and bottom of the tank."""
        return mesh.boundary_faces(self._wall)

    def surface(self, mesh):
        """The liquid surface z = H (flat: a symmetry plane, no vortex)."""
        return mesh.boundary_faces(lambda x, y, z: z > (1.0 - 1e-6) * self.H and not self._wall(x, y, z))

    def impeller(self, mesh):
        """Blades and shaft."""
        return mesh.boundary_faces(lambda x, y, z: not self._wall(x, y, z) and z < (1.0 - 1e-6) * self.H)

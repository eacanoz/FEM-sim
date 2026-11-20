# Warpage of a plate from the temperature across its thickness: the part is ejected with a temperature profile T(z) (hotter in the core, and different
# on its two faces if the two halves of the mold are not at the same temperature), is taken as stress-free in that state (the hot layers have relaxed)
# and cools to room temperature free of the mold. Each layer wants to contract by the volumetric change of the material between its temperature
# and room temperature, the same in every direction (the cube root of the ratio of the specific volumes of the PVT law, at ambient pressure),
#
#     eps*(z) = (v(T_room) / v(T(z)))^(1/3) - 1  (negative: contraction),
#
# and the layers that cannot all contract by their own amount bend the plate and stay in stress. For a free plate with an isotropic eps*(z) the
# curvature is that of its linear part, k = 12 / h^3 integral eps*(z) z dz, and the stress is -E (eps* - e0 - k z) / (1 - nu): this module gives
# the pieces (the through-thickness cooling of the two-faced column, the strain from the PVT law, the plate as a 3D solid of the Elasticity module)
# and the formula to compare with. Not in it yet: the pressure frozen into the part (the packing), the freezing history of each layer inside the mold
# (the stress it builds up before the ejection), the anisotropy of the fibres and the parts that are not flat plates. SI units, T in C.

import numpy as np

import Source.Physics.Elasticity as elasticity


def shrinkage_strain(pvt, T, T_room=25.0, ambient=1e5):

    """The isotropic contraction eps* of material at temperature T (any shape) cooled to T_room with a Tait PVT law (specific_volume(p, T))."""

    T = np.asarray(T, dtype=float)
    v = np.asarray(pvt.specific_volume(ambient, T), dtype=float)
    v_room = float(pvt.specific_volume(ambient, float(T_room)))
    return (v_room / v) ** (1.0 / 3.0) - 1.0


def fibre_volume_fraction(pvt, mass_fraction, fibre_density=2550.0, T=25.0, ambient=1e5):

    """The volume fraction of fibre of a composite that has the mass fraction w of it (30 % of glass: 0.30) at temperature T: w v_f / v_c, the specific volume of the fibre
    1 / rho_f and that of the composite (its Tait PVT law) at ambient pressure."""

    v_c = float(pvt.specific_volume(ambient, float(T)))
    return float(mass_fraction) / float(fibre_density) / v_c


def full_widths(edges_half, thickness):

    """Widths (m) of the cells across the whole thickness of a wall from the cells of a half gap: `edges_half` on (0, 1) (0 the midplane, 1 the
    wall: Source/Physics/HeleShaw setThermal); the half gap is thickness / 2. Order: from one face, through the midplane, to the other."""

    half = np.diff(np.asarray(edges_half, dtype=float)) * 0.5 * np.asarray(thickness, dtype=float)[..., None]
    return np.concatenate([half[..., ::-1], half], axis=-1)


def mirror(T_half):

    """The column of the whole thickness from that of a half gap (midplane first): the wall at one face first, the other face last."""

    T_half = np.asarray(T_half, dtype=float)
    return np.concatenate([T_half[..., ::-1], T_half], axis=-1)


def cool_columns(T, widths, rhocp, k, T_a, T_b, htc_a=None, htc_b=None, duration=None, dt=0.05, until=None):

    """The columns T (n, m) of cells of the given widths (n, m) [m], cooled (or warmed) by the faces: the first cell against a face at T_a, the last one
    against a face at T_b, through the coefficients htc_a and htc_b [W/m2K] (None: the face at the temperature of the wall itself). Backward
    Euler in steps of dt, for `duration` s or until until(T) (a function of the whole array) is True. Returns (T, the time that it took)."""

    from Source.Physics.HeleShaw import _tridiagonal
    T = np.array(T, dtype=float)
    widths = np.broadcast_to(np.asarray(widths, dtype=float), T.shape)
    a = k / (0.5 * (widths[:, 1:] + widths[:, :-1]))                                          # between the centres of the cells
    wall_a = 1.0 / (0.5 * widths[:, 0] / k + (0.0 if htc_a is None else 1.0 / htc_a))
    wall_b = 1.0 / (0.5 * widths[:, -1] / k + (0.0 if htc_b is None else 1.0 / htc_b))
    t = 0.0
    while True:
        if until is not None and until(T):
            break
        if duration is not None and t >= duration * (1.0 - 1e-12):
            break
        if duration is None and until is None:
            break
        h = dt if duration is None else min(dt, duration - t)
        lower, upper = np.zeros_like(T), np.zeros_like(T)
        lower[:, 1:] = -a
        upper[:, :-1] = -a
        diag = rhocp * widths / h
        diag[:, 1:] += a
        diag[:, :-1] += a
        diag[:, 0] += wall_a
        diag[:, -1] += wall_b
        rhs = rhocp * widths / h * T
        rhs[:, 0] += wall_a * T_a                                                              # T_a, T_b: numbers or one per column
        rhs[:, -1] += wall_b * T_b
        T = _tridiagonal(lower, diag, upper, rhs)
        t += h
        if t > 1e6:
            raise RuntimeError("cool_columns: no se alcanzo la condicion de parada.")
    return T, t


def mirror_orientation(A_half):

    """The orientation tensors (..., ncells, 3, 3) of the whole thickness from those of a half gap (midplane first): the cells of the first face are the
    reflection through the midplane of the others (the components along the normal z change sign)."""

    A_half = np.asarray(A_half, dtype=float)
    M = np.diag([1.0, 1.0, -1.0])
    return np.concatenate([(M @ A_half @ M)[..., ::-1, :, :], A_half], axis=-3)


def fiber_layers(A_full, eps_matrix, E_m, nu_m, E_f, nu_f, c, aspect, eps_fibre=0.0, closure=None):

    """The stiffness (nl, 6, 6) and the eigenstrain (nl, 6) of each layer of a plate (to PlateWarpage.set_layers) from the orientation tensors of its
    layers (nl, 3, 3), the strain of the matrix (nl,) (the PVT strain of its temperature), the properties of the matrix and of the fibre, the volume
    fraction c and the aspect ratio of the fibres (Micromechanics.oriented_material with the hybrid closure unless another is given)."""

    from Source.Physics.FiberOrientation import closure_hybrid
    from Source.Physics.Micromechanics import oriented_material
    closure = closure_hybrid if closure is None else closure
    Cs, es = [], []
    for A, em in zip(np.asarray(A_full), np.asarray(eps_matrix)):
        C, e = oriented_material(E_m, nu_m, E_f, nu_f, c, aspect, float(em), eps_fibre, A, closure(A))
        Cs.append(C)
        es.append(e)
    return np.array(Cs), np.array(es)


def curvature(eps, widths):

    """The curvature k of a free plate with the isotropic eigenstrain eps (layers, from one face to the other) of the given widths:
    k = integral eps z dz / integral z^2 dz about the midplane, so that the strain of the plate is e0 + k z (z from the first face to the last);
    returns (k, e0), the mean strain."""

    eps, w = np.asarray(eps, dtype=float), np.asarray(widths, dtype=float)
    z0 = np.cumsum(w) - w
    zc = z0 + 0.5 * w - 0.5 * w.sum()
    h = w.sum()
    e0 = float(np.sum(eps * w) / h)
    I = float(np.sum(w * (zc ** 2 + w ** 2 / 12.0)))
    k = float(np.sum(w * eps * zc) / I)
    return k, e0


class PlateWarpage:

    """A flat rectangular plate Lx x Ly x h as a 3D solid of hex27 with one layer of elements per layer of the column (the widths of the cells, from
    z = -h/2 to h/2), the material E, nu. set_profile(eps) gives every layer its eigenstrain (the same over the whole plate) and solve() frees it."""

    def __init__(self, Lx, Ly, widths, nx=2, ny=2, E=1.5e9, nu=0.38):
        from Source.Pre_processing.Mesh import Mesh
        from Source.enums import ElementType
        widths = np.asarray(widths, dtype=float)
        self.widths, self.h = widths, float(widths.sum())
        self.Lx, self.Ly = float(Lx), float(Ly)
        mesh = Mesh()
        mesh.generate3DMesh((Lx, Ly, self.h), (nx, ny, len(widths)), ElementType.hexahedron, 2, origin=(-Lx / 2, -Ly / 2, -self.h / 2))
        edges = -self.h / 2 + np.concatenate([[0.0], np.cumsum(widths)])
        uniform = -self.h / 2 + np.linspace(0.0, self.h, len(widths) + 1)
        # the nodes of a layer move to the edges of its cell (and the middle ones to the middle): piecewise linear, an affine map of every element
        lo = np.concatenate([uniform, uniform[:-1] + 0.5 * np.diff(uniform)])
        new = np.concatenate([edges, edges[:-1] + 0.5 * np.diff(edges)])
        order = np.argsort(lo)
        for node in mesh.NL:
            x, y, z = node.coor
            node.coor = (x, y, float(np.interp(z, lo[order], new[order])))
        self.mesh = mesh
        self.solid = elasticity.Elasticity(mesh, E=E, nu=nu)
        self.E, self.nu = E, nu
        self.nx, self.ny = nx, ny

    def set_profile(self, eps):

        """The isotropic eigenstrain eps of each layer (from the first face to the last)."""

        eps = np.asarray(eps, dtype=float)
        zc = np.mean(self.solid.disc.node_xy[self.solid.disc.conn][:, :, 2], axis=1)
        edges = -self.h / 2 + np.concatenate([[0.0], np.cumsum(self.widths)])
        layer = np.clip(np.searchsorted(edges, zc) - 1, 0, len(eps) - 1)
        self.solid.set_eigenstrain(np.stack([eps[layer]] * 3 + [0 * eps[layer]] * 3, axis=1), at='element')

    def _layer_of_elements(self):
        zc = np.mean(self.solid.disc.node_xy[self.solid.disc.conn][:, :, 2], axis=1)
        edges = -self.h / 2 + np.concatenate([[0.0], np.cumsum(self.widths)])
        return np.clip(np.searchsorted(edges, zc) - 1, 0, len(self.widths) - 1)

    def set_layers(self, C_layers, eps_layers):

        """The stiffness (nl, 6, 6) and the eigenstrain (nl, 6, Voigt with engineering shears) of each layer, from the first face to the last: the plate of
        a material with fibres whose orientation changes across the thickness (Micromechanics.oriented_material)."""

        layer = self._layer_of_elements()
        self.solid.set_stiffness(np.asarray(C_layers, dtype=float)[layer])
        self.solid.set_eigenstrain(np.asarray(eps_layers, dtype=float)[layer], at='element')

    def curvatures(self):

        """(k_xx, k_yy, k_xy) of the solution, with w'' = -k: a quadratic fitted to the deflection of the first face, w = c + a x + b y - (k_xx x^2 +
        k_yy y^2 + k_xy x y) / 2, so that the strain of the plate is e0 + k z."""

        X = self.solid.disc.node_xy
        face = np.abs(X[:, 2] + self.h / 2) < 1e-9
        x, y, w = X[face, 0], X[face, 1], self.solid.u[face, 2]
        M = np.column_stack([np.ones_like(x), x, y, x * x, y * y, x * y])
        c = np.linalg.lstsq(M, w, rcond=None)[0]
        return np.array([-2.0 * c[3], -2.0 * c[4], -c[5]])

    def solve(self):
        return self.solid.solve()

    def curvature(self):

        """k of the solution from the deflection of the midline y = 0 (a parabola fitted to its ends and middle: w'' = -k)."""

        X = self.solid.disc.node_xy
        line = (np.abs(X[:, 1]) < 1e-9) & (np.abs(X[:, 2] + self.h / 2) < 1e-9)
        return -2.0 * np.polyfit(X[line, 0], self.solid.u[line, 2], 2)[0]

    def deflection(self):

        """Largest deflection of the bottom face with respect to its mean plane (w at the corners minus the centre) [m]."""

        X = self.solid.disc.node_xy
        face = np.abs(X[:, 2] + self.h / 2) < 1e-9
        corner = face & (np.abs(X[:, 0]) > self.Lx / 2 - 1e-9) & (np.abs(X[:, 1]) > self.Ly / 2 - 1e-9)
        centre = face & (np.abs(X[:, 0]) < 1e-9) & (np.abs(X[:, 1]) < 1e-9)
        return float(self.solid.u[corner, 2].mean() - self.solid.u[centre, 2].mean())


def laminate_response(C_layers, eps_layers, widths):

    """Classical laminate theory of the free plate: the in-plane strain e0 and the curvatures k (both (xx, yy, gamma_xy)) of the plate whose layers have the
    stiffness C (nl, 6, 6) and the eigenstrain eps (nl, 6) (Voigt with engineering shears) of the given widths, from one face to the other. Each layer is
    reduced to plane stress (sigma_zz = sigma_xz = sigma_yz = 0, so that only its in-plane eigenstrain counts); A, B, D from the reduced Q, and
        [A B; B D] [e0; k] = [N*; M*],    N* = integral Q eps* dz,  M* = integral Q eps* z dz."""

    p, o = [0, 1, 3], [2, 4, 5]
    widths = np.asarray(widths, dtype=float)
    z0 = np.cumsum(widths) - widths - 0.5 * widths.sum()
    A, B, D = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    N, M = np.zeros(3), np.zeros(3)
    for C, e, w, lo in zip(np.asarray(C_layers), np.asarray(eps_layers), widths, z0):
        Q = C[np.ix_(p, p)] - C[np.ix_(p, o)] @ np.linalg.solve(C[np.ix_(o, o)], C[np.ix_(o, p)])
        hi = lo + w
        A += Q * (hi - lo)
        B += Q * (hi ** 2 - lo ** 2) / 2
        D += Q * (hi ** 3 - lo ** 3) / 3
        N += Q @ e[p] * (hi - lo)
        M += Q @ e[p] * (hi ** 2 - lo ** 2) / 2
    sol = np.linalg.solve(np.block([[A, B], [B, D]]), np.concatenate([N, M]))
    return sol[:3], sol[3:]

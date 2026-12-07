# Rotating reference frame with inertia (MRF, multiple reference frames; SRF when the zone is the whole domain): stirred tanks without baffles,
# a rotor in a round housing, any flow that is steady when seen from the rotating part.
#
# Absolute-velocity formulation (the one of the commercial codes for MRF). The unknown is the velocity u in the inertial frame everywhere; inside
# a zone that turns at Omega about the point c the equations are written in the frame of the zone, where the flow is steady:
#
#     rho ((u - u_f) . grad) u + rho Omega x u - div(2 mu eps(u)) + grad p = f,      div u = 0,      u_f = Omega x (x - c)
#
# The convecting velocity is the velocity relative to the frame, u_r = u - u_f, and rho Omega x u holds both the Coriolis and the centrifugal
# forces: with u = u_r + u_f, rho (u_r . grad u + Omega x u) = rho (u_r . grad u_r + 2 Omega x u_r + Omega x (Omega x r)). Outside the zones
# u_f = 0 and Omega = 0: the inertial Navier-Stokes equations. u is the same physical velocity on both sides of the edge of a zone, so the edge
# needs no condition (no interpolation and no jump), and the viscous stress is that of u because a rigid rotation does not strain the fluid.
#
# Boundary conditions take the absolute velocity: a fixed wall of the tank u = 0, a wall of the impeller (or of a rotor that turns with the
# zone) u = Omega x (x - c), RotatingFrame.wall_velocity. An impeller that is not meshed can be a part of D1 at rest in the frame
# (RotatingFrame.body: a MovingBody whose shape does not turn and whose velocity is Omega x (x - c)).
#
# The frame enters the nonlinear flow term (FlowTerm, numpy path): u_f is added to the convecting velocity as the velocity of a mesh (the same
# place as ALE), so the SUPG weight, the tau of the stabilization and the convection all use the relative velocity, and rho Omega x u enters the
# Galerkin rows and the momentum residual of PSPG and SUPG with its exact tangent. It needs inertia (setInertia): without it there is no frame
# to speak of.
#
# Zone: the elements whose centroid lies inside `region` (a Shape of Shapes.py, a function of the points, a name of mesh.regions, a list of
# element ids or a boolean mask), or all of them (region=None: SRF). Its edge follows the faces of the elements. MRF is exact only where the
# geometry looks the same from the frame: a round tank, a rotor in a round housing. With baffles or a second rotor that does not turn with the
# zone it is the frozen-rotor approximation (the impeller at one angle): the standard first estimate, and the starting state of a transient
# sliding mesh (D6).

import numpy as np

from Source.Physics.MovingBody import MovingBody, RigidMotion


class RotatingFrame:

    """A zone of the flow that turns at `omega` [rad/s] about `center` (2 coordinates in 2D: about z; 3 in 3D: about `axis`). See the header.

    region: where the frame applies (elements by their centroid): None (the whole domain), a Shape (inside: phi < 0), a function
    points (n, dim) -> bool, the name of a region of the mesh, element ids or a boolean mask over the elements."""

    def __init__(self, omega, center, axis=(0.0, 0.0, 1.0), region=None, name=None):

        self.omega = float(omega)
        self.center = np.asarray(center, dtype=float)
        self.dim = len(self.center)
        if self.dim not in (2, 3):
            raise ValueError("El centro del marco debe tener 2 o 3 coordenadas.")
        self.axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
        self.region = region
        self.name = name

    # ----- kinematics -----

    @property
    def omega_vector(self):
        return self.omega * self.axis

    def frame_velocity(self, points):

        """u_f = Omega x (x - c) at the points (..., dim)."""

        r = np.asarray(points, dtype=float) - self.center
        if self.dim == 2:
            return self.omega * np.stack([-r[..., 1], r[..., 0]], axis=-1)
        return np.cross(self.omega_vector, r)

    def wall_velocity(self, *point):

        """The absolute velocity of a wall that turns with the frame at the point (x, y[, z]), as a list: pass the method itself to
        flow.addBC_VelocityEdges(edges, frame.wall_velocity), which calls it with the coordinates of each node."""

        x = np.ravel(np.asarray(point, dtype=float))[:self.dim]
        return [float(v) for v in self.frame_velocity(x)]

    def cross_matrix(self):

        """[Omega x]: the matrix with Omega x u = [Omega x] u (dim x dim)."""

        if self.dim == 2:
            return self.omega * np.array([[0.0, -1.0], [1.0, 0.0]])
        w = self.omega_vector
        return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])

    # ----- zone -----

    def element_mask(self, mesh, centroids):

        """Boolean (nel,): the elements of the zone, from their centroids (nel, dim)."""

        nel = len(centroids)
        region = self.region
        if region is None:
            return np.ones(nel, dtype=bool)
        if isinstance(region, str):
            if region not in getattr(mesh, 'regions', {}):
                raise ValueError(f"La malla no tiene la region '{region}' (tiene: {sorted(getattr(mesh, 'regions', {}))}).")
            mask = np.zeros(nel, dtype=bool)
            mask[np.asarray(mesh.regions[region], dtype=int)] = True
            return mask
        if hasattr(region, 'inside'):
            return np.asarray(region.inside(centroids), dtype=bool)
        if callable(region):
            return np.asarray(region(centroids), dtype=bool).reshape(nel)
        values = np.asarray(region)
        if values.dtype == bool:
            if values.shape != (nel,):
                raise ValueError(f"La mascara de la zona tiene {values.shape} valores y la malla {nel} elementos.")
            return values
        mask = np.zeros(nel, dtype=bool)
        mask[values.astype(int)] = True
        return mask

    def gauss(self, disc, mesh):

        """The frame at the Gauss points: u_f (nel, ngp, dim) and the indicator of the zone (nel,)."""

        if disc.dim != self.dim:
            raise ValueError(f"El marco rotatorio es {self.dim}D y la malla {disc.dim}D.")
        centroids = disc.node_xy[disc.conn].mean(axis=1)
        mask = self.element_mask(mesh, centroids)
        return self.frame_velocity(disc.x_gp) * mask[:, None, None], mask

    def nodal_mask(self, mesh):

        """Boolean per node: the nodes of the elements of the zone."""

        conn = np.asarray(mesh.conn)
        coords = np.asarray(mesh.coords, dtype=float)[:, :self.dim]
        mask = self.element_mask(mesh, coords[conn].mean(axis=1))
        nodes = np.zeros(len(coords), dtype=bool)
        nodes[np.unique(conn[mask])] = True
        return nodes

    def relative_velocity(self, model, u=None):

        """u - u_f at the nodes of the zone and u elsewhere (nodal, (n, dim)): the velocity seen from the rotating part."""

        mesh = model.mesh
        U = np.asarray(model.physics.var['u'].values if u is None else u, dtype=float).reshape(-1, self.dim)
        xy = np.asarray(mesh.coords, dtype=float)[:, :self.dim]
        return U - self.frame_velocity(xy) * self.nodal_mask(mesh)[:, None]

    # ----- parts at rest in the frame -----

    def body(self, shape, **kwargs):

        """A rigid part at rest in the frame (an impeller that is not meshed): a MovingBody of D1 whose shape keeps its placement and whose velocity
        is Omega x (x - c). kwargs go to MovingBody (penalty, mu_ref, interior_penalty, name). Add it with flow.addMovingBody."""

        motion = RigidMotion(self.center, omega=self.omega, axis=self.axis, angle=lambda t: 0.0)
        return MovingBody(shape, motion, **kwargs)


def power_number(power, rho, rpm, diameter):

    """Np = P / (rho N^3 d^5), N in revolutions per second."""

    n = rpm / 60.0
    return power / (rho * n ** 3 * diameter ** 5)


def reynolds_number(rho, mu, rpm, diameter):

    """Re = rho N d^2 / mu of a stirred tank, N in revolutions per second."""

    return rho * (rpm / 60.0) * diameter ** 2 / mu


def nagata_power_number(Re, d, T, b, H=None, blade_angle=90.0):

    """Power number of a two-blade paddle in a tank WITHOUT baffles (Nagata, Yokoyama & Maeda 1956, Kagaku Kogaku 20, 582; coefficients as
    tabulated by Kato and coworkers, J. Chem. Eng. Japan 2012, Table 1):

        Np = A / Re + B ((1e3 + 1.2 Re^0.66) / (1e3 + 3.2 Re^0.66))^p (H / T)^(0.35 + b / T) (sin theta)^1.2
        A = 14 + (b / T) (670 (d / T - 0.6)^2 + 185),   B = 10^(1.3 - 4 (b / T - 0.5)^2 - 1.14 d / T),
        p = 1.1 + 4 b / T - 2.5 (d / T - 0.5)^2 - 7 (b / T)^4

    d impeller diameter, T tank diameter, b blade height, H liquid height (default T), blade_angle in degrees (90: flat paddle). Kato and
    coworkers find the Kamei correlation (kamei_power_number) closer to their measurements."""

    H = T if H is None else H
    Re = np.asarray(Re, dtype=float)
    bT, dT = b / T, d / T
    A = 14.0 + bT * (670.0 * (dT - 0.6) ** 2 + 185.0)
    B = 10.0 ** (1.3 - 4.0 * (bT - 0.5) ** 2 - 1.14 * dT)
    p = 1.1 + 4.0 * bT - 2.5 * (dT - 0.5) ** 2 - 7.0 * bT ** 4
    s = Re ** 0.66
    return (A / Re + B * ((1e3 + 1.2 * s) / (1e3 + 3.2 * s)) ** p * (H / T) ** (0.35 + bT)
            * np.sin(np.radians(blade_angle)) ** 1.2)


def kamei_power_number(Re, d, T, b, H=None, n_blades=2, blade_angle=90.0):

    """Power number of a paddle in a tank WITHOUT baffles, Kamei, Hiraoka, Kato et al. (1995, 1996), as tabulated by Kato and coworkers
    (J. Chem. Eng. Japan 2009, 2012), over the laminar, transitional and turbulent ranges:

        Np = [1.2 pi^4 beta^2 / (8 d^3 / (T^2 H))] f,      f = C_L / Re_G + C_t {[(C_tr / Re_G) + Re_G]^-1 + (f_inf / C_t)^(1/m)}^m
        Re_G = [pi eta ln(T/d) / (4 d / (beta T))] Re,     beta = 2 ln(T/d) / [(T/d) - (d/T)],
        eta = 0.711 {0.157 + [n_p ln(T/d)]^0.611} / {n_p^0.52 [1 - (d/T)^2]},     gamma = [eta ln(T/d) / (beta T/d)^5]^(1/3)
        C_L = 0.215 eta n_p (d/H) [1 - (d/T)^2] + 1.83 (b sin(theta) / H) (n_p / (2 sin(theta)))^(1/3)
        X = gamma n_p^0.7 b sin(theta)^1.6 / H,    C_t = [(1.96 X^1.19)^-7.8 + 0.25^-7.8]^(-1/7.8),    m = [(0.71 X^0.373)^-7.8 + 0.333^-7.8]^(-1/7.8)
        C_tr = 23.8 (d/T)^-3.24 (b sin(theta) / T)^-1.18 X^-0.74,    f_inf = 0.0151 (d/T) C_t^0.308

    The extracted text of the tables lost the Greek letters; their places (pi, beta, eta, gamma, theta) follow the published form of the
    correlation and were checked against nagata_power_number (laminar constants within a few per cent for usual paddles)."""

    H = T if H is None else H
    Re = np.asarray(Re, dtype=float)
    s = np.sin(np.radians(blade_angle))
    n_p = float(n_blades)
    ln = np.log(T / d)
    beta = 2.0 * ln / (T / d - d / T)
    eta = 0.711 * (0.157 + (n_p * ln) ** 0.611) / (n_p ** 0.52 * (1.0 - (d / T) ** 2))
    gamma = (eta * ln / (beta * T / d) ** 5) ** (1.0 / 3.0)
    Re_G = np.pi * eta * ln / (4.0 * d / (beta * T)) * Re
    C_L = 0.215 * eta * n_p * (d / H) * (1.0 - (d / T) ** 2) + 1.83 * (b * s / H) * (n_p / (2.0 * s)) ** (1.0 / 3.0)
    X = gamma * n_p ** 0.7 * b * s ** 1.6 / H
    C_t = ((1.96 * X ** 1.19) ** -7.8 + 0.25 ** -7.8) ** (-1.0 / 7.8)
    m = ((0.71 * X ** 0.373) ** -7.8 + 0.333 ** -7.8) ** (-1.0 / 7.8)
    C_tr = 23.8 * (d / T) ** -3.24 * (b * s / T) ** -1.18 * X ** -0.74
    f_inf = 0.0151 * (d / T) * C_t ** 0.308
    f = C_L / Re_G + C_t * (1.0 / (C_tr / Re_G + Re_G) + (f_inf / C_t) ** (1.0 / m)) ** m
    return 1.2 * np.pi ** 4 * beta ** 2 / (8.0 * d ** 3 / (T ** 2 * H)) * f

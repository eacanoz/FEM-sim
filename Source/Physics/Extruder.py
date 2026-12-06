# Extruder screws: the developed channel of a single screw (Tadmor's flat-plate model, solved in 3D with its flight clearance) and the
# reference formulas it is checked against. Phase D4 of docs/PLAN_DOMINIOS_MOVILES.md; the 2D sections and moving parts of twin screws are in
# Source/Physics/MovingBody.py.
#
# Frame of the screw. The channel is unrolled onto a plane: x across the channel (normal to the flights), y from the root (y = 0) to the
# barrel (y = H), z down the channel. In the frame of the screw the flights stand still and the barrel slides over them with the speed of
# the barrel surface V_b = pi D N in the circumferential direction c. With t = (cos phi, sin phi) the direction of the flights and
# n = (-sin phi, cos phi) its normal in the plane (c, a) (a: axial, towards the discharge), the barrel moves with
#
#     V_bx = -V_b sin(phi)   (across the channel),      V_bz = V_b cos(phi)   (down the channel),
#
# and an axial pressure gradient G_a = dp/da is G_x = G_a cos(phi) across and G_z = G_a sin(phi) down the channel.
#
# Developed flow: the velocity does not change along the channel (no change of depth, no entrance), and the pressure is its mean gradient
# plus a periodic part. The cell is one period across (channel W plus flight e, normal to the flights), the whole depth, and a slab of
# thickness Lz along the channel: periodic in z (the pressure rises G_z Lz) and, with a flight clearance, periodic across (the next channel is
# one turn further down: the pressure rises G_x (W + e), which drives the leakage over the flight together with the drag of the barrel).
# Without clearance the flights touch the barrel and the cell is the channel alone, with walls on both sides.
#
# Throughput through a plane normal to the axis, p flights:  Q = p [Q_z + cot(phi) (W + e) q_L], with Q_z the flow down the channel
# (integral of w over the section of the cell) and q_L the leakage over the flight (integral of u over the depth, the same at every x).
# Power: the work of the barrel on the melt, from the reactions of the barrel nodes; per unit axial length p P_z / sin(phi), with P_z the power
# per unit length of channel.
#
# Reference (Newtonian, flat, no clearance; Tadmor and Klein 1970, Tadmor and Gogos 2006, ch. 6):
#     Q_z = F_d V_bz W H / 2 - F_p W H^3 G_z / (12 mu),
#     F_d = 16 W / (pi^3 H) sum_{i odd} tanh(i pi H / (2 W)) / i^3,      F_p = 1 - 192 H / (pi^5 W) sum_{i odd} tanh(i pi W / (2 H)) / i^5.
# Exact for that problem: the flow down the channel does not depend on the circulation across it (linear Stokes).
#
# Not included: the curvature of the channel (the flat model; the curved channel carries a little less, about 1 - H/D for the drag), the
# temperature and the changes of depth along the screw (a sequence of developed sections), solids conveying and melting.

import numpy as np

from Source.Pre_processing.Mesh import Mesh


def tadmor_shape_factors(W, H, terms=400):

    """Shape factors (F_d, F_p) of the drag and pressure flows of a Newtonian fluid in a rectangular channel of width W and depth H whose lid
    moves along it (Tadmor and Klein 1970). Both tend to 1 as W / H grows."""

    i = np.arange(1, 2 * terms, 2, dtype=float)
    F_d = 16.0 * W / (np.pi ** 3 * H) * np.sum(np.tanh(i * np.pi * H / (2.0 * W)) / i ** 3)
    F_p = 1.0 - 192.0 * H / (np.pi ** 5 * W) * np.sum(np.tanh(i * np.pi * W / (2.0 * H)) / i ** 5)
    return float(F_d), float(F_p)


def tadmor_channel_flow(W, H, V_bz, G_z, mu):

    """Flow down a rectangular channel W x H [m3/s] with the lid moving at V_bz along it and the pressure gradient G_z (Newtonian, mu)."""

    F_d, F_p = tadmor_shape_factors(W, H)
    return F_d * V_bz * W * H / 2.0 - F_p * W * H ** 3 * G_z / (12.0 * mu)


class ScrewChannel:

    """Developed channel of a single screw in the frame of the screw, a periodic slab of hex27 (Taylor-Hood).

    D: barrel diameter [m]; H: channel depth (root to barrel) [m]; pitch: lead of the screw [m]; e: flight width normal to the flight [m];
    clearance: gap between flight tip and barrel [m] (0: flights touching the barrel, Tadmor's channel); flights: number of starts.
    Fluid: `mu` (Newtonian) or a viscosity `law` (Source.Physics.Rheology; with a temperature-dependent law, give the temperature T, at which
    it is taken). Mesh: nx across the channel, ny in its depth, n_gap in the clearance and n_flight across the flight tip.

    channel.solve(rpm, gradient) -> {'Q' throughput [m3/s], 'Q_z' flow down one channel, 'leakage' q_L [m2/s], 'power' [W per m of axis],
    'torque' [N m per m of axis], 'dissipation' [W per m of axis] (the power is the dissipation plus gradient * Q), 'Q_tadmor' (the
    flat-channel formula with the same W and H, Newtonian only)}; gradient = dp/da, the rise of the pressure
    along the axis towards the discharge [Pa/m] (positive: the screw pumps against it)."""

    def __init__(self, D, H, pitch, e, clearance=0.0, flights=1, mu=None, law=None, T=None, nx=24, ny=8, n_gap=3, n_flight=6):

        from Source.core import Model
        from Source.Material import material
        from Source.Physics.FluidFlow import ff
        from Source.enums import StudyType, SolverType, DirectSolvers

        self.D, self.H, self.pitch, self.e = float(D), float(H), float(pitch), float(e)
        self.delta, self.p = float(clearance), int(flights)
        if (mu is None) == (law is None):
            raise ValueError("ScrewChannel: indique la viscosidad mu (newtoniano) o una ley de viscosidad law, no las dos.")
        if not (0.0 <= self.delta < self.H):
            raise ValueError("ScrewChannel: la holgura debe estar entre 0 y la profundidad del canal.")
        self.phi = float(np.arctan(self.pitch / (np.pi * self.D)))          # helix angle at the barrel
        self.period = self.pitch / self.p * np.cos(self.phi)                 # W + e, normal to the flights
        self.W = self.period - self.e
        if self.W <= 0.0:
            raise ValueError("ScrewChannel: el filete es mas ancho que el paso (W <= 0).")
        self.Lz = self.W / nx
        self.mesh = mesh = self._mesh(nx, ny, n_gap, n_flight)

        if law is not None and T is not None:
            from Source.Physics.Rheology import AtTemperature
            law = AtTemperature(law, float(T))
        self.law = law
        mu_ref = mu if mu is not None else getattr(law, 'mu0', None)
        self.model = model = Model(name='canal de husillo', dim=3, mesh=mesh, mat=material('masa', miu=1.0 if mu is None else float(mu)), psc=ff)
        flow = self.flow = model.physics
        if law is not None:
            flow.setViscosityLaw(law)
        self.mu = mu

        H, d, P, Lz = self.H, self.delta, self.period, self.Lz
        tol = 1e-9 * max(P, H)
        self.barrel = mesh.boundary_faces(lambda x, y, z: y > H - tol)
        top = H - d
        walls = mesh.boundary_faces(lambda x, y, z: y < H - tol and tol < z < Lz - tol
                                    and (d == 0.0 or (x < P - tol and not (x < tol and y > top))))
        self.walls = walls
        self._z = mesh.boundary_faces(lambda x, y, z: z > Lz - tol)
        model.addPeriodic(self._z, shift=(0.0, 0.0, -Lz))
        self._x = None
        if d > 0.0:
            self._x = mesh.boundary_faces(lambda x, y, z: x > P - tol and tol < z < Lz - tol)
            model.addPeriodic(self._x, shift=(-P, 0.0, 0.0))
        # Newton to the round-off floor: the residual of the first step (from rest, against the moving barrel) is large, and a relative
        # 1e-10 of it leaves the power of a power-law melt 1e-3 away from its dissipation
        model.solverConfiguration(Study=StudyType.steady_state, Method=SolverType.direct, Solver=DirectSolvers.PARDISO, nonlinearTol=1e-14)
        self.xyz = np.array(mesh.coords, dtype=float)

    # ----- mesh -----

    def _mesh(self, nx, ny, n_gap, n_flight):

        """Hex27 slab: the channel [0, W] x [0, H - delta], the clearance above it [0, W] x [H - delta, H] and above the flight tip
        [W, W + e] x [H - delta, H], one layer of thickness Lz along z. Structured, so that the periodic sides match node by node."""

        import gmsh

        W, H, d, P, Lz = self.W, self.H, self.delta, self.period, self.Lz
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            geo = gmsh.model.geo
            top = H - d if d > 0.0 else H

            def block(x0, x1, y0, y1, n_x, n_y, points):
                corners = [points[c] if c in points else points.setdefault(c, geo.addPoint(c[0], c[1], 0.0))
                           for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
                lines = []
                for k in range(4):
                    a, b = corners[k], corners[(k + 1) % 4]
                    if (a, b) in edges:
                        lines.append(edges[(a, b)])
                    elif (b, a) in edges:
                        lines.append(-edges[(b, a)])
                    else:
                        line = edges[(a, b)] = geo.addLine(a, b)
                        geo.mesh.setTransfiniteCurve(line, (n_x if k % 2 == 0 else n_y) + 1)
                        lines.append(line)
                surface = geo.addPlaneSurface([geo.addCurveLoop(lines)])
                geo.mesh.setTransfiniteSurface(surface)
                geo.mesh.setRecombine(2, surface)
                return surface

            points, edges = {}, {}
            surfaces = [block(0.0, W, 0.0, top, nx, ny, points)]
            if d > 0.0:
                surfaces.append(block(0.0, W, top, H, nx, n_gap, points))
                surfaces.append(block(W, P, top, H, n_flight, n_gap, points))
            geo.extrude([(2, s) for s in surfaces], 0.0, 0.0, Lz, numElements=[1], recombine=True)
            geo.synchronize()
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(2)
            return Mesh.from_gmsh_model()
        finally:
            gmsh.finalize()

    # ----- solution -----

    def barrel_velocity(self, rpm):

        V = np.pi * self.D * float(rpm) / 60.0
        return np.array([-V * np.sin(self.phi), 0.0, V * np.cos(self.phi)])

    def solve(self, rpm, gradient=0.0):

        """Solves the developed channel at `rpm` with the axial pressure gradient `gradient` [Pa/m] and returns the throughput and the power."""

        model, flow = self.model, self.flow
        V = self.barrel_velocity(rpm)
        G_x, G_z = gradient * np.cos(self.phi), gradient * np.sin(self.phi)
        flow.addBC_VelocityEdges(self.barrel, list(V))
        flow.addBC_NoSlipEdges(self.walls)          # last: where the flights touch the barrel the wall holds (no flow through the flight)
        model.periodic[0]['jumps'] = {'p': -G_z * self.Lz}
        if self._x is not None:
            model.periodic[1]['jumps'] = {'p': -G_x * self.period}
        model._system_cache = None
        model.solve()
        return self.results(rpm, gradient)

    def results(self, rpm, gradient):

        model = self.model
        disc, layout = model.geometry, model.layout
        x = np.array(model._state(), dtype=float)
        U = layout.split(x)['u'].reshape(-1, 3)
        u_gp = np.matmul(disc.N, U[disc.conn])                                       # (nel, ngp, 3)
        volume = disc.detJw
        Q_z = float(np.sum(volume * u_gp[..., 2])) / self.Lz                          # integral of w over the section
        q_L = float(np.sum(volume * u_gp[..., 0])) / (self.Lz * self.period)          # integral of u over the depth (mean over x)
        Q = self.p * (Q_z + self.period * q_L / np.tan(self.phi))

        # power of the barrel: its reactions times the velocity of its nodes (each periodic copy of a node carries its share; where the
        # flights touch the barrel the corner nodes belong to the flight and stand still)
        system = model._system()
        _, R = system._assemble(x)
        dofs = layout.dofs('u')
        nodes = np.unique(np.array([n for f in self.barrel for n in f], dtype=int))
        V = self.barrel_velocity(rpm)
        P_z = float(np.sum(R[dofs[nodes]] * U[nodes])) / self.Lz
        power = self.p * P_z / np.sin(self.phi)
        omega = 2.0 * np.pi * float(rpm) / 60.0

        # viscous dissipation, per unit axial length (the power is this plus the work against the pressure, gradient * Q)
        grad = np.einsum('egka,ekb->egba', disc.B, U[disc.conn])                     # du_b/dx_a
        strain = 0.5 * (grad + np.swapaxes(grad, 2, 3))
        gamma2 = 2.0 * np.einsum('egab,egab->eg', strain, strain)
        mu = self.mu if self.law is None else self.law(gamma2, 0.0)
        dissipation = self.p * float(np.sum(volume * mu * gamma2)) / (self.Lz * np.sin(self.phi))

        out = {'Q': Q, 'Q_z': Q_z, 'leakage': q_L, 'power': power, 'torque': power / omega if omega else 0.0,
               'dissipation': dissipation, 'W': self.W, 'phi': self.phi, 'V_b': np.linalg.norm(V)}
        if self.mu is not None:
            out['Q_tadmor'] = self.p * tadmor_channel_flow(self.W, self.H, V[2], gradient * np.sin(self.phi), self.mu)
        return out


# ----- gaps of rotating parts (2D sections, Source/Physics/MovingBody.py) -----

def field_at(model, points, field='u', values=None):

    """A nodal field of the model (current solution, or `values`) at points (n, dim), interpolated on the linear sub-simplices of the mesh
    (Source/Post_processing/Mixing.PointLocator). NaN outside the mesh."""

    from Source.Post_processing.Mixing import _locator

    locator = _locator(model.mesh)
    cells, bary = locator.locate(np.asarray(points, dtype=float))
    if values is None:
        values = np.asarray(model.layout.split(np.array(model._state()))[field], dtype=float)
    values = np.asarray(values, dtype=float)
    n_nodes = len(locator.coords)
    values = values.reshape(n_nodes, -1) if values.size != n_nodes else values
    out = np.full((len(cells),) + values.shape[1:], np.nan)
    found = cells >= 0
    out[found] = locator.interpolate(values, cells[found], bary[found])
    return out


def radial_flux(model, center, angle, r0, r1, omega=0.0, n=400, u=None):

    """Flow rate [m2/s] through the radial segment at `angle` from radius r0 to r1 about `center`, positive in the direction of increasing
    angle, relative to a frame turning at `omega` about `center` (u - omega x r; 0: the fixed frame). Points beyond a curved wall at the ends
    of the segment (outside the straight sub-simplices) are left out. In the frame of a screw that turns at
    omega, a line that starts inside the screw counts only the flow through its gaps; with a round barrel the flow is steady there, so it is
    the same at every angle."""

    r = np.linspace(r0, r1, n)
    e_r = np.array([np.cos(angle), np.sin(angle)])
    e_t = np.array([-np.sin(angle), np.cos(angle)])
    points = np.asarray(center, dtype=float) + r[:, None] * e_r
    velocity = field_at(model, points, 'u', u)
    u_t = velocity @ e_t - omega * r
    inside = np.flatnonzero(~np.isnan(u_t))
    if inside.size < 2 or inside[-1] - inside[0] + 1 != inside.size:
        raise ValueError("radial_flux: el segmento sale de la malla.")
    # the ends may fall just outside a curved wall (the sub-simplices of a quadratic mesh are straight): the sliver is left out
    return float(np.trapezoid(u_t[inside], r[inside]))


def reynolds_pressure(theta, gap, radius, wall_speed, q, mu):

    """Pressure along a thin gap by lubrication (Reynolds), p(theta) - p(theta[0]): a gap of height gap(theta) at the radius `radius`, one wall
    moving at wall_speed along it (in the direction of increasing theta) and the other at rest, the flow rate q per unit depth (the same
    through every section: a steady gap). dp/ds = 12 mu (wall_speed gap / 2 - q) / gap^3, s = radius theta."""

    h = np.asarray(gap, dtype=float)
    slope = 12.0 * mu * (wall_speed * h / 2.0 - q) / h ** 3 * radius
    theta = np.asarray(theta, dtype=float)
    return np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(theta))])


def crest_gaps(model, body, flights, centerline, radius, barrel_radius, mu, t=None, clearance=0.0, span=3.0, n=801):

    """The gaps between the crests of a self-wiping screw (Shapes.booy_profile(flights, centerline, radius, clearance=clearance), the part
    `body` of the flow of `model`) and its round barrel (barrel_radius), at the time t (default: flow.moving_time), one entry per crest:

        'angle'          direction of the middle of the crest [rad]
        'q'              flow rate through the gap in the frame of the screw [m2/s per m], positive in the direction of rotation
        'dp'             pressure after the crest minus before it, across the part of the gap thinner than span * (barrel_radius - radius)
        'q_lubrication'  the flow rate that lubrication gives for that dp in the same gap (Reynolds, barrel moving at -omega barrel_radius in the
                         frame of the screw): it should match q when the gap is resolved
        'valid'          False where the crest faces the other screw instead of the barrel (the formula does not apply)

    In the frame of the screw the round barrel slides along the gap and the gap does not change: the flow is steady there, the same through
    every radial line of the crest."""

    from Source.Physics.MovingBody import _flow_of
    from Source.Pre_processing.Shapes import booy_radius

    t = _flow_of(model).moving_time if t is None else float(t)
    center = np.asarray(body.motion.center_at(t), dtype=float)
    omega = float(body.motion.omega_at(t))
    turn = float(body.motion.angle_at(t))
    RB, R, delta = float(barrel_radius), float(radius), float(barrel_radius) - float(radius)
    s = np.linspace(-np.pi / flights, np.pi / flights, n)
    gap = RB - booy_radius(s, flights, centerline - clearance, R)
    thin = gap <= span * delta
    s, gap = s[thin], gap[thin]
    out = []
    for k in range(flights):
        middle = turn + 2.0 * np.pi * k / flights
        theta = middle + s
        beyond = center + (RB + delta) * np.c_[np.cos(theta[[0, len(theta) // 2, -1]]), np.sin(theta[[0, len(theta) // 2, -1]])]
        valid = bool(np.all(np.isnan(field_at(model, beyond, 'p'))))         # beyond the barrel there is no mesh: the crest faces it
        entry = {'angle': float(middle), 'valid': valid}
        if valid:
            q = radial_flux(model, center, middle, R - delta, RB, omega)
            ends = center + (RB - gap[[0, -1]] / 2.0)[:, None] * np.c_[np.cos(theta[[0, -1]]), np.sin(theta[[0, -1]])]
            p = field_at(model, ends, 'p')
            dp = float(p[1] - p[0])
            I2, I3 = np.trapezoid(gap ** -2, s) * RB, np.trapezoid(gap ** -3, s) * RB
            q_lub = (-omega * RB / 2.0 * I2 - dp / (12.0 * mu)) / I3
            entry.update(q=q, dp=dp, q_lubrication=float(q_lub))
        out.append(entry)
    return out

# Shapes of rigid parts given by a level function phi(x): phi < 0 inside, phi > 0 outside, phi = 0 on the contour. They describe the parts that
# move over a fixed mesh (Source/Physics/MovingBody.py: screws, rotors, impellers), in the frame of the part: the motion maps the points of the mesh
# to that frame before asking the shape.
#
# phi is a signed distance for the circle, the box and the polygon; for the profiles given in polar form (Booy screw, impeller) it is the radial
# difference r - r_profile(theta), with the right sign and zero on the contour but not a distance. A smoothed indicator
# would read it as a distance; the parts use only its sign.
#
# Shapes combine: a | b (union, min), a & b (intersection, max), a - b (difference, max(a, -b)). Points are arrays (..., dim).

import numpy as np


class Shape:

    """A level function phi(points) of the frame of the part: points (..., dim) -> (...), negative inside."""

    def __init__(self, phi, dim):
        self._phi = phi
        self.dim = int(dim)

    def __call__(self, points):
        points = np.asarray(points, dtype=float)
        if points.shape[-1] != self.dim:
            raise ValueError(f"La forma es {self.dim}D y los puntos tienen {points.shape[-1]} coordenadas.")
        return self._phi(points)

    def inside(self, points):
        return self(points) < 0.0

    def _check(self, other):
        if not isinstance(other, Shape) or other.dim != self.dim:
            raise ValueError("Solo se combinan formas de la misma dimension.")

    def __or__(self, other):
        self._check(other)
        return Shape(lambda p: np.minimum(self(p), other(p)), self.dim)

    def __and__(self, other):
        self._check(other)
        return Shape(lambda p: np.maximum(self(p), other(p)), self.dim)

    def __sub__(self, other):
        self._check(other)
        return Shape(lambda p: np.maximum(self(p), -other(p)), self.dim)


def circle(radius, center=(0.0, 0.0)):

    """Disk of the given radius (2D); a sphere with a 3D center."""

    c = np.asarray(center, dtype=float)
    return Shape(lambda p: np.linalg.norm(p - c, axis=-1) - float(radius), len(c))


def cylinder(radius, axis=2, center=(0.0, 0.0, 0.0)):

    """Infinite circular cylinder along the coordinate axis (3D)."""

    c = np.asarray(center, dtype=float)
    others = [a for a in range(3) if a != axis]
    return Shape(lambda p: np.linalg.norm((p - c)[..., others], axis=-1) - float(radius), 3)


def box(lower, upper):

    """Axis-aligned box (rectangle in 2D) between the corners lower and upper: exact signed distance."""

    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0

    def phi(p):
        q = np.abs(p - centre) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        return outside + np.minimum(q.max(axis=-1), 0.0)

    return Shape(phi, len(lo))


def polygon(vertices):

    """Closed polygon (2D) through the vertices, in any order of rotation: exact signed distance (winding number for the sign)."""

    V = np.asarray(vertices, dtype=float)
    A, Bv = V, np.roll(V, -1, axis=0)

    def phi(p):
        shape = p.shape[:-1]
        q = p.reshape(-1, 2)
        d2 = np.full(len(q), np.inf)
        winding = np.zeros(len(q), dtype=int)
        for a, b in zip(A, Bv):
            e = b - a
            w = q - a
            t = np.clip((w @ e) / (e @ e), 0.0, 1.0)
            d2 = np.minimum(d2, ((w - t[:, None] * e) ** 2).sum(axis=1))
            cross = e[0] * w[:, 1] - e[1] * w[:, 0]
            up = (a[1] <= q[:, 1]) & (b[1] > q[:, 1]) & (cross > 0)
            down = (a[1] > q[:, 1]) & (b[1] <= q[:, 1]) & (cross < 0)
            winding += up.astype(int) - down.astype(int)
        d = np.sqrt(d2)
        return np.where(winding != 0, -d, d).reshape(shape)

    return Shape(phi, 2)


def polar(radius_of_angle, center=(0.0, 0.0)):

    """Star-shaped region r <= radius_of_angle(theta) around the center (2D); phi = r - radius(theta)."""

    c = np.asarray(center, dtype=float)

    def phi(p):
        d = p - c
        return np.hypot(d[..., 0], d[..., 1]) - radius_of_angle(np.arctan2(d[..., 1], d[..., 0]))

    return Shape(phi, 2)


# ----- screws -----

def booy_angles(n_flights, centerline, radius):

    """Angles of the self-wiping profile of Booy (1978) for co-rotating twin screws: (tip, flank), with the tip angle
    alpha = pi / n - 2 arccos(C / (2 R)) and the flank angle 2 arccos(C / (2 R)); the root (radius C - R) spans alpha too."""

    C, R, n = float(centerline), float(radius), int(n_flights)
    if not R < C < 2.0 * R:
        raise ValueError(f"La distancia entre ejes C = {C} debe cumplir R < C < 2R (R = {R}).")
    flank = 2.0 * np.arccos(C / (2.0 * R))
    tip = np.pi / n - flank
    if tip < 0.0:
        raise ValueError(f"Con {n} filetes y C/R = {C / R:.4g} el perfil autolimpiante no existe (angulo de cresta {np.degrees(tip):.3g} grados < 0): "
                         f"C/R debe ser al menos {2.0 * np.cos(np.pi / (2 * n)):.4g}.")
    return tip, flank


def booy_radius(theta, n_flights, centerline, radius):

    """r(theta) of the self-wiping profile with a tip centred at theta = 0 (period 2 pi / n). The flank is the arc of radius C that the tip
    of the other screw traces in the frame of this one (co-rotating screws at the same speed: the other one translates on a circle)."""

    C, R, n = float(centerline), float(radius), int(n_flights)
    tip, flank = booy_angles(n, C, R)
    period = 2.0 * np.pi / n
    s = np.abs((np.asarray(theta, dtype=float) + period / 2.0) % period - period / 2.0)      # distance to the middle of the tip
    phi = np.clip(tip / 2.0 + flank - s, 0.0, flank)                                         # angle from the root along the flank
    r_flank = -R * np.cos(phi) + np.sqrt(np.maximum(C ** 2 - (R * np.sin(phi)) ** 2, 0.0))
    return np.where(s <= tip / 2.0, R, np.where(s >= tip / 2.0 + flank, C - R, r_flank))


def booy_profile(n_flights, centerline, radius, center=(0.0, 0.0), clearance=0.0):

    """Cross-section of a self-wiping co-rotating screw element (Booy): n_flights flights, tip radius `radius`, distance between the axes
    `centerline`. The second screw of the pair is the same profile turned by twin_screw_offset(n_flights) about its own axis.

    clearance: gap between the two screws. The profile is the self-wiping one of the distance centerline - clearance (flanks of that radius,
    root centerline - clearance - radius), so the tip of each screw passes the other at `clearance` and the tip radius stays. Without it the
    screws touch, and the shear in the intermeshing zone, and with it the power, grow without limit as the mesh is refined."""

    if not 0.0 <= clearance < centerline - radius:
        raise ValueError("La holgura entre husillos debe estar entre 0 y la profundidad del canal.")
    return polar(lambda t: booy_radius(t, n_flights, centerline - clearance, radius), center)


def twin_screw_offset(n_flights):

    """Angle of the second screw of a co-rotating self-wiping pair (on the +x side of the first) relative to the first, so that the tip of each one
    faces the root of the other: pi - pi / n modulo the period 2 pi / n (pi / n for an even number of flights, 0 for an odd one)."""

    n = int(n_flights)
    return (np.pi - np.pi / n) % (2.0 * np.pi / n)


def impeller(n_blades, radius, blade_width, hub_radius=0.0, center=(0.0, 0.0)):

    """Rushton-like impeller seen from the shaft (2D): n_blades straight blades of the given width from the center to `radius`, joined by a hub."""

    c = np.asarray(center, dtype=float)
    blade = box((0.0, -blade_width / 2.0), (radius, blade_width / 2.0))

    def phi(p):
        d = p - c
        values = []
        for k in range(int(n_blades)):
            a = 2.0 * np.pi * k / n_blades
            ca, sa = np.cos(a), np.sin(a)
            local = np.stack([ca * d[..., 0] + sa * d[..., 1], -sa * d[..., 0] + ca * d[..., 1]], axis=-1)
            values.append(blade(local))
        value = np.min(values, axis=0)
        if hub_radius > 0.0:
            value = np.minimum(value, np.hypot(d[..., 0], d[..., 1]) - hub_radius)
        return value

    return Shape(phi, 2)


def helical(profile, pitch, axis_point=(0.0, 0.0), length=None):

    """3D screw from a 2D cross-section: the section at height z is the profile turned by 2 pi z / pitch about the z axis through axis_point
    (a right-handed flight for pitch > 0). length = (z0, z1) caps it; None, infinite. A kneading block is a stack of such pieces with
    pitch = inf (use extruded) at staggered angles."""

    a = np.asarray(axis_point, dtype=float)

    def phi(p):
        angle = 2.0 * np.pi * p[..., 2] / float(pitch)
        ca, sa = np.cos(angle), np.sin(angle)
        x, y = p[..., 0] - a[0], p[..., 1] - a[1]
        local = np.stack([ca * x + sa * y + a[0], -sa * x + ca * y + a[1]], axis=-1)
        value = profile(local)
        if length is not None:
            value = np.maximum(value, np.maximum(length[0] - p[..., 2], p[..., 2] - length[1]))
        return value

    return Shape(phi, 3)


def extruded(profile, length=None, angle=0.0, axis_point=(0.0, 0.0)):

    """3D prism of a 2D profile along z, turned by `angle` about the z axis through axis_point (a kneading disc), capped by length = (z0, z1)."""

    a = np.asarray(axis_point, dtype=float)
    ca, sa = np.cos(angle), np.sin(angle)

    def phi(p):
        x, y = p[..., 0] - a[0], p[..., 1] - a[1]
        value = profile(np.stack([ca * x + sa * y + a[0], -sa * x + ca * y + a[1]], axis=-1))
        if length is not None:
            value = np.maximum(value, np.maximum(length[0] - p[..., 2], p[..., 2] - length[1]))
        return value

    return Shape(phi, 3)

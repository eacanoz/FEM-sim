# Cooling channels of the mold as 1D circuits: the coolant (water, constant properties) flows along a polyline in the mold block, warms as it takes
# the heat of the wall, and gives the mold the convection coefficient of the pipe. Per station (a length of the channel) of the mold's mesh, the
# faces of the hole (a boundary group of Source.Pre_processing.MoldMesh) have the coefficient h_eff and the coolant temperature T_eff of the
# station; the coolant is marched along the channel with the exact solution of a stretch at a constant wall temperature,
#
#     T_out = T_w - (T_w - T_in) exp(-NTU),     NTU = h pi d L / (m_dot cp),
#
# T_w the mean of the mold temperature over the faces of the station, and the mold sees the mean coolant temperature T_eff = T_w - q / (h pi d L),
# q = m_dot cp (T_out - T_in): what the mold gives is what the coolant takes (Mold.step iterates the two until T_eff stops changing). The
# faces of a mesh have less area than the smooth pipe (a polygon around the hole): h_eff = h pi d L / area keeps the conductance of the pipe.
# h from the Nusselt number of the pipe: Gnielinski (turbulent, with the laminar Nu = 3.66 of a wall at constant temperature below Re = 2300 and
# a blend to Re = 4000) or Dittus-Boelter (Nu = 0.023 Re^0.8 Pr^0.4, heating the fluid), at the properties of the coolant, which do not change with
# its temperature here. Correlations of the literature, not validated against measurements of this mold. SI units.

import numpy as np
import scipy.sparse as sp

import Source.Simulation.Operators as ops


class Coolant:

    """Properties of the coolant (default: water at 25 C): rho, cp, k, mu."""

    def __init__(self, rho=997.0, cp=4180.0, k=0.607, mu=8.9e-4):
        self.rho, self.cp, self.k, self.mu = float(rho), float(cp), float(k), float(mu)


def reynolds(m_dot, d, coolant):
    return 4.0 * m_dot / (np.pi * d * coolant.mu)


def prandtl(coolant):
    return coolant.mu * coolant.cp / coolant.k


def _gnielinski_turbulent(Re, Pr):
    f = (0.79 * np.log(Re) - 1.64) ** -2
    return (f / 8.0) * (Re - 1000.0) * Pr / (1.0 + 12.7 * np.sqrt(f / 8.0) * (Pr ** (2.0 / 3.0) - 1.0))


def nusselt_gnielinski(Re, Pr):

    """Gnielinski (1976): Nu = (f / 8)(Re - 1000) Pr / (1 + 12.7 sqrt(f / 8)(Pr^(2/3) - 1)), f = (0.79 ln Re - 1.64)^-2 for Re >= 4000; Nu = 3.66
    below 2300 (laminar, constant wall temperature); linear in Re between."""

    if Re >= 4000.0:
        return float(_gnielinski_turbulent(Re, Pr))
    if Re <= 2300.0:
        return 3.66
    w = (Re - 2300.0) / 1700.0
    return float((1.0 - w) * 3.66 + w * _gnielinski_turbulent(4000.0, Pr))


def nusselt_dittus_boelter(Re, Pr, n=0.4):

    """Nu = 0.023 Re^0.8 Pr^n for Re >= 1e4; 3.66 below 2300 and linear in Re between."""

    top = 0.023 * 1e4 ** 0.8 * Pr ** n
    if Re >= 1e4:
        return float(0.023 * Re ** 0.8 * Pr ** n)
    if Re <= 2300.0:
        return 3.66
    return float(3.66 + (Re - 2300.0) / (1e4 - 2300.0) * (top - 3.66))


class Channel:

    """A cooling circuit: the polyline `points` (n, 3) of its axis in the flow direction, the diameter d, the coolant flow m_dot [kg/s] at T_in [C].
    Mold.addChannel(channel, faces) binds it to the faces of its hole. station_length: the length of each station (default 5 diameters)."""

    def __init__(self, points, diameter, flow, T_in, coolant=None, correlation='gnielinski', station_length=None):
        self.points = np.asarray(points, dtype=float)
        self.d = float(diameter)
        self.m_dot = float(flow)
        self.T_in = float(T_in)
        self.coolant = Coolant() if coolant is None else coolant
        seg = np.diff(self.points, axis=0)
        self.seg_length = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_length)])
        self.length = float(self.cum[-1])
        self.station_length = float(station_length) if station_length is not None else 5.0 * self.d
        self.Re = reynolds(self.m_dot, self.d, self.coolant)
        self.Pr = prandtl(self.coolant)
        self.Nu = nusselt_gnielinski(self.Re, self.Pr) if correlation == 'gnielinski' else nusselt_dittus_boelter(self.Re, self.Pr)
        self.h = self.Nu * self.coolant.k / self.d
        self.heat = 0.0                                                   # J taken by the coolant so far

    def arclength(self, X):

        """Position along the axis of the points X (n, 3): the foot of the perpendicular on the nearest stretch."""

        best, s = np.full(len(X), np.inf), np.zeros(len(X))
        for k in range(len(self.seg_length)):
            a, b = self.points[k], self.points[k + 1]
            u = (b - a) / self.seg_length[k]
            t = np.clip((X - a) @ u, 0.0, self.seg_length[k])
            dist = np.linalg.norm(X - (a + np.outer(t, u)), axis=1)
            better = dist < best
            best[better] = dist[better]
            s[better] = self.cum[k] + t[better]
        return s

    def set_stations(self, n_stations, UA, area_fe):
        self.n_stations = n_stations
        self.area_fe = area_fe
        self.L_station = self.length / n_stations
        self.UA = UA
        self.h_eff = UA / area_fe

    def bind(self, mold, faces):

        """The faces of the hole in the mold: the station of each, the convection matrix (constant: h_eff per station) and the weights of the mean
        wall temperature. Sets T_out, T_eff, q per station."""

        from Source.Physics.Mold import _scatter_facets
        facets = mold.disc.facets(faces)
        X = np.mean(facets.x, axis=1)
        X = np.pad(X, ((0, 0), (0, 3 - X.shape[1])))
        s = self.arclength(X)
        n_st = max(1, int(np.ceil(self.length / self.station_length)))
        station = np.minimum((s / self.length * n_st).astype(int), n_st - 1)
        area_face = facets.detJw.sum(axis=1)
        area_fe = np.bincount(station, weights=area_face, minlength=n_st)
        if np.any(area_fe <= 0):
            raise ValueError("Una estacion del canal no tiene caras del orificio: el eje no esta en el orificio o la malla es muy gruesa.")
        UA = np.full(n_st, self.h * np.pi * self.d * self.length / n_st)           # W/K of the pipe of a station
        self.set_stations(n_st, UA, area_fe)
        n = mold.n
        h_face = self.h_eff[station]
        self.Kr = _scatter_facets(ops.facet_mass(facets, h_face[:, None]), facets.nodes, n)
        fs = ops.facet_source(facets, 1.0)
        nn = facets.nodes.shape[1]
        self.S = sp.csr_matrix((fs.ravel(), (facets.nodes.ravel(), np.repeat(station, nn))), shape=(n, n_st))     # int N dA per station
        self.W = (sp.diags(1.0 / area_fe) @ self.S.T).tocsr()                # mean of a nodal field over the faces of each station
        self.T_eff = np.full(n_st, self.T_in)
        self.T_out = np.full(n_st, self.T_in)
        self.q = np.zeros(n_st)
        return self

    def march(self, Tw):

        """The coolant along the channel for the wall temperatures Tw of the stations (exact for a constant wall temperature in each): sets T_out,
        T_eff and q [W] per station."""

        C = self.m_dot * self.coolant.cp
        ntu = self.UA / C
        T_out = np.empty(self.n_stations)
        previous = self.T_in
        for j in range(self.n_stations):
            T_out[j] = Tw[j] - (Tw[j] - previous) * np.exp(-ntu[j])
            previous = T_out[j]
        T_start = np.concatenate([[self.T_in], T_out[:-1]])
        self.q = C * (T_out - T_start)
        self.T_out = T_out
        self.T_eff = Tw - self.q / self.UA

    def update(self, T):

        """The coolant for the mold temperature T (nodes): marches it and returns the load vector of the convection, S (h_eff T_eff)."""

        self.march(self.W @ T)
        return self.S @ (self.h_eff * self.T_eff)

    def outlet_temperature(self):
        return float(self.T_out[-1])

    def profile(self):

        """(s, T) of the coolant at the end of each station, from the inlet."""

        s = self.L_station * np.arange(0, self.n_stations + 1)
        return s, np.concatenate([[self.T_in], self.T_out])

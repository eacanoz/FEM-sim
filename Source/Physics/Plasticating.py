# Plasticating single-screw extruder in 1D along the screw: feeding from the hopper, solids conveying, melting and melt conveying, chained
# to give the throughput, the pressure, the solid bed and the power along the whole screw. The 3D developed channel of the melt is in
# Source/Physics/Extruder.py (ScrewChannel); this is the zone model that uses the same flat-channel frame (Tadmor) for the whole screw.
#
# Frame and geometry. The channel is unrolled onto a plane in the frame of the screw: the barrel slides over the flights with V_b = pi D N, at
# the helix angle phi of the barrel (tan phi = lead / (pi D)); V_bz = V_b cos(phi) down the channel and V_bx = V_b sin(phi) across it. W is
# the channel width normal to the flights, H(a) the local depth (feed, compression and metering sections), z the down-channel coordinate
# (dz = da / sin(phi), a along the axis). Flat channel: no curvature, one helix angle.
#
# 1. Hopper (Janssen): the pressure under a column of pellets of height h in a hopper of diameter D_h,
#        P0 = rho_bulk g D_h / (4 f_w K) [1 - exp(-4 f_w K h / D_h)].
#
# 2. Solids conveying (Darnell and Mol 1956, flat-plate form). The compacted pellets move as a plug down the channel with V_pl. The barrel
#    slides over it with the relative velocity at the angle theta (the conveying angle) from the circumferential direction:
#        V_pl = V_b sin(theta) / sin(theta + phi),     axial plug velocity V_pa = V_b tan(theta) tan(phi) / (tan(theta) + tan(phi)),
#        throughput  G = rho_bed V_pa pi H (D - H) W / (W + e)     (flights occupy e / (W + e) of the annulus).
#    Force balance on a slice dz of the plug (isotropic pressure P in the plug, K P on the flanks): the barrel drags it with f_b P W along the
#    relative velocity; its cross-channel part pushes the plug against the flight, which reacts with F* = f_b P W sin(theta + phi); the root
#    (f_s P W), both flanks (2 f_s K P H) and the reaction (f_s F*) brake it:
#        dP/dz = B P,    B = [f_b cos(theta + phi) - f_s (1 + 2 K H / W) - f_s f_b sin(theta + phi)] / H.
#    The pressure rises (or falls) exponentially. G sets theta; a G beyond the capacity of the plug (V_pa -> V_b tan(phi), the plug turning
#    with the barrel as a nut) is refused. Power from the barrel: f_b P W V_b cos(theta) per unit length of channel.
#
# 3. Melting (Tadmor 1967, contiguous solids melting). Where the barrel is above the melting point T_m a melt film of thickness delta
#    separates the solid bed (width X, moving down the channel with the constant velocity V_sz) from the barrel. The cross-channel drag of
#    the barrel scrapes the film into a melt pool at the pushing flight. Heat balance at the interface, with a linear temperature in the film
#    and half of its viscous dissipation going to the interface,
#        [k_m (T_b - T_m) + mu V_j^2 / 2] / delta = w (C_s (T_m - T_s) + lambda),      w: melting rate per unit area,
#    and the mass balance of the film, rho_m V_bx delta(x) / 2 = integral_0^x w, give delta^2 = 4 A x / (rho_m V_bx) and the melting rate
#    per unit length of channel
#        omega = Phi sqrt(X),    Phi = sqrt(rho_m V_bx [k_m (T_b - T_m) + mu V_j^2 / 2] / (C_s (T_m - T_s) + lambda)),
#    V_j = |V_b - V_sz| the speed of the barrel relative to the bed. The solid bed shrinks as d(rho_s V_sz X H)/dz = -omega: constant depth,
#    X / W = (1 - Phi z / (2 rho_s V_sz H sqrt(W)))^2; linear taper H = H1 - A z, X / W = [psi/A - (psi/A - 1) sqrt(H1 / H)]^2 with
#    psi = Phi / (rho_s V_sz sqrt(W)). The film viscosity is taken at the shear rate V_j / delta (mean film thickness 2/3 of delta(X)) and at
#    (T_b + T_m) / 2. melting_scale multiplies Phi: the constant of the model is to be checked against the screw pull-out measurements of a
#    machine (and against the printed form of Tadmor and Klein 1970). X > W means that the channel narrows faster than the bed melts: the
#    bed jams (plugging, the origin of surging); it is flagged.
#    Pressure in the melting zone: the melt pool (width W - X) carries the molten part of the flow with drag and pressure flow.
#
# 4. Melt conveying: the developed channel of Tadmor with the shape factors F_d, F_p (Source/Physics/Extruder.py):
#        Q = F_d V_bz W H / 2 - F_p W H^3 / (12 mu) dP/dz,
#    with the viscosity of the law at the shear rate V_b / H. Power per unit length of channel W [mu (V_bz^2 + 4 V_bx^2) / H + V_bz H / 2 dP/dz]
#    (no net cross-channel flow).
#
# Operating point (flood feeding): the throughput G is the one whose pressure at the end of the screw equals the pressure the die asks for it.
# Not included: the temperature of the melt (the melt is taken at the barrel temperature; the dissipation is reported), the delay zone
# (melting starts where the barrel first exceeds T_m), leakage over the flights, the curvature of the channel, starve feeding.

import numpy as np
from scipy.optimize import brentq

from Source.Physics.Extruder import tadmor_shape_factors

G_EARTH = 9.81


def janssen_pressure(rho_bulk, height, diameter, wall_friction=0.3, K=0.4):

    """Pressure under a column of pellets (Janssen) [Pa]: bulk density, height and diameter of the hopper, wall friction coefficient and
    ratio of the horizontal to the vertical stress. Tends to rho g h for a shallow column and to rho g D / (4 f K) for a deep one."""

    c = 4.0 * wall_friction * K / diameter
    return float(rho_bulk * G_EARTH / c * (1.0 - np.exp(-c * height)))


class Polymer:

    """Pellets and melt of a polymer for the 1D extruder.

    rho_bulk: bulk density of the pellets in the hopper; rho_bed: density of the compacted plug and solid bed; rho_m: melt density;
    f_barrel, f_screw: friction coefficients of the pellets on the barrel and on the screw; K: ratio of the stress on the flanks to the pressure
    of the plug; T_m: melting point; heat_of_fusion [J/kg]; C_s: heat capacity of the solid; T_feed: temperature of the pellets; k_m, Cp_m:
    conductivity and heat capacity of the melt; law: viscosity law law(gamma_dot^2, T) (Source/Physics/Rheology.py) or mu (Newtonian)."""

    def __init__(self, rho_bulk, rho_bed, rho_m, f_barrel, f_screw, T_m, heat_of_fusion, C_s, k_m, Cp_m, law=None, mu=None, K=1.0,
                 T_feed=25.0):

        if (law is None) == (mu is None):
            raise ValueError("Polymer: indique la ley de viscosidad law o la viscosidad mu, no las dos.")
        self.rho_bulk, self.rho_bed, self.rho_m = float(rho_bulk), float(rho_bed), float(rho_m)
        self.f_b, self.f_s, self.K = float(f_barrel), float(f_screw), float(K)
        self.T_m, self.lam, self.C_s, self.T_feed = float(T_m), float(heat_of_fusion), float(C_s), float(T_feed)
        self.k_m, self.Cp_m = float(k_m), float(Cp_m)
        self.law, self.mu = law, (None if mu is None else float(mu))
        self._tables = {}

    def viscosity(self, gamma_dot, T):

        """Melt viscosity at the shear rate gamma_dot and the temperature T [°C] (tabulated in log gamma_dot for each T)."""

        if self.law is None:
            return self.mu
        key = round(float(T), 6)
        table = self._tables.get(key)
        if table is None:
            g = np.logspace(-4, 7, 600)
            table = self._tables[key] = (np.log(g), np.log(np.asarray(self.law(g ** 2, float(T)), dtype=float)))
        return float(np.exp(np.interp(np.log(max(float(gamma_dot), 1e-4)), *table)))


class Screw:

    """Single-screw geometry: barrel diameter D, lead (pitch), flight width e normal to the flight, flights (starts), and the sections
    [(length, depth at its start, depth at its end), ...] from the hopper to the tip (feed, compression, metering, or more)."""

    def __init__(self, D, pitch, e, sections, flights=1):

        self.D, self.pitch, self.e, self.p = float(D), float(pitch), float(e), int(flights)
        self.sections = [(float(L), float(h0), float(h1)) for L, h0, h1 in sections]
        self.phi = float(np.arctan(self.pitch / (np.pi * self.D)))
        self.W = self.pitch / self.p * np.cos(self.phi) - self.e
        if self.W <= 0.0:
            raise ValueError("Screw: el filete es mas ancho que el paso (W <= 0).")
        self.length = sum(L for L, _, _ in self.sections)
        self._ends = np.cumsum([0.0] + [L for L, _, _ in self.sections])
        if any(min(h0, h1) <= 0.0 or max(h0, h1) >= self.D / 2 for _, h0, h1 in self.sections):
            raise ValueError("Screw: las profundidades deben ser positivas y menores que el radio.")

    def depth(self, a):

        """Channel depth at the axial position a [m] from the start of the flights."""

        a = min(max(float(a), 0.0), self.length)
        k = min(int(np.searchsorted(self._ends, a, side='right')) - 1, len(self.sections) - 1)
        L, h0, h1 = self.sections[k]
        return h0 + (h1 - h0) * (a - self._ends[k]) / L

    @property
    def compression_ratio(self):
        return self.sections[0][1] / self.sections[-1][2]


def _barrel_function(barrel):

    """barrel: a temperature [°C], a function of the axial position, or zones [(axial end of the zone, T), ...]."""

    if callable(barrel):
        return barrel
    if np.isscalar(barrel):
        return lambda a: float(barrel)
    ends = np.array([e for e, _ in barrel], dtype=float)
    temps = [float(T) for _, T in barrel]
    return lambda a: temps[min(int(np.searchsorted(ends, a, side='left')), len(temps) - 1)]


class PlasticatingExtruder:

    """1D model of a single-screw extruder from the hopper to the tip (see the header of the module).

    screw: Screw; polymer: Polymer; barrel: barrel temperature (°C, function of the axial position or zones [(end, T), ...]); die: the pressure
    the die needs for a volumetric melt flow, die(Q) [Pa], or None (free discharge); hopper_pressure: pressure at the start of the flights
    [Pa] (janssen_pressure); melting_scale: factor on the melting rate (calibration); n: steps along the screw."""

    def __init__(self, screw, polymer, barrel, die=None, hopper_pressure=2.0e3, melting_scale=1.0, n=1500):

        self.screw, self.polymer = screw, polymer
        self.barrel = _barrel_function(barrel)
        self.die = die
        self.P0 = float(hopper_pressure)
        self.melting_scale = float(melting_scale)
        self.n = int(n)

    # ----- pieces -----

    def plug_capacity(self, rpm, H):

        """Largest mass flow [kg/s] that the plug can carry at depth H (theta -> 90 deg, the plug turning with the barrel as a nut)."""

        s = self.screw
        V_b = np.pi * s.D * rpm / 60.0
        return self.polymer.rho_bed * V_b * np.tan(s.phi) * np.pi * H * (s.D - H) * s.W / (s.W + s.e)

    def conveying_angle(self, G, rpm, H):

        """Conveying angle theta [rad] of the plug for the mass flow G [kg/s] at depth H (None beyond the capacity of the plug)."""

        r = G / self.plug_capacity(rpm, H)
        if not 0.0 <= r < 1.0:
            return None
        return float(np.arctan(r * np.tan(self.screw.phi) / (1.0 - r)))

    def plug_growth(self, theta, H):

        """B in dP/dz = B P for the plug at the conveying angle theta and depth H [1/m] (Darnell-Mol, flat plate)."""

        s, m = self.screw, self.polymer
        a = theta + s.phi
        return (m.f_b * np.cos(a) - m.f_s * (1.0 + 2.0 * m.K * H / s.W) - m.f_s * m.f_b * np.sin(a)) / H

    def melting_constant(self, T_b, V_j, X, rpm):

        """Phi [kg/(m^1.5 s)] of omega = Phi sqrt(X) and the film thickness delta(X) [m], with the film viscosity at the shear rate V_j / delta
        (mean thickness 2/3 delta(X)) and the temperature (T_b + T_m) / 2 (fixed point)."""

        s, m = self.screw, self.polymer
        V_bx = np.pi * s.D * rpm / 60.0 * np.sin(s.phi)
        conduction = m.k_m * (T_b - m.T_m)
        enthalpy = m.C_s * (m.T_m - m.T_feed) + m.lam
        T_film = 0.5 * (T_b + m.T_m)
        delta = 1e-4
        for _ in range(60):
            mu = m.viscosity(V_j / (2.0 / 3.0 * delta), T_film)
            A = max(conduction + 0.5 * mu * V_j ** 2, 0.0) / enthalpy
            Phi = self.melting_scale * np.sqrt(m.rho_m * V_bx * A)
            new = 2.0 * Phi * np.sqrt(max(X, 0.0)) / (m.rho_m * V_bx) if X > 0.0 else delta
            if abs(new - delta) <= 1e-7 * max(delta, 1e-12):
                break
            delta = np.sqrt(delta * new) if new > 0.0 else new      # geometric damping: the film thickens as mu rises
        return float(Phi), float(delta), float(mu)

    def melt_gradient(self, Q, width, H, rpm, T):

        """dP/dz [Pa/m] and the power per unit length of channel [W/m] of a melt channel of the given width carrying Q [m3/s] (one channel)."""

        s = self.screw
        V_b = np.pi * s.D * rpm / 60.0
        V_bz, V_bx = V_b * np.cos(s.phi), V_b * np.sin(s.phi)
        mu = self.polymer.viscosity(V_b / H, T)
        F_d, F_p = tadmor_shape_factors(width, H)
        dPdz = 12.0 * mu * (F_d * V_bz * width * H / 2.0 - Q) / (F_p * width * H ** 3)
        power = width * (mu * (V_bz ** 2 + 4.0 * V_bx ** 2) / H + V_bz * H / 2.0 * dPdz)
        return float(dPdz), float(power)

    # ----- march along the screw -----

    def march(self, G, rpm):

        """Profiles along the screw for the mass flow G [kg/s] at rpm (see run)."""

        s, m = self.screw, self.polymer
        G_ch = G / s.p                                  # per channel
        V_b = np.pi * s.D * rpm / 60.0
        sphi = np.sin(s.phi)
        a = np.linspace(0.0, s.length, self.n + 1)
        H = np.array([s.depth(x) for x in a])
        T_b = np.array([self.barrel(x) for x in a])
        P = np.zeros_like(a); Xw = np.ones_like(a); Xr = np.ones_like(a); zone = np.zeros(len(a), dtype=int); power = np.zeros_like(a)
        theta = np.full(len(a), np.nan); delta = np.full(len(a), np.nan)
        flags = {'solids_limited': False, 'plugging': False, 'starved': False, 'unmelted': False}
        P[0] = self.P0
        state = 'solids'
        V_sz = u = None
        melt_start = melt_end = None

        def melting_rates(k_a, uk):
            # state u = sqrt(X H): du/dz = -omega / (2 rho_s V_sz u), finite up to the end of the bed (omega = Phi sqrt(X))
            Hk = s.depth(k_a)
            X = max(uk, 0.0) ** 2 / Hk
            if X > s.W * (1.0 + 1e-9):
                flags['plugging'] = True
                X = s.W
            V_j = np.sqrt(V_b ** 2 - 2.0 * V_b * V_sz * np.cos(s.phi) + V_sz ** 2)
            Phi, d, mu_f = self.melting_constant(self.barrel(k_a), V_j, X, rpm)
            du = -Phi * np.sqrt(X) / (2.0 * m.rho_bed * V_sz * max(uk, 1e-30))
            # pressure: the whole channel as a melt channel carrying the whole flow, the bed moving with the melt
            dPdz, pw = self.melt_gradient(G_ch / m.rho_m, s.W, Hk, rpm, self.barrel(k_a))
            pw_film = X * mu_f * V_j ** 2 / max(2.0 / 3.0 * d, 1e-9)
            return du, dPdz, (s.W - X) / s.W * pw + pw_film, X, d

        for k in range(len(a) - 1):
            da = a[k + 1] - a[k]
            dz = da / sphi
            if state == 'solids' and T_b[k] > m.T_m:
                state = 'melting'
                melt_start = a[k]
                V_sz = G_ch / (m.rho_bed * s.W * H[k])
                u = np.sqrt(s.W * H[k])
            if state == 'solids':
                Hm = 0.5 * (H[k] + H[k + 1])
                th = self.conveying_angle(G, rpm, Hm)
                if th is None:
                    flags['solids_limited'] = True
                    return None, flags
                theta[k] = th
                P[k + 1] = P[k] * np.exp(self.plug_growth(th, Hm) * dz)
                power[k] = m.f_b * P[k] * s.W * V_b * np.cos(th) / sphi * s.p
                Xw[k + 1] = 1.0; zone[k] = 0
            elif state == 'melting':
                du1, dP1, pw, X, d = melting_rates(a[k], u)
                u_mid = u + 0.5 * dz * du1
                if u_mid > 0.0:
                    du2, dP2, _, _, _ = melting_rates(a[k] + 0.5 * da, u_mid)
                else:
                    du2, dP2 = du1, dP1
                u_new = u + dz * du2
                delta[k] = d; zone[k] = 1
                power[k] = pw / sphi * s.p
                P[k + 1] = P[k] + dz * dP2
                if u_new <= 0.0:                         # the bed is gone within this step
                    melt_end = a[k] + da * u / (u - u_new)
                    Xw[k + 1] = Xr[k + 1] = 0.0
                    state = 'melt'
                else:
                    u = u_new
                    Xw[k + 1] = min(u ** 2 / H[k + 1], s.W) / s.W
                    Xr[k + 1] = u ** 2 / (H[k + 1] * s.W)
            else:
                Hm = 0.5 * (H[k] + H[k + 1])
                dPdz, pw = self.melt_gradient(G_ch / m.rho_m, s.W, Hm, rpm, 0.5 * (T_b[k] + T_b[k + 1]))
                P[k + 1] = P[k] + dz * dPdz
                power[k] = pw / sphi * s.p
                Xw[k + 1] = Xr[k + 1] = 0.0; zone[k] = 2
        zone[-1] = zone[-2]
        P_end = float(P[-1])                            # unclipped: below 0 the die gets less than the channel would pump
        if np.any(P < 0.0):
            flags['starved'] = True                      # the channel is only partly full where the pressure would be negative
            P = np.maximum(P, 0.0)
        power[-1] = power[-2]
        if state != 'melt':
            flags['unmelted'] = True
        omega_rad = 2.0 * np.pi * rpm / 60.0
        total = float(np.trapezoid(power, a))
        out = {'a': a, 'H': H, 'T_barrel': T_b, 'P': P, 'X_W': Xw, 'X_W_required': Xr, 'zone': zone, 'theta': theta, 'delta': delta,
               'power_density': power, 'G': G, 'Q': G / m.rho_m, 'P_end': P_end, 'power': total,
               'torque': total / omega_rad if omega_rad else 0.0, 'specific_energy': total / G if G > 0 else np.nan,
               'melt_start': melt_start, 'melt_end': melt_end, 'rpm': rpm}
        out.update(flags)
        return out, flags

    def run(self, rpm, G=None):

        """Profiles along the screw at rpm. G [kg/s] given (forced throughput), or None: flood feeding, the G whose pressure at the tip equals
        what the die asks (die(Q), or 0 with no die). Returns a dict of arrays along the axial position 'a': 'P', 'H', 'X_W' (solid bed width
        over channel width), 'X_W_required' (the width the bed would need without jamming: above 1, plugging), 'zone' (0 solids, 1 melting,
        2 melt), 'theta' (conveying angle), 'delta' (melt film), 'power_density' [W/m of axis], 'T_barrel'; and 'G' [kg/s], 'Q' [m3/s of
        melt], 'P_end', 'power' [W], 'torque' [N m], 'specific_energy' [J/kg],
        'melt_start', 'melt_end' (axial positions, None if not reached), flags 'solids_limited', 'plugging', 'starved', 'unmelted'."""

        if G is not None:
            out, flags = self.march(float(G), rpm)
            if out is None:
                raise ValueError("PlasticatingExtruder: el tapon de solidos no puede llevar ese caudal (supera su capacidad).")
            return out
        s, m = self.screw, self.polymer
        hot = [a for a in np.linspace(0.0, s.length, 400) if self.barrel(a) > m.T_m]
        solids_end = hot[0] if hot else s.length
        V_b = np.pi * s.D * rpm / 60.0
        drag = max(m.rho_m * s.p * tadmor_shape_factors(s.W, s.depth(a))[0] * V_b * np.cos(s.phi) * s.W * s.depth(a) / 2.0
                   for a in np.linspace(0.0, s.length, 50))
        G_max = 2.0 * drag
        if solids_end > 0.0:
            G_max = min(G_max, 0.999 * min(self.plug_capacity(rpm, s.depth(a)) for a in np.linspace(0.0, solids_end, 50)))

        def mismatch(G):
            out, _ = self.march(G, rpm)
            if out is None:
                return -1e12
            target = 0.0 if self.die is None else float(self.die(G / self.polymer.rho_m))
            return out['P_end'] - target

        lo, hi = 1e-6 * G_max, G_max
        if mismatch(lo) < 0.0:
            raise ValueError("PlasticatingExtruder: ni con un caudal minimo llega la presion que pide el cabezal.")
        if mismatch(hi) > 0.0:
            out = self.march(hi, rpm)[0]
            out['solids_limited'] = True                 # the plug at its capacity still overfeeds the die: limited by the solids
            return out
        G = brentq(mismatch, lo, hi, xtol=1e-9 * G_max, rtol=1e-10)
        return self.march(G, rpm)[0]

# +++++++++++++++++++++++++++++++++++++++++++++++
# Author: Edgar Alejandro Cano Zapata
# E-mail: edgara.cano@outlook.com
# Blog: ---
# +++++++++++++++++++++++++++++++++++++++++++++++

# Viscosity laws of generalized Newtonian fluids: mu(gamma_dot, T).
#
# The shear rate is gamma_dot = sqrt(2 eps:eps), eps = (grad u + grad u^T) / 2 (gamma_dot = |du/dy| in simple shear).
# A law is called with gamma2 = gamma_dot^2 (smooth in the velocity gradient) and the temperature T in the units of
# the model (°C); laws that need absolute temperatures convert internally. They are written with jax.numpy, so the
# flow physics differentiates them automatically (Newton tangent with dmu/dgamma and dmu/dT):
#
#     flow.setViscosityLaw(CarreauYasuda(mu0=3000, mu_inf=0, lam=0.5, n=0.35))
#     flow.setViscosityLaw(CrossWLF(n=0.27, tau_star=3e4, D1=1e13, D2=263.15, A1=28.0, A2=51.6))   # needs a 'T' field
#
# Shear-thinning laws with a zero-shear plateau (Carreau, Cross) behave well at gamma_dot = 0. The power law and the
# yield-stress laws are singular there and are regularized: a minimum shear rate (power law) and the exponential
# regularization of Papanastasiou (Bingham, Herschel-Bulkley).

import warnings

import numpy as np

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from Source.Physics.Physics import KELVIN_OFFSET

_TINY = 1e-30   # keeps sqrt(gamma2) differentiable at gamma2 = 0


def _gamma(gamma2, gamma_min=0.0):
    return jnp.sqrt(gamma2 + gamma_min ** 2 + _TINY)


class ViscosityLaw:

    """Base class: mu(gamma2, T) with jax.numpy. uses_temperature tells the flow physics to read a temperature field."""

    uses_temperature = False
    uses_pressure = False      # the law reads the pressure too: mu(gamma2, T, p)

    def __call__(self, gamma2, T):
        raise NotImplementedError

    def viscosity(self, gamma_dot, T=0.0):

        """mu at shear rates (and temperatures) given as numbers or arrays, for plots and tables."""

        g, t = np.broadcast_arrays(np.asarray(gamma_dot, dtype=float), np.asarray(T, dtype=float))
        return np.asarray(jax.vmap(self.__call__)(jnp.asarray(g.ravel() ** 2), jnp.asarray(t.ravel()))).reshape(g.shape)


class SlipLaw:

    """Wall shear stress as a function of the slip velocity, tau(u_s), with jax.numpy; odd in u_s, so that it opposes the slip."""

    def __call__(self, slip):
        raise NotImplementedError


class NavierSlip(SlipLaw):

    """tau = beta u_s: beta [Pa s/m] is the friction coefficient, mu / beta the extrapolation length. Linear."""

    def __init__(self, beta):
        self.beta = float(beta)

    def __call__(self, slip):
        return self.beta * slip


class PowerSlip(SlipLaw):

    """Power law of polymer melts (Hatzikiriakos), tau = k |u_s|^m sign(u_s), with an optional stress tau_c below which the wall
    sticks (tau_c (1 - exp(-|u_s| / u_c)) sign(u_s) is added, smooth for Newton: smaller u_c, sharper threshold). u_min regularizes the
    power at zero slip, singular for m < 1: below u_min the law is linear in u_s."""

    def __init__(self, k, m, tau_c=0.0, u_c=1e-6, u_min=1e-9):
        self.k, self.m, self.tau_c, self.u_c, self.u_min = map(float, (k, m, tau_c, u_c, u_min))

    def __call__(self, slip):
        magnitude = jnp.sqrt(slip * slip + self.u_min ** 2)
        tau = self.k * magnitude ** (self.m - 1.0) * slip
        if self.tau_c:
            tau = tau + self.tau_c * (-jnp.expm1(-magnitude / self.u_c)) * slip / magnitude
        return tau


class Newtonian(ViscosityLaw):

    def __init__(self, mu):
        self.mu = float(mu)

    def __call__(self, gamma2, T):
        return self.mu + 0.0 * gamma2


class PowerLaw(ViscosityLaw):

    """mu = K gamma_dot^(n - 1) (Ostwald-de Waele), with gamma_dot >= gamma_min so that mu stays finite for n < 1."""

    def __init__(self, K, n, gamma_min=1e-3):
        self.K, self.n, self.gamma_min = float(K), float(n), float(gamma_min)

    def __call__(self, gamma2, T):
        return self.K * (gamma2 + self.gamma_min ** 2) ** ((self.n - 1.0) / 2.0)


class CarreauYasuda(ViscosityLaw):

    """mu = mu_inf + (mu0 - mu_inf) (1 + (lam gamma_dot)^a)^((n - 1) / a). a = 2 is the Carreau law."""

    def __init__(self, mu0, lam, n, a=2.0, mu_inf=0.0):
        self.mu0, self.lam, self.n, self.a, self.mu_inf = float(mu0), float(lam), float(n), float(a), float(mu_inf)

    def __call__(self, gamma2, T):
        lg_a = (self.lam ** 2 * gamma2 + _TINY) ** (self.a / 2.0)
        return self.mu_inf + (self.mu0 - self.mu_inf) * (1.0 + lg_a) ** ((self.n - 1.0) / self.a)


class AtTemperature(ViscosityLaw):

    """Any law of temperature at a fixed temperature T [°C]: an isothermal flow without a temperature field (the capillary rheometer
    with a Cross-WLF melt, for example). The law does not read a field."""

    def __init__(self, law, T):
        self.law, self.T = law, float(T)

    def __call__(self, gamma2, T=0.0):
        return self.law(gamma2, self.T)


class Cross(ViscosityLaw):

    """mu = mu0 / (1 + (mu0 gamma_dot / tau_star)^(1 - n)): zero-shear plateau mu0, power law of index n beyond
    the shear stress tau_star [Pa].

    gamma_min [1/s]: the shear rate is taken as sqrt(gamma_dot^2 + gamma_min^2). The law itself is finite at rest, but its
    derivative in gamma_dot^2 grows as gamma_dot^-(1+n) there: a melt that comes to rest (packing, a closed end) gives Newton an
    unbounded tangent. A gamma_min of 1e-2 1/s changes mu at rest by (mu0 gamma_min / tau_star)^(1-n) (about 1 % for a PP) and
    nothing where it flows. 0 (the default) is the law as written."""

    def __init__(self, mu0, tau_star, n, gamma_min=0.0):
        self.mu0, self.tau_star, self.n, self.gamma_min = float(mu0), float(tau_star), float(n), float(gamma_min)

    def __call__(self, gamma2, T):
        x2 = (self.mu0 / self.tau_star) ** 2 * (gamma2 + self.gamma_min ** 2) + _TINY
        return self.mu0 / (1.0 + x2 ** ((1.0 - self.n) / 2.0))


class CrossWLF(ViscosityLaw):

    """Cross-WLF model of polymer melts (the form used by injection-molding software):

        mu = mu0(T) / (1 + (mu0(T) gamma_dot / tau_star)^(1 - n)),   mu0(T) = D1 exp(-A1 (T - D2) / (A2 + T - D2))

    with T and D2 in Kelvin (the law converts the model temperature from °C). The pressure enters through D3 [K/Pa]:
    T* = D2 + D3 p and A2 = A2~ + D3 p, so that mu0 = D1 exp(-A1 (T - D2 - D3 p) / (A2~ + T - D2)). With D3 > 0 the
    pressure is read as a field of the flow itself, with its absolute level: use the true pressure at the outlet.
    Valid above T* (roughly the glass transition). gamma_min: as in Cross, for flows that come to rest."""

    uses_temperature = True

    def __init__(self, n, tau_star, D1, D2, A1, A2, D3=0.0, gamma_min=0.0):
        self.n, self.tau_star, self.D1, self.D2, self.A1, self.A2, self.D3 = map(float, (n, tau_star, D1, D2, A1, A2, D3))
        self.gamma_min = float(gamma_min)
        self.uses_pressure = self.D3 != 0.0

    def zero_shear(self, T, p=0.0):
        dT = T + KELVIN_OFFSET - self.D2
        return self.D1 * jnp.exp(-self.A1 * (dT - self.D3 * p) / (self.A2 + dT))

    def gamma_min_for(self, tol, T):

        """The gamma_min [1/s] that changes the viscosity at rest by the fraction `tol` at the temperature T [°C] (use the coldest one
        of the flow, where mu0 is largest and the change is largest): mu(0) = mu0 / (1 + x^(1 - n)) with x = mu0 gamma_min / tau_star,
        so gamma_min = tau_star / mu0 (tol / (1 - tol))^(1 / (1 - n)). The derivative of mu in gamma_dot^2 grows as gamma_dot^-(1 + n)
        at rest: a gamma_min of 1 % keeps the tangent of Newton finite and changes nothing where the melt flows."""

        if not 0.0 < tol < 1.0:
            raise ValueError("tol es una fraccion entre 0 y 1.")

        return float(self.tau_star / self.zero_shear(T) * (tol / (1.0 - tol)) ** (1.0 / (1.0 - self.n)))

    def viscosity(self, gamma_dot, T=0.0, p=0.0):

        """Viscosity for plots and tables. Warns below T* = D2 + D3 p (about the glass transition): the law is an extrapolation there,
        mu0 grows without bound as T approaches A2 + ... from above and the WLF form is not valid underneath."""

        t = np.asarray(T, dtype=float)
        limit = self.D2 + self.D3 * np.asarray(p, dtype=float) - KELVIN_OFFSET
        if np.any(t < limit):
            warnings.warn(f"Cross-WLF evaluada a {float(np.min(t)):.1f} C, por debajo de T* = {float(np.max(limit)):.1f} C: extrapolacion "
                          "fuera del rango de validez de la forma WLF.", stacklevel=2)

        g, t, p = np.broadcast_arrays(np.asarray(gamma_dot, dtype=float), t, np.asarray(p, dtype=float))
        return np.asarray(jax.vmap(self.__call__)(jnp.asarray(g.ravel() ** 2), jnp.asarray(t.ravel()), jnp.asarray(p.ravel()))).reshape(g.shape)

    def __call__(self, gamma2, T, p=0.0):
        mu0 = self.zero_shear(T, p)
        x2 = (mu0 / self.tau_star) ** 2 * (gamma2 + self.gamma_min ** 2) + _TINY
        return mu0 / (1.0 + x2 ** ((1.0 - self.n) / 2.0))


class Bingham(ViscosityLaw):

    """Bingham plastic with the Papanastasiou regularization: mu = mu_p + tau_y (1 - exp(-m gamma_dot)) / gamma_dot.

    tau_y [Pa] yield stress, mu_p plastic viscosity, m [s] regularization (larger m: closer to the ideal Bingham
    fluid, harder for Newton; m tau_y / mu_p of 100 to 1000 is usual)."""

    def __init__(self, mu_p, tau_y, m):
        self.mu_p, self.tau_y, self.m = float(mu_p), float(tau_y), float(m)

    def __call__(self, gamma2, T):
        g = _gamma(gamma2)
        mg = self.m * g
        # (1 - exp(-m g)) / g, written to stay accurate (-> m) at small shear rates
        ratio = jnp.where(mg < 1e-6, self.m * (1.0 - 0.5 * mg), -jnp.expm1(-mg) / g)
        return self.mu_p + self.tau_y * ratio


class HerschelBulkley(ViscosityLaw):

    """mu = K gamma_dot^(n - 1) + tau_y (1 - exp(-m gamma_dot)) / gamma_dot (Papanastasiou), gamma_dot >= gamma_min."""

    def __init__(self, K, n, tau_y, m, gamma_min=1e-3):
        self.K, self.n, self.tau_y, self.m, self.gamma_min = map(float, (K, n, tau_y, m, gamma_min))

    def __call__(self, gamma2, T):
        g = _gamma(gamma2)
        mg = self.m * g
        ratio = jnp.where(mg < 1e-6, self.m * (1.0 - 0.5 * mg), -jnp.expm1(-mg) / g)
        return self.K * (gamma2 + self.gamma_min ** 2) ** ((self.n - 1.0) / 2.0) + self.tau_y * ratio


class Arrhenius(ViscosityLaw):

    """Temperature dependence of any law by time-temperature superposition:

        mu(gamma_dot, T) = a_T mu_ref(a_T gamma_dot),   a_T = exp(E_R (1/T - 1/T_ref))   (T, T_ref in K from °C)

    E_R = E_a / R [K]. For a Newtonian law it reduces to mu_ref * a_T."""

    uses_temperature = True

    def __init__(self, law, E_R, T_ref):
        self.law, self.E_R, self.T_ref = law, float(E_R), float(T_ref)

    def shift(self, T):
        return jnp.exp(self.E_R * (1.0 / (T + KELVIN_OFFSET) - 1.0 / (self.T_ref + KELVIN_OFFSET)))

    def __call__(self, gamma2, T):
        aT = self.shift(T)
        return aT * self.law(aT ** 2 * gamma2, T)


class WLF(ViscosityLaw):

    """Time-temperature superposition with the WLF shift of any law, given at the temperature T_ref [°C]:

        mu(gamma_dot, T) = a_T mu_ref(a_T gamma_dot)
        log10 a_T = C1 (T_ref - Ts) / (C2 + T_ref - Ts) - C1 (T - Ts) / (C2 + T - Ts)

    Ts [°C] is the standard temperature of the material, C1 = 8.86 and C2 = 101.6 K the universal constants about it. This is the
    Carreau-WLF law of Cadmould, P1 a_T / (1 + a_T P2 gamma_dot)^P3, with T_ref = T0:

        WLF(CarreauYasuda(mu0=P1, lam=P2, n=1 - P3, a=1), Ts=Ts, T_ref=T0)

    Valid above Ts - C2."""

    uses_temperature = True

    def __init__(self, law, Ts, T_ref, C1=8.86, C2=101.6):
        self.law, self.Ts, self.T_ref, self.C1, self.C2 = law, float(Ts), float(T_ref), float(C1), float(C2)

    def shift(self, T):
        d, d_ref = T - self.Ts, self.T_ref - self.Ts
        return 10.0 ** (self.C1 * (d_ref / (self.C2 + d_ref) - d / (self.C2 + d)))

    def __call__(self, gamma2, T):
        aT = self.shift(T)
        return aT * self.law(aT ** 2 * gamma2, T)


def wlf_shift(C1, C2, T_ref):

    """a_T(T) = 10^(-C1 (T - T_ref) / (C2 + T - T_ref)), T and T_ref in °C, C2 in K: for ve.setTemperatureShift (Fitting.fit_wlf
    gives C1 and C2). Valid above T_ref - C2."""

    C1, C2, T_ref = float(C1), float(C2), float(T_ref)
    return lambda T: 10.0 ** (-C1 * (T - T_ref) / (C2 + T - T_ref))


def arrhenius_shift(E_R, T_ref):

    """a_T(T) = exp(E_R (1/T - 1/T_ref)), T in °C (Kelvin inside), E_R = E_a / R [K]: for ve.setTemperatureShift."""

    E_R, T_ref = float(E_R), float(T_ref)
    return lambda T: jnp.exp(E_R * (1.0 / (T + KELVIN_OFFSET) - 1.0 / (T_ref + KELVIN_OFFSET)))


class Exponential(ViscosityLaw):

    """mu(gamma_dot, T) = mu_ref(gamma_dot) exp(-b (T - T_ref)): a simple temperature factor (b [1/K])."""

    uses_temperature = True

    def __init__(self, law, b, T_ref):
        self.law, self.b, self.T_ref = law, float(b), float(T_ref)

    def __call__(self, gamma2, T):
        return self.law(gamma2, T) * jnp.exp(-self.b * (T - self.T_ref))


class TaitPVT:

    """Two-domain modified Tait equation of state of polymers (the form of the injection-molding databases): specific volume
    v(p, T) [m3/kg], density 1 / v. T in the units of the model (°C, Kelvin inside), p [Pa] absolute.

        v = v0(T) [1 - C ln(1 + p / B(T))] + vt(T, p),   C = 0.0894,   T_t(p) = b5 + b6 p   (transition)
        melt,  T > T_t:  v0 = b1m + b2m (T - b5),  B = b3m exp(-b4m (T - b5)),  vt = 0
        solid, T < T_t:  v0 = b1s + b2s (T - b5),  B = b3s exp(-b4s (T - b5)),  vt = b7 exp(b8 (T - b5) - b9 p)

    b1 [m3/kg], b2 [m3/kg K], b3 [Pa], b4 [1/K], b5 [K], b6 [K/Pa], b7 [m3/kg], b8 [1/K], b9 [1/Pa]. The jump between the domains is
    smoothed over `width` [K] (a logistic weight) so that Newton can differentiate it; width -> 0 is the sharp law. Written with
    jax.numpy: the flow and the heat physics differentiate it in p and T."""

    names = ('b1m', 'b2m', 'b3m', 'b4m', 'b1s', 'b2s', 'b3s', 'b4s', 'b5', 'b6', 'b7', 'b8', 'b9')

    def __init__(self, b1m, b2m, b3m, b4m, b1s, b2s, b3s, b4s, b5, b6, b7, b8, b9, C=0.0894, width=1.0):
        self.b = dict(zip(self.names, map(float, (b1m, b2m, b3m, b4m, b1s, b2s, b3s, b4s, b5, b6, b7, b8, b9))))
        self.C, self.width = float(C), float(width)

    def transition(self, p):
        """T_t(p) [°C]."""
        return self.b['b5'] + self.b['b6'] * p - KELVIN_OFFSET

    def specific_volume(self, p, T):
        b = self.b
        TK = T + KELVIN_OFFSET
        dT = TK - b['b5']
        melt = (b['b1m'] + b['b2m'] * dT) * (1.0 - self.C * jnp.log1p(p / (b['b3m'] * jnp.exp(-b['b4m'] * dT))))
        solid = ((b['b1s'] + b['b2s'] * dT) * (1.0 - self.C * jnp.log1p(p / (b['b3s'] * jnp.exp(-b['b4s'] * dT))))
                 + b['b7'] * jnp.exp(b['b8'] * dT - b['b9'] * p))
        w = 0.5 * (1.0 + jnp.tanh((TK - b['b5'] - b['b6'] * p) / (2.0 * max(self.width, 1e-12))))
        return w * melt + (1.0 - w) * solid

    def density(self, p, T):
        return 1.0 / self.specific_volume(p, T)

    def specific_volume_crystallinity(self, p, T, X):

        """v(p, T, X) with the relative crystallinity X of a kinetics instead of the transition: (1 - X) v_melt + X v_solid, each branch
        extended beyond its own domain, the solid one without vt (vt is the crystallization of the slow cooling of the pvT measurement,
        which X now carries)."""

        b = self.b
        dT = T + KELVIN_OFFSET - b['b5']
        melt = (b['b1m'] + b['b2m'] * dT) * (1.0 - self.C * jnp.log1p(p / (b['b3m'] * jnp.exp(-b['b4m'] * dT))))
        solid = (b['b1s'] + b['b2s'] * dT) * (1.0 - self.C * jnp.log1p(p / (b['b3s'] * jnp.exp(-b['b4s'] * dT))))
        return (1.0 - X) * melt + X * solid

    def density_crystallinity(self, p, T, X):
        return 1.0 / self.specific_volume_crystallinity(p, T, X)

    def expansion(self, p, T):

        """Thermal expansion beta = (1/v) dv/dT of the Tait part of each domain, mixed by the transition weight without its derivative and
        without the term vt of the solid: the jump at the transition and vt are the volume of crystallization, not an expansion
        (beta T Dp/Dt with them cools a freezing melt by some 30 K, while the latent heat it stands for is not modelled)."""

        b = self.b
        TK = T + KELVIN_OFFSET
        dT = TK - b['b5']

        def branch(b1, b2, b3, b4):
            B = b3 * jnp.exp(-b4 * dT)
            v0 = b1 + b2 * dT
            g = 1.0 - self.C * jnp.log1p(p / B)
            return v0 * g, b2 * g + v0 * (-self.C) * (p / B) * b4 / (1.0 + p / B)    # v and dv/dT

        vm, dvm = branch(b['b1m'], b['b2m'], b['b3m'], b['b4m'])
        vs, dvs = branch(b['b1s'], b['b2s'], b['b3s'], b['b4s'])
        w = 0.5 * (1.0 + jnp.tanh((TK - b['b5'] - b['b6'] * p) / (2.0 * max(self.width, 1e-12))))
        return (w * dvm + (1.0 - w) * dvs) / (w * vm + (1.0 - w) * vs)

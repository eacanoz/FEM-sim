"""Fitting with measured data (block 3 of docs/PLAN_LIMITACIONES.md): the viscosity-shear rate curves of eight materials and the pvT table
of a polypropylene with 30 % glass fibre, as the manufacturers publish them (Test/data/fichas/*.csv).

Run from the project root:  python Test/test_fitting_datasheets.py
"""

import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Physics.Fitting import fit_cross_wlf, fit_tait, eta_band, _cross_wlf_eta
from Source.Physics.Rheology import CrossWLF
from Source.Physics.FluidFlow import ff

DATA = os.path.join(os.path.dirname(__file__), 'data', 'fichas')

# Largest rms of ln(model / data) accepted for each material, a little above what the fit gives (in brackets). The PS ECO curve has
# scatter of its own at the lowest shear rates (the viscosity goes up and down between neighbouring points): that is its floor.
RMS = {'Apec1745': 0.03,                       # (1.9 %)  polycarbonate
       'POLYFORTFPP20T': 0.015,                # (1.0 %)  PP, 20 % talc
       'POLYFORTFPP30GFC': 0.005,              # (0.0 %)  PP, 30 % glass fibre
       'Rynite530NC010': 0.015,                # (0.8 %)  PET, glass fibre
       'StyrolutionPS158NL': 0.02,             # (1.3 %)  PS
       'StyrolutionPSECO168NBC100': 0.12,      # (9.1 %)  PS
       'XANTAR19R': 0.005,                     # (0.0 %)  PC
       'ZytelHTN330NC010': 0.01}               # (0.4 %)  PPA


def viscosity_data(name):
    T, g, eta = np.loadtxt(os.path.join(DATA, f'{name}_viscosidad.csv'), delimiter=',', skiprows=2, unpack=True)
    return g, T, eta


def predict(params, g, T):
    return _cross_wlf_eta(g, T, 0.0 * g, *(params[k] for k in ('n', 'tau_star', 'D1', 'D2', 'A1', 'A2', 'D3')))


def test_cross_wlf_fits_every_datasheet():

    for name, limit in RMS.items():
        g, T, eta = viscosity_data(name)
        fit = fit_cross_wlf(g, T, eta)
        worst = np.max(np.abs(np.log(predict(fit.params, g, T) / eta)))
        print(f"   {name:28s} {len(g):3d} puntos, T {T.min():.0f}-{T.max():.0f} C: rms {fit.rms:.2%}, peor punto {worst:.1%}, "
              f"n = {fit.params['n']:.3f}, D2 = {fit.params['D2']:.1f} K")
        assert fit.rms < limit, (name, fit.rms)
        assert abs(np.sqrt(np.mean(np.log(predict(fit.params, g, T) / eta) ** 2)) - fit.rms) < 1e-9


def test_warnings_say_what_the_data_cannot_determine():

    """Rynite and the PP with glass fibre are measured only on the power-law branch (no point near the Newtonian plateau): mu0 and
    tau_star come only together. Three temperatures over 20 K do not separate D1, D2 and A1. The PS 158N spans 100 K and reaches the plateau."""

    def warnings_of(name):
        return ' '.join(fit_cross_wlf(*viscosity_data(name)).warnings)

    for name in ('Rynite530NC010', 'POLYFORTFPP30GFC'):
        assert 'meseta' in warnings_of(name), name

    for name in ('Apec1745', 'StyrolutionPS158NL', 'ZytelHTN330NC010'):
        assert 'meseta' not in warnings_of(name), name

    for name in ('POLYFORTFPP20T', 'POLYFORTFPP30GFC', 'Rynite530NC010', 'ZytelHTN330NC010'):
        assert 'Rango de temperatura' in warnings_of(name), name

    assert 'Rango de temperatura' not in warnings_of('StyrolutionPS158NL')


def test_leaving_one_temperature_out():

    """Fit with two of the three temperatures and predict the third (interpolation for the middle one, extrapolation for the ends):
    the error that a user of the fit will actually have. Between 0.1 and 8 % on the clean curves; 13 to 25 % on the PS ECO, whose own
    scatter is 9 %."""

    worst = {}

    for name in RMS:
        g, T, eta = viscosity_data(name)
        errors = []
        for out in np.unique(T):
            keep = T != out
            fit = fit_cross_wlf(g[keep], T[keep], eta[keep])
            errors.append(np.sqrt(np.mean(np.log(predict(fit.params, g[~keep], T[~keep]) / eta[~keep]) ** 2)))
        worst[name] = max(errors)

    print("   error rms al predecir la temperatura omitida (el peor caso de cada material): "
          + ", ".join(f"{k} {v:.1%}" for k, v in worst.items()))

    for name, error in worst.items():
        assert error < (0.30 if name == 'StyrolutionPSECO168NBC100' else 0.09), (name, error)

    assert worst['StyrolutionPSECO168NBC100'] > 0.10             # the noisy curve is the one that cannot be extrapolated


def test_bootstrap_band_covers_the_true_curve():

    """Calibration: synthetic data from the law fitted to the PS 158N plus 3 % scatter, refitted with the bootstrap; the 90 % band of the
    viscosity contains the true curve at most of the points (a band for the curve, not for the individual points)."""

    g, T, eta = viscosity_data('StyrolutionPS158NL')
    true = fit_cross_wlf(g, T, eta).params
    exact = predict(true, g, T)
    inside = []

    for seed in range(8):
        data = exact * np.exp(0.03 * np.random.default_rng(100 + seed).standard_normal(len(g)))
        fit = fit_cross_wlf(g, T, data, bootstrap=80, seed=seed)
        lower, best, upper = eta_band(fit, g, T)
        assert np.all(lower <= best * (1 + 1e-9)) and np.all(best <= upper * (1 + 1e-9))
        inside.append(np.mean((exact >= lower) & (exact <= upper)))

    print(f"   fraccion de la curva verdadera dentro de la banda del 90 %: {np.round(inside, 2)}, media {np.mean(inside):.2f}")
    assert np.mean(inside) > 0.75


def test_tait_on_the_measured_pvt_table():

    """560 points (seven pressures, 20 to 280 C) of the PP 30 GFC K1079: the fit is the one stored in the material file of the
    repository (Source/data/materials), to a fraction of a percent, and describes the table to 0.04 % rms."""

    p, T, v = np.loadtxt(os.path.join(DATA, 'POLYFORTFPP30GFCK1079_pvt.csv'), delimiter=',', skiprows=2, unpack=True)
    fit = fit_tait(p * 1e6, T, v * 1e-3)
    print(f"   Tait: rms {fit.rms:.3%} (fundido {fit.params['rms_melt']:.3%}, solido {fit.params['rms_solid']:.3%}, transicion "
          f"{fit.params['rms_transition']:.3%}), error maximo {fit.params['max_error']:.2%}")

    assert fit.rms < 5e-4 and fit.params['max_error'] < 6e-3

    root = os.path.join(os.path.dirname(__file__), '..', 'Source', 'data', 'materials', 'POLYFORT_FPP30GFC_K1079.json')
    stored = json.load(open(root, encoding='utf-8'))['pvt']
    for name in ('b1m', 'b2m', 'b3m', 'b4m', 'b1s', 'b2s', 'b3s', 'b4s', 'b5', 'b6', 'b7', 'b8', 'b9'):
        assert abs(fit.params[name] / stored[name] - 1) < 0.01, (name, fit.params[name], stored[name])


def test_gamma_min_and_validity_warnings():

    g, T, eta = viscosity_data('StyrolutionPS158NL')
    law = fit_cross_wlf(g, T, eta).model
    cold = float(T.min())

    # gamma_min_for gives the requested change of the viscosity at rest, exactly
    for tol in (0.01, 0.05):
        gamma_min = law.gamma_min_for(tol, cold)
        regularized = CrossWLF(law.n, law.tau_star, law.D1, law.D2, law.A1, law.A2, gamma_min=gamma_min)
        mu0 = float(law.zero_shear(cold))
        mu_rest = float(regularized(0.0, cold))
        print(f"   PS 158N a {cold:.0f} C: gamma_min = {gamma_min:.3g} 1/s cambia la viscosidad en reposo en {1 - mu_rest / mu0:.4f}")
        assert abs(1 - mu_rest / mu0 - tol) < 1e-9

    # ... and the derivative of Newton stays finite where the law as written has a derivative that diverges
    import jax
    slope = lambda law_, gamma2: float(jax.grad(lambda x: law_(x, cold))(gamma2))
    regularized = CrossWLF(law.n, law.tau_star, law.D1, law.D2, law.A1, law.A2, gamma_min=law.gamma_min_for(0.01, cold))
    ratio = abs(slope(law, 1e-12)) / abs(slope(regularized, 1e-12))
    print(f"   derivada de mu en gamma2 = 1e-12: {ratio:.3g} veces mayor sin gamma_min")
    assert ratio > 1e3

    # below T* the law warns
    below = law.D2 - 273.15 - 10.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        law.viscosity(100.0, below)
        law.viscosity(100.0, cold)
    assert len(caught) == 1 and 'T*' in str(caught[0].message), [str(c.message) for c in caught]

    # D3 != 0 reads the pressure as absolute: the flow says it
    flow = object.__new__(ff)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        flow.setViscosityLaw(CrossWLF(0.25, 3e4, 1e13, 263.15, 28.0, 51.6, D3=2e-7))
        flow.setViscosityLaw(CrossWLF(0.25, 3e4, 1e13, 263.15, 28.0, 51.6))
    assert len(caught) == 1 and 'ABSOLUTA' in str(caught[0].message)
    assert flow.viscosity_fields == ['T']


if __name__ == "__main__":
    tests = [test_cross_wlf_fits_every_datasheet, test_warnings_say_what_the_data_cannot_determine, test_leaving_one_temperature_out,
             test_bootstrap_band_covers_the_true_curve, test_tait_on_the_measured_pvt_table, test_gamma_min_and_validity_warnings]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

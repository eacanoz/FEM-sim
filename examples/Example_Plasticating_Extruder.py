## Ejemplo: extrusora monohusillo completa en 1D, de la tolva a la punta (Source/Physics/Plasticating.py)
#
# Husillo de 60 mm y L/D = 30 para PP: alimentación de 10 D con canal de 8 mm, compresión de 10 D de 8 a 3 mm (relación 2.7) y dosificación
# de 10 D con 3 mm. Garganta refrigerada a 50 °C durante 4 D y barril a 200, 220 y 230 °C. Cabezal de lámina (rendija de 300 x 0.6 mm,
# 40 mm de largo, con la ley del PP) y paquete de mallas.
#
# El modelo encadena: presión de la tolva (Janssen) -> tapón de sólidos (Darnell-Mol) -> fusión (Tadmor, lecho sólido contiguo) -> canal de
# fundido (Tadmor), y busca el caudal con el que la presión en la punta es la que pide el cabezal (alimentación por gravedad, a tolva llena).
#
# Resultado: la producción, la presión, el ancho del lecho sólido y la potencia a lo largo del husillo a 60, 90 y 120 rpm, y dónde termina la
# fusión según las rpm y la temperatura del barril (si termina después de la compresión, llegan gránulos sin fundir a la dosificación).
#
# Parámetros: python Example_Plasticating_Extruder.py

import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Source.Material import material
from Source.Physics.Plasticating import Polymer, Screw, PlasticatingExtruder, janssen_pressure
from Source.logger_config import sim_logger

sim_logger.setLevel(logging.WARNING)

D = 60e-3
screw = Screw(D, pitch=D, e=6e-3, sections=[(10 * D, 8e-3, 8e-3), (10 * D, 8e-3, 3e-3), (10 * D, 3e-3, 3e-3)])
BARREL = [(4 * D, 50.0), (12 * D, 200.0), (20 * D, 220.0), (30 * D, 230.0)]          # (fin de la zona [m], T [°C])

mat = material.from_file('PP_homopolimero_MFR8_representativo')
# Datos de sólido representativos de un PP homopolímero (no medidos): densidad aparente de la granza, del lecho compactado, fricción sobre
# acero, punto y calor de fusión, capacidad calorífica del sólido.
pp = Polymer(rho_bulk=520.0, rho_bed=750.0, rho_m=mat.rho, f_barrel=0.45, f_screw=0.25, K=0.6, T_m=165.0, heat_of_fusion=100e3,
             C_s=2100.0, k_m=mat.k, Cp_m=mat.Cp, law=mat.viscosity_law, T_feed=25.0)

# ----- cabezal: rendija con la ley del PP a 230 °C + paquete de mallas -----
gd = np.logspace(-4, 6, 800)
tau = np.asarray(mat.viscosity_law(gd ** 2, 230.0)) * gd


def slit_pressure(Q, w=0.30, h=0.6e-3, L=40e-3):
    b = h / 2.0
    flow = lambda tw: w * 2.0 * b ** 2 / tw ** 2 * np.trapezoid(np.linspace(0, tw, 400) * np.interp(np.linspace(0, tw, 400), tau, gd),
                                                                  np.linspace(0, tw, 400))
    return brentq(lambda tw: flow(tw) - Q, 1e-3, 1e8) * L / b


die = lambda Q: slit_pressure(Q) + 15e5 * Q / (40.0 / 3600.0 / mat.rho)
P0 = janssen_pressure(pp.rho_bulk, height=0.5, diameter=0.25)
print(f"Husillo: φ = {np.degrees(screw.phi):.1f}°, W = {screw.W * 1e3:.1f} mm, relación de compresión {screw.compression_ratio:.2f}; "
      f"presión bajo la tolva {P0:.0f} Pa", flush=True)

extruder = PlasticatingExtruder(screw, pp, BARREL, die=die, hopper_pressure=P0, n=1200)
runs = {}
for rpm in (60.0, 90.0, 120.0):
    t0 = time.perf_counter()
    r = runs[rpm] = extruder.run(rpm)
    flags = [k for k in ('solids_limited', 'plugging', 'starved', 'unmelted') if r[k]]
    print(f"{rpm:5.0f} rpm: {r['G'] * 3600:5.1f} kg/h, {r['P_end'] / 1e5:4.0f} bar en la punta (máx. {r['P'].max() / 1e5:4.0f}), "
          f"fusión de {r['melt_start'] / D:.1f} a {r['melt_end'] / D:.1f} D, {r['power'] / 1e3:5.2f} kW, {r['torque']:4.0f} N m, "
          f"{r['specific_energy'] / 3.6e6:.3f} kWh/kg, avisos: {flags or 'ninguno'} ({time.perf_counter() - t0:.1f} s)", flush=True)

# ----- final de la fusión según rpm y temperatura del barril -----
temps = (190.0, 210.0, 230.0, 250.0)
rpms = (40.0, 70.0, 100.0, 130.0, 160.0)
ends = np.full((len(temps), len(rpms)), np.nan)
for i, T in enumerate(temps):
    ex = PlasticatingExtruder(screw, pp, [(4 * D, 50.0), (30 * D, T)], die=die, hopper_pressure=P0, n=600)
    for j, rpm in enumerate(rpms):
        r = ex.run(rpm)
        ends[i, j] = r['melt_end'] / D if r['melt_end'] is not None else np.inf
print("Final de la fusión [D] (filas: barril a", temps, "°C; columnas:", rpms, "rpm)")
print(np.round(ends, 1))

# ----- figura -----
fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
aD = runs[90.0]['a'] / D
ax = axes[0, 0]
ax.fill_between(aD, 0, runs[90.0]['H'] * 1e3, color='0.8', label='canal')
ax.set_ylabel('profundidad del canal [mm]'); ax.set_xlabel('posición axial [D]'); ax.set_ylim(0, 10)
ax2 = ax.twinx(); ax2.step(aD, runs[90.0]['T_barrel'], 'C3', where='post'); ax2.set_ylabel('barril [°C]', color='C3')
ax2.axhline(pp.T_m, color='C3', ls=':'); ax2.text(1, pp.T_m + 4, f'T_m = {pp.T_m:.0f} °C', color='C3')
ax.set_title('Husillo: alimentación, compresión, dosificación; temperatura del barril')
for rpm, c in zip(runs, ('C0', 'C1', 'C2')):
    r = runs[rpm]
    axes[0, 1].plot(r['a'] / D, r['P'] / 1e5, c, label=f"{rpm:.0f} rpm, {r['G'] * 3600:.0f} kg/h")
    axes[1, 0].plot(r['a'] / D, r['X_W'], c, label=f"{rpm:.0f} rpm")
    axes[1, 1].plot(r['a'] / D, r['power_density'] / 1e3 * D, c, label=f"{rpm:.0f} rpm, {r['power'] / 1e3:.1f} kW")
axes[0, 1].set_ylabel('presión [bar]'); axes[0, 1].set_title('Presión a lo largo del husillo (la punta: lo que pide el cabezal)')
axes[1, 0].set_ylabel('ancho del lecho sólido X / W'); axes[1, 0].set_title('Lecho sólido: empieza a fundir al pasar T_m')
axes[1, 1].set_ylabel('potencia por diámetro de husillo [kW / D]'); axes[1, 1].set_title('Dónde se consume la potencia')
for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
    ax.set_xlabel('posición axial [D]'); ax.grid(True); ax.legend()
    for x in (10, 20):
        ax.axvline(x, color='0.6', ls='--', lw=0.8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados_vtk', 'extrusora_1d.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=110)
print("Figura:", os.path.abspath(out))
if 'Agg' not in plt.get_backend():
    plt.show()

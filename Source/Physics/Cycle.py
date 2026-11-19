# The injection cycle on a mold: filling (and what follows it), cooling until the part can be ejected, the mold open, and the next shot, repeated
# until the mold is at its periodic state. The mold (Source/Physics/Mold.py) keeps its temperature from one cycle to the next; every cycle
# starts from a fresh cavity, built by the function `build()` that the user gives (a configured HeleShawFilling: mesh, gap, setThermal, gates or
# runners, fibres... without the mold: the cycle calls setMold on it).
#
#   closed:  fill(**fill_options) -> after_fill(filling) (packing, for example) -> cooling in steps of dt_cool until the ejection criterion
#            (the largest centre temperature of the filled nodes below T_eject, or the mean over the thickness, or a function(filling) -> bool)
#            or t_cool_max
#   open:    Mold.rest(t_open, dt_open, h_air, T_air): the interface loses heat to the air
#
# Periodic state: the temperature of the mold at the start of the cycle changes between cycles by less than `tol` [C] (largest over its nodes).
# Each cycle reports its times, the heat that the melt gave the mold, that the channels took away and that the open mold lost to the air (the
# change of the energy of the mold is the difference, exactly), the pressure peak and the temperature of the mold surface at the start. SI units.

import numpy as np


class MoldCycle:

    def __init__(self, build, mold, T_eject, t_open=5.0, dt_cool=0.1, dt_open=0.5, t_cool_max=600.0, h_air=15.0, T_air=25.0, criterion='core',
                 fill_options=None, after_fill=None):
        self.build, self.mold = build, mold
        self.T_eject, self.t_open = float(T_eject), float(t_open)
        self.dt_cool, self.dt_open, self.t_cool_max = float(dt_cool), float(dt_open), float(t_cool_max)
        self.h_air, self.T_air = float(h_air), float(T_air)
        self.criterion = criterion
        self.fill_options = dict(progress=False, batch=0.1) if fill_options is None else dict(fill_options)
        self.after_fill = after_fill
        self.history = []

    def _ejectable(self, filling):
        if callable(self.criterion):
            return bool(self.criterion(filling))
        filled = filling.fill_factor >= 1.0
        if not np.any(filled):
            return True
        if self.criterion == 'core':
            return float(np.max(filling.T[filled, 0])) <= self.T_eject
        if self.criterion == 'mean':
            return float(np.max(filling.mean_temperature()[filled])) <= self.T_eject
        raise ValueError(f"Criterio de expulsion desconocido: {self.criterion!r} ('core', 'mean' o una funcion).")

    def run_cycle(self):

        """One cycle from the temperature that the mold has now: returns its record (also appended to history)."""

        mold = self.mold
        T_start = mold.T.copy()
        surface_start = mold.interface_temperature().copy()
        e0, h_in, h_out, h_open = mold.energy(), mold.heat_in, mold.heat_out, mold.heat_open
        filling = self.build()
        filling.setMold(mold)
        history = filling.fill(**self.fill_options)
        peak = max((row[2] for row in history), default=0.0)
        t_fill = float(filling.time)
        if self.after_fill is not None:
            self.after_fill(filling)
        t_closed = float(filling.time)
        t_cool = filling.cool(self.t_cool_max, self.dt_cool, until=self._ejectable)
        short_shot = filling.short_shot is not None
        mold.rest(self.t_open, self.dt_open, self.h_air, self.T_air)
        record = dict(cycle=len(self.history) + 1, t_fill=t_fill, t_after_fill=t_closed - t_fill, t_cool=t_cool, t_open=self.t_open,
                      period=t_closed + t_cool + self.t_open, peak_pressure=float(peak), short_shot=short_shot,
                      ejected=bool(self._ejectable(filling)), heat_in=mold.heat_in - h_in, heat_out=mold.heat_out - h_out,
                      heat_air=mold.heat_open - h_open, energy_change=mold.energy() - e0,
                      surface_start_mean=float(surface_start.mean()), surface_start_max=float(surface_start.max()),
                      change=float(np.max(np.abs(mold.T - T_start))), mold_T_start=T_start)
        record['balance'] = abs(record['energy_change'] - (record['heat_in'] - record['heat_out'] - record['heat_air'])) / max(record['heat_in'], 1e-300)
        self.history.append(record)
        self.filling = filling
        return record

    def run(self, max_cycles=60, tol=0.05, progress=False):

        """Cycles until the mold at the start of a cycle differs from the one before by less than tol [C] (the change over a whole cycle: the
        start of this cycle against the start of the last). Returns the records; self.converged says whether it got there."""

        self.converged = False
        previous = self.mold.T.copy()
        for _ in range(max_cycles):
            record = self.run_cycle()
            drift = float(np.max(np.abs(record['mold_T_start'] - previous))) if len(self.history) > 1 else np.inf
            previous = record['mold_T_start']
            record['drift'] = drift
            if progress:
                print(f"   ciclo {record['cycle']}: llenado {record['t_fill']:.3g} s, enfriamiento {record['t_cool']:.3g} s, periodo {record['period']:.3g} s, "
                      f"superficie {record['surface_start_mean']:.2f} C, deriva {drift:.3g} C", flush=True)
            if drift < tol:
                self.converged = True
                break
        return self.history

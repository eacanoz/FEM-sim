"""Names, units and color maps of the fields the simulations leave behind, so a plot is labeled and colored without the user asking.

    label('T')                 # 'T [°C]'
    label('u', 0)              # 'u (comp. 0)'
    colormap('vorticity')      # 'coolwarm'
    is_symmetric('vorticity')  # True: a field of both signs, drawn with the zero at the middle of the scale

A field that is not in the table keeps its own name and the default color map.
"""

DEFAULT_CMAP = 'viridis'

# name: (label with unit, color map, symmetric about zero)
FIELDS = {
    'T': ('T [°C]', 'inferno', False),
    'p': ('p [Pa]', 'viridis', False),
    'u': ('velocidad [m/s]', 'viridis', False),
    'speed': ('|u| [m/s]', 'viridis', False),
    'shear_rate': ('velocidad de cizalla [1/s]', 'magma', False),
    'viscosity': ('viscosidad [Pa·s]', 'cividis', False),
    'vorticity': ('vorticidad [1/s]', 'coolwarm', True),
    'divergence': ('div u [1/s]', 'coolwarm', True),
    'fill_time': ('tiempo de llenado [s]', 'viridis', False),
    'fill_factor': ('fracción llena', 'Blues', False),
    'frozen_fraction': ('fracción solidificada', 'Blues', False),
    'crystallinity': ('cristalinidad relativa', 'YlOrBr', False),
}


def label(name, component=None):

    base = FIELDS.get(name, (name,))[0]
    if component is None or component == 'magnitude':
        return base

    return f"{base} (comp. {component})"


def colormap(name):
    return FIELDS.get(name, (None, DEFAULT_CMAP))[1]


def is_symmetric(name):
    return bool(FIELDS.get(name, (None, None, False))[2])

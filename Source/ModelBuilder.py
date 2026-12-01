"""Models described as data (the case type 'model' of Source/Cases.py): a geometry with named boundaries, a material, one physics, the
conditions of each boundary and a study. It is what the model builder of the interface edits, and it runs from the command line too:

    # placa.toml                                  python -m femsim placa.toml
    type = "model"
    name = "placa_con_orificio"
    [material]
    k = 3.0
    [geometry]
    shape = "rectangle_with_hole"
    width = 2.0
    height = 2.0
    hole_radius = 0.4
    mesh_size = 0.08
    [physics]
    kind = "heat"
    initial = 20.0
    [[bc]]
    boundary = "hole"
    type = "temperature"
    value = 150.0
    [[bc]]
    boundary = "left"
    type = "convection"
    h = 10.0
    T_ext = 25.0

Geometry: SHAPES (parametric 2D shapes meshed with gmsh, with the boundaries named) or shape = "file" (a .msh with physical groups, read by
Mesh.read_msh; its groups are the boundaries). Physics: PHYSICS (heat, flow), each with its settings and the types of condition a boundary
accepts. A boundary without a condition is the natural one of each physics (insulated, free traction). To add a shape or a physics, add an entry
to SHAPES or PHYSICS: the case type, the server and the builder read them (describe() gives them as data).

Boundary conditions are checked against the boundaries of the geometry before solving (check), with messages that name the condition.
"""

import os

import numpy as np

KINDS = ('triangles', 'quadrilaterals')
AXISYMMETRIC_SHAPES = ('rectangle',)       # the shapes that can be the meridian half plane (x = r >= 0, the axis at x = 0)


# ----- geometry -----

def _gmsh_session(size, elements, build):

    """Runs build(gmsh.model) inside a gmsh session (it makes the boundary groups) and returns the imported Mesh."""

    import gmsh
    from Source.Pre_processing.Mesh import Mesh

    try:
        gmsh.initialize(interruptible=False)             # also callable from a thread that is not the main one
    except TypeError:
        gmsh.initialize()

    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('modelo')
        build(gmsh.model)
        gmsh.option.setNumber('Mesh.MeshSizeMax', size)
        gmsh.option.setNumber('Mesh.MeshSizeMin', size / 20)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
        if elements == 'quadrilaterals':
            gmsh.option.setNumber('Mesh.RecombineAll', 1)
            gmsh.option.setNumber('Mesh.Algorithm', 8)          # frontal-Delaunay for quads
        gmsh.model.mesh.generate(2)

        # The recombination into quadrilaterals leaves some triangles when the size is coarse for the shape (a few elements across a thin gap), and
        # the solver needs one type of element: then every element is split in four quadrilaterals (the edges halve, so the size doubles)
        if elements == 'quadrilaterals' and len(gmsh.model.mesh.getElementTypes(2)) > 1:
            gmsh.model.mesh.clear()
            gmsh.option.setNumber('Mesh.MeshSizeMax', 2 * size)
            gmsh.option.setNumber('Mesh.SubdivisionAlgorithm', 1)
            gmsh.model.mesh.generate(2)
            if len(gmsh.model.mesh.getElementTypes(2)) > 1:
                raise ValueError("No se pudo mallar solo con cuadriláteros con ese tamaño: use un tamaño de malla menor o triángulos.")

        return Mesh.from_gmsh_model()
    finally:
        gmsh.finalize()


def _boxes(model, surface):

    """[(curve tag, (xmin, ymin, xmax, ymax))] of the boundary curves of a surface."""

    curves = [tag for _, tag in model.getBoundary([(2, surface)], oriented=False)]
    boxes = []
    for tag in curves:
        x0, y0, _, x1, y1, _ = model.occ.getBoundingBox(1, tag)
        boxes.append((tag, (x0, y0, x1, y1)))
    return boxes


def _tolerance(width, height):

    """The bounding boxes of OpenCASCADE are a little larger than the curves (about 1e-7): a side is a box of that thickness."""

    return max(1e-6, 1e-5 * max(width, height))


def _sides(model, surface, width, height, names, tol):

    """Physical groups left, right, bottom, top of the rectangle [0, width] x [0, height]; returns the tags that are not a side."""

    found = {name: [] for name in names}
    others = []
    for tag, (x0, y0, x1, y1) in _boxes(model, surface):
        if abs(x1 - x0) < tol and abs(x0) < tol:
            found['left'].append(tag)
        elif abs(x1 - x0) < tol and abs(x0 - width) < tol:
            found['right'].append(tag)
        elif abs(y1 - y0) < tol and abs(y0) < tol:
            found['bottom'].append(tag)
        elif abs(y1 - y0) < tol and abs(y0 - height) < tol:
            found['top'].append(tag)
        else:
            others.append(tag)
    for name, tags in found.items():
        model.addPhysicalGroup(1, tags, name=name)
    return others


def _rectangle(p):

    def build(model):
        surface = model.occ.addRectangle(0, 0, 0, p['width'], p['height'])
        model.occ.synchronize()
        _sides(model, surface, p['width'], p['height'], ('left', 'right', 'bottom', 'top'), _tolerance(p['width'], p['height']))
        model.addPhysicalGroup(2, [surface], name='domain')

    return build


def _rectangle_with_hole(p):

    def build(model):
        x = p['width'] / 2 if p['hole_x'] is None else p['hole_x']
        y = p['height'] / 2 if p['hole_y'] is None else p['hole_y']
        plate = model.occ.addRectangle(0, 0, 0, p['width'], p['height'])
        hole = model.occ.addDisk(x, y, 0, p['hole_radius'], p['hole_radius'])
        cut, _ = model.occ.cut([(2, plate)], [(2, hole)])
        model.occ.synchronize()
        surface = cut[0][1]
        others = _sides(model, surface, p['width'], p['height'], ('left', 'right', 'bottom', 'top'), _tolerance(p['width'], p['height']))
        model.addPhysicalGroup(1, others, name='hole')
        model.addPhysicalGroup(2, [surface], name='domain')

    return build


def _annulus(p):

    def build(model):
        outer = model.occ.addDisk(0, 0, 0, p['outer_radius'], p['outer_radius'])
        inner = model.occ.addDisk(0, 0, 0, p['inner_radius'], p['inner_radius'])
        cut, _ = model.occ.cut([(2, outer)], [(2, inner)])
        model.occ.synchronize()
        surface = cut[0][1]
        boxes = sorted(_boxes(model, surface), key=lambda item: item[1][2] - item[1][0])
        model.addPhysicalGroup(1, [boxes[0][0]], name='inner')
        model.addPhysicalGroup(1, [boxes[-1][0]], name='outer')
        model.addPhysicalGroup(2, [surface], name='domain')

    return build


def _disk(p):

    def build(model):
        surface = model.occ.addDisk(0, 0, 0, p['radius'], p['radius'])
        model.occ.synchronize()
        model.addPhysicalGroup(1, [tag for tag, _ in _boxes(model, surface)], name='wall')
        model.addPhysicalGroup(2, [surface], name='domain')

    return build


def _check_rectangle(p):
    if p['width'] <= 0 or p['height'] <= 0:
        raise ValueError("width y height deben ser positivos.")


def _check_hole(p):
    _check_rectangle(p)
    x = p['width'] / 2 if p['hole_x'] is None else p['hole_x']
    y = p['height'] / 2 if p['hole_y'] is None else p['hole_y']
    r = p['hole_radius']
    if r <= 0:
        raise ValueError("hole_radius debe ser positivo.")
    if x - r <= 0 or x + r >= p['width'] or y - r <= 0 or y + r >= p['height']:
        raise ValueError("El orificio no cabe dentro de la placa (hole_radius, hole_x, hole_y): debe quedar separado de los bordes.")


def _check_annulus(p):
    if not 0 < p['inner_radius'] < p['outer_radius']:
        raise ValueError("Se exige 0 < inner_radius < outer_radius.")


def _check_disk(p):
    if p['radius'] <= 0:
        raise ValueError("radius debe ser positivo.")


# name -> title, parameters with their defaults (None: optional), the boundaries it makes, the checker and the builder of the gmsh model
SHAPES = {
    'rectangle': {'title': 'Rectángulo', 'params': {'width': 1.0, 'height': 0.5}, 'boundaries': ['left', 'right', 'bottom', 'top'],
                  'check': _check_rectangle, 'build': _rectangle,
                  'doc': 'Rectángulo [0, width] x [0, height]. Lados: left, right, bottom, top.'},
    'rectangle_with_hole': {'title': 'Placa con orificio',
                            'params': {'width': 1.0, 'height': 1.0, 'hole_radius': 0.2, 'hole_x': None, 'hole_y': None},
                            'boundaries': ['left', 'right', 'bottom', 'top', 'hole'], 'check': _check_hole, 'build': _rectangle_with_hole,
                            'doc': 'Rectángulo con un orificio circular (por defecto en el centro). Lados: left, right, bottom, top y hole.'},
    'annulus': {'title': 'Anillo', 'params': {'inner_radius': 0.5, 'outer_radius': 1.0}, 'boundaries': ['inner', 'outer'],
                'check': _check_annulus, 'build': _annulus, 'doc': 'Corona circular centrada en el origen. Bordes: inner y outer.'},
    'disk': {'title': 'Disco', 'params': {'radius': 0.5}, 'boundaries': ['wall'], 'check': _check_disk, 'build': _disk,
             'doc': 'Disco centrado en el origen. Borde: wall.'},
}


def geometry_defaults():

    """The keys of the section [geometry] of a case and their defaults (the union of the parameters of every shape)."""

    defaults = {'shape': 'rectangle', 'file': None, 'mesh_size': 0.05, 'elements': 'triangles', 'axisymmetric': False}
    for shape in SHAPES.values():
        for key, value in shape['params'].items():
            defaults.setdefault(key, value)
    return defaults


def make_mesh(geometry, uploads=None):

    """The Mesh of a [geometry] section (a dictionary with the keys of geometry_defaults). `uploads`: folder of the files of shape = 'file'."""

    check_geometry(geometry)
    shape = geometry['shape']
    size = float(geometry['mesh_size'])

    if shape == 'file':
        return read_file(geometry['file'], uploads)

    spec = SHAPES[shape]
    params = {key: geometry.get(key, default) for key, default in spec['params'].items()}

    return _gmsh_session(size, geometry['elements'], spec['build'](params))


def read_file(name, uploads=None):

    """A mesh of a .msh file: a path, or the name of a file in the folder of uploads. Its 1D physical groups are the boundaries."""

    from Source.Pre_processing.Mesh import Mesh

    if not name:
        raise ValueError("geometry.file: indique el archivo .msh.")
    uploads = uploads or os.environ.get('FEMSIM_UPLOADS')          # the server of the interface keeps the uploaded files there
    path = name if os.path.isfile(name) else (os.path.join(uploads, os.path.basename(name)) if uploads else name)
    if not os.path.isfile(path):
        raise ValueError(f"geometry.file: no existe el archivo {name!r}.")
    if not path.lower().endswith('.msh'):
        raise ValueError("geometry.file: por ahora solo se leen archivos .msh con grupos físicos (los bordes con nombre).")

    mesh = Mesh.read_msh(path)
    if mesh.PD != 2:
        raise ValueError("geometry.file: por ahora solo mallas 2D (el constructor de modelos 3D es el siguiente paso).")
    return mesh


def check_geometry(geometry):

    """Checks a [geometry] section without meshing it (the same checks that make_mesh does first). Raises ValueError."""

    shape = geometry['shape']
    if shape == 'file':
        if not geometry['file']:
            raise ValueError("geometry.file: indique el archivo .msh.")
    elif shape not in SHAPES:
        raise ValueError(f"geometry.shape {shape!r} desconocida (formas: {sorted(SHAPES)} o 'file').")
    else:
        spec = SHAPES[shape]
        spec['check']({key: geometry.get(key, default) for key, default in spec['params'].items()})

    if geometry['mesh_size'] <= 0:
        raise ValueError("geometry.mesh_size debe ser positivo.")
    if geometry.get('axisymmetric') and shape != 'file' and shape not in AXISYMMETRIC_SHAPES:
        raise ValueError(f"geometry.axisymmetric: la forma {shape!r} no puede ser el plano meridiano (solo {list(AXISYMMETRIC_SHAPES)} o un archivo con x >= 0).")
    if geometry['elements'] not in KINDS:
        raise ValueError(f"geometry.elements debe ser uno de {list(KINDS)}.")


def boundaries_of(geometry):

    """The names of the boundaries a geometry makes without meshing it (None for a file: they are in the file)."""

    spec = SHAPES.get(geometry['shape'])
    return list(spec['boundaries']) if spec else None


# ----- material -----

MATERIAL_KEYS = ('k', 'rho', 'Cp', 'mu')


def material_defaults():

    """Keys of the section [material] of a case: a library file and the properties (None: from the file, or the default of the physics)."""

    return {'file': None, **{key: None for key in MATERIAL_KEYS}}


def _setting(params, key):

    """A setting of [physics]: the value of the case, or the default of its physics."""

    value = params['physics'].get(key)
    return PHYSICS[params['physics']['kind']]['settings'][key] if value is None else value


class Context:

    """What the builders and conditions of a physics need to know about a case: its mesh, material (properties and viscosity law) and settings."""

    def __init__(self, params, mesh):

        self.params, self.mesh = params, mesh
        self.kind = params['physics']['kind']
        self.axisymmetric = bool(params['geometry'].get('axisymmetric'))
        self.props, self.law, self.material_name = resolve_material(params)
        self.symmetry_nodes = set()
        for bc in params['bc']:
            if bc['type'] == 'symmetry':
                self.symmetry_nodes.update(int(i) for i in np.ravel(mesh.boundary_edges(bc['boundary'])))

    def setting(self, key):
        return _setting(self.params, key)


def resolve_material(params):

    """(properties, viscosity law or None, name) of a case. Every property is the one of the case if given, else the one of the library file,
    else the default of the physics; the viscosity of a flow is the law of the file (at rest to start, then shear-thinning, and with the
    temperature of the flow), unless material.mu is given: a fixed viscosity overrides the law."""

    from Source.Material import material as Material

    kind = params['physics']['kind']
    spec = params['material']
    physics = PHYSICS[kind]

    library = None
    if spec.get('file'):
        try:
            library = Material.from_file(spec['file'])
        except (FileNotFoundError, ValueError) as error:
            raise ValueError(f"material.file: {error}") from None

    properties = {}
    for key, default in physics['material'].items():
        if spec.get(key) is not None:
            properties[key] = float(spec[key])
        elif library is not None and getattr(library, key, None) is not None:
            properties[key] = float(getattr(library, key))
        elif key == 'mu' and library is not None:
            continue                                   # a library material gives its viscosity as a law, below
        else:
            properties[key] = default

    law = None
    if 'mu' in physics['material'] and spec.get('mu') is None and library is not None:
        law = getattr(library, 'viscosity_law', None)
        if law is None:
            raise ValueError(f"material {library.name!r}: no tiene ley de viscosidad (sección 'viscosity'): indique material.mu.")
        from Source.Applications import rest_viscosity
        properties['mu'] = rest_viscosity(law, float(_setting(params, 'temperature' if kind == 'flow' else 'initial')))

    return properties, law, (library.name if library is not None else 'modelo')


# ----- physics -----

HEAT_TYPES = ('temperature', 'flux', 'convection', 'radiation')


def _heat_model(ctx, name):

    from Source.Material import material
    from Source.Physics.HeatTransfer import ht
    from Source.core import Model

    p = ctx.props
    model = Model(name=name, dim=2, mesh=ctx.mesh, mat=material('modelo', k=p['k'], rho=p['rho'], Cp=p['Cp']), psc=ht, axisymmetric=ctx.axisymmetric)
    model.physics.Convection = False
    if ctx.setting('source'):
        model.physics.setSource(ctx.setting('source'))
    model.physics.initField('T', ctx.setting('initial'))

    return model


def _apply_heat(heat, edges, bc):

    kind = bc['type']
    if kind == 'temperature':
        heat.addBC_TemperatureEdges(edges, bc['value'])
    elif kind == 'flux':
        heat.addBC_HeatFluxEdges(edges, bc['value'])
    elif kind == 'convection':
        heat.addBC_ConvectionEdges(edges, bc['h'], bc['T_ext'])
    elif kind == 'radiation':
        heat.addBC_RadiationEdges(edges, bc['emissivity'], bc['T_ext'])


def _flow_model(ctx, name):

    from Source.Material import material
    from Source.Physics.FluidFlow import ff
    from Source.core import Model

    model = Model(name=name, dim=2, mesh=ctx.mesh, mat=material('fluido', miu=ctx.props['mu'], rho=ctx.props['rho']), psc=ff, axisymmetric=ctx.axisymmetric)
    if ctx.setting('inertia'):
        model.physics.setInertia(True)

    return model


def _flow_heat_model(ctx, name):

    from Source.Material import material
    from Source.Physics.FluidFlow import ff
    from Source.Physics.HeatTransfer import ht
    from Source.core import Model

    p = ctx.props
    mat = material('fundido', miu=p['mu'], rho=p['rho'], Cp=p['Cp'], k=p['k'])
    model = Model(name=name, dim=2, mesh=ctx.mesh, mat=mat, psc=[ff, ht], axisymmetric=ctx.axisymmetric)
    if ctx.setting('source'):
        model.physics.heat.setSource(ctx.setting('source'))
    if ctx.setting('inertia'):
        model.physics.fluid.setInertia(True)
    model.physics.setVelocity('u')                       # the heat is carried by the velocity that is being solved
    model.physics.setStabilization('SUPG')
    model.physics.initField('T', ctx.setting('initial'))

    return model


def _inlet_flow(fluid, edges, bc, ctx):

    """Flow rate q through a straight boundary with a parabolic profile: zero at an end that is a wall, with its peak at an end that is on a
    symmetry boundary or on the axis (half a slit, a pipe), and symmetric if both ends are walls. q is per unit depth [m2/s], or in an
    axisymmetric model the volume flow [m3/s]; the peak is scaled so that the discrete flow rate is q."""

    coords = ctx.mesh.coords
    ids = np.unique(np.ravel(edges))
    xy = coords[ids][:, :2]
    span = np.ptp(xy, axis=0)
    if span.min() > 1e-6 * span.max():
        raise ValueError(f"bc ({bc['boundary']}, inlet_flow): el borde debe ser recto y paralelo a un eje.")

    t_axis = int(np.argmax(span))
    n_axis = 1 - t_axis
    t = xy[:, t_axis]
    t0, length = t.min(), np.ptp(t)
    peak_at_start = int(ids[np.argmin(t)]) in ctx.symmetry_nodes
    peak_at_end = int(ids[np.argmax(t)]) in ctx.symmetry_nodes

    def profile(value):
        s = (np.asarray(value) - t0) / length
        if peak_at_start and not peak_at_end:
            return 1.0 - s ** 2
        if peak_at_end and not peak_at_start:
            return 1.0 - (1.0 - s) ** 2
        return 4.0 * s * (1.0 - s)

    weight = 2.0 * np.pi * xy[:, 0] if ctx.axisymmetric else np.ones(len(ids))
    order = np.argsort(t)
    peak = bc['q'] / np.trapezoid(profile(t[order]) * weight[order], t[order])
    inward = 1.0 if coords[:, :2].mean(axis=0)[n_axis] > xy[0, n_axis] else -1.0

    def velocity(x, y):
        value = [0.0, 0.0]
        value[n_axis] = inward * peak * float(profile((x, y)[t_axis]))
        return tuple(value)

    fluid.addBC_VelocityEdges(edges, velocity)


def _apply_flow(fluid, edges, bc, ctx):

    kind = bc['type']
    if kind == 'no_slip':
        fluid.addBC_NoSlipEdges(edges)
    elif kind == 'velocity':
        fluid.addBC_VelocityEdges(edges, [bc['ux'], bc['uy']])
    elif kind == 'inlet_flow':
        _inlet_flow(fluid, edges, bc, ctx)
    elif kind == 'outlet':
        fluid.addBC_OutletEdges(edges, bc['p'])
    elif kind == 'symmetry':
        fluid.addBC_SymmetryEdges(edges)


def _solve_flow(model, ctx):

    """A viscosity law is switched on from a Newtonian solution (its viscosity at rest): shear-thinning laws converge best that way."""

    if ctx.law is None:
        model.solve()
        return

    from Source.Physics.Rheology import AtTemperature

    model.solve()
    model.physics.setViscosityLaw(AtTemperature(ctx.law, float(ctx.setting('temperature'))))
    model.solve()


def _solve_flow_heat(model, ctx):

    fluid = model.physics.fluid
    if ctx.law is not None:
        model.solve()                                                  # Newtonian, without heating: the starting point
        fluid.setViscosityLaw(ctx.law)
    fluid.setViscousHeating(bool(ctx.setting('viscous_heating')))
    model.solve()


def _flow_outputs(model, ctx, fluid):

    """The flow rates and pressures of the boundaries that drive the flow: flow_in_<b>, p_mean_<b> (inlet or velocity), flow_out_<b> (outlet),
    and pressure_drop = the mean pressure of the first inlet minus the pressure of the first outlet."""

    mesh, out = ctx.mesh, {}
    p_in = p_out = None
    for bc in ctx.params['bc']:
        edges = mesh.boundary_edges(bc['boundary'])
        nodes = np.unique(np.ravel(edges))
        if bc['type'] in ('inlet_flow', 'velocity'):
            out[f"flow_in_{bc['boundary']}"] = float(-fluid.flowRate(edges))
            out[f"p_mean_{bc['boundary']}"] = float(np.mean(np.asarray(model.sol['p'])[nodes]))
            p_in = out[f"p_mean_{bc['boundary']}"] if p_in is None else p_in
        elif bc['type'] == 'outlet':
            out[f"flow_out_{bc['boundary']}"] = float(fluid.flowRate(edges))
            p_out = bc['p'] if p_out is None else p_out
    if p_in is not None and p_out is not None:
        out['pressure_drop'] = p_in - p_out

    return out


_FLOW_TYPES = {
    'no_slip': {'title': 'Pared (velocidad nula)', 'params': {}},
    'velocity': {'title': 'Velocidad impuesta', 'params': {'ux': None, 'uy': None}},
    'inlet_flow': {'title': 'Entrada con caudal (perfil parabólico)', 'params': {'q': None}},
    'outlet': {'title': 'Salida con presión', 'params': {'p': 0.0}},
    'symmetry': {'title': 'Simetría / eje', 'params': {}},
}
_HEAT_TYPES = {
    'temperature': {'title': 'Temperatura fija', 'params': {'value': None}},
    'flux': {'title': 'Flujo de calor saliente [W/m²]', 'params': {'value': None}},
    'convection': {'title': 'Convección', 'params': {'h': None, 'T_ext': None}},
    'radiation': {'title': 'Radiación', 'params': {'emissivity': None, 'T_ext': None}},
}

# name -> title, doc, the material properties it uses (defaults when there is no library material), its settings (defaults), the fields it solves,
# whether it takes a transient study, the conditions of a boundary ({type: {title, params: {parameter: default, None = required}}}) and the functions:
# build(ctx, name) -> model, apply(model, edges, bc, ctx), solve(model, ctx), outputs(model, ctx) -> dict of extra results.
PHYSICS = {
    'heat': {
        'title': 'Conducción de calor', 'doc': 'Calor por conducción, ∇·(k∇T) + Q = ρCp ∂T/∂t. Un borde sin condición está aislado.',
        'material': {'k': 1.0, 'rho': 1000.0, 'Cp': 1000.0}, 'settings': {'source': 0.0, 'initial': 20.0},
        'fields': ['T'], 'transient': True, 'uses_law': False, 'bc_types': _HEAT_TYPES,
        'build': _heat_model, 'apply': lambda model, edges, bc, ctx: _apply_heat(model.physics, edges, bc),
        'solve': lambda model, ctx: model.solve(), 'outputs': lambda model, ctx: {},
    },
    'flow': {
        'title': 'Flujo de un fluido',
        'doc': 'Flujo incompresible (Stokes, o Navier–Stokes con inercia). Con un material de biblioteca la viscosidad es su ley (adelgazante, a la '
               'temperatura indicada); con material.mu es newtoniano. Un borde sin condición es de tracción libre.',
        'material': {'mu': 1.0, 'rho': 1000.0}, 'settings': {'inertia': False, 'temperature': 230.0},
        'fields': ['u', 'p'], 'transient': False, 'uses_law': True, 'bc_types': _FLOW_TYPES,
        'build': _flow_model, 'apply': lambda model, edges, bc, ctx: _apply_flow(model.physics, edges, bc, ctx),
        'solve': _solve_flow, 'outputs': lambda model, ctx: _flow_outputs(model, ctx, model.physics),
    },
    'flow_heat': {
        'title': 'Flujo con calor (fundido)',
        'doc': 'Flujo y temperatura resueltos a la vez: la viscosidad depende de la velocidad de corte y de la temperatura (ley del material), el calentamiento '
               'viscoso es una fuente de calor y el calor lo transporta el flujo. Estacionario. Cada borde admite condiciones de flujo y de calor.',
        'material': {'mu': 1.0, 'rho': 1000.0, 'Cp': 1000.0, 'k': 1.0},
        'settings': {'inertia': False, 'viscous_heating': True, 'source': 0.0, 'initial': 230.0},
        'fields': ['u', 'p', 'T'], 'transient': False, 'uses_law': True, 'bc_types': {**_FLOW_TYPES, **_HEAT_TYPES},
        'build': _flow_heat_model,
        'apply': lambda model, edges, bc, ctx: (_apply_heat(model.physics.heat, edges, bc) if bc['type'] in HEAT_TYPES
                                                else _apply_flow(model.physics.fluid, edges, bc, ctx)),
        'solve': _solve_flow_heat, 'outputs': lambda model, ctx: _flow_outputs(model, ctx, model.physics.fluid),
    },
}

BC_KEYS = ('value', 'h', 'T_ext', 'emissivity', 'ux', 'uy', 'p', 'q')


def physics_defaults():

    """Keys of [material] and [physics] of a case: every setting is None (the default of its physics applies), but the kind."""

    settings = {'kind': 'heat'}
    for spec in PHYSICS.values():
        for key in spec['settings']:
            settings.setdefault(key, None)
    return material_defaults(), settings


STUDY_DEFAULTS = {'kind': 'steady', 'total_time': 10.0, 'time_step': 0.1, 'theta': 1.0}


def check(params, boundaries=None):

    """Semantic checks of a resolved case (sections and the list of conditions): the physics and its conditions, the boundaries that exist,
    the material, the study. `boundaries`: the names of the boundaries (default: those of the shape; a file is checked when it is read).
    Raises ValueError."""

    kind = params['physics']['kind']
    if kind not in PHYSICS:
        raise ValueError(f"physics.kind {kind!r} desconocida (disponibles: {sorted(PHYSICS)}).")
    physics = PHYSICS[kind]

    check_geometry(params['geometry'])

    for key, default in physics['settings'].items():
        value = params['physics'].get(key)
        if value is None:
            continue
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"physics.{key} debe ser verdadero o falso.")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"physics.{key} debe ser un número.")
    for key in MATERIAL_KEYS:
        value = params['material'].get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0):
            raise ValueError(f"material.{key} debe ser un número positivo.")

    if params['material'].get('file'):
        from Source.Material import material as Material
        try:
            Material._find(params['material']['file'])
        except FileNotFoundError as error:
            raise ValueError(f"material.file: {error}") from None

    if params['study']['kind'] not in ('steady', 'transient'):
        raise ValueError("study.kind debe ser 'steady' o 'transient'.")
    if params['study']['kind'] == 'transient':
        if not physics['transient']:
            raise ValueError(f"La física {kind!r} solo admite estudio estacionario por ahora.")
        if params['study']['total_time'] <= 0 or params['study']['time_step'] <= 0 or params['study']['time_step'] > params['study']['total_time']:
            raise ValueError("study: se exige 0 < time_step <= total_time.")
        if not 0 < params['study']['theta'] <= 1:
            raise ValueError("study.theta debe estar en (0, 1].")

    names = boundaries if boundaries is not None else boundaries_of(params['geometry'])
    for i, bc in enumerate(params['bc']):
        where = f"bc[{i}] ({bc['boundary']}, {bc['type']})"
        if bc['type'] not in physics['bc_types']:
            raise ValueError(f"{where}: tipo de condición desconocido para la física {kind!r} (válidos: {sorted(physics['bc_types'])}).")
        if names is not None and bc['boundary'] not in names:
            raise ValueError(f"{where}: el borde {bc['boundary']!r} no existe en la geometría (bordes: {names}).")
        for key, default in physics['bc_types'][bc['type']]['params'].items():
            if bc.get(key) is None:
                if default is None:
                    raise ValueError(f"{where}: falta {key}.")
                bc[key] = default
            elif isinstance(bc[key], bool) or not isinstance(bc[key], (int, float)):
                raise ValueError(f"{where}: {key} debe ser un número.")
        extra = [key for key in BC_KEYS if bc.get(key) is not None and key not in physics['bc_types'][bc['type']]['params']]
        if extra:
            raise ValueError(f"{where}: {extra} no se usa en este tipo de condición (usa {list(physics['bc_types'][bc['type']]['params'])}).")
        if bc['type'] == 'inlet_flow' and bc['q'] <= 0:
            raise ValueError(f"{where}: el caudal q debe ser positivo.")

    types_of = {bc['type'] for bc in params['bc']}
    if 'heat' in kind and params['study']['kind'] == 'steady' and not types_of & {'temperature', 'convection', 'radiation'}:
        raise ValueError("El problema estacionario de calor no tiene ninguna condición que fije la temperatura (temperature, convection o "
                         "radiation): con los bordes aislados la solución no es única.")

    if params['geometry'].get('axisymmetric') and kind in ('flow', 'flow_heat') and params['geometry']['shape'] == 'rectangle':
        if not any(bc['boundary'] == 'left' and bc['type'] == 'symmetry' for bc in params['bc']):
            raise ValueError("Geometría axisimétrica: el borde 'left' es el eje (x = r = 0) y necesita la condición 'symmetry'.")


# ----- building and solving -----

def build(params, uploads=None):

    """(model, mesh, context) of a resolved and checked case: the geometry meshed, the physics, the conditions."""

    mesh = make_mesh(params['geometry'], uploads)
    check(params, boundaries=sorted(mesh.groups))

    ctx = Context(params, mesh)
    physics = PHYSICS[ctx.kind]
    model = physics['build'](ctx, params.get('name') or 'modelo')

    for bc in params['bc']:
        physics['apply'](model, mesh.boundary_edges(bc['boundary']), bc, ctx)

    study = params['study']
    if study['kind'] == 'transient':
        model.solverConfiguration(Study='transient', Method='auto', timeStep=study['time_step'], totalTime=study['total_time'],
                                  timeDisc=study['theta'])
    elif ctx.kind == 'flow_heat':
        model.solverConfiguration(Study='steady', Type='nonlinear', Method='direct')
    elif ctx.law is not None:
        model.solverConfiguration(Study='steady', Method='direct')
    else:
        model.solverConfiguration(Study='steady', Method='auto')

    return model, mesh, ctx


def summary(model):

    """{field: {min, max, mean}} of the solution (the last step of a transient one) and the sizes of the model."""

    fields = {}
    for name, values in model.sol.items():
        values = np.asarray(values, dtype=float)
        if values.ndim == 3 or (model.timeVector is not None and values.shape[-1] == len(model.timeVector)):
            values = values[..., -1]
        magnitude = np.linalg.norm(values, axis=1) if values.ndim == 2 else values
        fields[name] = {'min': float(np.min(magnitude)), 'max': float(np.max(magnitude)), 'mean': float(np.mean(magnitude))}
    return fields


def run(params, directory, stem, uploads=None):

    """Solves a case and writes its VTK files in directory. Returns the dictionary of results of Cases."""

    model, mesh, ctx = build(params, uploads)
    physics = PHYSICS[ctx.kind]
    physics['solve'](model, ctx)

    results = {'physics': ctx.kind, 'material': ctx.material_name, 'nodes': mesh.getNoN(), 'elements': mesh.getNoE(), 'element_type': mesh.element_type}
    converged, iterations = getattr(model, 'nonlinear_converged', None), getattr(model, 'newton_iterations', None)
    if converged is not None:                          # a linear problem (Newtonian flow, heat) has neither
        results['converged'] = bool(converged)
    if iterations is not None:
        results['newton_iterations'] = int(iterations)
    results.update(physics['outputs'](model, ctx))
    for name, stats in summary(model).items():
        for key, value in stats.items():
            results[f"{name}_{key}"] = value

    if model.timeVector is not None:
        results['steps'] = len(model.timeVector)

    if params['output']['vtk']:
        results['vtk'] = model.exportVTK(os.path.join(directory, stem))

    return results


# ----- description for the interface -----

def describe():

    """The shapes and physics as plain data (JSON): what the model builder of the interface is made of."""

    return {
        'shapes': [{'name': name, 'title': s['title'], 'doc': s['doc'], 'params': s['params'], 'boundaries': s['boundaries'],
                    'axisymmetric': name in AXISYMMETRIC_SHAPES}
                   for name, s in SHAPES.items()],
        'physics': [{'name': name, 'title': s['title'], 'doc': s['doc'], 'material': s['material'], 'settings': s['settings'],
                     'fields': s['fields'], 'transient': s['transient'], 'uses_law': s['uses_law'],
                     'bc_types': [{'name': t, 'title': v['title'], 'params': v['params']} for t, v in s['bc_types'].items()]}
                    for name, s in PHYSICS.items()],
        'study': STUDY_DEFAULTS, 'elements': list(KINDS),
    }

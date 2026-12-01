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

    defaults = {'shape': 'rectangle', 'file': None, 'mesh_size': 0.05, 'elements': 'triangles'}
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
    if geometry['elements'] not in KINDS:
        raise ValueError(f"geometry.elements debe ser uno de {list(KINDS)}.")


def boundaries_of(geometry):

    """The names of the boundaries a geometry makes without meshing it (None for a file: they are in the file)."""

    spec = SHAPES.get(geometry['shape'])
    return list(spec['boundaries']) if spec else None


# ----- physics -----

def _heat(spec, mesh, name):

    from Source.Material import material
    from Source.Physics.HeatTransfer import ht
    from Source.core import Model

    m, p = spec['material'], spec['physics']
    model = Model(name=name, dim=2, mesh=mesh, mat=material('modelo', k=m['k'], rho=m['rho'], Cp=m['Cp']), psc=ht)
    model.physics.Convection = False
    if p['source']:
        model.physics.setSource(p['source'])
    model.physics.initField('T', p['initial'])

    return model


def _heat_bc(physics, edges, bc):

    kind = bc['type']
    if kind == 'temperature':
        physics.addBC_TemperatureEdges(edges, bc['value'])
    elif kind == 'flux':
        physics.addBC_HeatFluxEdges(edges, bc['value'])
    elif kind == 'convection':
        physics.addBC_ConvectionEdges(edges, bc['h'], bc['T_ext'])
    elif kind == 'radiation':
        physics.addBC_RadiationEdges(edges, bc['emissivity'], bc['T_ext'])


def _flow(spec, mesh, name):

    from Source.Material import material
    from Source.Physics.FluidFlow import ff
    from Source.core import Model

    m, p = spec['material'], spec['physics']
    model = Model(name=name, dim=2, mesh=mesh, mat=material('fluido', miu=m['mu'], rho=m['rho']), psc=ff)
    if p['inertia']:
        model.physics.setInertia(True)

    return model


def _flow_bc(physics, edges, bc):

    kind = bc['type']
    if kind == 'no_slip':
        physics.addBC_NoSlipEdges(edges)
    elif kind == 'velocity':
        physics.addBC_VelocityEdges(edges, [bc['ux'], bc['uy']])
    elif kind == 'outlet':
        physics.addBC_OutletEdges(edges, bc['p'])
    elif kind == 'symmetry':
        physics.addBC_SymmetryEdges(edges)


# name -> title, doc, the material properties it uses (with defaults), its settings, the fields it solves, the conditions of a boundary
# ({type: {parameter: default, None = required}}), the model builder and the function that applies one condition. Transient studies: heat only.
PHYSICS = {
    'heat': {
        'title': 'Conducción de calor', 'doc': 'Calor por conducción, ∇·(k∇T) + Q = ρCp ∂T/∂t. Un borde sin condición está aislado.',
        'material': {'k': 1.0, 'rho': 1000.0, 'Cp': 1000.0}, 'settings': {'source': 0.0, 'initial': 20.0},
        'fields': ['T'], 'transient': True, 'build': _heat, 'apply': _heat_bc,
        'bc_types': {
            'temperature': {'title': 'Temperatura fija', 'params': {'value': None}},
            'flux': {'title': 'Flujo de calor saliente [W/m²]', 'params': {'value': None}},
            'convection': {'title': 'Convección', 'params': {'h': None, 'T_ext': None}},
            'radiation': {'title': 'Radiación', 'params': {'emissivity': None, 'T_ext': None}},
        },
    },
    'flow': {
        'title': 'Flujo de un fluido', 'doc': 'Flujo incompresible newtoniano (Stokes, o Navier–Stokes con inercia). Un borde sin condición es de tracción libre.',
        'material': {'mu': 1.0, 'rho': 1000.0}, 'settings': {'inertia': False},
        'fields': ['u', 'p'], 'transient': False, 'build': _flow, 'apply': _flow_bc,
        'bc_types': {
            'no_slip': {'title': 'Pared (velocidad nula)', 'params': {}},
            'velocity': {'title': 'Velocidad impuesta', 'params': {'ux': None, 'uy': None}},
            'outlet': {'title': 'Salida con presión', 'params': {'p': 0.0}},
            'symmetry': {'title': 'Simetría', 'params': {}},
        },
    },
}

BC_KEYS = ('value', 'h', 'T_ext', 'emissivity', 'ux', 'uy', 'p')


def physics_defaults():

    """Keys of [material] and [physics] of a case with their defaults: the union over the physics."""

    material = {}
    settings = {'kind': 'heat'}
    for spec in PHYSICS.values():
        for key, value in spec['material'].items():
            material.setdefault(key, value)
        for key, value in spec['settings'].items():
            settings.setdefault(key, value)
    return material, settings


STUDY_DEFAULTS = {'kind': 'steady', 'total_time': 10.0, 'time_step': 0.1, 'theta': 1.0}


def check(params, boundaries=None):

    """Semantic checks of a resolved case (sections and the list of conditions): the physics and its conditions, the boundaries that exist,
    the study. `boundaries`: the names of the boundaries (default: those of the shape; a file is checked when it is read). Raises ValueError."""

    kind = params['physics']['kind']
    if kind not in PHYSICS:
        raise ValueError(f"physics.kind {kind!r} desconocida (disponibles: {sorted(PHYSICS)}).")
    physics = PHYSICS[kind]

    check_geometry(params['geometry'])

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

    if kind == 'heat' and params['study']['kind'] == 'steady' and not any(bc['type'] in ('temperature', 'convection', 'radiation') for bc in params['bc']):
        raise ValueError("El problema estacionario de calor no tiene ninguna condición que fije la temperatura (temperature, convection o "
                         "radiation): con los bordes aislados la solución no es única.")


# ----- building and solving -----

def build(params, uploads=None):

    """(model, mesh) of a resolved and checked case: the geometry meshed, the physics, the conditions."""

    mesh = make_mesh(params['geometry'], uploads)
    check(params, boundaries=sorted(mesh.groups))

    physics = PHYSICS[params['physics']['kind']]
    model = physics['build'](params, mesh, params.get('name') or 'modelo')

    for bc in params['bc']:
        physics['apply'](model.physics, mesh.boundary_edges(bc['boundary']), bc)

    study = params['study']
    if study['kind'] == 'transient':
        model.solverConfiguration(Study='transient', Method='auto', timeStep=study['time_step'], totalTime=study['total_time'],
                                  timeDisc=study['theta'])
    else:
        model.solverConfiguration(Study='steady', Method='auto')

    return model, mesh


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

    model, mesh = build(params, uploads)
    model.solve()

    results = {'physics': params['physics']['kind'], 'nodes': mesh.getNoN(), 'elements': mesh.getNoE(), 'element_type': mesh.element_type}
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
        'shapes': [{'name': name, 'title': s['title'], 'doc': s['doc'], 'params': s['params'], 'boundaries': s['boundaries']}
                   for name, s in SHAPES.items()],
        'physics': [{'name': name, 'title': s['title'], 'doc': s['doc'], 'material': s['material'], 'settings': s['settings'],
                     'fields': s['fields'], 'transient': s['transient'],
                     'bc_types': [{'name': t, 'title': v['title'], 'params': v['params']} for t, v in s['bc_types'].items()]}
                    for name, s in PHYSICS.items()],
        'study': STUDY_DEFAULTS, 'elements': list(KINDS),
    }

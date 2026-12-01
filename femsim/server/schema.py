"""Description of the types of case for a user interface: the sections and keys of every `@case_type` of Source/Cases.py as plain data
(JSON-ready), so a form can be generated instead of written by hand."""

import inspect
import os

from Source import Cases


def _kind(default):

    if default is Cases.REQUIRED or default is None:
        return None
    if isinstance(default, bool):
        return 'boolean'
    if isinstance(default, int):
        return 'integer'
    if isinstance(default, float):
        return 'number'
    if isinstance(default, str):
        return 'string'
    if isinstance(default, (list, tuple)):
        return 'list'
    return None


def _field(key, default):

    required = default is Cases.REQUIRED
    kind = _kind(default)
    field = {'key': key, 'required': required, 'default': None if required else default, 'type': kind}

    # A key whose default is None is optional and of free type (a material property, T_wall): the form shows an empty box.
    if kind is None:
        field['type'] = 'string' if key == 'file' else ('any' if not required else 'number')
    if key == 'file':
        field['widget'] = 'material'
    if key == 'directory':
        field['widget'] = 'hidden'                       # the server decides where the results go
    if kind == 'list':
        field['item_type'] = 'number' if all(isinstance(v, (int, float)) for v in default) else 'string'

    return field


def case_type_schema(name):

    """{'name', 'doc', 'sections': [{'name', 'fields': [...]}], 'lists': [{'name', 'fields'}] ([[bc]]), 'builder'} of one type of case."""

    cls = Cases.CASE_TYPES[name]
    doc = inspect.cleandoc(cls.__doc__ or '')
    sections = [{'name': section, 'fields': [_field(key, default) for key, default in defaults.items()]}
                for section, defaults in cls.defaults.items()]

    lists = [{'name': item, 'fields': [_field(key, default) for key, default in defaults.items()]}
             for item, defaults in getattr(cls, 'lists', {}).items()]

    # builder: the interface edits this type in its own editor (the model builder) and not in the generic form of sections
    return {'name': name, 'title': doc.splitlines()[0] if doc else name, 'doc': doc, 'sections': sections, 'lists': lists,
            'builder': getattr(cls, 'builder', None)}


def case_types_schema():

    return [case_type_schema(name) for name in sorted(Cases.CASE_TYPES)]


def materials():

    """Names of the materials of the library (see Source.Material.material.library)."""

    from Source.Material import material
    return material.library()


def material_info(name):

    """What the interface shows of a material of the library: its properties, its viscosity law (the section of the file) and whether it
    has PVT and crystallization data. Raises KeyError if the library has no such material."""

    from Source.Material import material

    if name not in material.library():
        raise KeyError(name)

    spec = material.from_file(name).to_dict()
    return {'id': name, 'name': spec.get('name', name), 'source': spec.get('source'), 'properties': spec.get('properties', {}),
            'viscosity': spec.get('viscosity'), 'pvt': 'pvt' in spec, 'kinetics': 'kinetics' in spec}


def examples(folder=None):

    """Case files shipped with the project (examples/casos/*.toml) as {'id', 'case'} with the case as a dictionary."""

    if folder is None:
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'examples', 'casos')

    found = []
    if os.path.isdir(folder):
        for file in sorted(os.listdir(folder)):
            if file.lower().endswith('.toml'):
                case = Cases.load_case(os.path.join(folder, file))
                case.pop('_file', None)
                found.append({'id': os.path.splitext(file)[0], 'case': case})

    return found

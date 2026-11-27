"""Geometry import from CAD and mesh files, meshed with gmsh when needed.

    cad = CADGeometry('part.step')                    # reads and inspects: cad.summary(), cad.entities(2)
    mesh = cad.mesh(size=2.0, groups={'inlet': lambda x, y, z: x < 1e-6, 'wall': [4, 7]}, scale=1e-3)
    mesh = Mesh.from_cad('part.igs', size=2.0)        # the same in one call

Formats (by extension)
    CAD (OpenCASCADE): .step .stp .iges .igs .brep .brp .xao   -> solids/surfaces, meshed with gmsh
    surface meshes:    .stl                                   -> reclassified into smooth patches and remeshed (or kept: remesh=False)
    meshes:            .msh .vtk .unv .inp .med .mesh .bdf .cgns ...  -> read as they are (remesh=False), nothing to mesh
Proprietary formats (.sldprt, .catpart, .prt, .x_t, .sat, .3dm) are not readable by gmsh: export them from the CAD program to STEP.

Units: the file is read in its own units converted to mm for STEP/IGES (gmsh/OpenCASCADE), and `size`, `size_min`, `local_size`
and the coordinates the selectors see are in that unit; `scale` multiplies the coordinates of the resulting mesh (1e-3: mm to metres).

Selectors (`groups`): name -> one of
    callable(x, y, z) -> bool   applied to the centre of every entity of the boundary dimension (faces of a 3D mesh, edges of a 2D one)
    list of gmsh entity tags    as listed by cad.entities(dim)
    (dim, selector)             to choose the dimension (3: volumes -> mesh.regions; 2: faces; 1: edges)
    'labels' in `labels=True`   the names stored in the STEP file become groups too
The groups end up in mesh.groups / mesh.regions exactly as for Mesh.read_msh.
"""

import contextlib
import math
import os

import numpy as np

CAD_EXTENSIONS = {'.step', '.stp', '.iges', '.igs', '.brep', '.brp', '.xao'}
SURFACE_MESH_EXTENSIONS = {'.stl'}
MESH_EXTENSIONS = {'.msh', '.vtk', '.unv', '.inp', '.med', '.mesh', '.bdf', '.cgns', '.diff', '.p3d', '.ply2', '.off', '.mail'}
UNSUPPORTED_EXTENSIONS = {'.sldprt', '.sldasm', '.catpart', '.catproduct', '.prt', '.x_t', '.x_b', '.sat', '.sab', '.3dm', '.ipt',
                          '.iam', '.dwg', '.dxf', '.fcstd', '.3mf', '.obj'}


def _kind(path):

    ext = os.path.splitext(str(path))[1].lower()
    if ext in CAD_EXTENSIONS:
        return 'cad'
    if ext in SURFACE_MESH_EXTENSIONS:
        return 'stl'
    if ext in MESH_EXTENSIONS:
        return 'mesh'
    if ext in UNSUPPORTED_EXTENSIONS:
        raise ValueError(f"{ext}: gmsh no lee este formato. Exportalo desde el programa CAD a STEP (.step) o IGES.")
    raise ValueError(f"Extension '{ext}' desconocida. Admitidos: {sorted(CAD_EXTENSIONS | SURFACE_MESH_EXTENSIONS | MESH_EXTENSIONS)}")


@contextlib.contextmanager
def gmsh_session():

    """A clean gmsh session that is always finalized."""

    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        yield gmsh
    finally:
        gmsh.finalize()


def _entity_center(gmsh, dim, tag):

    try:
        return np.array(gmsh.model.occ.getCenterOfMass(dim, tag), dtype=float)
    except Exception:
        b = gmsh.model.getBoundingBox(dim, tag)
        return np.array([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2])


def load_model(gmsh, path, heal=None, conformal=None, labels=False, angle=40.0, remesh=None, dim=None, tolerance=None):

    """Loads `path` into the open gmsh model and returns its kind ('cad', 'stl' or 'mesh').

    heal: repair the shapes (sewing the faces within `tolerance`, default 1e-3 of the box diagonal, closing watertight shells into solids,
    small edges and faces; default: for IGES only, which usually comes as loose surfaces). conformal: fragment
    the volumes of an assembly so that they share interfaces and mesh conformally (default: when there is more than one solid).
    labels: import the names and colours of the STEP file. angle: dihedral angle (degrees) that separates the patches of an STL.
    remesh: for STL, rebuild the triangulation (default); False keeps the triangles of the file. dim: for STL, 3 closes the surface into a
    volume. tolerance: Geometry.Tolerance for stitching."""

    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    kind = _kind(path)
    ext = os.path.splitext(path)[1].lower()

    if tolerance is not None:
        gmsh.option.setNumber('Geometry.Tolerance', tolerance)

    if kind == 'cad':
        gmsh.option.setString('Geometry.OCCTargetUnit', 'MM')
        gmsh.option.setNumber('Geometry.OCCImportLabels', 1 if labels else 0)
        if ext == '.xao':
            gmsh.open(path)
            return kind
        try:
            gmsh.model.occ.importShapes(path)
        except Exception as error:
            if 'target unit' not in str(error):
                raise
            gmsh.option.setString('Geometry.OCCTargetUnit', '')      # a file whose unit OpenCASCADE cannot convert: as written
            gmsh.model.occ.importShapes(path)
        if heal is None:
            heal = ext in ('.iges', '.igs')
        if heal:
            # sews the faces within 1e-3 of the box diagonal (IGES leaves gaps of that order) and closes shells into solids
            try:
                gmsh.model.occ.synchronize()
                b = gmsh.model.getBoundingBox(-1, -1)
                tol = tolerance if tolerance is not None else 1e-3 * math.dist(b[:3], b[3:])
            except Exception:
                tol = 1e-6
            gmsh.model.occ.healShapes(tolerance=tol, sewFaces=True, makeSolids=True)
        gmsh.model.occ.synchronize()
        volumes = gmsh.model.getEntities(3)
        if conformal is None:
            conformal = len(volumes) > 1
        if conformal and len(volumes) > 1:
            gmsh.model.occ.fragment(volumes, [])
            gmsh.model.occ.synchronize()
        return kind

    gmsh.merge(path)
    if kind == 'stl' and (remesh is None or remesh):
        gmsh.model.mesh.removeDuplicateNodes()
        gmsh.model.mesh.classifySurfaces(angle * math.pi / 180, True, True, math.pi)
        gmsh.model.mesh.createGeometry()
        if dim == 3:
            surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
            gmsh.model.geo.addVolume([gmsh.model.geo.addSurfaceLoop(surfaces)])
            gmsh.model.geo.synchronize()
    return kind


class CADGeometry:

    """A geometry file inspected with gmsh and ready to mesh. The file is read again for every mesh() (gmsh keeps one global model),
    so the object is cheap and holds only the description: use `entities`, `summary` and `bounding_box` to see what the file has.

    Parameters of load_model (heal, conformal, labels, angle, tolerance) are kept here; `remesh` too (see load_model)."""

    def __init__(self, path, heal=None, conformal=None, labels=False, angle=40.0, remesh=None, tolerance=None):

        self.path = str(path)
        self.kind = _kind(self.path)
        self.options = dict(heal=heal, conformal=conformal, labels=labels, angle=angle, remesh=remesh, tolerance=tolerance)
        self._entities = {}
        self._names = {}
        with gmsh_session() as gmsh:
            load_model(gmsh, self.path, **self.options)
            self.bounding_box = tuple(gmsh.model.getBoundingBox(-1, -1))
            for d in (0, 1, 2, 3):
                rows = []
                for _, tag in gmsh.model.getEntities(d):
                    try:
                        b = gmsh.model.getBoundingBox(d, tag)
                    except Exception:                       # entity without geometry (a mesh file's points)
                        continue
                    row = {'tag': tag, 'center': _entity_center(gmsh, d, tag), 'bbox': b, 'name': gmsh.model.getEntityName(d, tag)}
                    if d >= 1:
                        try:
                            row['measure'] = gmsh.model.occ.getMass(d, tag)
                        except Exception:
                            row['measure'] = None
                    rows.append(row)
                self._entities[d] = rows
            self.has_mesh = len(gmsh.model.mesh.getNodes()[0]) > 0
        if not self._entities[2] and not self._entities[3] and not self.has_mesh:
            raise ValueError(f"{self.path}: no se encontro geometria.")

    # ----- inspection -----

    @property
    def dimension(self):
        """3 if the file has solids (or an STL, which can be closed into one), else 2."""
        return 3 if self._entities[3] else 2

    def entities(self, dim):
        """List of dicts (tag, center, bbox, name, measure: length/area/volume) of the entities of dimension dim (0 to 3)."""
        return list(self._entities[dim])

    def summary(self):
        x0, y0, z0, x1, y1, z1 = self.bounding_box
        names = sorted({e['name'] for d in (2, 3) for e in self._entities[d] if e['name']})
        text = (f"{os.path.basename(self.path)} ({self.kind}): {len(self._entities[3])} solids, {len(self._entities[2])} faces, "
                f"{len(self._entities[1])} edges; box [{x0:.4g}, {x1:.4g}] x [{y0:.4g}, {y1:.4g}] x [{z0:.4g}, {z1:.4g}]")
        return text + (f"; names: {', '.join(names)}" if names else "")

    def __repr__(self):
        return f"CADGeometry({self.summary()})"

    # ----- meshing -----

    def mesh(self, size=None, size_min=None, curvature=0, dim=None, order=1, groups=None, local_size=None, labels=None,
             recombine=False, algorithm=None, scale=1.0, surface=None, optimize=True, write=None):

        """Meshes the geometry with gmsh and returns a Mesh (see Mesh.from_gmsh_model).

        size, size_min: element size bounds in the file units (size default: 1/20 of the box diagonal; size_min: size / 3). curvature: elements
        per 2 pi on curved edges (0: none). dim: 3 (tetrahedra) or 2 (triangles on the surface, or quadrilaterals with recombine); default: 3 if
        the file has solids. order: 1 or 2. groups: named selectors (see the module). local_size: {group name: size}, refines around
        the entities of that group. labels: groups from the names of the file (default: those of the constructor). algorithm: 2D
        algorithm of gmsh (1 MeshAdapt, 5 Delaunay, 6 Frontal-Delaunay, 8 Frontal-Delaunay for quads). scale: multiplies the coordinates. surface: keep
        the three coordinates of a 2D mesh (default: if it is not flat). write: also save the gmsh mesh to this .msh path."""

        from .Mesh import Mesh

        dim = dim or self.dimension
        if dim == 3 and not (self._entities[3] or self.kind == 'stl'):
            raise ValueError("La geometria no tiene solidos: usa dim=2 para mallar sus superficies.")
        if labels is None:
            labels = self.options['labels']
        options = dict(self.options)
        if self.kind == 'stl':
            options['dim'] = dim
        diag = math.dist(self.bounding_box[:3], self.bounding_box[3:])
        size = size if size is not None else diag / 20.0

        with gmsh_session() as gmsh:
            load_model(gmsh, self.path, **options)
            existing = self.kind == 'mesh' or (self.kind == 'stl' and options['remesh'] is False)

            self._define_groups(gmsh, groups or {}, dim, labels)

            if not existing:
                gmsh.option.setNumber('Mesh.MeshSizeMax', size)
                gmsh.option.setNumber('Mesh.MeshSizeMin', size_min if size_min is not None else size / 3)
                if curvature:
                    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', curvature)
                if algorithm is not None:
                    gmsh.option.setNumber('Mesh.Algorithm', algorithm)
                if recombine:
                    if dim != 2:
                        raise ValueError("recombine (cuadrilateros) solo para dim=2; los hexaedros necesitan una geometria estructurada.")
                    gmsh.option.setNumber('Mesh.RecombineAll', 1)
                    gmsh.option.setNumber('Mesh.Algorithm', 8 if algorithm is None else algorithm)
                self._apply_local_size(gmsh, local_size or {}, dim, size)
                gmsh.model.mesh.generate(dim)
                if optimize and dim == 3:
                    gmsh.model.mesh.optimize('Netgen')
                if order > 1:
                    gmsh.model.mesh.setOrder(order)

            if write is not None:
                gmsh.option.setNumber('Mesh.SaveAll', 0 if gmsh.model.getPhysicalGroups() else 1)
                gmsh.write(str(write))

            if surface is None:
                z = np.asarray(gmsh.model.mesh.getNodes()[1]).reshape(-1, 3)[:, 2]
                surface = bool(len(z)) and (z.max() - z.min()) > 1e-9 * max(diag, 1.0)
            return Mesh.from_gmsh_model(surface=surface and dim == 2, scale=scale)

    # ----- groups -----

    @staticmethod
    def _resolve(gmsh, spec, dim, tags_of_dim):

        """Tags of the entities of dimension dim that a selector picks."""

        if callable(spec):
            return [t for t in tags_of_dim if spec(*_entity_center(gmsh, dim, t))]
        tags = [int(t) for t in np.atleast_1d(spec)]
        missing = set(tags) - set(tags_of_dim)
        if missing:
            raise ValueError(f"Entidades {sorted(missing)} no existen en la dimension {dim} (cad.entities({dim}) las lista).")
        return tags

    def _define_groups(self, gmsh, groups, dim, labels):

        boundary_dim = dim - 1
        for name, spec in groups.items():
            d = boundary_dim
            if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], int) and not callable(spec[0]):
                d, spec = spec
            tags = self._resolve(gmsh, spec, d, [t for _, t in gmsh.model.getEntities(d)])
            if not tags:
                raise ValueError(f"El grupo '{name}' no selecciono ninguna entidad de dimension {d}.")
            gmsh.model.addPhysicalGroup(d, tags, name=name)

        if labels:
            seen = {(d, g) for d, g in gmsh.model.getPhysicalGroups()}
            by_name = {}
            for d in (boundary_dim, dim):
                for _, tag in gmsh.model.getEntities(d):
                    name = gmsh.model.getEntityName(d, tag)
                    if name and name not in groups:
                        by_name.setdefault((d, name), []).append(tag)
            for (d, name), tags in by_name.items():
                gmsh.model.addPhysicalGroup(d, tags, name=name)

        # a volume mesh needs its own physical volume if any group exists, or gmsh would drop the unnamed elements
        if gmsh.model.getPhysicalGroups() and dim in (2, 3) and not any(d == dim for d, _ in gmsh.model.getPhysicalGroups()):
            gmsh.model.addPhysicalGroup(dim, [t for _, t in gmsh.model.getEntities(dim)], name='domain')

    def _apply_local_size(self, gmsh, local_size, dim, size):

        if not local_size:
            return
        names = {gmsh.model.getPhysicalName(d, t): (d, t) for d, t in gmsh.model.getPhysicalGroups()}
        for name, h in local_size.items():
            if name not in names:
                raise ValueError(f"local_size: el grupo '{name}' no esta definido en groups.")
            d, t = names[name]
            entities = gmsh.model.getEntitiesForPhysicalGroup(d, t)
            points = gmsh.model.getBoundary([(d, e) for e in entities], recursive=True, combined=False) if d > 0 else [(0, e) for e in entities]
            gmsh.model.mesh.setSize(points, h)
        gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 1)
        gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 1)


def import_geometry(path, size=None, **kwargs):

    """One call: CADGeometry(path, <load options>).mesh(size, <mesh options>). Load options (heal, conformal, labels, angle, remesh,
    tolerance) go to the constructor, the rest to mesh()."""

    load_keys = ('heal', 'conformal', 'angle', 'remesh', 'tolerance')
    load = {k: kwargs.pop(k) for k in load_keys if k in kwargs}
    if 'labels' in kwargs:
        load['labels'] = kwargs['labels']
    return CADGeometry(path, **load).mesh(size=size, **kwargs)

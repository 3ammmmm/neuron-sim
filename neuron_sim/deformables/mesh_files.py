"""Read surface meshes and tetrahedral meshes from files.

Surface meshes (triangles) feed the solid ``Mesh`` shape, cloth and point sampling; tetrahedral meshes feed
the FEM and PBD bodies directly. Lengths are whatever unit the file uses, times ``scale``; the engine works in
metres, so a file in millimetres wants ``scale=1e-3``.

Formats
-------
Surface: ``.obj`` and ``.stl`` (ASCII and binary) are read here with NumPy only. ``.ply``, ``.glb``,
``.gltf``, ``.off`` and every other format need the optional package ``trimesh`` (``pip install trimesh``).
When ``trimesh`` is installed it reads every surface file, OBJ and STL included.

Tetrahedra: Gmsh ``.msh`` (ASCII, format 2.2 and 4.1, element type 4), legacy VTK ``.vtk`` (ASCII
``UNSTRUCTURED_GRID``, cell type 10, file versions up to 5.1) and TetGen ``.node`` + ``.ele`` pairs (first index
0 or 1). Other element types in these files are skipped.

All readers return ``float64`` coordinates of shape ``(n, 3)`` and zero-based ``int64`` index arrays. Nodes
that no element uses are kept; the samplers drop them. A file that cannot be read, or that is malformed,
raises ``SceneError`` naming the file and, where it applies, the line.
"""

import os

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mesh_files",
    summary="Read triangle surfaces (OBJ, STL, and more with trimesh) and tetrahedral meshes (msh, vtk, node/ele).",
    reference=(),
    kernel=(),
    static=(),
    host=("SURFACE_SUFFIXES", "TET_SUFFIXES", "weld_vertices", "load_surface", "read_obj", "read_stl",
          "load_tets", "read_msh", "read_vtk", "read_tetgen"),
    device_entry=None,
    status="reference",
    internal=False,
)

SURFACE_SUFFIXES = ('.obj', '.stl', '.ply', '.glb', '.gltf', '.off')
TET_SUFFIXES = ('.msh', '.vtk', '.node', '.ele')

_STL_RECORD = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
_GMSH_TET = 4
_VTK_TET = 10


def _error(path, line, message):
    """A SceneError that names the file and, when ``line`` is not 0, the line."""
    from neuron_sim.errors import SceneError
    where = f'{path}, line {line}' if line else str(path)
    return SceneError(f'{where}: {message}')


def _text(path):
    """The whole file as text; a missing or unreadable file is a SceneError."""
    try:
        with open(path, encoding='utf-8', errors='replace') as handle:
            return handle.read()
    except OSError as error:
        raise _error(path, 0, f'cannot read the file ({error.strerror or error})') from None


def _bytes(path):
    try:
        with open(path, 'rb') as handle:
            return handle.read()
    except OSError as error:
        raise _error(path, 0, f'cannot read the file ({error.strerror or error})') from None


def _scale(path, scale):
    """``scale`` as a finite, nonzero (3,) float64 vector."""
    try:
        values = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,)).copy()
    except (TypeError, ValueError):
        raise _error(path, 0, f'scale must be a number or three numbers, got {scale!r}') from None
    if not np.isfinite(values).all() or np.any(values == 0):
        raise _error(path, 0, f'scale must be finite and nonzero, got {scale!r}')
    return values


def _checked(path, vertices, faces, width):
    """Cast to float64 / int64 and check every index; an empty mesh is a SceneError."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, width)
    if not len(faces):
        kind = 'triangles' if width == 3 else 'tetrahedra'
        raise _error(path, 0, f'the file holds no {kind}')
    if not np.isfinite(vertices).all():
        raise _error(path, 0, 'the file holds a coordinate that is not a finite number')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise _error(path, 0, f'an element refers to a node outside 0..{len(vertices) - 1}')
    return np.ascontiguousarray(vertices), np.ascontiguousarray(faces)


def weld_vertices(vertices, faces):
    """Merge vertices with exactly equal coordinates and renumber the faces.

    Parameters
    ----------
    vertices : array_like, shape (n, 3)
        Coordinates in any length unit.
    faces : array_like, shape (m, k)
        Zero-based vertex indices (triangles, tetrahedra or any other element width).

    Returns
    -------
    vertices : ndarray, shape (n', 3), float64
        The distinct vertices, in the order of their first occurrence (deterministic).
    faces : ndarray, shape (m, k), int64
        The same elements in terms of the merged vertices. Faces are not dropped here, even when two of
        their corners merged.
    """
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3) + 0.0     # + 0.0 turns -0.0 into 0.0
    faces = np.asarray(faces, dtype=np.int64)
    if not len(vertices):
        return vertices.copy(), faces.copy()
    _, first, inverse = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    order = np.argsort(first, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return np.ascontiguousarray(vertices[first[order]]), rank[inverse][faces]


def _optional_trimesh():
    """The ``trimesh`` module, or None when it is not installed."""
    try:
        import trimesh
    except ImportError:
        return None
    return trimesh


def load_surface(path, *, scale=1.0):
    """Load a triangle surface mesh from a file.

    Parameters
    ----------
    path : str or os.PathLike
        A surface file. With the optional package ``trimesh`` installed, any format it reads (a file that
        holds a scene of several meshes is concatenated into one). Without it, ``.obj`` and ``.stl`` only.
    scale : float or (3,) floats, optional
        Factor applied to every coordinate, for example ``1e-3`` for a file in millimetres. A negative
        product of the factors mirrors the mesh; the faces are then rewound so they keep their sense.

    Returns
    -------
    vertices : ndarray, shape (n, 3), float64
        Vertex coordinates times ``scale`` (metres when the file is in metres).
    faces : ndarray, shape (m, 3), int64
        Zero-based triangle corners.

    Raises
    ------
    DependencyError
        The format needs ``trimesh`` and it is not installed.
    SceneError
        The file is missing, unreadable, malformed or holds no triangles, or it is a tetrahedral mesh file
        (a ``TET_SUFFIXES`` suffix), which ``load_tets`` reads.
    """
    path = os.fspath(path)
    factor = _scale(path, scale)
    if not os.path.isfile(path):
        raise _error(path, 0, 'no such file')
    suffix = os.path.splitext(path)[1].lower()
    if suffix in TET_SUFFIXES:
        raise _error(path, 0, f"'{suffix}' is a tetrahedral mesh file, not a surface mesh; pass it as file= "
                              "(fem bodies and PBD solids), or read it with mesh_files.load_tets")
    trimesh = _optional_trimesh()
    if trimesh is not None:
        try:
            loaded = trimesh.load(path, force='mesh')
            if hasattr(loaded, 'dump'):                 # a scene: join its meshes
                loaded = loaded.dump(concatenate=True)
            vertices, faces = np.asarray(loaded.vertices), np.asarray(loaded.faces)
        except Exception as error:                      # trimesh raises many types for a bad file
            raise _error(path, 0, f'trimesh could not read the file ({error})') from None
        vertices, faces = _checked(path, vertices, faces, 3)
    elif suffix == '.obj':
        vertices, faces = read_obj(path)
    elif suffix == '.stl':
        vertices, faces = read_stl(path)
    else:
        from neuron_sim.errors import DependencyError
        raise DependencyError(f"{path}: reading '{suffix or 'this'}' files needs the optional package trimesh; "
                              "install it with: pip install trimesh. OBJ and STL files are read without it.")
    vertices = vertices * factor
    if np.prod(np.sign(factor)) < 0:
        faces = faces[:, [0, 2, 1]]
    return vertices, np.ascontiguousarray(faces)


def read_obj(path):
    """Read the triangles of a Wavefront OBJ file.

    Reads ``v`` (the first three numbers) and ``f`` lines; ``f`` entries may be ``i``, ``i/t``, ``i//n`` or
    ``i/t/n``, positive (one based) or negative (relative to the vertices read so far). Polygons are split
    into triangles as a fan from their first corner. Every other line (normals, texture coordinates, groups,
    materials, lines) is ignored.

    Parameters
    ----------
    path : str or os.PathLike
        A Wavefront ``.obj`` file.

    Returns
    -------
    vertices : ndarray, shape (n, 3), float64
    faces : ndarray, shape (m, 3), int64, zero based

    Raises
    ------
    SceneError
        The file is missing, unreadable or malformed; the message names the file and, when known, the line.
    """
    path = os.fspath(path)
    vertices, faces, lines = [], [], []
    for number, raw in enumerate(_text(path).splitlines(), 1):
        parts = raw.split('#', 1)[0].split()
        if not parts:
            continue
        if parts[0] == 'v':
            try:
                if len(parts) < 4:
                    raise ValueError
                vertices.append([float(value) for value in parts[1:4]])
            except ValueError:
                raise _error(path, number, f'a vertex needs three numbers: {raw.strip()!r}') from None
        elif parts[0] == 'f':
            if len(parts) < 4:
                raise _error(path, number, f'a face needs at least three corners: {raw.strip()!r}')
            corners = []
            for token in parts[1:]:
                try:
                    index = int(token.split('/', 1)[0])
                except ValueError:
                    raise _error(path, number, f'bad face corner {token!r}') from None
                if index == 0:
                    raise _error(path, number, 'face indices start at 1; 0 is not a valid index')
                corners.append(index - 1 if index > 0 else len(vertices) + index)
            for k in range(1, len(corners) - 1):
                faces.append((corners[0], corners[k], corners[k + 1]))
                lines.append(number)
    if not faces:
        raise _error(path, 0, 'the file holds no faces')
    faces = np.asarray(faces, dtype=np.int64)
    bad = np.flatnonzero((faces < 0).any(1) | (faces >= len(vertices)).any(1))
    if len(bad):
        raise _error(path, lines[bad[0]], f'a face refers to a vertex outside 1..{len(vertices)}')
    return _checked(path, vertices, faces, 3)


def read_stl(path):
    """Read an STL file, ASCII or binary, and weld its corners.

    STL stores three corners per triangle; corners with exactly equal coordinates are merged into one vertex
    (first occurrence order), so a closed part comes back as a closed mesh. The stored normals are ignored.

    Parameters
    ----------
    path : str or os.PathLike
        A ``.stl`` file, ASCII or binary.

    Returns
    -------
    vertices : ndarray, shape (n, 3), float64
    faces : ndarray, shape (m, 3), int64, zero based

    Raises
    ------
    SceneError
        The file is missing, unreadable or malformed; the message names the file and, when known, the line.
    """
    path = os.fspath(path)
    data = _bytes(path)
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], 'little')
        if 84 + 50 * count == len(data):
            records = np.frombuffer(data, dtype=_STL_RECORD, count=count, offset=84)
            corners = records['vertices'].astype(np.float64).reshape(-1, 3)
            vertices, faces = weld_vertices(corners, np.arange(3 * count).reshape(-1, 3))
            return _checked(path, vertices, faces, 3)
    if not data.lstrip().lower().startswith(b'solid'):
        raise _error(path, 0, 'not an STL file: neither an ASCII file starting with "solid" nor a binary file '
                     'whose size matches its triangle count')
    corners, loop, opened, inside = [], 0, 0, False
    for number, raw in enumerate(data.decode('utf-8', errors='replace').splitlines(), 1):
        parts = raw.split()
        if not parts:
            continue
        word = parts[0].lower()
        if word == 'facet':
            if inside:
                raise _error(path, opened, 'a facet is not closed by "endfacet" before the next facet')
            loop, opened, inside = 0, number, True
        elif word == 'vertex':
            if not inside:
                raise _error(path, number, 'a vertex lies outside a facet')
            try:
                if len(parts) != 4:
                    raise ValueError
                corners.append([float(value) for value in parts[1:]])
            except ValueError:
                raise _error(path, number, f'a vertex needs three numbers: {raw.strip()!r}') from None
            loop += 1
        elif word == 'endfacet':
            if loop != 3:
                raise _error(path, opened, f'a facet has {loop} vertices; STL facets are triangles')
            inside = False
    if inside:
        raise _error(path, opened, 'the file ends inside a facet (no "endfacet"); the file may be cut off')
    if not corners:
        raise _error(path, 0, 'the file holds no facets')
    vertices, faces = weld_vertices(corners, np.arange(len(corners)).reshape(-1, 3))
    return _checked(path, vertices, faces, 3)


def load_tets(path):
    """Load a tetrahedral mesh, choosing the reader from the file suffix.

    Parameters
    ----------
    path : str or os.PathLike
        A ``.msh``, ``.vtk``, ``.node`` or ``.ele`` file (for TetGen either file of the pair).

    Returns
    -------
    nodes : ndarray, shape (n, 3), float64
        Node coordinates in the file's unit (metres expected).
    tets : ndarray, shape (m, 4), int64
        Zero-based corners of each tetrahedron, as stored (orientation is fixed by the samplers).
    """
    path = os.fspath(path)
    suffix = os.path.splitext(path)[1].lower()
    if suffix == '.msh':
        return read_msh(path)
    if suffix == '.vtk':
        return read_vtk(path)
    if suffix in ('.node', '.ele'):
        return read_tetgen(path)
    raise _error(path, 0, f"unknown tetrahedral mesh suffix '{suffix}'; use one of {', '.join(TET_SUFFIXES)}")


class _Lines:
    """Non-blank lines of a text file with their numbers, read one at a time."""

    def __init__(self, path, text, comment=None):
        self.path = path
        self.rows = []
        for number, raw in enumerate(text.splitlines(), 1):
            body = raw.split(comment, 1)[0] if comment else raw
            if body.strip():
                self.rows.append((number, body.split()))
        self.position = 0

    def more(self):
        return self.position < len(self.rows)

    def next(self, what='a line'):
        if not self.more():
            raise _error(self.path, 0, f'the file ends where {what} was expected')
        row = self.rows[self.position]
        self.position += 1
        return row

    def ints(self, what, count=None):
        number, tokens = self.next(what)
        try:
            values = [int(token) for token in tokens]
        except ValueError:
            raise _error(self.path, number, f'expected {what} (integers), got {" ".join(tokens)!r}') from None
        if count is not None and len(values) < count:
            raise _error(self.path, number, f'expected {what}: {count} integers, got {len(values)}')
        return number, values

    def floats(self, what, count):
        number, tokens = self.next(what)
        try:
            if len(tokens) < count:
                raise ValueError
            return number, [float(token) for token in tokens[:count]]
        except ValueError:
            raise _error(self.path, number, f'expected {what}: {count} numbers, got {" ".join(tokens)!r}') from None

    def expect(self, word):
        number, tokens = self.next(word)
        if tokens[0] != word:
            raise _error(self.path, number, f'expected {word}, got {tokens[0]!r}')


def _resolve(path, tags, tets, lines):
    """Map node tags of each element to zero-based rows; an unknown tag is a SceneError."""
    out = np.empty((len(tets), 4), dtype=np.int64)
    for row, (corners, number) in enumerate(zip(tets, lines, strict=True)):
        for k, tag in enumerate(corners):
            index = tags.get(tag)
            if index is None:
                raise _error(path, number, f'an element refers to node {tag}, which the file does not define')
            out[row, k] = index
    return out


def read_msh(path):
    """Read the 4-node tetrahedra (element type 4) of a Gmsh ASCII file, format 2.2 or 4.1.

    Node tags need not be contiguous; nodes keep the order of the file. Elements of every other type (points,
    lines, triangles, higher-order tetrahedra) are skipped. Binary files and format 4.0 are refused: save the
    mesh as ASCII 4.1 or 2.2.

    Parameters
    ----------
    path : str or os.PathLike
        A Gmsh ``.msh`` file in ASCII format 2.2 or 4.1.

    Returns
    -------
    nodes : ndarray, shape (n, 3), float64
    tets : ndarray, shape (m, 4), int64, zero based

    Raises
    ------
    SceneError
        The file is missing, unreadable or malformed; the message names the file and, when known, the line.
    """
    path = os.fspath(path)
    lines = _Lines(path, _text(path))
    major = None
    coordinates, tags = [], {}
    tets, tet_lines = [], []
    while lines.more():
        number, tokens = lines.next()
        head = tokens[0]
        if head == '$MeshFormat':
            number, tokens = lines.next('the mesh format line')
            if len(tokens) < 2:
                raise _error(path, number, 'the format line needs a version and a file type')
            if tokens[1] != '0':
                raise _error(path, number, 'binary .msh files are not read; save the mesh as ASCII')
            version = tokens[0]
            if version.startswith('2'):
                major = 2
            elif version.startswith('4.1'):
                major = 4
            else:
                raise _error(path, number, f'Gmsh format {version} is not read; save the mesh as format 4.1 or 2.2')
            lines.expect('$EndMeshFormat')
        elif head == '$Nodes':
            if major is None:
                raise _error(path, number, '$Nodes comes before $MeshFormat')
            if major == 2:
                count = lines.ints('the node count', 1)[1][0]
                for _ in range(count):
                    number, tokens = lines.next('a node')
                    try:
                        if len(tokens) < 4:
                            raise ValueError
                        tag, xyz = int(tokens[0]), [float(value) for value in tokens[1:4]]
                    except ValueError:
                        raise _error(path, number, f'a node line is "tag x y z", got {" ".join(tokens)!r}') from None
                    if tag in tags:
                        raise _error(path, number, f'node {tag} is defined twice')
                    tags[tag] = len(coordinates)
                    coordinates.append(xyz)
            else:
                _, header = lines.ints('the node section header', 4)
                for _ in range(header[0]):
                    count = lines.ints('a node block header', 4)[1][3]
                    start = len(coordinates)
                    for k in range(count):              # the tags of the block, then their coordinates
                        number, values = lines.ints('a node tag', 1)
                        if values[0] in tags:
                            raise _error(path, number, f'node {values[0]} is defined twice')
                        tags[values[0]] = start + k
                    for _ in range(count):              # x y z, then u v w for parametric nodes
                        coordinates.append(lines.floats('node coordinates', 3)[1])
            lines.expect('$EndNodes')
        elif head == '$Elements':
            if major is None:
                raise _error(path, number, '$Elements comes before $MeshFormat')
            if major == 2:
                count = lines.ints('the element count', 1)[1][0]
                for _ in range(count):
                    number, values = lines.ints('an element', 3)
                    kind, ntags = values[1], values[2]
                    if kind != _GMSH_TET:
                        continue
                    corners = values[3 + ntags:]
                    if len(corners) != 4:
                        raise _error(path, number, f'a 4-node tetrahedron lists {len(corners)} nodes')
                    tets.append(corners)
                    tet_lines.append(number)
            else:
                _, header = lines.ints('the element section header', 4)
                for _ in range(header[0]):
                    _, block = lines.ints('an element block header', 4)
                    kind, count = block[2], block[3]
                    for _ in range(count):
                        number, values = lines.ints('an element', 2)
                        if kind != _GMSH_TET:
                            continue
                        if len(values) != 5:
                            raise _error(path, number, f'a 4-node tetrahedron lists {len(values) - 1} nodes')
                        tets.append(values[1:])
                        tet_lines.append(number)
            lines.expect('$EndElements')
        elif head.startswith('$'):
            end = '$End' + head[1:]
            while True:
                _, tokens = lines.next(end)
                if tokens[0] == end:
                    break
        else:
            raise _error(path, number, f'expected a section such as $Nodes, got {head!r}')
    if major is None:
        raise _error(path, 0, 'no $MeshFormat section: not a Gmsh mesh file')
    if not tets:
        raise _error(path, 0, 'the file holds no 4-node tetrahedra (Gmsh element type 4)')
    return _checked(path, coordinates, _resolve(path, tags, tets, tet_lines), 4)


def read_vtk(path):
    """Read the tetrahedra (cell type 10) of a legacy ASCII VTK file holding an UNSTRUCTURED_GRID.

    Both the classic ``CELLS`` layout (a count before each cell) and the ``OFFSETS`` / ``CONNECTIVITY``
    layout of file version 5.1 are read. Other cell types are skipped. Point and cell data are ignored.

    Parameters
    ----------
    path : str or os.PathLike
        A legacy ASCII ``.vtk`` file.

    Returns
    -------
    nodes : ndarray, shape (n, 3), float64
    tets : ndarray, shape (m, 4), int64, zero based

    Raises
    ------
    SceneError
        The file is missing, unreadable or malformed; the message names the file and, when known, the line.
    """
    path = os.fspath(path)
    rows = _text(path).splitlines()
    if not rows or 'vtk' not in rows[0].lower():
        raise _error(path, 1, 'not a legacy VTK file: the first line must be "# vtk DataFile Version ..."')
    if len(rows) < 3 or rows[2].strip().upper() != 'ASCII':
        raise _error(path, 3, 'only ASCII VTK files are read; save the mesh as ASCII')
    tokens = [(token, number) for number, row in enumerate(rows[3:], 4) for token in row.split()]
    position = 0

    def take(count, what):
        nonlocal position
        if count < 0:
            raise _error(path, tokens[position - 1][1] if position else 3, f'negative count {count} in {what}')
        if position + count > len(tokens):
            raise _error(path, tokens[-1][1] if tokens else 3, f'the file ends inside {what}')
        chunk = tokens[position:position + count]
        position += count
        return chunk

    def numbers(count, what, kind):
        chunk = take(count, what)
        try:
            return np.array([kind(token) for token, _ in chunk], dtype=np.float64 if kind is float else np.int64)
        except ValueError:
            bad = next(item for item in chunk if not _parses(item[0], kind))
            raise _error(path, bad[1], f'bad number {bad[0]!r} in {what}') from None

    dataset, points, cells, types, types_line = None, None, None, None, 0
    keywords = ('DATASET', 'POINTS', 'CELLS', 'CELL_TYPES', 'POINT_DATA', 'CELL_DATA')
    while position < len(tokens):
        word, number = tokens[position]
        word = word.upper()
        position += 1
        if word == 'DATASET':
            dataset = take(1, 'DATASET')[0][0].upper()
            if dataset != 'UNSTRUCTURED_GRID':
                raise _error(path, number, f'only UNSTRUCTURED_GRID datasets hold tetrahedra, got {dataset}')
        elif word == 'POINTS':
            count = int(numbers(1, 'POINTS', int)[0])
            take(1, 'POINTS')                           # the data type
            points = numbers(3 * count, 'POINTS', float).reshape(count, 3)
        elif word == 'CELLS':
            first, second = numbers(2, 'CELLS', int)
            if position < len(tokens) and tokens[position][0].upper() == 'OFFSETS':
                take(2, 'OFFSETS')
                offsets = numbers(int(first), 'OFFSETS', int)
                if position >= len(tokens) or tokens[position][0].upper() != 'CONNECTIVITY':
                    raise _error(path, tokens[min(position, len(tokens) - 1)][1], 'expected CONNECTIVITY after OFFSETS')
                take(2, 'CONNECTIVITY')
                flat = numbers(int(second), 'CONNECTIVITY', int)
                if len(offsets) < 1 or offsets[0] < 0 or np.any(np.diff(offsets) < 0) or offsets[-1] > len(flat):
                    raise _error(path, number, 'OFFSETS do not match CONNECTIVITY')
                cells = [(flat[offsets[k]:offsets[k + 1]], number) for k in range(len(offsets) - 1)]
            else:
                flat = numbers(int(second), 'CELLS', int)
                cells, at = [], 0
                for _ in range(int(first)):
                    if at >= len(flat) or flat[at] < 0 or at + 1 + flat[at] > len(flat):
                        raise _error(path, number, 'CELLS size does not match the cell counts')
                    cells.append((flat[at + 1:at + 1 + flat[at]], number))
                    at += 1 + int(flat[at])
        elif word == 'CELL_TYPES':
            count = int(numbers(1, 'CELL_TYPES', int)[0])
            types = numbers(count, 'CELL_TYPES', int)
            types_line = number
        elif word in ('POINT_DATA', 'CELL_DATA'):
            break
        else:                                           # METADATA, FIELD and other blocks: skip to a keyword
            while position < len(tokens) and tokens[position][0].upper() not in keywords:
                position += 1
    if dataset is None:
        raise _error(path, 0, 'no DATASET line')
    if points is None or cells is None or types is None:
        missing = [name for name, value in (('POINTS', points), ('CELLS', cells), ('CELL_TYPES', types))
                   if value is None]
        raise _error(path, 0, f'missing {", ".join(missing)}')
    if len(types) != len(cells):
        raise _error(path, types_line, f'{len(types)} cell types for {len(cells)} cells')
    tets = []
    for (corners, number), kind in zip(cells, types, strict=True):
        if kind != _VTK_TET:
            continue
        if len(corners) != 4:
            raise _error(path, number, f'a tetrahedron (cell type 10) lists {len(corners)} points')
        tets.append(corners)
    if not tets:
        raise _error(path, 0, 'the file holds no tetrahedra (VTK cell type 10)')
    return _checked(path, points, np.asarray(tets, dtype=np.int64), 4)


def _parses(token, kind):
    try:
        kind(token)
    except ValueError:
        return False
    return True


def read_tetgen(path):
    """Read a TetGen ``.node`` + ``.ele`` pair; either file may be given, the other is found beside it.

    Node numbers may start at 0 or 1 (or anywhere): elements are resolved through the numbers the ``.node``
    file gives. Elements with 10 nodes (second order) keep their four corners.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.node`` or the ``.ele`` file of the pair.

    Returns
    -------
    nodes : ndarray, shape (n, 3), float64
    tets : ndarray, shape (m, 4), int64, zero based

    Raises
    ------
    SceneError
        The file is missing, unreadable or malformed; the message names the file and, when known, the line.
    """
    path = os.fspath(path)
    base, suffix = os.path.splitext(path)
    if suffix.lower() not in ('.node', '.ele'):
        raise _error(path, 0, 'a TetGen mesh is a .node file and an .ele file')
    node_path, ele_path = base + '.node', base + '.ele'
    for name in (node_path, ele_path):
        if not os.path.isfile(name):
            raise _error(name, 0, 'no such file (a TetGen mesh needs both the .node and the .ele file)')
    nodes = _Lines(node_path, _text(node_path), comment='#')
    number, header = nodes.ints('the header "points dimension attributes markers"', 2)
    if header[1] != 3:
        raise _error(node_path, number, f'the mesh must be three-dimensional, the header says {header[1]}')
    tags, coordinates = {}, []
    for _ in range(header[0]):
        number, tokens = nodes.next('a node')
        try:
            if len(tokens) < 4:
                raise ValueError
            tag, xyz = int(tokens[0]), [float(value) for value in tokens[1:4]]
        except ValueError:
            raise _error(node_path, number, f'a node line is "index x y z ...", got {" ".join(tokens)!r}') from None
        if tag in tags:
            raise _error(node_path, number, f'node {tag} is defined twice')
        tags[tag] = len(coordinates)
        coordinates.append(xyz)
    elements = _Lines(ele_path, _text(ele_path), comment='#')
    number, header = elements.ints('the header "tetrahedra nodes-per-tetrahedron attributes"', 2)
    if header[1] not in (4, 10):
        raise _error(ele_path, number, f'tetrahedra have 4 or 10 nodes, the header says {header[1]}')
    tets, tet_lines = [], []
    for _ in range(header[0]):
        number, tokens = elements.next('a tetrahedron')
        try:                                            # region attributes after the corners may be real
            if len(tokens) < 1 + header[1]:
                raise ValueError
            corners = [int(token) for token in tokens[1:5]]
        except ValueError:
            raise _error(ele_path, number, f'a tetrahedron line is "index n1 n2 n3 n4 ...", got '
                         f'{" ".join(tokens)!r}') from None
        tets.append(corners)
        tet_lines.append(number)
    if not tets:
        raise _error(ele_path, 0, 'the file holds no tetrahedra')
    return _checked(node_path, coordinates, _resolve(ele_path, tags, tets, tet_lines), 4)

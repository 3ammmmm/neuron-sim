"""Compile an MJCF path, string or MjSpec into a convex-piece collision model."""

from collections import Counter
from dataclasses import replace
from itertools import product
from os import fspath

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.contact.core.nonconvex_mesh.static import SEAM_LIMIT, decompose, seam_counts

_GEOM = ('type', 'pos', 'contype', 'conaffinity', 'condim', 'priority', 'friction', 'solref', 'solimp', 'margin',
         'gap', 'group', 'material', 'rgba', 'adhesion', 'surfacevel', 'userdata')
_PAIR = ('condim', 'friction', 'gap', 'margin', 'solref', 'solreffriction', 'solimp', 'adhesion')


def _surface(mesh, source):
    """The closed triangle surface of ``mesh`` in its geom's mesh frame: ``(vertices, faces)``.

    Inline triangles are used as given. Any other mesh is read from the compiled ``source``: for an inline
    mesh with vertices only that is its convex hull, which is what MuJoCo collides it as.
    """
    if len(mesh.uservert) and len(mesh.userface) and not mesh.refpos.any() \
            and np.array_equal(mesh.refquat, [1, 0, 0, 0]):
        return (np.asarray(mesh.uservert).reshape(-1, 3) * mesh.scale,
                np.asarray(mesh.userface).reshape(-1, 3))
    asset = mesh.id
    start = source.mesh_vertadr[asset]
    points = source.mesh_vert[start:start + source.mesh_vertnum[asset]]
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, source.mesh_quat[asset])
    start = source.mesh_faceadr[asset]
    faces = source.mesh_face[start:start + source.mesh_facenum[asset]]
    return points @ rotation.reshape(3, 3).T + source.mesh_pos[asset], faces


def _child(geom, name, meshname):
    attributes = {key: getattr(geom, key) for key in _GEOM}
    orientation = geom.alt.type.name.removeprefix('mjORIENTATION_').lower()
    attributes[orientation] = geom.quat if orientation == 'quat' else getattr(geom.alt, orientation)
    child = geom.parent.add_geom(name=name, meshname=meshname, mass=0, **attributes)
    if geom.frame is not None:
        child.set_frame(geom.frame)
    return child


def _check_seams(model, meshnames, pieces):
    """Refuse a model whose contact assembly would need more than ``SEAM_LIMIT`` seam comparisons per step.

    ``meshnames`` gives the mesh asset of each split source geom and ``pieces`` the pieces of each asset. The
    error names the mesh with the most comparisons, its piece count and the ways to stay under the limit.
    """
    counts = seam_counts(model)
    total = sum(counts.values())
    if total <= SEAM_LIMIT:
        return
    share = Counter()
    for key, count in counts.items():
        for name in {meshnames[source] for source in key if source in meshnames}:
            share[name] += count
    name, count = share.most_common(1)[0]
    raise ValueError(f'nonconvex: the model needs {total} cross-piece seam comparisons per step, more than the limit '
                     f'of {SEAM_LIMIT}; mesh {name!r} is split into {len(pieces[name])} pieces and its contacts with '
                     f'the geoms it can touch need {count} of them. Pass a smaller max_parts, split only some meshes with '
                     f'nonconvex={{"meshes": [...]}}, or remove contacts it cannot have with contype/conaffinity bits '
                     f'or <exclude>')


def load(source, *, meshes=None, max_parts=32, max_vertices=64):
    """Return (expanded MjModel, engine Model). Select assets by name, default all mesh geoms.

    Run nonconvex_contacts on expanded poses. Inside the step contact_geom holds expanded (piece) IDs, like
    every other model table; ``geom_source`` maps them to pre-expansion IDs and ``source_body`` gives the body
    of each pre-expansion geom. contact_cand remains an index into the expanded candidate layout.
    A contact sensor that names a split mesh by geom matches every piece of it.

    Raises ValueError naming the mesh when a selected mesh cannot be decomposed within the budgets (a closed,
    consistently oriented surface; at most 128 distinct cutting planes, 256 intermediate cells, ``max_parts``
    pieces of ``max_vertices`` vertices each), or when the pieces and the geoms they can touch need more than
    ``SEAM_LIMIT`` (4096) cross-piece seam comparisons per step. A robot with detailed collision meshes usually
    needs ``meshes=`` naming only the meshes to split.
    """
    if isinstance(source, mujoco.MjSpec):
        spec = source.copy()
    elif isinstance(source, str) and source.lstrip().startswith('<'):
        spec = mujoco.MjSpec.from_string(source)
    else:
        spec = mujoco.MjSpec.from_file(fspath(source))
    original = spec.compile()
    loader.check_supported(original)
    geoms = [(geom.id, geom) for geom in spec.geoms]
    if sorted(index for index, _ in geoms) != list(range(original.ngeom)):
        raise ValueError('source compilation must preserve geom IDs')
    selected = {meshes} if isinstance(meshes, str) else None if meshes is None else set(meshes)
    targets = [(index, geom) for index, geom in geoms if geom.type == mujoco.mjtGeom.mjGEOM_MESH
               and (selected is None or geom.meshname in selected)]
    assets = {geom.meshname for _, geom in targets}
    if selected is not None and assets != selected:
        raise ValueError(f'unknown or unused meshes: {selected - assets}')
    meshnames = {index: geom.meshname for index, geom in targets}
    pieces = {}
    for name in sorted(assets):
        mesh = spec.mesh(name)
        try:
            parts = decompose(*_surface(mesh, original), max_parts=max_parts, max_vertices=max_vertices)
        except ValueError as error:
            raise ValueError(f'nonconvex: mesh {name!r} cannot be decomposed: {error}. Pass '
                             f'nonconvex={{"meshes": [...]}} with only the meshes to split (in a Scene the names '
                             f'carry the entity prefix, such as "<entity>/<mesh>"); a max_parts or max_vertices limit can '
                             f'also be raised') from error
        pieces[name] = [spec.add_mesh(name=f'__part_{mesh.id}_{index}', uservert=part.ravel(), scale=[1.] * 3,
                                      refpos=[0.] * 3, refquat=[1., 0., 0., 0.]).name
                        for index, part in enumerate(parts)]
    bodies = {geom.parent.id: geom.parent for _, geom in targets if geom.parent.id}
    for body in bodies.values():
        if not body.explicitinertial:
            spec.adopt_inertial(body)
    names = {}
    for index, geom in targets:
        first, *rest = pieces[geom.meshname]
        geom.meshname = first
        children = [_child(geom, f'__child_{index}_{ordinal}', part) for ordinal, part in enumerate(rest)]
        geoms.extend((index, child) for child in children)
        if geom.name:
            names[geom.name] = [geom.name, *(child.name for child in children)]
    for pair in list(spec.pairs):
        left, right = pair.geomname1, pair.geomname2
        if left == right and left in names:
            raise ValueError('explicit self-pair on source mesh')
        for first, second in product(names.get(left, [left]), names.get(right, [right])):
            if (first, second) != (left, right):
                spec.add_pair(geomname1=first, geomname2=second, **{key: getattr(pair, key) for key in _PAIR})
    expanded = spec.compile()
    if sorted(geom.id for _, geom in geoms) != list(range(expanded.ngeom)):
        raise ValueError('expanded compilation must preserve geom IDs')
    mapping = np.empty(expanded.ngeom, dtype=np.int32)
    for index, geom in geoms:
        mapping[geom.id] = index
    model = loader.put_model(expanded)
    arrays = dict(model.arrays, geom_source=mapping, source_mesh=original.geom_dataid.copy(),
                  source_body=original.geom_bodyid.copy(), source_pos=original.geom_pos.copy(),
                  source_quat=original.geom_quat.copy())
    model = replace(model, arrays=arrays, sizes=dict(model.sizes, nsourcegeom=original.ngeom))
    _check_seams(model, meshnames, pieces)
    return expanded, model

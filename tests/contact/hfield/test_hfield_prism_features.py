"""Prism face and edge tables built on the device equal the hull tables built on the host.

The emitter's face list, normal vertices and edge order must match contact/core/mesh.py _hull, which
builds the packed constants of the whole-field height-field/convex path. A standalone kernel runs the
emitter on random prisms (fine and coarse cells, low and high bases, a flat top and a steep top) and
compares its four tiles with those packed tables.
"""

from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.contact.core.mesh import HField, _hull
from neuron_sim.contact.hfield import hfield_prism_features as features
from tests.support import compiled

pytestmark = pytest.mark.simulator

RTOL = 2e-6
FLOOR = 1e-7
NAMES = ('normals', 'edges', 'edge_normals', 'units')


def _field(rng, kind):
    """One random height field: random grid, cell size, height scale and base depth."""
    nrow, ncol = (int(value) for value in rng.integers(2, 7, size=2))
    size = np.array([rng.uniform(.01, 2.), rng.uniform(.01, 2.), rng.uniform(.01, 3.), rng.uniform(.01, 1.)])
    data = rng.uniform(0., 1., (nrow, ncol))
    if kind == 'flat':
        data[:] = rng.uniform(0., 1.)
    elif kind == 'steep':
        size[:2] = rng.uniform(.002, .01, size=2)
        size[2] = rng.uniform(2., 5.)
        data = (np.indices((nrow, ncol)).sum(0) % 2).astype(float)
    return HField(data.astype(np.float32), size.astype(np.float32))


def _prisms(count, seed):
    """(count, 6, 3) float32 prism vertices from the production prism builder; envs 0 and 1 are flat and steep."""
    from neuron_sim.contact.hfield.hfield_sphere_pair.kernel import _vertices

    rng = np.random.default_rng(seed)
    prisms = []
    for env in range(count):
        field = _field(rng, ('flat', 'steep')[env] if env < 2 else 'random')
        rows, cols = field.hfield_data.shape
        index = rng.integers(2 * (rows - 1) * (cols - 1), size=1)
        prisms.append(_vertices(field, index)[0])
    return np.stack(prisms)


def _tables(prism):
    """Packed tables of one prism, built exactly as the whole-field kernel bakes them."""
    piece = _hull(prism, features._FACES)
    units = []
    for start, end in piece.edge:
        delta = piece.vert[end] - piece.vert[start]
        length = np.float32(sqrt(sum(value * value for value in delta)))
        units.append((*(delta / length), length))
    return (piece.face_normal.T, piece.vert[piece.edge].reshape(-1, 6).T,
            piece.edge_face_normal.reshape(-1, 6).T, np.asarray(units, np.float32).T)


def test_topology_matches_hull():
    edges, edge_faces = features._EDGES, features._EDGE_FACES
    assert edges.shape == edge_faces.shape == (9, 2)
    assert len({tuple(edge) for edge in edges.tolist()}) == 9
    for (start, end), pair in zip(edges.tolist(), edge_faces.tolist(), strict=True):
        assert pair[0] != pair[1]
        for face in pair:
            assert {start, end} <= set(features._FACES[face])
    for face, ids in zip(features._FACES, zip(features._FIRST, features._SECOND, features._LAST, strict=True),
                         strict=True):
        assert ids == (face[0], face[1], face[-1])
    for prism in _prisms(16, 7):
        piece = _hull(prism, features._FACES)
        np.testing.assert_array_equal(edges, piece.edge, strict=True)
        np.testing.assert_array_equal(piece.face_normal[edge_faces], piece.edge_face_normal, strict=True)
        first, second, last = (prism[list(ids)] for ids in (features._FIRST, features._SECOND, features._LAST))
        normal = np.cross(second - first, last - first)
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        np.testing.assert_array_equal(normal, piece.face_normal, strict=True)


def test_ops_and_lifetimes():
    from neuron_sim.contact.convex_ccd.convex.kernel import _Work
    from neuron_sim.runtime import conv as _conv
    from tests.support.contact.tile_kinds import convex_tile_kinds

    cx = _conv.Context(1)
    vertices = cx.temp(3, 6)
    work = _Work(cx)
    held = work.temp(1, 1)
    with pytest.raises(ValueError, match=r'\(3, 6\)'):
        features.emit(work, vertices.cols(0, 5))
    begin, live = len(cx.ops), cx.live
    outputs = features.emit(work, vertices)
    assert [tile.shape for tile in outputs] == [(3, 5), (6, 9), (6, 9), (4, 9)]
    assert work.owned == [held, *outputs]
    assert len({tile.slot for tile in (vertices, held, *outputs)}) == 6
    for tile in outputs:
        assert tile.ref()[1:] == (0, tile.shape[0], 0, tile.shape[1])
    assert cx.live == live + 4 * sum(rows * width for rows, width in (tile.shape for tile in outputs))
    kinds = {op[0] for op in cx.ops[begin:]}
    assert kinds <= convex_tile_kinds(), kinds - convex_tile_kinds()
    work.keep()
    assert cx.live == 4 * 18


def _kernel(group):
    """Standalone kernel: one (3, 6) vertex tile in, the four feature tiles out."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.convex_ccd.convex import kernel as convex
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    vertices = cx.temp(3, 6)
    refs = tuple(tile.ref() for tile in features.emit(convex._Work(cx), vertices))
    shapes, dtypes, ops, source = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), vertices.slot
    assert cx.peak <= _conv.CAPACITY

    @nki.jit
    def kernel(points):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=slots[source], src=points)
        convex.execute_ops(slots, ops)
        result = []
        for ref in refs:
            value = _conv._view(slots, ref)
            out = nl.ndarray(value.shape, value.dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=value)
            result.append(out)
        return tuple(result)

    return kernel


def _inputs(nenv):
    group = nenv // 128
    prisms = _prisms(nenv, nenv)
    return prisms, np.ascontiguousarray(prisms.transpose(0, 2, 1)).reshape(128, group, 3, 6)


def _check(outputs, prisms):
    expected = [np.stack(table) for table in zip(*map(_tables, prisms), strict=True)]
    for name, output, want in zip(NAMES, outputs, expected, strict=True):
        got = np.asarray(output)
        assert got.shape == (128, len(prisms) // 128, *want.shape[1:]), name
        got = got.reshape(want.shape)
        np.testing.assert_allclose(got, want, rtol=RTOL, atol=FLOOR, err_msg=name)
        if name == 'edges':
            np.testing.assert_array_equal(got, want, err_msg='edge ends are copies of the vertices')


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [128, 256])
def test_simulator(nenv):
    import nki

    from neuron_sim.contact.hfield.narrowphase_hfield_convex import kernel as whole_field
    from tests.support import kernel_contract_checks as _testing

    assert features._FACES == whole_field._FACES
    prisms, points = _inputs(nenv)
    with _testing.simulator_only():
        outputs = nki.simulate(_kernel(nenv // 128))(points)
    _check(outputs, prisms)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [128, 256])
def test_compiled(nenv, tmp_path):
    prisms, points = _inputs(nenv)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(_kernel(nenv // 128), points, artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size
    _check(outputs, prisms)

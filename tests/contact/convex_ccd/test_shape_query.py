"""Shape sweeps against MuJoCo geometry distances, the query's host entry, and the kernel against the reference.
"""

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.shape_query.host import batch, shape_query
from neuron_sim.contact.convex_ccd.shape_query.reference import run
from neuron_sim.contact.convex_ccd.shape_query.static import BINDING
from neuron_sim.contact.convex_ccd.shape_query.static import prepare
from neuron_sim.runtime import loader
from tests.support import compiled

SHAPES = {'sphere': 'type="sphere" size=".125"', 'capsule': 'type="capsule" size=".125 .25"',
          'box': 'type="box" size=".25 .125 .1875"', 'convex': 'type="mesh" mesh="diamond"'}
BOUND = 16 * np.finfo(np.float32).eps


def scene(kind, dtype, size=7):
    source = f'''<mujoco><asset><mesh name="diamond" vertex=".25 0 0  -.25 0 0  0 .125 0  0 -.125 0
                 0 0 .1875  0 0 -.1875"/></asset><worldbody>
        <geom type="sphere" size=".25" pos="1 0 0"/>
        <geom type="sphere" size=".25"/>
        <geom type="box" size=".003 .8 .8" pos=".375 3 0"/>
        <geom type="plane" size="0 0 .1" pos="0 0 -2"/>
        <geom {SHAPES[kind]}/></worldbody></mujoco>'''
    mjm = mujoco.MjModel.from_xml_string(source)
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    model = loader.put_model(mjm).cast(dtype)
    positions = np.tile(state.geom_xpos.astype(dtype), (size, 1, 1))
    matrices = np.tile(state.geom_xmat.astype(dtype), (size, 1, 1))
    data = SimpleNamespace(geom_xpos=positions, geom_xmat=matrices)
    return mjm, state, model, data


def cases(kind, size, dtype):
    mjm, state, model, data = scene(kind, dtype, size)
    rotation = np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]], dtype) @ data.geom_xmat[0, 4].reshape(3, 3)
    if kind == 'capsule':
        rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype)
    starts = [[-2, 0, 0], [-2, 3, 0], [-2, 0, 0], [0, 0, 0], [0, 6, 1], [2, 6, 0],
              [0, 0, 0], [2, 0, 0], [0, 6, -3], [-2, 0, 0], [-2, 3, 0], [.375, 3, 0]]
    moves = [[4, 0, 0], [256, 0, 0], [-4, 0, 0], [-4, 0, 0], [0, 0, -5], [0, 0, 0],
             [0, 0, 0], [-4, 0, 0], [0, 0, 4], [4, 0, 0], [1, 0, 0], [0, 0, 0]]
    rows = np.arange(size) % len(starts)
    data.geom_xpos[np.isin(rows, [6, 9]), 0] = 0
    data.geom_xpos[rows == 6, 2] = 0
    positions = np.asarray(starts, dtype)[rows]
    displacements = np.asarray(moves, dtype)[rows]
    variation = (np.arange(size) // 12).astype(dtype) / 64
    moving = np.isin(rows, [0, 1, 9])
    positions[moving, 0] -= variation[moving]
    displacements[moving, 0] += variation[moving]
    positions[rows == 4, 2] += variation[rows == 4]
    inputs = batch(model, data, positions, rotation, displacements)
    return mjm, state, model, data, inputs, prepare(model, 4, [3, 0, 2, 1, 0])


def distance(mjm, state, inputs, row, target, time):
    state.geom_xpos[:] = inputs.geom_xpos[row]
    state.geom_xmat[:] = inputs.geom_xmat[row].reshape(-1, 9)
    state.geom_xpos[4] = inputs.start[row].astype(float) + time * inputs.displacement[row].astype(float)
    state.geom_xmat[4] = inputs.rotation[row].ravel()
    return mujoco.mj_geomDistance(mjm, state, 4, target, 100., None)


def check_geometry(mjm, state, inputs, result):
    ids = np.array([1, 2, -1, 1, 3, -1, 0, 0, 3, 0, -1, 2])[np.arange(inputs.nenv) % 12]
    np.testing.assert_array_equal(result.geom, ids)
    np.testing.assert_array_equal(result.hit, ids >= 0)
    np.testing.assert_array_equal(result.fraction[ids < 0], -1)
    np.testing.assert_array_equal(result.point[ids < 0], 0)
    np.testing.assert_array_equal(result.normal[ids < 0], 0)
    for row in range(min(inputs.nenv, 12)):
        expected = [idx for idx in range(4) if distance(mjm, state, inputs, row, idx, 0.) <= 0]
        actual = result.overlaps[row]
        assert list(actual[actual >= 0]) == expected
        assert result.count[row] == len(expected)
        if expected:
            assert result.fraction[row] == 0
    for row, inside in ((0, .5), (1, 2.375/256), (4, 1.), (7, .25), (9, .5)):
        if row >= inputs.nenv:
            continue
        target = int(ids[row])
        assert distance(mjm, state, inputs, row, target, 0.) > 0
        assert distance(mjm, state, inputs, row, target, inside) <= 0
        if row == 1:
            assert distance(mjm, state, inputs, row, target, 1.) > 0
        low, high = 0., inside
        for _ in range(52):
            mid = (low + high) / 2
            if distance(mjm, state, inputs, row, target, mid) > 0:
                low = mid
            else:
                high = mid
        bound = BOUND if inputs.dtype == np.float32 else 1.e-12
        assert abs(result.fraction[row] - high) <= bound * (1 + high), (row, result.fraction[row], high)
        axis = [0, 0, 1] if row == 4 else [1 if row == 7 else -1, 0, 0]
        np.testing.assert_allclose(result.normal[row], axis, rtol=bound, atol=bound)
        if target in (0, 1):
            point = inputs.geom_xpos[row, target] + .25 * np.array(axis)
            np.testing.assert_allclose(result.point[row], point, rtol=bound, atol=bound)
        elif target == 2:
            assert abs(result.point[row, 0] - .372) <= bound
        else:
            assert abs(result.point[row, 2] + 2) <= bound


@pytest.mark.parametrize('kind', SHAPES)
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_c_distance_and_refinement(kind, dtype):
    mjm, state, model, data, inputs, _ = cases(kind, 12, dtype)
    result = shape_query(model, data, 4, inputs.start, inputs.rotation, inputs.displacement)
    check_geometry(mjm, state, inputs, result)


@pytest.mark.parametrize('kind', SHAPES)
def test_plane_support(kind):
    _, _, model, data = scene(kind, np.float64)
    rotation = data.geom_xmat[0, 4].reshape(3, 3)
    result = shape_query(model, data, 4, [1, 0, 1], rotation, [0, 0, -4], candidates=[3])
    extent = dict(sphere=.125, capsule=.375, box=.1875, convex=.1875)[kind]
    np.testing.assert_allclose(result.fraction, (3 - extent) / 4, atol=1.e-14, rtol=0)
    np.testing.assert_array_equal(result.point[:, 2], -2)


def test_oblique_ball_and_tangent():
    _, _, model, data = scene('sphere', np.float64, 3)
    result = shape_query(model, data, 4, [[-2, .225, 0], [-2, .375, 0], [-2, .376, 0]], np.eye(3),
                         [4, 0, 0], candidates=[1])
    np.testing.assert_allclose(result.fraction, [.425, .5, -1], rtol=0, atol=1.e-15)
    np.testing.assert_allclose(result.normal[0], [-.8, .6, 0], rtol=0, atol=1.e-15)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_oblique_capsule_side(dtype):
    _, _, model, data = scene('capsule', dtype, 1)
    start = np.array([-2., .2647970801333442, -.08367584744938542], dtype)
    move = np.array([1.8834651216513458, -.4164683997932518, .02801402322734657], dtype)
    result = shape_query(model, data, 4, start, np.eye(3), move, candidates=[1])
    origin, direction = start[:2].astype(float), move[:2].astype(float)
    roots = np.roots([direction @ direction, 2 * (origin @ direction), origin @ origin - .375**2])
    assert result.hit[0]
    bound = BOUND if dtype == np.float32 else 1.e-13
    np.testing.assert_allclose(result.fraction[0], roots.min(), atol=bound, rtol=bound)
    np.testing.assert_allclose(result.normal[0, :2], (origin + roots.min() * direction) / .375, atol=bound, rtol=bound)


@pytest.mark.parametrize('size', [1, 7, 129])
def test_permutation_and_candidates(size):
    _, _, model, data, inputs, _ = cases('capsule', size, np.float32)
    before = data.geom_xpos.copy()
    result = shape_query(model, data, 4, inputs.start, inputs.rotation, inputs.displacement,
                         candidates=[3, 2, 1, 0, 0, 4])
    np.testing.assert_array_equal(data.geom_xpos, before)
    order = np.random.default_rng(955).permutation(size)
    data.geom_xpos = data.geom_xpos[order]
    data.geom_xmat = data.geom_xmat[order]
    shuffled = shape_query(model, data, 4, inputs.start[order], inputs.rotation[order], inputs.displacement[order])
    for field in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, field)[order], getattr(shuffled, field))


@pytest.mark.parametrize('candidates', [[], [4], [4, 4]])
def test_empty(candidates):
    _, _, model, data = scene('sphere', np.float64, 1)
    result = shape_query(model, data, 4, [0, 0, 0], np.eye(3), candidates=candidates)
    assert not result.hit.any() and not result.count.any()
    np.testing.assert_array_equal(result.overlaps, -1)
    np.testing.assert_array_equal(result.geom, -1)
    np.testing.assert_array_equal(result.fraction, -1)


@pytest.mark.parametrize('invalid', [-1, 5])
def test_invalid_id(invalid):
    _, _, model, data = scene('sphere', np.float64)
    with pytest.raises(IndexError):
        shape_query(model, data, 4, [0, 0, 0], np.eye(3), candidates=[invalid])


def test_default_candidates_skip_unsupported_targets():
    source = '''<mujoco><worldbody>
        <geom type="sphere" size=".25" pos="1 0 0"/>
        <geom type="ellipsoid" size=".25 .125 .1875" pos="0 0 0"/>
        <geom type="cylinder" size=".25 .25" pos="0 3 0"/>
        <geom type="sphere" size=".125"/></worldbody></mujoco>'''
    mjm = mujoco.MjModel.from_xml_string(source)
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    model = loader.put_model(mjm).cast(np.float64)
    data = SimpleNamespace(geom_xpos=state.geom_xpos[None].copy(), geom_xmat=state.geom_xmat[None].copy())
    query = prepare(model, 3)
    assert [geom for geom, _ in query.targets] == [0]
    result = shape_query(model, data, 3, [-2, 0, 0], np.eye(3), [4, 0, 0])
    assert result.hit[0] and result.geom[0] == 0
    np.testing.assert_allclose(result.fraction[0], (3 - .375) / 4, rtol=0, atol=1.e-12)
    np.testing.assert_array_equal(result.overlaps[0], -1)
    for unsupported in (1, 2):
        with pytest.raises(ValueError, match='convex core'):
            prepare(model, 3, [0, unsupported])
    with pytest.raises(ValueError, match='convex core'):
        prepare(model, 1)


@pytest.mark.simulator
def test_reject_invalid_request():
    _, _, model, data = scene('box', np.float64)
    with pytest.raises(ValueError, match='plane'):
        shape_query(model, data, 3, [0, 0, 0], np.eye(3))
    with pytest.raises(ValueError, match='nonfinite'):
        shape_query(model, data, 4, [np.nan, 0, 0], np.eye(3))
    with pytest.raises(TypeError, match='float32'):
        shape_query(model, data, 4, [0, 0, 0], np.eye(3), device='sim')
    with pytest.raises(ValueError, match='device'):
        shape_query(model, data, 4, [0, 0, 0], np.eye(3), device='unknown')


def compare(result, reference):
    for name in BINDING.writes:
        actual, expected = getattr(result, name), getattr(reference, name)
        if expected.dtype.kind == 'f':
            np.testing.assert_allclose(actual, expected, atol=BOUND, rtol=BOUND, equal_nan=False)
        else:
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', SHAPES)
def test_nki_cast(kind):
    import nki

    size = 129 if kind == 'sphere' else 127
    mjm, state, model, data, inputs, query = cases(kind, size, np.float32)
    reference = run(query, inputs)
    with (patch.object(nki, 'simulate', wraps=nki.simulate) as launch,
          patch('neuron_sim.contact.convex_ccd.shape_query.reference.run',
                side_effect=AssertionError('NumPy reference fallback'))):
        result = shape_query(model, data, 4, inputs.start, inputs.rotation, inputs.displacement,
                             candidates=[2, 1, 0, 3, 2], device='sim')
    assert launch.call_count == (size + 127) // 128
    check_geometry(mjm, state, inputs, result)
    compare(result, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 2049])
def test_nki_ball_entry(size):
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data = scene('sphere', np.float32, size)
    start = np.zeros((size, 3), np.float32)
    start[:, 0] = -2
    start[:, 1] = np.random.default_rng(955).uniform(-.3, .3, size)
    with _testing.simulator_only():
        result = shape_query(model, data, 4, start, np.eye(3), [4, 0, 0], device='sim', candidates=[1])
    chord = np.sqrt(.375**2 - start[:, 1].astype(float)**2)
    expected = np.column_stack((-chord, start[:, 1], np.zeros(size))) / .375
    assert result.hit.all()
    np.testing.assert_allclose(result.fraction, (2 - chord) / 4, rtol=BOUND, atol=BOUND)
    np.testing.assert_allclose(result.normal, expected, rtol=BOUND, atol=BOUND)
    np.testing.assert_allclose(result.point, .25 * expected, rtol=BOUND, atol=BOUND)


@pytest.mark.compiled
@pytest.mark.parametrize('kind', SHAPES)
def test_trn2_cast(kind, tmp_path):
    from neuronxcc.proto import ir_debug_info_pb2

    from neuron_sim.contact.convex_ccd.shape_query.kernel import build
    from neuron_sim.runtime import conv as _conv

    mjm, state, _, _, inputs, query = cases(kind, 128, np.float32)
    kernel = build(query)
    compiler = compiled.fresh()
    with kernel.compilation(tmp_path):
        neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(inputs)),
                                              artifacts_dir=str(tmp_path), simulate_compiled=True)
    queues = {}
    for path in (tmp_path / 'sg00').glob('debug_info_asm_*.dbg'):
        info = ir_debug_info_pb2.ir_debug_info.FromString(path.read_bytes())
        queues[path.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
    log = (tmp_path / 'log-neuron-cc.txt').read_text()
    re.search(r'(\d+) DGE instructions were scanned', log)[1]
    re.search(r'DMA Ring Spill\s*│\s*(\S+)', log)[1]
    assert Path(neff).stat().st_size > 0
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    fields = {name: value.reshape(getattr(inputs, name).shape)
              for name, value in zip(kernel.writes, outputs, strict=True)}
    result = inputs.replace(**fields)
    check_geometry(mjm, state, inputs, result)
    compare(result, run(query, inputs))

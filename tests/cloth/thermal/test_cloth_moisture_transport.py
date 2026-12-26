"""Two-level replay of the same material inventories and moving cloth slots."""

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_moisture_transport.static import BINDING, STAGES
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state
from neuron_sim.cloth.thermal.cloth_moisture_transport import reference as cloth_moisture_transport
from neuron_sim.cloth.thermal.cloth_moisture_transport.reference import ClothMoistureTransport
from neuron_sim.cloth.thermal.cloth_moisture_transport.reference import cloth_moisture_transport as step
from neuron_sim.cloth.thermal.cloth_moisture_transport.reference import cloth_moisture_transport as numpy_ref
from tests.support import compiled as compiled_support

FACES = np.array([[0, 1, 2], [1, 0, 3], [0, 2, 4], [2, 1, 5]])
UV = np.array([[0, 0], [1, 0], [0, 1], [1, -1], [-1, 0], [1, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def mesh(dtype, count=2, envs=1):
    reference = UV[:count + 2].astype(dtype)
    points = np.pad(reference, ((0, 0), (0, 1)))
    return reference, np.tile(points, (envs, 1, 1)), FACES[:count]


def check(actual, expected, terms=None):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    ratio = abs(actual.astype(float) - expected) / ((1 + scale) * 16 * np.finfo(actual.dtype).eps)
    assert np.max(ratio, initial=0) <= 1, ratio


def balance(result, initial, transfers, absorbed, released):
    assert all(value.dtype == initial.dtype for value in result[:-1])
    assert result.valid.dtype == np.bool_
    check(result.transfer, transfers)
    check(result.absorbed, absorbed)
    check(result.released, released)
    expected = initial.astype(float) + absorbed - released
    terms = initial.astype(float) + absorbed + released
    for neighbor, amount in enumerate(np.asarray(transfers).T, start=1):
        expected[:, 0] -= amount
        expected[:, neighbor] += amount
        terms[:, [0, neighbor]] += abs(amount[:, None])
    check(result.water, expected, terms)
    net = initial.astype(float).sum(1) + np.sum(absorbed, axis=1) - np.sum(released, axis=1)
    check(result.water.sum(1), net, (initial.astype(float) + absorbed + released).sum(1))


def test_binding():
    assert BINDING is cloth_moisture_transport.BINDING
    assert BINDING.segment == step.__name__ and STAGES == ()
    assert BINDING.reads == tuple(inspect.signature(step).parameters)
    assert BINDING.writes == ClothMoistureTransport._fields


@pytest.mark.parametrize('initial, expected', [([1, 0], .25), ([0, 2], -.5), ([1, 1], 0), ([2, 2], 0), ([0, 0], 0)])
def test_pair(dtype, initial, expected):
    water = np.array([initial], dtype)
    result = step(*mesh(dtype), water, 2, [1, 4], 2, .25)
    balance(result, water, [[expected]], [[0, 0]], [[0, 0]])
    np.testing.assert_array_equal(water, [initial])
    np.testing.assert_array_equal(result.moisture, [[initial[0] - expected, (initial[1] + expected) / 4]])


@pytest.mark.parametrize('reverse', [False, True])
def test_contention(dtype, reverse):
    reference, points, faces = mesh(dtype, 4)
    points[0, 1, 0], points[0, 2, 1] = 3, 4
    water = np.array([[1, 0, 0, 0]], dtype)
    if reverse:
        water = 1 - water
    result = step(reference, points, faces, water, 1, 1, [2, 1, 2], 1)
    transfers = np.array([[6, 4, 10]]) / (-20 if reverse else 20)
    balance(result, water, transfers, np.zeros((1, 4)), np.zeros((1, 4)))
    assert np.all((result.water >= 0) & (result.water <= 1))


def test_both_limits_and_external_competition(dtype):
    water = np.array([[1, 0, 0]], dtype)
    result = step(*mesh(dtype, 3), water, [1, .25, 2], 1, [2, 2], .5,
                  supply=[0, 2, 0], drain=[4, 0, 0])
    balance(result, water, [[.125, .25]], [[0, .125, 0]], [[.5, 0, 0]])
    np.testing.assert_array_equal(result.unused_supply, [[0, .875, 0]])
    np.testing.assert_array_equal(result.unmet_drain, [[1.5, 0, 0]])


def test_no_recycling(dtype):
    water = np.array([[.25, 0, 1]], dtype)
    result = step(*mesh(dtype, 3), water, 1, 1, 8, 1, supply=[0, 0, 1], drain=[0, 1, 0])
    balance(result, water, [[.25, -.75]], [[0, 0, 0]], [[0, 0, 0]])
    np.testing.assert_array_equal(result.unused_supply, [[0, 0, 1]])
    np.testing.assert_array_equal(result.unmet_drain, [[0, 1, 0]])


def test_permuted_neighbors(dtype):
    reference, points, faces = mesh(dtype, 4)
    points[0, 1, 0], points[0, 2, 1] = 3, 4
    water = np.array([[0, 1, .5, .75]], dtype)
    result = step(reference, points, faces[[2, 3, 0, 1]], water, 1, 1, [.5, .25, .125], .5)
    np.testing.assert_array_equal(result.transfer, [[-.1875, -.25, .15625]])
    np.testing.assert_array_equal(result.water, [[.25, .84375, .59375, .5625]])


def test_chain(dtype):
    reference, points, faces = mesh(dtype, 4)
    faces = faces.copy()
    faces[3] = [1, 3, 5]
    points[0, 5, :2] = reference[5] = [2, -1]
    water = np.array([[.5, .25, 1, 0]], dtype)
    result = step(reference, points, faces, water, 1, 1, 1, .5)
    np.testing.assert_array_equal(result.transfer, [[.125, -.25, .125]])
    np.testing.assert_array_equal(result.water, [[.625, .25, .75, .125]])
    np.testing.assert_array_equal(result.water.sum(1), water.sum(1))


def test_isolated_wet_dry_cycle(dtype):
    inputs = mesh(dtype, 1)
    water = np.array([[0]], dtype)
    for supply, drain, end in [(4, 0, 1), (0, 1, .5), (0, 3, 0)]:
        result = step(*inputs, water, 1, 2, 5, .5, supply=supply, drain=drain, alpha_warp=1)
        assert result.transfer.shape == (1, 0)
        np.testing.assert_array_equal(result.water, [[end]])
        np.testing.assert_array_equal(result.stretch, [[[1 + end / 2, 1]]])
        np.testing.assert_array_equal(result.unused_supply - result.unmet_drain, (supply - drain) / 2 + water - end)
        water = result.water


@pytest.mark.parametrize('reason', ['disabled', 'reference', 'position', 'capacity', 'stretch'])
def test_invalid_face_is_sealed(dtype, reason):
    reference, points, faces = mesh(dtype, 3)
    options = {}
    capacity = [1, 1, 1]
    water = np.array([[1, .5, 0]], dtype)
    if reason == 'disabled':
        options['enabled'] = [True, False, True]
    elif reason == 'reference':
        reference[3] = reference[1]
    elif reason == 'position':
        points[0, 3] = np.nan
    elif reason == 'capacity':
        capacity[1] = water[0, 1] = 0
    else:
        options['alpha_warp'] = [0, -2, 0]
    result = step(reference, points, faces, water, capacity, 1, .25, 1, supply=[0, 1, 0], drain=[0, 1, 0], **options)
    np.testing.assert_array_equal(result.valid, [[True, False, True]])
    np.testing.assert_array_equal(result.transfer, [[0, .25]])
    np.testing.assert_array_equal(result.water, [[.75, water[0, 1], .25]])
    np.testing.assert_array_equal(result.unused_supply, [[0, 1, 0]])
    np.testing.assert_array_equal(result.unmet_drain, [[0, 1, 0]])
    np.testing.assert_array_equal(result.face_force[:, 1], 0)


@pytest.mark.parametrize('reason', ['boundary', 'conductance', 'length', 'time', 'split'])
def test_no_exchange(dtype, reason):
    reference, points, faces = mesh(dtype)
    boundary = np.zeros_like(faces, bool)
    if reason == 'boundary':
        boundary[1, 0] = True
    if reason == 'length':
        points[:, 1] = points[:, 0]
    slots = faces.copy()
    if reason == 'split':
        points = np.concatenate([points, points[:, :1]], axis=1)
        slots[1, 1] = 4
    water = np.array([[1, 0]], dtype)
    result = step(reference, points, faces, water, 1, 1, int(reason != 'conductance'), int(reason != 'time'),
                  current_faces=slots, boundary=boundary)
    np.testing.assert_array_equal(result.transfer, 0)
    np.testing.assert_array_equal(result.water, water)
    assert result.valid.all()


def test_updated_mechanics(dtype):
    reference, points, faces = mesh(dtype)
    dry = np.tile(reference[:3], (2, 1, 1))
    water = np.array([[1, 0]], dtype)
    result = step(dry, points, faces, water, 1, [2, 1], 1, .25, supply=[0, 1], alpha_warp=.5,
                  alpha_weft=-.25, warp=4, weft=2, shear=3, fixed=[True, False, False, True])
    balance(result, water, [[.25]], [[0, .25]], [[0, 0]])
    nodes = np.zeros((4, 3))
    for face, ratio in enumerate([.375, .5]):
        along, across = 1 + ratio / 2, 1 - ratio / 4
        axial, transverse = (1 - along**2) / 2, (1 - across**2) / 2
        horizontal, vertical = 2 * axial, transverse
        force = np.array([[horizontal, vertical, 0], [-horizontal, 0, 0], [0, -vertical, 0]]) * (-1)**face
        np.testing.assert_array_equal(result.reference_metric[0, face], np.diag([along**2, across**2]))
        np.testing.assert_array_equal(result.strain[0, face], np.diag([axial, transverse]))
        np.testing.assert_array_equal(result.stress[0, face], np.diag([4 * axial, 2 * transverse]))
        np.testing.assert_array_equal(result.energy[0, face], axial**2 + transverse**2 / 2)
        np.testing.assert_array_equal(result.face_force[0, face], force)
        nodes[faces[face]] += force
    np.testing.assert_array_equal(result.node_force, [nodes])
    np.testing.assert_array_equal(result.reaction, -nodes[None] * [[1], [0], [0], [1]])


def test_restored_face_identity(dtype):
    reference, points, faces = mesh(dtype)
    model = cloth_batch_state.bind(points[0], points[0] * 0, faces, .5, 1, 6)
    source = cloth_batch_state.create(model, [3, 7], [[True], [False]])
    target = cloth_batch_state.create(model, [7, 3])
    for field in (target.faces, target.face_id, target.boundary):
        field[0] = field[0, ::-1].copy()
    state = cloth_batch_state.restore(model, target, [7, 3], source)
    water = np.array([[1, 0], [1, 0]], dtype)
    result = step(reference, state.position, faces, water, 1, 1, 1, .25, current_faces=state.faces,
                  face_id=state.face_id, boundary=state.boundary, alpha_warp=[1, 2])
    np.testing.assert_array_equal(result.transfer, [[.25], [0]])
    np.testing.assert_array_equal(result.stretch[..., 0], [[1.75, 1.5], [2, 1]])


def test_deformed_batch(dtype):
    reference, points, faces = mesh(dtype, 4, 129)
    rng = np.random.default_rng(53)
    points += rng.uniform(-.35, .35, points.shape).astype(dtype)
    capacity = rng.uniform(.5, 2, (129, 4)).astype(dtype)
    water = (capacity * rng.uniform(size=capacity.shape)).astype(dtype)
    conductance = rng.uniform(0, 6, (129, 3)).astype(dtype)
    result = step(reference, points, faces, water, capacity, 1, conductance, .5, alpha_warp=.25, warp=1)
    xyz = points.astype(float)
    spans = xyz[:, [1, 2, 2]] - xyz[:, [0, 0, 1]]
    lengths = np.sqrt(np.sum(spans**2, axis=-1))
    old = water.astype(float)
    room = capacity.astype(float) - old
    fraction = old / capacity
    raw = .5 * lengths * conductance * (fraction[:, :1] - fraction[:, 1:])
    positive, negative = np.maximum(raw, 0), np.maximum(-raw, 0)
    outgoing = positive.sum(1, keepdims=True)
    incoming = negative.sum(1, keepdims=True)
    send = positive * old[:, :1] / np.maximum(old[:, :1], outgoing)
    receive = negative * room[:, :1] / np.maximum(room[:, :1], incoming)
    expected = np.minimum(send, room[:, 1:]) - np.minimum(receive, old[:, 1:])
    balance(result, water, expected, np.zeros_like(old), np.zeros_like(old))
    check(result.stretch[:, 1:, 0], 1 + .25 * (old[:, 1:] + expected))
    assert np.all((result.water >= 0) & (result.water <= capacity))


def test_empty(dtype):
    result = step(*mesh(dtype, 0, 7), np.empty((7, 0), dtype), 1, 1, 1, 1)
    assert result.water.shape == result.transfer.shape == (7, 0)
    np.testing.assert_array_equal(result.node_force, np.zeros((7, 2, 3)))


@pytest.mark.parametrize('invalid', [dict(capacity=.5), dict(dry_mass=0), dict(conductance=-1), dict(dt=np.nan),
                                     dict(supply=-1), dict(face_id=[[1, 1]], current_faces=FACES[:2])])
def test_invalid_inputs(dtype, invalid):
    parameters = dict(capacity=1, dry_mass=1, conductance=1, dt=1)
    with pytest.raises(ValueError):
        step(*mesh(dtype), np.array([[1, 0]], dtype), **(parameters | invalid))


def _inputs(case, count):
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, -1], [-1, 0], [1, 1]], np.float32)
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 2, 4], [2, 1, 5]])
    if case == 'isolated':
        faces = faces[:1]
    points = np.zeros((count, 7, 3), np.float32)
    points[:, :6, :2] = uv
    points[:, 6] = [.25, 0, .25]
    fixed = np.zeros(points.shape[:2], bool)
    fixed[::2, [0, 2, 6]] = True
    shape = (count, len(faces))
    water = np.full(shape, .25, np.float32)
    water[:, 0] = .875
    data = dict(reference=uv, position=points, faces=faces, water=water, capacity=1., dry_mass=.75,
                conductance=.5, dt=.25, fixed=fixed, alpha_warp=.25, alpha_weft=-.125, warp=1.5, weft=2., shear=.5)
    if case == 'shared':
        water[:] = [1, 0, 0, 0]
        water[1::2] = 1 - water[1::2]
        data.update(conductance=[8, 4, 12])
    elif case == 'limits':
        water[:] = [1, 0, 0, 0]
        data.update(capacity=[1, .25, 2, 1], conductance=[2, 2, 0], dt=.5,
                    supply=[0, 2, 0, 0], drain=[4, 0, 0, 0])
    elif case == 'recycle':
        water[:] = [.25, 0, 1, .25]
        data.update(conductance=8, dt=1., supply=[0, 0, 1, 0], drain=[0, 1, 0, 0])
    elif case == 'sealed':
        data.update(conductance=0.)
    elif case == 'slots':
        ids = np.array([np.roll([2, 0, 3, 1], row) for row in range(count)])
        slots = faces[ids]
        boundary = np.zeros_like(slots, bool)
        boundary[ids == 2, 0] = True
        boundary[ids == 0, 1] = True
        slots[(ids == 1) & (np.arange(count)[:, None] % 2 == 0), 1] = 6
        data.update(face_id=ids, current_faces=slots, boundary=boundary, reference=uv[faces])
    elif case == 'invalid':
        water[:, 1] = 0
        points[0, 4] = np.nan
        points[1, 1] = points[1, 0]
        alpha = np.full(shape, .25, np.float32)
        alpha[2, 0] = -2
        alpha[3, 2] = -2
        data.update(capacity=[1, 0, 1, 1], enabled=[True, True, True, False], alpha_warp=alpha, supply=2.)
    elif case in ('cycle', 'isolated'):
        data.update(supply=.625, drain=.5, dry_mass=1.25)
    elif case == 'tail':
        rng = np.random.default_rng(153)
        points += rng.uniform(-.125, .125, points.shape).astype(np.float32)
        water[:] = rng.random(shape, dtype=np.float32)
        data.update(conductance=rng.uniform(0, 3, (count, 3)), dry_mass=[1, 1.25, .75, 2],
                    supply=rng.random(shape), drain=rng.random(shape))
    return data


def _check(actual, expected, data):
    assert actual._fields == expected._fields == BINDING.writes
    assert actual.valid.dtype == np.bool_
    np.testing.assert_array_equal(actual.valid, expected.valid)
    slots = np.broadcast_to(data['faces'], (*expected.water.shape, 3))
    batch = np.arange(len(slots))[:, None, None]
    if 'face_id' in data:
        slots = data['current_faces'][batch[:, :, 0], np.argsort(data['face_id'])]
    terms = np.zeros_like(expected.node_force, dtype=float)
    np.add.at(terms, (batch, slots), abs(expected.face_force.astype(float)))
    ratios = {}
    for name in BINDING.writes[:-1]:
        value, ref = getattr(actual, name), getattr(expected, name)
        assert value.shape == ref.shape and value.dtype == ref.dtype == np.float32
        scale = terms if name in ('node_force', 'reaction') else abs(ref.astype(float))
        error = abs(value.astype(float) - ref)
        ratios[name] = float(np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)), initial=0))
        assert ratios[name] <= 1., (name, ratios[name])
        if name in ('stretch', 'reference_metric', 'strain', 'stress', 'energy', 'face_force'):
            np.testing.assert_array_equal(value[~expected.valid], 0.)
    np.testing.assert_array_equal(actual.transfer[expected.transfer == 0], 0.)
    np.testing.assert_array_equal(actual.reaction, np.where(data['fixed'][..., None], -actual.node_force, 0.))
    assert np.all((actual.water >= 0) & (actual.water <= data['capacity']))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('shared', 7), ('limits', 1), ('recycle', 1), ('sealed', 7), ('slots', 7),
    ('invalid', 7), ('cycle', 7), ('isolated', 1), ('tail', 129),
])
def test_transport(level, case, count, tmp_path):
    from neuron_sim.cloth.thermal.cloth_moisture_transport import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    data = _inputs(case, count)
    assert kernel.BINDING is BINDING
    program = kernel.build(data['faces'], data['position'].shape[1])
    assert program.sbuf_peak <= CAPACITY
    launches = 0

    def compiled(self, *args):
        nonlocal launches
        launches += 1
        folder = tmp_path / str(launches)
        folder.mkdir()
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, outputs = compile_trn2(self.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and np.isin(outputs[-1], (0, 1)).all()
        return outputs

    frames = 3 if case == 'cycle' else 1
    for frame in range(frames):
        if frame:
            data['position'][:, 1, 0] += .125
            data['conductance'] = [1., .125, .75] if frame == 1 else [.125, 0., 1.5]
            data['supply'], data['drain'] = (.25, 1.) if frame == 1 else (1., .125)
        before = data['water'].copy()
        expected = numpy_ref(**data)
        with patch.object(kernel, 'build', return_value=program):
            with simulator_only() if level == 'nki' else patch.object(Kernel, 'simulate_batch', compiled):
                actual = kernel.cloth_moisture_transport(**data)
        np.testing.assert_array_equal(data['water'], before)
        _check(actual, expected, data)
        data['water'] = actual.water
        if case == 'limits':
            np.testing.assert_allclose(actual.transfer, [[.125, .25, 0]], rtol=16 * np.finfo(np.float32).eps, atol=0)
        if case == 'sealed':
            np.testing.assert_array_equal(actual.water, before)
        if case == 'slots':
            assert np.any(actual.transfer[:, 0]) and np.any(actual.node_force[:, 6])
        if case == 'invalid':
            np.testing.assert_array_equal(actual.water[:, [1, 3]], before[:, [1, 3]])
    if level == 'trn2':
        assert launches == frames * ((count + 127) // 128)

"""Compare both device snapshots and every dynamics field with the reference."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import layout
from neuron_sim.fem.core.fem_batch_state import reference as batch
from neuron_sim.fem.core.fem_batch_state import reference as numpy_ref
from neuron_sim.fem.material.fem_plasticity.reference import fem_plasticity
from neuron_sim.fem.material.fem_viscoelastic.reference import fem_viscoelastic
from neuron_sim.types import Binding, Data
from tests.support import compiled as compiled_support

REFERENCE_NODES = ('node_id', 'source_id', 'reference', 'fixed', 'inv_mass', 'position', 'velocity', 'temperature')
HISTORY = ('history', 'plastic_strain', 'equivalent_plastic_strain')
ELEMENTS = ('element_id', 'material_id', 'plastic', 'parameters', *HISTORY)
MOTION = ('position', 'velocity', 'temperature')


def _sample(dtype, count):
    data = batch.make_state(count, 5, 2, dtype)
    rows = np.arange(count)
    data.env_id[:] = 23 + 11 * rows
    data.source_id[:] = data.node_id[:] = [71, 8, 42, 105, 19]
    data.reference[:] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]]
    data.tets[:] = [[0, 1, 2, 3], [0, 2, 1, 4]]
    data.element_id[:] = [30, 14]
    data.material_id[:] = [12, 17]
    data.plastic[:, 1] = True
    data.parameters[:] = [[2, 3, 1, 4, .5], [6, 5, .05, .2, 0]]
    data.fixed[:, 1] = True
    data.inv_mass[:] = [1, 0, 2, .5, 1]
    data.position[:] = data.reference * [1.125, .875, 1.25] + rows[:, None, None] / 512
    data.velocity[:] = (rows[:, None, None] + np.arange(15).reshape(5, 3)) / 1024
    data.temperature[:] = 273 + rows[:, None] * 10 + np.arange(5)
    scale = (rows[:, None] * 2 + [1, 2]) / 4096
    data.history[:] = scale[..., None, None] * np.diag([1, 2, 3])
    data.plastic_strain[:] = scale[..., None, None] * np.diag([2, -1, -1])
    data.equivalent_plastic_strain[:] = 3 * scale
    return data


def _reference_target(data, reorder='both'):
    count, width = data.node_id.shape
    result = batch.make_state(count, width, data.element_id.shape[1], data.dtype)
    for dst, src in enumerate(reversed(range(count))):
        result.env_id[dst] = data.env_id[src]
        nodes = np.arange(width)
        elements = np.arange(data.element_id.shape[1])
        if reorder != 'elements':
            nodes = np.roll(nodes, 1 + dst % 3)
        if reorder != 'nodes':
            elements = elements[::-1]
        for name in REFERENCE_NODES:
            if name not in MOTION:
                getattr(result, name)[dst] = getattr(data, name)[src, nodes]
        for name in ELEMENTS:
            if name not in HISTORY:
                getattr(result, name)[dst] = getattr(data, name)[src, elements]
        result.tets[dst] = np.argsort(nodes)[data.tets[src, elements]]
    return result


def _check_identity(actual, saved):
    for names, axis in ((MOTION, 'node_id'), (HISTORY, 'element_id')):
        lookup = {(env, key): (row, slot) for row, env in enumerate(saved.env_id)
                  for slot, key in enumerate(getattr(saved, axis)[row]) if key >= 0}
        for row, env in enumerate(actual.env_id):
            for slot, key in enumerate(getattr(actual, axis)[row]):
                if key >= 0:
                    for name in names:
                        equal(getattr(actual, name)[row, slot], getattr(saved, name)[lookup[env, key]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_extension(dtype):
    data = _sample(dtype, 1)
    names = {field.name for field in batch.FIELDS}
    assert names == {'env_id', 'tets', *REFERENCE_NODES, *ELEMENTS}
    assert isinstance(batch.BINDING, Binding) and isinstance(data, Data)
    assert set(batch.BINDING.reads) == set(batch.BINDING.writes) == names
    assert batch not in layout.extensions()
    for name in names:
        array = getattr(data, name)
        assert array.shape[0] == 1
        if array.dtype.kind == 'f':
            assert array.dtype == dtype


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('reorder', ['nodes', 'elements', 'both'])
def test_identity(dtype, count, reorder):
    saved = _sample(dtype, count)
    target = _reference_target(saved, reorder)
    result = batch.restore(saved, target)
    _check_identity(result, saved)
    for name in batch.BINDING.writes:
        value = getattr(result, name)
        assert not np.shares_memory(value, getattr(saved, name))
        assert not np.shares_memory(value, getattr(target, name))
        if name not in MOTION + HISTORY:
            equal(value, getattr(target, name))


def _advance_reference(data, dt):
    reference = data.reference[0]
    cells = data.tets[0]
    visco = fem_viscoelastic(reference, cells[:1], data.position, data.history[:, :1], *data.parameters[0, :1].T, dt)
    plastic = fem_plasticity(reference, cells[1:], data.position - reference, *data.parameters[0, 1:, :4].T,
                             data.plastic_strain[:, 1:], data.equivalent_plastic_strain[:, 1:])
    data.history[:, :1] = visco.history
    data.plastic_strain[:, 1:] = plastic.plastic_strain
    data.equivalent_plastic_strain[:, 1:] = plastic.equivalent_plastic_strain
    local = np.concatenate((visco.element_force, plastic.element_force), axis=1)
    nodal = np.zeros_like(data.position)
    for elem, corners in enumerate(cells):
        for corner, node in enumerate(corners):
            nodal[:, node] += local[:, elem, corner]
    for node in range(len(reference)):
        if not data.fixed[0, node]:
            data.velocity[:, node] += dt * (data.inv_mass[:, node, None] * nodal[:, node])
            data.position[:, node] += dt * data.velocity[:, node]
    return np.concatenate((visco.first_piola, plastic.stress), axis=1), local, nodal


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_steps(dtype, count):
    saved = _sample(dtype, count)
    state = batch.restore(saved, _reference_target(saved))
    expected = _sample(dtype, count)
    dt = dtype(1 / 64)
    for _ in range(2):
        stress, local, nodal = _advance_reference(expected, dt)
        response = batch.step(state, dt)
        equal(response.stress, stress[::-1, ::-1])
        equal(response.element_force, local[::-1, ::-1])
        for dst, ids in enumerate(state.node_id):
            equal(response.nodal_force[dst], nodal[count - 1 - dst, [list(saved.node_id[0]).index(key) for key in ids]])
        _check_identity(response.state, expected)
        equal(response.state.position[state.fixed], state.position[state.fixed])
        equal(response.state.velocity[state.fixed], state.velocity[state.fixed])
        state = response.state


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_instantaneous_branch_force(dtype):
    data = _sample(dtype, 1)
    data.element_id[0, 1] = -1
    data.tets[0, 1] = -1
    data.position[:] = data.reference
    data.parameters[0, 0] = [0, 0, 0, 3, 1]
    data.history[0, 0] = np.diag([1, 0, 0])
    response = batch.step(batch.restore(data, data), 0)
    equal(response.stress[0, 0], np.diag([-6, 0, 0]))
    equal(response.nodal_force[0], [[-1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    equal(response.element_force[0, 1], 0)
    equal(response.state.position, data.position)
    equal(response.state.history, data.history)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('change', ['material_id', 'parameters', 'plastic', 'element_id', 'reference', 'corners'])
def test_incompatible(dtype, change):
    saved = _sample(dtype, 1)
    target = _sample(dtype, 1)
    if change == 'corners':
        target.tets[0, 0, :2] = [1, 0]
    elif change == 'reference':
        target.reference[0, 3, 2] += 1
    elif change == 'plastic':
        target.plastic[0, 0] = True
    else:
        getattr(target, change)[0, 0] += 1
    result = batch.restore(saved, target)
    for name in HISTORY:
        equal(getattr(result, name)[0, 0], 0)
        equal(getattr(result, name)[0, 1], getattr(saved, name)[0, 1])
    equal(result.temperature, saved.temperature)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reset_and_new_boundary(dtype):
    saved = _sample(dtype, 7)
    target = _reference_target(saved)
    target.env_id[2] = 999
    target.temperature.fill(101)
    target.history.fill(2)
    target.fixed[1, 0] = True
    target.position[1, 0] = [4, 5, 6]
    reset = np.arange(7) % 3 == 0
    result = batch.restore(saved, target, reset)
    for name in batch.BINDING.writes:
        equal(getattr(result, name)[[0, 2, 3, 6]], getattr(target, name)[[0, 2, 3, 6]])
    equal(result.position[1, 0], [4, 5, 6])
    equal(result.velocity[1, 0], 0)
    equal(result.temperature[1], np.roll(saved.temperature[5], 2))
    equal(result.history[4], saved.history[2, ::-1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('width', [0, 3])
def test_empty(dtype, width):
    data = batch.make_state(7, width, 0, dtype)
    data.env_id[:] = np.arange(7)
    data.node_id[:] = data.source_id[:] = np.arange(width)
    data.velocity.fill(2)
    data.temperature.fill(333)
    result = batch.step(batch.restore(data, _reference_target(data)), .5)
    equal(result.nodal_force, 0)
    equal(result.state.position, 1)
    equal(result.state.temperature, 333)
    assert result.element_force.shape == (7, 0, 4, 3)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('field,index,value', [
    ('env_id', (), 23), ('node_id', (2,), 71), ('element_id', (1,), 30), ('source_id', (1,), 999),
    ('tets', (0, 1), -1), ('tets', (1, 2), 5), ('tets', (0, 1), 0), ('parameters', (0, 4), 0),
])
def test_atomic_rejection(dtype, field, index, value):
    saved = _sample(dtype, 7)
    target = _sample(dtype, 7)
    target.temperature.fill(-3)
    getattr(target, field)[(-1, *index)] = value
    snapshot = [(array, array.copy()) for data in (saved, target) for array in vars(data).values()
                if isinstance(array, np.ndarray)]
    with pytest.raises(ValueError):
        batch.restore(saved, target)
    with pytest.raises(ValueError):
        batch.restore(target, saved)
    for array, original in snapshot:
        equal(array, original)


KERNEL_NODES = ('node_id', 'source_id', 'reference', 'fixed', 'inv_mass', 'position', 'velocity', 'temperature')
CELLS = ('element_id', 'material_id', 'plastic', 'parameters', 'history', 'plastic_strain',
         'equivalent_plastic_strain')


def _saved(count):
    state = numpy_ref.make_state(count, 6, 2, np.float32)
    rows = np.arange(count)
    state.env_id[:] = 2**52 + rows
    state.node_id[:, :5] = 2**41 + np.arange(5)
    state.source_id[:] = state.node_id
    state.reference[:, :5] = [[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, 0, 1], [0, .25, -2]]
    state.tets[:] = [[0, 1, 2, 3], [0, 1, 2, 4]]
    state.element_id[:] = [2**44, 2**44 + 1]
    state.material_id[:] = [31, 32]
    state.plastic[:, 1] = True
    state.parameters[:] = [[1, 2, .75, 1.25, .5], [2, 1.5, .05, .2, 0]]
    state.inv_mass[:] = [1, 0, .75, 1.5, .25, 0]
    state.fixed[:, 1] = True
    state.position[:] = state.reference @ np.array([[1.125, 0, .0625], [.125, .875, 0], [0, 0, 1.25]])
    state.position[:] += rows[:, None, None] / 512
    state.velocity[:] = (np.arange(18).reshape(6, 3) + rows[:, None, None]) / 2048
    state.temperature[:] = 200 + rows[:, None] * 10 + np.arange(6)
    scale = (1 + rows[:, None] + [0, 2]) / 8192
    state.history[:] = scale[..., None, None] * np.diag([2, 3, 4])
    state.plastic_strain[:] = scale[..., None, None] * np.diag([2, -1, -1])
    state.equivalent_plastic_strain[:] = scale * 4
    return state


def _kernel_target(saved):
    result = numpy_ref.make_state(saved.nenv, 6, 2, np.float32)
    for dst, src in enumerate(reversed(range(saved.nenv))):
        order = np.roll(np.arange(5), 1 + dst % 3)
        elements = [1, 0] if dst % 2 == 0 else [0, 1]
        result.env_id[dst] = saved.env_id[src]
        for name in KERNEL_NODES[:5]:
            getattr(result, name)[dst, :5] = getattr(saved, name)[src, order]
        for name in CELLS[:4]:
            getattr(result, name)[dst] = getattr(saved, name)[src, elements]
        result.tets[dst] = np.argsort(order)[saved.tets[src, elements]]
    result.position[:] = result.reference * [1, 1.125, 1]
    result.velocity[:] = -.125
    result.temperature[:] = 50
    result.history[:] = np.eye(3) / 32
    result.plastic_strain[:] = np.diag([1, -1, 0]) / 64
    result.equivalent_plastic_strain[:] = .125
    return result


def _split(state, identity):
    rows = np.arange(state.nenv)
    slot = state.tets[:, 0, 0].copy()
    state.node_id[:, 5] = identity
    for name in ('source_id', 'reference', 'inv_mass'):
        getattr(state, name)[:, 5] = getattr(state, name)[rows, slot]
    state.tets[:, 0, 0] = 5


@pytest.fixture(scope='module')
def program():
    from neuron_sim.fem.core.fem_batch_state import kernel

    assert kernel.BINDING == numpy_ref.BINDING
    return kernel.build(_saved(7))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        from tests.support.kernel_contract_checks import simulator_only

        def simulate(program, *args):
            with simulator_only():
                return program.run(*args)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    tools = compiled_support.namespace()

    def compiled(program, *args):
        def launch(*inputs):
            folder = tmp_path / str(len(list(tmp_path.iterdir())))
            folder.mkdir()
            path, outputs = tools['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(path).stat().st_size
            assert size > 0
            return outputs

        return program.run(*args, launch=launch)

    return compiled


def _check(actual, expected, name, exact=False, scale=None, rounds=1):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    if exact or expected.dtype != np.float32:
        np.testing.assert_array_equal(actual.view(np.uint32) if actual.dtype == np.float32 else actual,
                                      expected.view(np.uint32) if expected.dtype == np.float32 else expected)
        return
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    error = np.abs(actual.astype(np.float64) - expected)
    if scale is None:
        scale = np.abs(expected.astype(np.float64))
    ratio = error / (16 * np.finfo(np.float32).eps * rounds * (1 + scale))
    assert ratio.max() <= 1, name


def _compare(actual, expected, rounds=1):
    restored, step = actual
    initial, reference = expected
    for name in numpy_ref.BINDING.writes:
        _check(getattr(restored, name), getattr(initial, name), name, True)
        _check(getattr(step.state, name), getattr(reference.state, name), name,
               name not in ('position', 'velocity', *CELLS[4:]))
    for name in ('position', 'velocity'):
        locked = initial.fixed | (initial.node_id < 0)
        _check(getattr(step.state, name)[locked], getattr(initial, name)[locked], name, True)
    for name in CELLS[4:]:
        inactive = (initial.element_id < 0) | (initial.plastic == (name == 'history'))
        _check(getattr(step.state, name)[inactive], getattr(initial, name)[inactive], name, True)
    for name in ('stress', 'element_force'):
        _check(getattr(step, name), getattr(reference, name), name)
    scale = np.zeros_like(reference.nodal_force, dtype=np.float64)
    rows, cells = np.nonzero(initial.element_id >= 0)
    np.add.at(scale, (rows[:, None], initial.tets[rows, cells]), np.abs(reference.element_force[rows, cells]))
    _check(step.nodal_force, reference.nodal_force, 'nodal_force', scale=scale, rounds=rounds)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['single', 'slots', 'material', 'type', 'split', 'repeat_split', 'reset',
                                  'fixed', 'ancestry', 'replace', 'two_frames', 'tail129'])
def test_commit(program, advance, case):
    from neuron_sim.fem.core.fem_batch_state import kernel

    count = {'single': 1, 'tail129': 129}.get(case, 7)
    saved = _saved(count)
    if case == 'tail129':
        program = kernel.build(saved)
    target = _kernel_target(saved)
    reset = np.zeros(count, bool)
    if case == 'material':
        target.material_id[::2, 0] += 1
        target.parameters[1::2, 1, 0] += .125
    elif case == 'type':
        saved.parameters[..., 4] = .25
        target.plastic[:] = ~target.plastic
        target.parameters[..., 4] = .25
    elif case == 'split':
        _split(target, 500)
    elif case == 'repeat_split':
        _split(saved, 500)
        saved.position[:, 5] += .0625
        saved.temperature[:, 5] = 999
        target = saved.replace(node_id=saved.node_id.copy())
        target.node_id[:, 5] = 501
        target = target.replace(position=target.reference.copy(), temperature=np.zeros_like(target.temperature))
    elif case in ('reset', 'tail129'):
        reset[1::3] = True
        target.env_id[2] = 17
    elif case == 'fixed':
        target.fixed[:, :3] = True
        target.fixed[:, 3:] = False
    elif case == 'ancestry':
        target.tets[::2, 0, :2] = target.tets[::2, 0, 1::-1]
        target.reference[1::2, 1, 0] += .125
    elif case == 'replace':
        target.element_id[:, 0] += 100
        target.node_id[:, 2] += 100
        target.source_id[:, 2] = target.node_id[:, 2]
        target.element_id[::2, 1] = -1
        target.tets[::2, 1] = -1
    dt = np.float32(0 if case == 'single' else .03125)
    restored = numpy_ref.restore(saved, target, reset)
    expected = numpy_ref.step(restored, dt)
    actual = advance(program, saved, target, dt, reset)
    _compare(actual, (restored, expected))
    if dt == 0:
        for name in ('position', 'velocity'):
            _check(getattr(actual[1].state, name), getattr(restored, name), name, True)
    for name in numpy_ref.BINDING.writes:
        for state in (actual[0], actual[1].state):
            for source in (saved, target):
                assert not np.shares_memory(getattr(state, name), getattr(source, name))
    if case == 'two_frames':
        second = _kernel_target(expected.state)
        second.fixed[:, 0] = True
        second.position[:, 0, 2] += .125
        carried = numpy_ref.restore(expected.state, second)
        next_frame = advance(program, actual[1].state, second, dt)
        _compare(next_frame, (numpy_ref.restore(actual[1].state, second), numpy_ref.step(carried, dt)), rounds=2)

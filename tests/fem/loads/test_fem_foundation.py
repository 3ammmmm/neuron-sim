"""Reference-area integration and two-sided work of FEM foundations.

Float32 boundary loads in the NKI simulator and trn2 compiler simulation.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.fem.loads.fem_foundation.reference import fem_foundation
from neuron_sim.fem.loads.fem_foundation.reference import fem_foundation as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _patch(dtype, nenv=1):
    reference = np.array([[0, 0, 0], [3, 0, 0], [0, 2, 0], [3, 0, 4], [0, 0, 5]], dtype=dtype)
    triangles = np.array([[0, 1, 2], [3, 1, 0]])
    faces = triangles.repeat(3, axis=0)
    weights = np.tile((1 - np.eye(3, dtype=dtype)) / 2, (2, 1))
    midpoints = np.array([[1.5, 1, 0], [0, 1, 0], [1.5, 0, 0],
                          [1.5, 0, 0], [1.5, 0, 2], [3, 0, 2]], dtype=dtype)
    rng = np.random.default_rng(2801)
    motion = rng.integers(-8, 9, (2, nenv, 5, 3)).astype(dtype) / 4
    shift, speed = rng.integers(-4, 5, (2, nenv, 1, 3)).astype(dtype) / 4
    return dict(faces=faces, weights=weights, area=[1, 1, 1, 2, 2, 2], position=reference + motion[0],
                velocity=motion[1], support_reference=midpoints, support_displacement=shift,
                support_velocity=speed, stiffness=[2, 3, 5], damping=[4, 1, 2])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_consistent_area_integral(dtype, nenv):
    data = _patch(dtype, nenv)
    result = fem_foundation(**data)
    assert all(field.dtype == dtype for field in result)
    reference = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [3, 0, 4], [0, 0, 5]]
    offset = data['position'].astype(float) - reference - data['support_displacement']
    rate = data['velocity'].astype(float) - data['support_velocity']
    mass = np.zeros((5, 5))
    for nodes, area in (([0, 1, 2], 3), ([0, 1, 3], 6)):
        mass[np.ix_(nodes, nodes)] += area / 12 * (1 + np.eye(3))
    elastic = mass @ offset * [2, 3, 5]
    viscous = mass @ rate * [4, 1, 2]
    assert_array_equal(result.external_force, -elastic - viscous)
    assert_array_equal(result.elastic_energy, (elastic * offset).sum((1, 2)) / 2)
    assert_array_equal(result.dissipation, (viscous * rate).sum((1, 2)))
    assert_array_equal(result.support_reaction.sum(axis=1), (elastic + viscous).sum(axis=1))
    assert_array_equal(result.external_force.sum(axis=1) + result.support_reaction.sum(axis=1), 0)
    assert_array_equal(result.external_force[:, 4], 0)


def test_energy_gradient_and_moving_support_work(dtype):
    data = _patch(dtype, 7)
    result = fem_foundation(**data)
    conservative = fem_foundation(**{**data, 'damping': 0})
    for node, axis in np.ndindex(5, 3):
        step = np.zeros_like(data['position'])
        step[:, node, axis] = 0.5
        plus = fem_foundation(**{**data, 'position': data['position'] + step})
        minus = fem_foundation(**{**data, 'position': data['position'] - step})
        assert_array_equal(minus.elastic_energy - plus.elastic_energy, conservative.external_force[:, node, axis])

    def energy(time):
        moved = dict(data, position=data['position'] + time * data['velocity'],
                     support_displacement=data['support_displacement'] + time * data['support_velocity'])
        return fem_foundation(**moved).elastic_energy

    power = (result.external_force * data['velocity']).sum((1, 2))
    power += (result.support_reaction * data['support_velocity']).sum((1, 2))
    assert_array_equal(power + energy(0.5) - energy(-0.5), -result.dissipation)


def test_pointwise_moving_dashpot(dtype):
    position = np.array([[[2, 4, 6], [0, 2, 4], [3, 1, 2]]], dtype=dtype)
    velocity = np.array([[[0, 1, 4], [2, 1, 0], [1, 3, 2]]], dtype=dtype)
    args = (np.array([[2, 0, 1]]), [[0.5, 0.25, 0.25]], [3], position, velocity,
            [1, 1, 2], [1, 0, -1])
    result = fem_foundation(*args, [3, 1, -1], 0, [2, 3, 4])
    assert_array_equal(result.displacement, [[[0, 1, 2.5]]])
    assert_array_equal(result.relative_velocity, [[[-2, 1, 3]]])
    assert_array_equal(result.traction, [[[4, -3, -12]]])
    assert_array_equal(result.support_reaction, [[[-12, 9, 36]]])
    assert_array_equal(result.external_force, [[[3, -2.25, -9], [3, -2.25, -9], [6, -4.5, -18]]])
    assert_array_equal(result.elastic_energy, [0])
    assert_array_equal(result.dissipation, [141])
    stationary = fem_foundation(*args, 0, 0, [2, 3, 4])
    assert_array_equal(stationary.traction, [[[-2, -6, -8]]])


def test_sliding_and_pointwise_coefficients(dtype):
    data = _patch(dtype)
    data.update(position=np.zeros_like(data['position']), velocity=np.zeros_like(data['velocity']),
                support_reference=0, support_displacement=[4, 5, 2], support_velocity=[1, 2, -3],
                stiffness=[[0, 0, 5]] * 3 + [[0, 0, 0]] * 3, damping=[0, 0, 2])
    result = fem_foundation(**data)
    assert_array_equal(result.traction, [[[0, 0, 4]] * 3 + [[0, 0, -6]] * 3])
    assert_array_equal(result.external_force[0, :, 2], [-8, -8, 4, -12, 0])
    assert_array_equal(result.elastic_energy, [30])
    assert_array_equal(result.dissipation, [162])


def test_fractional_area_and_environment_coefficients(dtype, record_property):
    data = _patch(dtype, 7)
    weights = np.array([[0.2, 0.3, 0.5]], dtype=dtype)
    area = dtype(1.7)
    stiffness = np.linspace(0.1, 2.3, 21, dtype=dtype).reshape(7, 1, 3)
    damping = dtype(0.6)
    data.update(faces=data['faces'][:1], weights=weights, area=area, support_reference=[1, 1, 0],
                stiffness=stiffness, damping=damping)
    result = fem_foundation(**data)
    basis = np.array([*weights[0], 0, 0], dtype=float)
    offset = basis @ data['position'] - [1, 1, 0] - data['support_displacement'][:, 0]
    rate = basis @ data['velocity'] - data['support_velocity'][:, 0]
    spring = stiffness[:, 0] * offset
    drag = damping * rate
    reaction = float(area) * (spring + drag)
    expected = (offset[:, None], rate[:, None], -(spring + drag)[:, None],
                -basis[None, :, None] * reaction[:, None], reaction[:, None],
                float(area) / 2 * (spring * offset).sum(axis=1), float(area) * (drag * rate).sum(axis=1))
    ratios = []
    for actual, reference in zip(result, expected, strict=True):
        assert actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
        ratio = np.max(np.abs(actual.astype(float) - reference) / bound)
        assert ratio <= 1
        ratios.append(ratio)
    record_property('max_error_ratio', float(max(ratios)))


@pytest.mark.parametrize('mode', ['comoving', 'disabled', 'empty', 'zero_area'])
def test_zero_response(dtype, mode):
    data = _patch(dtype, 7)
    if mode == 'comoving':
        data.update(position=np.zeros_like(data['position']) + data['support_displacement'], support_reference=0,
                    velocity=np.zeros_like(data['velocity']) + data['support_velocity'])
    elif mode == 'disabled':
        data.update(stiffness=0, damping=0)
    elif mode == 'empty':
        for name in ('faces', 'weights', 'area', 'support_reference'):
            data[name] = data[name][:0]
    else:
        data.update(area=0)
    result = fem_foundation(**data)
    assert result.support_reaction.shape == (7, len(data['faces']), 3)
    if mode != 'zero_area':
        assert_array_equal(result.traction, 0)
    for field in (result.support_reaction, result.external_force, result.elastic_energy, result.dissipation):
        assert_array_equal(field, 0)


FACES = np.array([[2, 0, 1], [2, 0, 1], [1, 3, 2]])
WEIGHTS = np.array([[.2, .3, .5], [.75, .25, 0], [.125, .25, .625]], np.float32)
AREA = np.array([1.7, .5, 2.25], np.float32)


def _state(nenv):
    rng = np.random.default_rng(128)

    def motion(rows):
        return rng.standard_normal((nenv, rows, 3), dtype=np.float32)

    return dict(position=motion(5), velocity=motion(5), support_reference=motion(3)[0],
                support_displacement=motion(3), support_velocity=motion(3),
                stiffness=rng.random((nenv, 1, 3), dtype=np.float32) * 4, damping=[1.25, 2.5, .5])


def _check(actual, expected):
    ratios = {}
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32, name
        for predicate in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(predicate(got), predicate(ref), err_msg=name)
        finite = np.isfinite(ref)
        values = ref[finite].astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(values) + 1)
        ratios[name] = float(np.max(np.abs(got[finite] - values) / bound, initial=0))
        assert ratios[name] <= 1, (name, ratios[name])
        np.testing.assert_array_equal(got[ref == 0], 0, err_msg=name)


def _compiled(program, state, compiler, folder):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    data = program.frame(**state)
    batches = []
    for index, args in enumerate(program.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](
            program.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True,
        )
        size = Path(neff).stat().st_size
        counts = compiler['instruction_counts'](artifacts)
        assert size > 0 and counts['MEMSET'] > 0
        if not program.empty_boundary:
            assert counts['TENSOR_TENSOR'] > 0 and counts['TENSOR_REDUCE'] > 0
        batches.append(outputs)
    width = 128 * program.G
    assert len(batches) == (data.nenv + width - 1) // width
    fields = []
    for chunks in zip(*batches, strict=True):
        assert all(tile.shape[:2] == (128, program.G) for tile in chunks)
        tail = chunks[0].shape[2:]
        shape = () if tail == (1, 1) else tail
        fields.append(np.concatenate(chunks).reshape(len(batches) * width, *shape)[:data.nenv])
    return program.trim_boundary(fem.FemFoundation(*fields))


@pytest.fixture(params=['nki', 'compiled'])
def evaluate(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'compiled':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled.namespace()

    def run(program, state, geometry=(FACES, WEIGHTS, AREA), frame=0):
        expected = numpy_ref(*geometry, **state)
        assert program.writes == expected._fields
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        assert program.instructions['DMA'] == 15 and program.instructions['Vector'] > 0
        if request.param == 'nki':
            with simulator_only():
                actual = program.run(**state)
        else:
            actual = _compiled(program, state, compiler, tmp_path / str(frame))
        _check(actual, expected)
        return actual

    return run


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_shared_nodes(evaluate, nenv, group):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    state = _state(nenv)
    result = evaluate(fem.build(FACES, WEIGHTS, AREA, 5, G=group), state)
    np.testing.assert_array_equal(result.external_force[:, 4], 0)
    assert (result.elastic_energy > 0).all() and (result.dissipation > 0).all()


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('mode', ['slide', 'dashpot', 'spring', 'zero_area', 'comoving'])
def test_release(evaluate, mode):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    state = _state(7)
    area = AREA
    if mode == 'slide':
        state['stiffness'][:, :, 1] = 0
        state['damping'][1] = 0
    elif mode == 'dashpot':
        state['stiffness'] = 0
    elif mode == 'spring':
        state['damping'] = 0
    elif mode == 'zero_area':
        area = 0
    else:
        state['position'][:] = [2, 4, -1]
        state['velocity'][:] = [-2, 1, 4]
        state.update(support_reference=1, support_displacement=[1, 3, -2], support_velocity=[-2, 1, 4])
    geometry = FACES, WEIGHTS, area
    result = evaluate(fem.build(*geometry, 5), state, geometry)
    if mode == 'slide':
        np.testing.assert_array_equal(result.external_force[:, :, 1], 0)
    elif mode == 'dashpot':
        assert (result.dissipation > 0).all()
    elif mode == 'spring':
        assert (result.elastic_energy > 0).all()
    else:
        np.testing.assert_array_equal(result.external_force, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_boundary(evaluate):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    geometry = FACES[:0], WEIGHTS[:0], AREA[:0]
    state = _state(7)
    state.update(support_reference=0, support_displacement=0, support_velocity=0)
    result = evaluate(fem.build(*geometry, 5), state, geometry)
    assert result.traction.shape == (7, 0, 3)
    np.testing.assert_array_equal(result.external_force, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_one_point(evaluate):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    geometry = FACES[:1], [[.5, .25, .25]], 2
    state = _state(1)
    state['position'][:] = 0
    state['velocity'][:] = 0
    state.update(support_reference=0, support_displacement=[2, 0, -1], support_velocity=[0, 3, 2],
                 stiffness=[1, 0, 2], damping=[0, 2, 1])
    result = evaluate(fem.build(*geometry, 5), state, geometry)
    np.testing.assert_array_equal(result.traction, [[[2, 6, 0]]])
    np.testing.assert_array_equal(result.external_force[0, 2], [2, 6, 0])
    np.testing.assert_array_equal(result.support_reaction, [[[-4, -12, 0]]])
    np.testing.assert_array_equal(result.elastic_energy, [6])
    np.testing.assert_array_equal(result.dissipation, [44])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('change', ['support_displacement', 'support_velocity', 'position', 'velocity', 'disable'])
def test_new_frame(evaluate, change):
    from neuron_sim.fem.loads.fem_foundation import kernel as fem

    program = fem.build(FACES, WEIGHTS, AREA, 5)
    state = _state(129 if change == 'support_velocity' else 7)
    before = evaluate(program, state)
    if change == 'disable':
        state.update(stiffness=0, damping=0)
    else:
        index = 2 if change in ('position', 'velocity') else 1
        state[change][-1, index] += [2, -3, 4]
    after = evaluate(program, state, frame=1)
    if change == 'disable':
        np.testing.assert_array_equal(after.external_force, 0)
        np.testing.assert_array_equal(after.support_reaction, 0)
    else:
        for old, new in zip(before, after, strict=True):
            np.testing.assert_array_equal(old[:-1], new[:-1])
        assert np.all(before.support_reaction[-1, 1] != after.support_reaction[-1, 1])
    stale = after._replace(external_force=before.external_force)
    with pytest.raises(AssertionError, match='external_force'):
        _check(stale, numpy_ref(FACES, WEIGHTS, AREA, **state))

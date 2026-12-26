"""Exercise the same raw thermoelastic frames in NKI and trn2 instruction simulation."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_thermoelastic_work.reference import fem_thermoelastic_work
from neuron_sim.fem.thermal.fem_thermoelastic_work.reference import fem_thermoelastic_work as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    limit = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / limit
    assert ratio.max(initial=0) <= 1, ratio.max()


def single(dtype, motion, *, translation=0, alpha=1 / 64, dt=0.5):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype)
    current = reference[None] @ motion.swapaxes(-1, -2) + translation
    velocity = current - reference
    return fem_thermoelastic_work(
        reference, np.arange(4)[None], current, velocity, np.full(current.shape[:2], 256, dtype),
        256, alpha, 4, 2, 8, dt,
    )


def test_signed_exchange_and_feedback(dtype):
    scale = np.array([0.875, 1.125], dtype)
    result = single(dtype, scale[:, None, None] * np.eye(3, dtype=dtype))
    signs = np.array([1., -1.])
    np.testing.assert_array_equal(result.volumetric_rate[:, 0], -signs * 3 / 8)
    np.testing.assert_array_equal(result.reversible_power[:, 0], signs * 24)
    np.testing.assert_array_equal(result.element_heat[:, 0], signs * 12)
    np.testing.assert_array_equal(result.nodal_heat, np.repeat(signs[:, None] * 3, 4, axis=1))
    np.testing.assert_array_equal(result.nodal_capacity, 2)
    np.testing.assert_array_equal(result.temperature, np.repeat(256 + signs[:, None] * 1.5, 4, axis=1))
    identity = signs[:, None, None, None] * np.eye(3)
    np.testing.assert_array_equal(result.thermal_stress, -0.375 * identity)
    np.testing.assert_array_equal(result.stress, -2.375 * identity)
    normals = np.array([[-1, -0.5, -1/3], [1, 0, 0], [0, 0.5, 0], [0, 0, 1/3]])
    check(result.nodal_force, 2.375 * signs[:, None, None] * normals, dtype)


@pytest.mark.parametrize('mode', ['translation', 'spin', 'shear', 'deviatoric'])
def test_isochoric(dtype, mode):
    motion = np.eye(3, dtype=dtype)
    expected = np.zeros((3, 3))
    translation = np.array([2, -3, 1], dtype) if mode == 'translation' else 0
    if mode == 'deviatoric':
        motion[0, 0], motion[2, 2] = 1.125, 0.875
        expected[0, 0], expected[2, 2] = 0.5, -0.5
    elif mode in ('spin', 'shear'):
        motion[0, 1] = 0.125
        motion[1, 0] = -0.125 if mode == 'spin' else 0.125
        if mode == 'shear':
            expected[0, 1] = expected[1, 0] = 0.5
    result = single(dtype, motion[None], translation=translation)
    for field in (result.volumetric_rate, result.reversible_power, result.nodal_heat, result.thermal_stress):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, 256)
    np.testing.assert_array_equal(result.stress[0, 0], expected)
    if mode in ('translation', 'spin'):
        np.testing.assert_array_equal(result.nodal_force, 0)


@pytest.mark.parametrize(('alpha', 'dt', 'power'), [(0, 1, 0), (1/64, 0, -24), (-1/64, 0.5, 24)])
def test_material_and_step(dtype, alpha, dt, power):
    result = single(dtype, 1.125 * np.eye(3, dtype=dtype)[None], alpha=alpha, dt=dt)
    np.testing.assert_array_equal(result.reversible_power, power)
    np.testing.assert_array_equal(result.temperature, 256 + power * dt / 8)
    np.testing.assert_array_equal(result.stress[0, 0], (2 - 16 * alpha * power * dt / 8) * np.eye(3))


@pytest.mark.parametrize('empty', [False, True])
def test_static_free_expansion(dtype, empty):
    reference = np.vstack((np.zeros(3, dtype), np.eye(3, dtype=dtype)))
    tets = np.empty((0, 4), int) if empty else np.arange(4)[None]
    current = 1.0625 * reference[None]
    temperature = np.array([[254, 258, 262, 266]], dtype)
    result = fem_thermoelastic_work(
        reference, tets, current, np.zeros_like(current), temperature, 256, 1/64, 4, 2, 8, 1,
    )
    np.testing.assert_array_equal(result.temperature, temperature)
    np.testing.assert_array_equal(result.nodal_force, np.zeros_like(current))
    np.testing.assert_array_equal(result.stress, np.zeros((1, len(tets), 3, 3)))
    if empty:
        np.testing.assert_array_equal(result.nodal_capacity, 0)
    else:
        np.testing.assert_array_equal(result.thermal_stress[0, 0], -np.eye(3))


def analytic(reference, tets, current, velocity, temperature, materials, dt):
    count = len(tets)
    rate, power, heat = np.zeros((3, count))
    nodal_heat, capacity = np.zeros((2, len(reference)))
    thermal, stress = np.zeros((2, count, 3, 3))
    local = np.zeros((count, 4, 3))
    force = np.zeros_like(reference)
    geometry = []
    for elem, nodes in enumerate(tets):
        basis = np.column_stack((np.ones(4), reference[nodes]))
        volume = abs(np.linalg.det(basis)) / 6
        gradients = np.linalg.inv(basis)[1:].T
        geometry.append((volume, gradients))
        _, alpha, lam, mu, specific = materials[:, elem]
        rate[elem] = np.trace(np.linalg.solve(basis, velocity[nodes])[1:])
        bulk = lam + 2 * mu / 3
        power[elem] = -3 * bulk * alpha * np.mean(temperature[nodes]) * volume * rate[elem]
        heat[elem] = dt * power[elem]
        for node in nodes:
            capacity[node] += specific * volume / 4
            nodal_heat[node] += heat[elem] / 4
    updated = temperature.copy()
    used = capacity > 0
    updated[used] += nodal_heat[used] / capacity[used]
    for elem, nodes in enumerate(tets):
        volume, gradients = geometry[elem]
        baseline, alpha, lam, mu, _ = materials[:, elem]
        displacement = (current[nodes] - reference[nodes]).T @ gradients
        expansion = alpha * (updated[nodes].mean() - baseline) * np.eye(3)
        elastic = (displacement + displacement.T) / 2 - expansion
        thermal[elem] = -lam * np.trace(expansion) * np.eye(3) - 2 * mu * expansion
        stress[elem] = lam * np.trace(elastic) * np.eye(3) + 2 * mu * elastic
        for corner, node in enumerate(nodes):
            local[elem, corner] = -volume * gradients[corner] @ stress[elem]
            force[node] += local[elem, corner]
    return rate, power, heat, nodal_heat, capacity, updated, thermal, stress, local, force


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_face(dtype, nenv):
    reference = np.array([[1, 0, 1], [3, 1, 1], [1, 2, 1], [2, 1, 3], [0, 1, -3], [9, 9, 9]], dtype)
    tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
    rng = np.random.default_rng(54)
    shape = (nenv, *reference.shape)
    current = reference + rng.normal(0, 0.04, shape).astype(dtype)
    velocity = rng.normal(0, 0.25, shape).astype(dtype)
    temperature = rng.uniform(270, 330, shape[:2]).astype(dtype)
    materials = np.array([[291, 307], [0.00025, 0.0005], [4, 2], [1, 3], [1.5, 2.25]], dtype)
    dt = rng.uniform(0.1, 0.5, nenv).astype(dtype)
    original = temperature.copy()
    result = fem_thermoelastic_work(reference, tets, current, velocity, temperature, *materials, dt)
    np.testing.assert_array_equal(temperature, original)
    np.testing.assert_array_equal(result.temperature[:, -1], original[:, -1])
    for field in (result.nodal_capacity, result.nodal_heat, result.nodal_force):
        np.testing.assert_array_equal(field[:, -1], 0)
    expected = [analytic(reference.astype(float), tets, current[env].astype(float), velocity[env].astype(float),
                         original[env].astype(float), materials.astype(float), float(dt[env])) for env in range(nenv)]
    for actual, values in zip(result, zip(*expected, strict=True), strict=True):
        check(actual, np.stack(values), dtype)


def _frame(mode, nenv):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], np.float32)
    tets = np.arange(4)[None]
    current = np.broadcast_to(reference, (nenv, 4, 3)).copy()
    temperature = np.full((nenv, 4), 256, np.float32)
    velocity = current * (-0.125 if mode == 'compression' else 0.125)
    if mode == 'shear':
        velocity.fill(0)
        velocity[..., 0] = current[..., 1] / 8
        velocity[..., 1] = current[..., 0] / 8
    current += velocity * 0.5
    alpha = 0 if mode == 'disabled' else 1 / 64
    dt = 0 if mode == 'zero_step' else 0.5
    if mode == 'shared':
        reference = np.array([[1, 0, 1], [3, 1, 1], [1, 2, 1], [2, 1, 3], [0, 1, -3], [9, 9, 9]], np.float32)
        tets = np.array([[0, 1, 2, 3], [2, 0, 1, 4]])
        rng = np.random.default_rng(154)
        current = reference + rng.normal(0, 0.12, (nenv, 6, 3)).astype(np.float32)
        velocity = rng.normal(0, 0.4, current.shape).astype(np.float32)
        temperature = rng.uniform(270, 330, current.shape[:2]).astype(np.float32)
        temperature[0, -1] = -0.
        dt = np.linspace(0, 0.25, nenv, dtype=np.float32)
        materials = ([285, 300], [0.012, -0.007], [3, 5], [2, 1], [4, 7])
    else:
        materials = (256, alpha, 4, 2, 8)
    return reference, tets, current, velocity, temperature, *materials, dt


def _compiled(program, inputs, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled.namespace()
    data = program.frame(*inputs)
    batches = []
    rows = program.shapes[3][2]
    nodes = inputs[0].shape[1]
    tails = ((rows, 1),) * 3 + ((nodes, 1),) * 3 + ((rows, 9),) * 2 + ((rows, 12), (nodes, 3))
    for index, args in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](
            program.function, *args, artifacts_dir=str(folder), simulate_compiled=True,
        )
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size > 0 and counts['TENSOR_TENSOR'] > 0
        for tile, tail in zip(outputs, tails, strict=True):
            assert tile.shape == (128, 1, *tail) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    shapes = ((rows,),) * 3 + ((nodes,),) * 3 + ((rows, 3, 3),) * 2 + ((rows, 4, 3), (nodes, 3))
    return work.FemThermoelasticWork(*(
        np.concatenate(tiles)[:data.nenv].reshape(data.nenv, *tail)
        for tiles, tail in zip(zip(*batches, strict=True), shapes, strict=True)
    ))


def _check(actual, expected):
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work

    assert actual._fields == expected._fields == work.BINDING.writes
    peak = (0., '')
    for name, field, target in zip(expected._fields, actual, expected, strict=True):
        assert field.dtype == target.dtype == np.float32 and field.shape == target.shape
        reference = target.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(reference) + 1)
        ratio = np.abs(field - reference) / bound
        worst = ratio.max(initial=0.)
        assert worst <= 1, (name, worst, np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, (float(worst), name))
    return peak


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('mode', 'nenv'), [
    ('compression', 1), ('expansion', 7), ('shear', 7), ('disabled', 7), ('zero_step', 1), ('shared', 129),
])
def test_frame(level, mode, nenv, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work
    from neuron_sim.runtime.conv import CAPACITY

    reference, tets, *inputs = _frame(mode, nenv)
    original = [field.copy() for field in inputs[:3]]
    expected = numpy_ref(reference, tets, *inputs)
    program = work.build(reference, tets)
    assert 0 < program.sbuf_peak <= CAPACITY
    if level == 'nki':
        actual = program.run(*inputs)
    else:
        actual = _compiled(program, inputs, tmp_path, monkeypatch)
    _check(actual, expected)
    for field, saved in zip(inputs[:3], original, strict=True):
        np.testing.assert_array_equal(field, saved, strict=True)
    if mode in ('compression', 'expansion'):
        sign = 1 if mode == 'compression' else -1
        np.testing.assert_array_equal(actual.reversible_power, sign * 24)
        np.testing.assert_array_equal(actual.temperature, 256 + sign * 1.5)
        np.testing.assert_array_equal(actual.thermal_stress[..., 0, 0], -sign * 0.375)
    elif mode == 'shared':
        np.testing.assert_array_equal(actual.temperature[:, -1].view(np.uint32), inputs[2][:, -1].view(np.uint32))
        np.testing.assert_array_equal(actual.nodal_force[:, -1], 0)
        assert np.any(actual.nodal_heat[-1, :3] != 0)
    else:
        np.testing.assert_array_equal(actual.temperature, inputs[2])
        np.testing.assert_array_equal(actual.nodal_heat, 0)
        np.testing.assert_array_equal(actual.thermal_stress, 0)
        assert np.any(actual.nodal_force != 0)


@pytest.mark.simulator
def test_reuse_raw_frame():
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work

    reference, tets, *inputs = _frame('shared', 129)
    program = work.build(reference, tets, G=2)
    before = program.run(*inputs)
    _check(before, numpy_ref(reference, tets, *inputs))
    inputs[1][-1, 3, 2] += 2
    inputs[2][-1, 1] += 20
    after = program.run(*inputs)
    _check(after, numpy_ref(reference, tets, *inputs))
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
    assert before.volumetric_rate[-1, 0] != after.volumetric_rate[-1, 0]
    assert np.any(before.nodal_force[-1] != after.nodal_force[-1])


@pytest.mark.simulator
def test_empty_mesh():
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work

    reference, tets, *inputs = _frame('compression', 1)
    _check(work.fem_thermoelastic_work(reference, tets[:0], *inputs), numpy_ref(reference, tets[:0], *inputs))


@pytest.mark.simulator
@pytest.mark.parametrize(('index', 'value'), [(-1, -0.1), (-2, 0), (-5, np.inf)])
def test_invalid_material_or_step(index, value):
    from neuron_sim.fem.thermal.fem_thermoelastic_work import kernel as work

    reference, tets, *inputs = _frame('compression', 1)
    inputs[index] = value
    with pytest.raises(ValueError):
        work.build(reference, tets).run(*inputs)

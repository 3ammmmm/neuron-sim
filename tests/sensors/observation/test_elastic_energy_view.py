"""Independent analytical checks for the scalar elastic energy view.

Exercise the same physical batches in the NKI and trn2 compiler simulators.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.elastic_energy_view.reference import elastic_energy_view
from tests.support import compiled
from tests.support.chip_probe import resources

XML = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body><joint type="ball" stiffness="13"/><geom size=".1"/></body>
    <body><joint name="s" type="slide" springref=".5" stiffness="4" damping="2"/>
      <geom size=".1"/></body>
    <body><joint name="h" type="hinge" springref="-.25" stiffness="8"/>
      <geom size=".1"/></body>
  </worldbody>
  <tendon><fixed springlength="1 2" stiffness="6" damping="3">
    <joint joint="s" coef="2"/><joint joint="h" coef="-1"/>
  </fixed></tendon>
</mujoco>
"""


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _batch(dtype, nenv, xml=XML):
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    return model, data


def _exact(actual, expected):
    expected = np.asarray(expected, dtype=actual.dtype)
    np.testing.assert_array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(('side', 'stretch'), [
    (0, [-1, 0, 0, 0, 1, 2, 1, 0, 0, -1]),
    (1, [0, 0, 0, 0, 1, 2, 1, 0, 0, 0]),
    (-1, [-1, 0, 0, 0, 0, 0, 0, 0, 0, -1]),
])
def test_loading_unloading(dtype, side, stretch):
    model, data = _batch(dtype, 1)
    data.qpos[:, 4:] = [.5, -.25]
    data.qvel.fill(7)
    history = None
    loss = 0
    lengths = [0, 1, 1.5, 2, 3, 4, 3, 2, 1, 0]
    for index, (length, displacement) in enumerate(zip(lengths, stretch, strict=True)):
        data.ten_length[:] = length
        data.ten_velocity[:] = 2 if index < 6 else -2
        step = (index + 1) / 16
        result = elastic_energy_view(model, data, step, side=side, history=history)
        power = 12 if displacement else 0
        loss += step * power
        _exact(result.extension, [[0, 0, displacement]])
        _exact(result.elastic_force, [[0, 0, -6 * displacement]])
        _exact(result.energy, [[0, 0, 3 * displacement**2]])
        _exact(result.dissipation_rate, [[0, 0, power]])
        _exact(result.dissipated, [[0, 0, loss]])
        _exact(result.group_dissipated, [[loss]])
        history = result.dissipated


@pytest.mark.parametrize('direction', [-1, 1])
def test_energy_derivative(dtype, direction):
    model, data = _batch(dtype, 1)
    delta = 1 / 16

    def sample(offset):
        data.qpos[0, 4:] = [.5 + direction + offset, -.25 + direction + offset]
        data.ten_length[:] = 1.5 + direction + offset
        return elastic_energy_view(model, data, 0)

    center = sample(0)
    gradient = (sample(delta).energy - sample(-delta).energy) / (2 * delta)
    _exact(gradient, [[4 * direction, 8 * direction, 3 * direction]])
    _exact(center.elastic_force, -gradient)
    _exact(center.dissipation_rate, [[0, 0, 0]])


def test_shared_groups_and_reset(dtype):
    model, data = _batch(dtype, 3)
    data.qpos[:, 4:] = [[1.5, -.75], [-.5, .25], [2.5, -.25]]
    data.qvel[:, 3:] = [[-3, 8], [4, -7], [1, 6]]
    data.ten_length[:, 0] = [0, 3, 4]
    data.ten_velocity[:, 0] = [2, -2, 1]
    history = np.arange(1, 10, dtype=dtype).reshape(3, 3)
    inputs = [data.qpos, data.qvel, data.ten_length, data.ten_velocity, history]
    before = [value.copy() for value in inputs]
    result = elastic_energy_view(model, data, [.5, .25, 0], side=[1, -1, 0], group_ids=[1, 0, 1],
                                 history=history, reset=[False, True, False])
    assert all(field.dtype == dtype for field in result)
    _exact(result.extension, [[1, -.5, -1], [0, 0, 1], [2, 0, 2]])
    _exact(result.elastic_force, [[-4, 4, 6], [0, 0, -6], [-8, 0, -12]])
    _exact(result.energy, [[2, 1, 3], [0, 0, 3], [8, 0, 12]])
    _exact(result.dissipation_rate, [[18, 0, 12], [0, 0, 12], [2, 0, 3]])
    _exact(result.dissipated, [[10, 2, 9], [0, 0, 3], [7, 8, 9]])
    _exact(result.group_energy, [[1, 5], [0, 3], [0, 20]])
    _exact(result.group_dissipation_rate, [[0, 30], [0, 12], [0, 5]])
    _exact(result.group_dissipated, [[2, 19], [0, 3], [8, 16]])
    for value, snapshot in zip(inputs, before, strict=True):
        _exact(value, snapshot)
        assert not any(np.shares_memory(value, field) for field in result)


@pytest.mark.parametrize('flag', ['spring', 'damper'])
def test_disabled_response(dtype, flag):
    xml = XML.replace('<worldbody>', f'<option><flag {flag}="disable"/></option><worldbody>')
    model, data = _batch(dtype, 1, xml)
    data.qpos[0, 4:] = [1.5, -1.25]
    data.ten_length[:] = 3
    data.qvel[:] = -2
    data.ten_velocity[:] = 2
    result = elastic_energy_view(model, data, .5, history=np.ones((1, 3), dtype=dtype))
    _exact(result.extension, [[1, -1, 1]])
    if flag == 'spring':
        _exact(result.elastic_force, [[0, 0, 0]])
        _exact(result.energy, [[0, 0, 0]])
        _exact(result.dissipated, [[5, 1, 7]])
    else:
        _exact(result.elastic_force, [[-4, 8, -6]])
        _exact(result.energy, [[2, 4, 3]])
        _exact(result.dissipation_rate, [[0, 0, 0]])
        _exact(result.dissipated, [[1, 1, 1]])


def test_batch_129(dtype):
    model, data = _batch(dtype, 129)
    data.qpos[:, 4:] = [.5, -.25]
    data.ten_length[:, 0] = np.linspace(0, 4, 129, dtype=dtype)
    data.ten_velocity[:, 0] = np.linspace(-2.3, 1.7, 129, dtype=np.float32)
    step = np.linspace(.01, .4, 129, dtype=dtype)
    result = elastic_energy_view(model, data, step)
    expected = []
    for index in range(129):
        length = float(data.ten_length[index, 0])
        gap = length - min(2, max(1, length))
        speed = float(data.ten_velocity[index, 0])
        rate = 3 * speed**2 if gap else 0
        expected.append([gap, -6 * gap if gap else 0, 3 * gap**2, rate, rate * float(step[index])])
    expected = np.array(expected)
    actual = np.column_stack([field[:, 2] for field in result[:5]])
    for field in result:
        assert field.dtype == dtype
    for group, column in zip(result[5:], (2, 3, 4), strict=True):
        _exact(group[:, 0], actual[:, column])
    _exact(actual[32:65], np.zeros((33, 5)))
    if dtype == np.float64:
        _exact(actual, expected)
        return
    ratio = np.abs(actual - expected) / ((np.abs(expected) + 1) * 16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1


@pytest.mark.parametrize('nenv', [0, 7])
def test_no_elements(dtype, nenv):
    model, data = _batch(dtype, nenv, '<mujoco/>')
    result = elastic_energy_view(model, data, .5)
    for field in result:
        assert field.shape == (nenv, 0) and field.dtype == dtype


@pytest.mark.parametrize('options', [dict(dt=-1), dict(dt=0, group_ids=[0, 2, 2]), dict(dt=0, side=2),
                                     dict(dt=0, reset=[1]), dict(dt=0, history=np.zeros((1, 2)))])
def test_invalid_inputs(dtype, options):
    model, data = _batch(dtype, 1)
    with pytest.raises(ValueError):
        elastic_energy_view(model, data, **options)


BALL = '<body><joint type="ball" stiffness="14"/><geom size=".1"/></body>'
SLIDE = '<body><joint name="s" type="slide" springref=".5" stiffness="4" damping="2"/><geom size=".1"/></body>'
HINGE = '<body><joint type="hinge" springref="-.25" stiffness="8"/><geom size=".1"/></body>'
TENDON = '<fixed springlength="1 2" stiffness="6" damping="3"><joint joint="s" coef="2"/></fixed>'


def _model(scenario, alternate=False):
    flag = f'<option><flag {scenario}="disable"/></option>' if scenario in ('spring', 'damper') else ''
    bodies = BALL + SLIDE + HINGE
    tendon = TENDON
    if scenario == 'single':
        bodies, tendon = SLIDE, ''
    if alternate:
        bodies = SLIDE + BALL
        tendon = TENDON.replace('1 2', '.25 .75') + TENDON.replace('1 2', '2 3')
    xml = f'<mujoco><compiler angle="radian"/>{flag}<worldbody>{bodies}</worldbody><tendon>{tendon}</tendon></mujoco>'
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)


def _check(actual, expected):
    assert actual._fields == expected._fields
    maximum = 0.
    for name, result, reference in zip(actual._fields, actual, expected, strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        target = reference.astype(np.float64)
        ratio = np.abs(result - target) / (16 * np.finfo(np.float32).eps * (np.abs(target) + 1))
        assert ratio.max() <= 1, (name, ratio.max())
        maximum = max(maximum, ratio.max())
        exact = reference == 0
        if name == 'dissipated':
            exact |= expected.dissipation_rate == 0
        np.testing.assert_array_equal(result[exact].view('I'), reference[exact].view('I'))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('scenario', ['cycle', 'tension', 'compression', 'spring', 'damper', 'remap', 'tail', 'single'])
def test_energy(level, scenario, tmp_path, monkeypatch):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.elastic_energy_view import kernel as device
    model = _model(scenario)
    kernel = device.build(model)
    count = 1 if scenario == 'single' else 3
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['Vector'] and kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    launches = []
    simulate = kernel.simulate_batch
    if level == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(*args):
        if level == 'nki':
            outputs = simulate(*args)
        else:
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            stats = resources(folder)
            assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['Vector'] > 0 and stats['instructions']['DMA'] > 0
        assert len(outputs) == 8
        assert all(value.shape == (128, 1, 1, count) and value.dtype == np.float32 for value in outputs)
        launches.append(kernel.function)
        return outputs

    monkeypatch.setattr(kernel, 'simulate_batch', launch)
    nenv = {'cycle': 1, 'tail': 129}.get(scenario, 7)
    rng = np.random.default_rng(174)
    history = reference_history = rng.uniform(.1, 2, (nenv, count)).astype('f')
    steps = {'cycle': 5, 'remap': 2, 'tail': 3}.get(scenario, 1)
    for frame in range(steps):
        alternate = scenario == 'remap' and frame == 1
        if alternate:
            model = _model(scenario, True)
            assert device.build(model).shapes == kernel.shapes
        data = loader.make_data(model, nenv, np.float32)
        for field in (data.qpos, data.qvel, data.ten_length, data.ten_velocity):
            field[:] = rng.uniform(-3, 4, field.shape)
        dt = np.linspace(0, .37, nenv, dtype='f')
        side = {'tension': 1, 'compression': -1}.get(scenario, 0)
        groups = None
        reset = None
        if scenario == 'cycle':
            data.qpos[:, 4:] = [.5, -.25]
            data.ten_length[:] = [1, 3, 4, 2, 0][frame]
            data.ten_velocity[:] = 2 if frame < 3 else -2
            dt = .25
        elif scenario in ('tension', 'compression'):
            data.ten_length[:, 0] = [-1, 0, 1, 1.5, 2, 3, 4]
            data.ten_velocity[:] = -3
        elif scenario in ('tail', 'remap'):
            side = np.roll([0, 1, -1], frame)
            groups = [[1, 0, 1], [0, 0, 1], [2, 1, 0]][frame]
            reset = (np.arange(nenv) + frame) % 3 == 1
        options = dict(side=side, group_ids=groups, reset=reset)
        expected = elastic_energy_view(model, data, dt, history=reference_history, **options)
        if alternate:
            packed, width = device.prepare(model, data, dt, history=history, **options)
            actual = device.unpack(kernel.simulate(packed), width)
        else:
            actual = device.run(model, data, dt, history=history, **options)
        _check(actual, expected)
        if scenario == 'cycle':
            np.testing.assert_array_equal(actual.extension[0], [0, 0, [0, 1, 2, 0, -1][frame]])
        history, reference_history = actual.dissipated, expected.dissipated
    assert launches == [kernel.function] * (steps * ((nenv + 127) // 128))

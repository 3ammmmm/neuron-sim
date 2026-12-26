"""Virtual work, per-channel quadrants and independent episode integration.

Rebind full pre-integration frames on both simulation levels.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.sensors.observation.actuator_work_view import reference as numpy_ref
from neuron_sim.sensors.observation.actuator_work_view.reference import Ledger, actuator_work_view
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, reference, dtype, scale=None, steps=1):
    assert actual.dtype == dtype and actual.shape == reference.shape
    if scale is None:
        scale = abs(reference)
    bound = 16 * np.finfo(dtype).eps * steps * (scale + 1)
    ratio = np.max(abs(actual.astype(float) - reference) / bound, initial=0)
    assert ratio <= 1
    return ratio


def test_force_limited_shared_joint(dtype):
    model = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><body><joint name="axis" range="-1 1"/>
    <geom type="sphere" size=".1"/></body></worldbody><actuator>
    <motor joint="axis" gear="2" forcerange="-1 1"/>
    <motor joint="axis" gear="-4"/>
    </actuator></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[:] = model.jnt_range[0, 1]
    data.qvel[:] = 3
    data.ctrl[:] = [10, .5]
    mujoco.mj_forward(model, data)
    assert data.actuator_force[0] != data.ctrl[0]
    result = actuator_work_view(data.actuator_moment.astype(dtype).reshape(1, 2, 1),
                                data.qvel.astype(dtype)[None], data.actuator_force.astype(dtype)[None],
                                model.actuator_group, 1, .25)
    np.testing.assert_array_equal(result.actuator_velocity[0], data.actuator_velocity)
    np.testing.assert_array_equal(result.actuator_power.net, [[6, -6]])
    np.testing.assert_array_equal(result.group_power.net, [[data.qfrc_actuator @ data.qvel]])
    np.testing.assert_array_equal(np.asarray(result.next_work)[:, 0, 0], [0, 1.5, -1.5])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_virtual_work_and_episode_integral(dtype, nenv):
    rng = np.random.default_rng(312 + nenv)
    groups = np.array([2, 0, 2, 3, 0, 2])
    history = None
    integral = np.zeros((3, nenv, 4))
    age = np.zeros((nenv, 1), int)
    maximum = 0
    for frame in range(11):
        moment = rng.uniform(-1, 1, (nenv, 6, 5)).astype(dtype)
        qvel = rng.uniform(-1, 1, (nenv, 5)).astype(dtype)
        force = rng.uniform(-1, 1, (nenv, 6)).astype(dtype)
        dt = rng.uniform(.001, .2, nenv).astype(dtype)
        ended = (np.arange(nenv) + frame) % 5 == 2
        ended[-1] = frame in (3, 4, 9)
        result = actuator_work_view(moment, qvel, force, groups, 4, dt, history, reset=ended)
        matrix, speed, load = (value.astype(float) for value in (moment, qvel, force))
        velocity = np.einsum('eav,ev->ea', matrix, speed)
        power = velocity * load
        parts = np.stack([power, power.clip(min=0), power.clip(max=0)])
        grouped = np.zeros_like(integral)
        age += 1
        for channel, group in enumerate(groups):
            grouped[:, :, group] += parts[:, :, channel]
            integral[:, :, group] += parts[:, :, channel] * dt
        generalized = np.einsum('eav,ea->ev', matrix, load)
        virtual = (generalized * speed).sum(axis=1)
        maximum = max(maximum, _reference_check(result.group_power.net.sum(axis=1), virtual, dtype,
                                                abs(power).sum(axis=1)),
                      _reference_check(result.actuator_velocity, velocity, dtype,
                                       abs(matrix * speed[:, None]).sum(axis=2)))
        np.testing.assert_array_equal(result.final_valid, ended, strict=True)
        for index in range(3):
            maximum = max(maximum, _reference_check(result.actuator_power[index], parts[index], dtype),
                          _reference_check(result.group_power[index], grouped[index], dtype,
                                           grouped[1] - grouped[2] if index == 0 else None))
            scale = integral[1] - integral[2] if index == 0 else abs(integral[index])
            for actual, mask in ((result.episode_work[index], np.ones(nenv, bool)),
                                 (result.final_work[index], ended), (result.next_work[index], ~ended)):
                maximum = max(maximum, _reference_check(actual[mask], integral[index, mask], dtype, scale[mask],
                                                        age[mask]))
                np.testing.assert_array_equal(actual[~mask], 0)
                np.testing.assert_array_equal(actual[:, 1], 0)
        integral[:, ended] = 0
        age[ended] = 0
        history = result.next_work


@pytest.mark.parametrize('zero', ['speed', 'moment', 'force', 'dt', 'orthogonal'])
def test_zero_work_and_snapshot_isolation(dtype, zero):
    moment = np.ones((3, 2, 2), dtype)
    speed = np.ones((3, 2), dtype)
    force = np.full((3, 2), -7, dtype)
    if zero == 'orthogonal':
        speed[:, 1] = -1
    elif zero != 'dt':
        {'moment': moment, 'speed': speed, 'force': force}[zero].fill(0)
    old = Ledger(*(np.full((3, 1), value, dtype) for value in (2, 5, -3)))
    ended = np.array([True, False, True])
    for value in (moment, speed, force, ended, *old):
        value.flags.writeable = False
    result = actuator_work_view(moment, speed, force, [0, 0], 1, int(zero != 'dt'), old, reset=ended)
    np.testing.assert_array_equal(result.group_power.net, -28 if zero == 'dt' else 0)
    for previous, episode, final, following in zip(old, result.episode_work, result.final_work,
                                                   result.next_work, strict=True):
        np.testing.assert_array_equal(episode, previous, strict=True)
        np.testing.assert_array_equal(following, previous * ~ended[:, None])
        following.fill(99)
        episode.fill(88)
        np.testing.assert_array_equal(final, previous * ended[:, None])
        assert not np.shares_memory(final, previous)
    assert not np.shares_memory(result.final_valid, ended)


@pytest.mark.parametrize(('nenv', 'nout', 'nv', 'ngroup'), [(0, 3, 2, 1), (7, 0, 2, 0), (1, 0, 0, 3), (3, 2, 0, 2)])
def test_empty_axes(dtype, nenv, nout, nv, ngroup):
    result = actuator_work_view(np.ones((nenv, nout, nv), dtype), np.ones((nenv, nv), dtype),
                                np.ones((nenv, nout), dtype), [0] * nout, ngroup, .5)
    np.testing.assert_array_equal(result.actuator_velocity, np.zeros((nenv, nout), dtype), strict=True)
    for values in result.next_work:
        np.testing.assert_array_equal(values, np.zeros((nenv, ngroup), dtype), strict=True)


@pytest.mark.parametrize('change', [
    dict(group_ids=[-1, 0]), dict(group_ids=[0, 2]), dict(group_ids=[0]), dict(group_ids=[0., 1.]),
    dict(ngroup=True), dict(dt=-.1), dict(dt=[.1, np.inf]), dict(dt=np.nan), dict(dt=[[1], [2]]),
    dict(reset=[0, 1]), dict(reset=[True]), dict(qvel=np.ones((1, 1))), dict(actuator_force=np.ones((2, 1))),
    dict(actuator_moment=np.ones((2, 2, 1), np.float32)), dict(old_work=Ledger(*[np.zeros((2, 1))] * 3)),
])
def test_invalid_frame(change):
    inputs = dict(actuator_moment=np.ones((2, 2, 1)), qvel=np.ones((2, 1)), actuator_force=np.ones((2, 2)),
                  group_ids=[1, 0], ngroup=2, dt=.2)
    with pytest.raises(ValueError):
        actuator_work_view(**(inputs | change))


GROUPS = (2, 0, 2, 3, 0, 2)


def _compile(kernel, batch, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *batch, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    report = resources(folder)
    assert Path(neff).stat().st_size == report['neff_bytes'] > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    directory = folder / 'sg00'
    graph, = directory.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [directory / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(inputs):
        for name, array in zip(kernel.reads, inputs, strict=True):
            np.save(directory / f'{name}.npy', array)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=directory, check=True)
        return tuple(np.load(path) for path in outputs)

    return first, replay


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.actuator_work_view import kernel as view
    programs = {}
    replays = {}

    def run(frame, history=None, *, groups=GROUPS, ngroup=4, width=1, model=None):
        moment, speed, force, dt, reset = frame
        key = (groups, ngroup, speed.shape[1], width, model is not None)
        if key not in programs:
            programs[key] = (view.build(model) if model is not None else
                             view.build(nv=speed.shape[1], group_ids=groups, ngroup=ngroup, G=width))
        kernel = programs[key]
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if model is not None:
            assert view.build(model) is kernel
        args = (moment, speed, force, dt, history)
        if request.param == 'nki':
            with _testing.simulator_only():
                if model is None:
                    return kernel.run(*args, reset=reset)
                result, info = _conv.run_segment(model, kernel.bind(*args, reset=reset), kernel.segment)
                assert info['executed'] == 'simulator' and info['instructions'] == kernel.instructions
                return kernel.unpack(result)

        data = kernel.bind(*args, reset=reset)
        chunks = []
        for batch in kernel.batches(data):
            if key not in replays:
                outputs, replays[key] = _compile(kernel, batch, tmp_path_factory.mktemp('work'))
            else:
                outputs = replays[key](batch)
            assert outputs[4].dtype == np.int32
            assert_array_equal(outputs[4], batch[-1], strict=True)
            chunks.append(outputs)
        fields = {}
        for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            values = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
            fields[name] = values.astype(bool) if name == 'final_valid' else values
        return kernel.unpack(data.replace(**fields))

    return run


def _kernel_check(actual, expected):
    assert_array_equal(actual.final_valid, expected.final_valid, strict=True)
    worst = (0., '', 0)
    maximum = 0.

    def compare(name, value, target):
        nonlocal worst, maximum
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all(), name
        error = abs(value.astype(float) - target)
        ratio = error / (16 * np.finfo('f').eps * (abs(target.astype(float)) + 1))
        if ratio.size:
            row = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
            worst = max(worst, (float(ratio.max()), name, row))
            maximum = max(maximum, float(error.max()))
            assert worst[0] <= 1, worst

    compare('velocity', actual.actuator_velocity, expected.actuator_velocity)
    for name in ('actuator_power', 'group_power', 'episode_work', 'final_work', 'next_work'):
        for part in numpy_ref.Ledger._fields:
            compare(f'{name}.{part}', getattr(getattr(actual, name), part), getattr(getattr(expected, name), part))
    for snapshot, following in zip(actual.final_work, actual.next_work, strict=True):
        assert_array_equal(snapshot[~expected.final_valid], 0)
        assert_array_equal(following[expected.final_valid], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_joint(execute):
    mjm = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><body><joint name="axis"/><geom type="sphere" size=".1"/></body></worldbody>
    <actuator><motor joint="axis" gear="2" forcerange="-1 1"/><motor joint="axis" gear="-4"/></actuator></mujoco>''')
    model = loader.put_model(mjm)
    data = mujoco.MjData(mjm)
    data.qvel[:] = 3
    data.ctrl[:] = [10, .5]
    mujoco.mj_forward(mjm, data)
    assert data.actuator_force[0] != data.ctrl[0]
    frame = (data.actuator_moment.astype('f').reshape(1, 2, 1), data.qvel.astype('f')[None],
             data.actuator_force.astype('f')[None], .25, np.array([True]))
    actual = execute(frame, groups=(0, 0), ngroup=1, model=model)
    _kernel_check(actual, numpy_ref.actuator_work_view(*frame[:3], [0, 0], 1, .25, reset=frame[-1]))
    assert_array_equal(actual.actuator_power.net, [[6, -6]])
    assert_array_equal(actual.group_power.net, [[0]])
    assert_array_equal(np.asarray(actual.final_work)[:, 0, 0], [0, 1.5, -1.5])


@pytest.mark.simulator
@pytest.mark.compiled
def test_reverse_transmission(execute):
    moment = np.zeros((129, 6, 5), 'f')
    moment[:, 0, 2] = 2
    moment[-1, 0, 2] = 4
    speed = np.full((129, 5), 3, 'f')
    force = np.ones((129, 6), 'f')
    ended = np.zeros(129, bool)
    previous = reference = None
    for direction in (1, -1):
        moment *= direction
        ended[-1] = direction < 0
        expected = numpy_ref.actuator_work_view(moment, speed, force, GROUPS, 4, .25, reference, reset=ended)
        actual = execute((moment, speed, force, .25, ended), previous)
        _kernel_check(actual, expected)
        previous, reference = actual.next_work, expected.next_work
    assert_array_equal(np.asarray(actual.final_work)[:, -1, 2], [0, 3, -3])
    assert_array_equal(np.asarray(actual.next_work)[:, 0, 2], [0, 1.5, -1.5])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_tail_isolation(execute, nenv):
    from neuron_sim.sensors.observation.actuator_work_view import kernel as view
    rng = np.random.default_rng(333 + nenv)
    padded = ((nenv + 127) // 128) * 128
    inputs = tuple(rng.uniform(-1, 1, shape).astype('f') for shape in
                   ((padded, 6, 5), (padded, 5), (padded, 6)))
    elapsed = rng.uniform(0, 1, padded).astype('f')
    ended = np.arange(padded) >= nenv - 1
    frame = (*inputs, elapsed, ended)
    full = execute(frame)
    _kernel_check(full, numpy_ref.actuator_work_view(*inputs, GROUPS, 4, elapsed, reset=ended))
    trimmed = execute(tuple(value[:nenv] for value in frame))
    for short, long in zip(trimmed, full, strict=True):
        if isinstance(short, view.Ledger):
            for part, reference in zip(short, long, strict=True):
                assert_array_equal(part, reference[:nenv], strict=True)
        else:
            assert_array_equal(short, long[:nenv], strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 127, 128, 129, 259])
def test_dynamic_episodes(execute, nenv):
    rng = np.random.default_rng(105 + nenv)
    previous = reference = None
    for step in range(5):
        moment, speed, force = (rng.uniform(-1, 1, shape).astype('f')
                                for shape in ((nenv, 6, 5), (nenv, 5), (nenv, 6)))
        elapsed = rng.uniform(.001, .2, nenv).astype('f')
        elapsed[::5] = 0 if step == 2 else .125
        ended = (np.arange(nenv) + step) % 3 == 1
        ended[-1] = step in (1, 2, 4)
        for array in (moment, speed, force, elapsed, ended):
            array.flags.writeable = False
        expected = numpy_ref.actuator_work_view(moment, speed, force, GROUPS, 4, elapsed, reference, reset=ended)
        actual = execute((moment, speed, force, elapsed, ended), previous)
        _kernel_check(actual, expected)
        for values in actual.episode_work:
            assert_array_equal(values[:, 1], 0)
        previous, reference = actual.next_work, expected.next_work


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', ['moment', 'speed', 'force', 'orthogonal', 'zero_dt', 'partial', 'default', 'all'])
def test_snapshot(execute, case):
    moment = np.ones((7, 6, 5), 'f')
    speed = np.ones((7, 5), 'f')
    force = np.full((7, 6), -2, 'f')
    ended = np.arange(7) % 2 == 0
    if case in ('moment', 'speed', 'force'):
        {'moment': moment, 'speed': speed, 'force': force}[case].fill(0)
    elif case == 'orthogonal':
        speed[:, -1] = -4
    elif case == 'default':
        ended = None
    elif case == 'all':
        ended.fill(True)
    elapsed = 0 if case == 'zero_dt' else .5
    old = numpy_ref.Ledger(*(np.full((7, 4), value, 'f') for value in (2, 5, -3)))
    for values in old:
        values.flags.writeable = False
    expected = numpy_ref.actuator_work_view(moment, speed, force, GROUPS, 4, elapsed, old, reset=ended)
    actual = execute((moment, speed, force, elapsed, ended), old)
    _kernel_check(actual, expected)
    for part, snapshot in enumerate(actual.final_work):
        actual.episode_work[part].fill(77)
        actual.next_work[part].fill(99)
        assert_array_equal(snapshot, expected.final_work[part], strict=True)
        assert not np.shares_memory(snapshot, old[part])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('groups', 'ngroup', 'nv', 'width', 'nenv'), [
    ((0,), 1, 1, 1, 1), ((1, 2, 3, 0, 1), 5, 9, 2, 257), ((0, 0, 0), 1, 3, 1, 7),
    ((), 0, 2, 1, 7), ((), 3, 0, 1, 1), ((0, 1), 2, 0, 1, 3),
])
def test_static_layout(execute, groups, ngroup, nv, width, nenv):
    rng = np.random.default_rng(182 + nv)
    inputs = tuple(rng.uniform(-1, 1, shape).astype('f') for shape in
                   ((nenv, len(groups), nv), (nenv, nv), (nenv, len(groups))))
    reset = np.arange(nenv) % 2 == 0
    old = numpy_ref.Ledger(*(np.full((nenv, ngroup), value, 'f') for value in (1, 3, -2)))
    expected = numpy_ref.actuator_work_view(*inputs, groups, ngroup, .125, old, reset=reset)
    actual = execute((*inputs, .125, reset), old, groups=groups, ngroup=ngroup, width=width)
    _kernel_check(actual, expected)

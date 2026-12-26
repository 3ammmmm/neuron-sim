"""Independent work, MuJoCo COM and per-environment endpoint checks.

Exercise consecutive gravity frames through NKI and the same lowered trn2 graph.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.gravity_energy_view.reference import GravityFrame, gravity_energy_view
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (scale + 1))
    assert ratio.max(initial=0) <= 1, ratio.max()


def test_offset_com_not_body_origin(dtype):
    model = mujoco.MjModel.from_xml_string('''
        <mujoco><option gravity="2 -3 -5"/><worldbody>
          <body pos="1 2 3"><freejoint/><geom type="sphere" size=".1" mass="4" pos="2 0 1"/></body>
        </worldbody></mujoco>''')
    state = mujoco.MjData(model)
    previous = None
    for quat, expected in [([1, 0, 0, 0], 80), ([0, 0, 0, 1], 112)]:
        state.qpos[3:] = quat
        mujoco.mj_forward(model, state)
        mujoco.mj_energyPos(model, state)
        assert state.energy[0] == expected
        data = SimpleNamespace(xipos=state.xipos[None].astype(dtype), xpos=state.xpos[None].astype(dtype))
        view = gravity_energy_view(data, model.body_mass.astype(dtype), model.opt.gravity[None].astype(dtype),
                                   np.zeros((1, 3), dtype), np.ones((1, 1, 2), bool), previous=previous)
        _reference_check(view.body_energy, [[0, expected]], dtype)
        _reference_check(view.position_delta, [[0 if previous is None else 32]], dtype)
        previous = view.frame


def test_work_and_reference_translation(dtype):
    data = SimpleNamespace(xipos=np.array([[[4, 1, -2], [1, 0, 1], [7, 3, 0]]], dtype))
    mass = np.array([2, 3, 0], dtype)
    gravity = np.array([[1, -2, -4]], dtype)
    origin = np.zeros((1, 3), dtype)
    members = np.array([[[1, 1, 1], [1, 0, 1], [0, 0, 0]]], bool)
    first = gravity_energy_view(data, mass, gravity, origin, members)
    data.xipos += [2, -1, 3]
    moved = gravity_energy_view(data, mass, gravity, origin, members, previous=first.frame)
    _reference_check(moved.position_delta, [[40, 16, 0]], dtype)
    origin += [2, -1, 3]
    shifted = gravity_energy_view(data, mass, gravity, origin, members, previous=moved.frame)
    _reference_check(shifted.origin_delta, [[-40, -16, 0]], dtype)
    _reference_check(shifted.body_energy, [[-20, 9, 0]], dtype)
    np.testing.assert_array_equal(shifted.group_energy, first.group_energy)
    np.testing.assert_array_equal(shifted.position_delta, 0)
    np.testing.assert_array_equal(shifted.gravity_delta, 0)


def test_common_rotation(dtype):
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], dtype) / 3
    members = np.ones((1, 1, 2), bool)
    for transform in (np.eye(3, dtype=dtype), rotation):
        data = SimpleNamespace(xipos=np.array([[[2, 1, 3], [0, -2, 1]]], dtype) @ transform)
        origin = np.array([[1, 1, 1]], dtype) @ transform
        gravity = np.array([[3, 1, -4]], dtype) @ transform
        view = gravity_energy_view(data, np.array([2, 1], dtype), gravity, origin, members)
        _reference_check(view.body_energy, [[10, 6]], dtype)
        _reference_check(view.group_energy, [[16]], dtype)


def test_regroup_and_restore(dtype):
    data = SimpleNamespace(xipos=np.zeros((3, 2, 3), dtype))
    mass = np.array([1, 2], dtype)
    gravity = np.tile(np.array([0, 0, -2], dtype), (3, 1))
    origin = np.zeros_like(gravity)
    members = np.ones((3, 1, 2), bool)
    start = gravity_energy_view(data, mass, gravity, origin, members)
    data.xipos[..., 2] = [1, 3]
    gravity[:, 2] = -4
    middle = gravity_energy_view(data, mass, gravity, origin, members, previous=start.frame)
    members[:, :, 0] = False
    restored = middle.frame.restore(start.frame, [False, True, False])
    end = gravity_energy_view(data, mass, gravity, origin, members, previous=restored)
    _reference_check(end.group_energy, [[24], [24], [24]], dtype)
    _reference_check(end.group_delta, [[0], [24], [0]], dtype)
    _reference_check(end.position_delta, [[0], [12], [0]], dtype)
    _reference_check(end.gravity_delta, [[0], [12], [0]], dtype)
    np.testing.assert_array_equal(middle.frame.gravity, gravity)
    np.testing.assert_array_equal(start.frame.xipos, 0)
    for field, source in zip(end.frame, (data.xipos, gravity, origin, mass), strict=True):
        assert field.dtype == dtype and not np.shares_memory(field, source)


def _potential(position, origin, gravity, mass):
    return -float(mass) * sum((float(coord) - float(base)) * float(accel)
                              for coord, base, accel in zip(position, origin, gravity, strict=True))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_changing_gravity_and_sets(dtype, nenv):
    rng = np.random.default_rng(730)
    previous = None
    last_order = np.arange(nenv)
    history = {}
    for step in range(4):
        order = rng.permutation(nenv)
        positions = rng.uniform(-1, 1, (nenv, 5, 3)).astype(dtype)
        gravity = rng.uniform(-3, 3, (nenv, 3)).astype(dtype)
        gravity[::5] = 0 if step % 2 else [0, 0, -2]
        origin = rng.uniform(-1, 1, (nenv, 3)).astype(dtype)
        mass = rng.uniform(0, 2, (nenv, 5)).astype(dtype)
        mass[:, 2] = 0
        members = rng.random((nenv, 4, 5)) > 0.5
        members[:, 0] = False
        reset = (order + step) % 7 == 0
        if previous is not None:
            rows = np.argsort(last_order)[order]
            previous = type(previous)(*(field[rows] for field in previous))
        view = gravity_energy_view(SimpleNamespace(xipos=positions), mass, gravity, origin, members,
                                   previous=previous, reset=reset)
        expected = np.zeros((nenv, 5))
        stages = np.zeros((nenv, 5, 5))
        for row, env in enumerate(order):
            current = positions[row], origin[row], gravity[row], mass[row]
            old_pos, old_origin, old_gravity, old_mass = current if reset[row] else history.get(env, current)
            for body in range(5):
                point = positions[row, body]
                expected[row, body] = _potential(point, origin[row], gravity[row], mass[row, body])
                stages[row, body] = [
                    _potential(old_pos[body], old_origin, old_gravity, old_mass[body]),
                    _potential(point, old_origin, old_gravity, old_mass[body]),
                    _potential(point, origin[row], old_gravity, old_mass[body]),
                    _potential(point, origin[row], gravity[row], old_mass[body]),
                    expected[row, body],
                ]
            history[env] = current
        _reference_check(view.body_energy, expected, dtype)
        np.testing.assert_array_equal(view.body_energy[:, 2], 0)
        totals = members @ stages
        sizes = members @ np.abs(stages)
        _reference_check(view.group_energy, totals[..., -1], dtype, sizes[..., -1])
        _reference_check(view.group_delta, totals[..., -1] - totals[..., 0], dtype, sizes[..., -1] + sizes[..., 0])
        np.testing.assert_array_equal(view.group_delta[reset], 0)
        for index, actual in enumerate((view.position_delta, view.origin_delta, view.gravity_delta, view.mass_delta)):
            _reference_check(actual, totals[..., index + 1] - totals[..., index], dtype,
                             sizes[..., index + 1] + sizes[..., index])
            np.testing.assert_array_equal(actual[reset], 0)
            np.testing.assert_array_equal(actual[:, 0], 0)
            if step == 0:
                np.testing.assert_array_equal(actual, 0)
        previous, last_order = view.frame, order


@pytest.mark.parametrize(('nenv', 'nbody', 'ngroup'), [(0, 2, 3), (7, 0, 2), (1, 3, 0)])
def test_empty_axes(dtype, nenv, nbody, ngroup):
    data = SimpleNamespace(xipos=np.zeros((nenv, nbody, 3), dtype))
    origin = np.zeros((nenv, 3), dtype)
    view = gravity_energy_view(data, np.zeros(nbody, dtype), origin, origin, np.zeros((nenv, ngroup, nbody), bool))
    assert view.body_energy.shape == (nenv, nbody)
    for field in view[1:-1]:
        assert field.shape == (nenv, ngroup) and field.dtype == dtype
        np.testing.assert_array_equal(field, 0)


def _compile(program, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    compile_trn2 = compiled.namespace()['compile_trn2']
    inputs = tuple(np.zeros(shape, dtype) for shape, dtype in zip(program.shapes, program.dtypes, strict=True))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    stats = resources(folder)
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    driver = compiler / 'starfish/bin/walrus_driver'
    tables = compiler / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True, timeout=30)
        result = tuple(np.load(path) for path in outputs)
        for value, spec in zip(result, first, strict=True):
            assert value.dtype == spec.dtype and value.shape == spec.shape
        assert np.isin(result[-1], (0, 1)).all()
        return result

    for value, expected in zip(replay(*inputs), first, strict=True):
        assert_array_equal(value, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def program(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.gravity_energy_view import kernel as device
    leaf = device.build(nbody=5, ngroup=4)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        leaf.simulate_batch = _compile(leaf, tmp_path_factory.mktemp('gravity'))
    return request.param, leaf


_SOURCES = ('position', 'origin', 'gravity', 'mass')


def _inputs(case, nenv, step):
    rng = np.random.default_rng(321 + (0 if case in (*_SOURCES, 'regroup') else step))
    position = rng.uniform(-1, 1, (nenv, 5, 3)).astype('f')
    mass = rng.uniform(0, 2, (nenv, 5)).astype('f')
    mass[:, 2] = 0
    gravity = rng.uniform(-3, 3, (nenv, 3)).astype('f')
    origin = rng.uniform(-1, 1, (nenv, 3)).astype('f')
    members = rng.random((nenv, 4, 5)) > .5
    members[:, 0] = True
    members[:, 1] = False
    members[:, 2] = np.arange(5) == step
    if case in _SOURCES:
        source = (position, origin, gravity, mass)[_SOURCES.index(case)]
        source += step * .25
    elif case == 'closed':
        position[:] = [2 + step, 1, -1]
        mass = np.array([2, 0, 0, 3, 1], 'f')
        gravity[:] = [1, -2, -4]
        origin[:] = 0
    elif case == 'zero':
        mass[::2] = 0
        if step == 1:
            gravity[:] = 0
    rows = np.arange(nenv)
    reset = (rows + step) % 4 == 0 if case in ('tail', 'select', 'reset') else np.zeros(nenv, bool)
    valid = (rows + step) % 3 != 0 if case in ('tail', 'select') else np.ones(nenv, bool)
    return (SimpleNamespace(xipos=position), mass, gravity, origin, members), reset, valid


def _kernel_check(actual, expected, baseline):
    for name, value, target in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        reference = target.astype(float)
        error = np.abs(value - reference)
        ratio = error / (16 * np.finfo('f').eps * (np.abs(reference) + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, ratio.max())
        if name.endswith('_delta'):
            assert_array_equal(value[baseline], 0)
        if name != 'body_energy':
            assert_array_equal(value[:, 1], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('case', 'nenv'), [('closed', 1), ('regroup', 7), ('zero', 7), ('reset', 11),
                                           ('select', 9), ('mixed', 31), ('tail', 129),
                                           *((source, 7) for source in _SOURCES)])
def test_frames(program, case, nenv):
    import nki
    from neuron_sim.sensors.observation.gravity_energy_view import kernel as device
    level, kernel = program
    previous = history = None
    initialized = np.zeros(nenv, bool)
    for step in range(4):
        args, reset, valid = _inputs(case, nenv, step)
        baseline = reset | ~initialized
        expected = gravity_energy_view(*args, previous=history, reset=baseline)
        if history is None:
            history = GravityFrame(*(np.zeros_like(value) for value in expected.frame))
        history = history.restore(expected.frame, valid)
        initialized |= valid
        with patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launch, \
                patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
            actual = device.gravity_energy_view(*args, previous=previous, reset=reset, valid=valid, kernel=kernel)
        assert launch.call_count == (nenv + 127) // 128
        if level == 'nki':
            assert simulate.call_count == launch.call_count
            assert all(call.args == (kernel.function,) for call in simulate.call_args_list)
        else:
            simulate.assert_not_called()
        _kernel_check(actual, expected, baseline)
        for value, target in zip(actual.frame, (*history, initialized), strict=True):
            assert_array_equal(value, target, strict=True)
        if previous is not None:
            for new, old in zip(actual.frame, previous, strict=True):
                assert not np.shares_memory(new, old)
                assert_array_equal(new[~valid], old[~valid], strict=True)
        if case == 'closed':
            assert actual.group_energy[0, 0] == -6 * (4 + step)
            assert actual.position_delta[0, 0] == (-6 if step else 0)
        if case == 'regroup':
            for delta in actual[2:-1]:
                assert_array_equal(delta, 0)
        if case in _SOURCES and step:
            for source in _SOURCES:
                delta = getattr(actual, source + '_delta')
                if case == source:
                    assert np.any(delta)
                else:
                    assert_array_equal(delta, 0)
        previous = actual.frame


@pytest.mark.simulator
@pytest.mark.compiled
def test_physical_tail(program):
    from neuron_sim.sensors.observation.gravity_energy_view import kernel as device
    _, kernel = program
    args, _, _ = _inputs('mixed', 129, 1)
    first, last = kernel.batches(device.prepare(*args))
    assert_array_equal(first[-1], 1)
    assert_array_equal(last[-1].ravel(), np.arange(128) == 0)
    outputs = kernel.simulate_batch(*last)
    expected = gravity_energy_view(*args)
    for result, field in zip(outputs[:7], expected[:-1], strict=True):
        assert_array_equal(result[0].ravel(), field[-1], strict=True)
    for result, prior in zip(outputs[7:], last[4:9], strict=True):
        assert_array_equal(result[1:], prior[1:], strict=True)
    assert_array_equal(outputs[-1][0], 1)

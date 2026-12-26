"""Exact batch-view comparisons for the reference and for both the NKI and compiled trn2 programs."""

import subprocess
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import make_data, put_model
from neuron_sim.io.state.batch_view_step.static import BINDING, VIEW_AXES
from neuron_sim.io.state.batch_view_step.reference import batch_view_step as reference
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(scope='module')
def kernel_model():
    return put_model(mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><geom type="plane" size="1 1 .1"/>
      <body><freejoint/><geom size=".2"/><body><joint type="ball"/><geom size=".1"/></body></body>
      <body><joint type="slide"/><geom size=".1"/></body>
    </worldbody></mujoco>''')).cast(np.float32)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from tests.support import kernel_contract_checks as _testing

    programs = {}
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']
        package = Path(find_spec('neuronxcc').origin).parent
        driver = package / 'starfish/bin/walrus_driver'
        tables = package / 'pwp/pwp_bin_trainium/act_info.json'

    def run(kernel, *ports):
        assert kernel.reads == BINDING.reads and kernel.writes == ()
        assert tuple(port.shape for port in ports) == kernel.shapes
        assert tuple(port.dtype for port in ports) == kernel.dtypes
        assert 0 < kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            with _testing.simulator_only():
                return kernel.simulate_batch(*ports)
        if kernel.function in programs:
            graph = programs[kernel.function]
            work = graph.parent
            names = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth')
            for name, port in zip(names[:len(ports)], ports, strict=True):
                np.save(work / f'{name}.npy', port)
            outputs = [work / f'value_output_{index}-birsim.npy' for index in range(2)]
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={work.parent}',
                            f'--act-root-json={tables}'], cwd=work, check=True)
            return tuple(np.load(path) for path in outputs)
        folder = tmp_path_factory.mktemp('batch_view')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, output = compile_trn2(kernel.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        programs[kernel.function], = (folder / 'sg00').glob('bir_debug.*after-hbm_usage*.json')
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert stats['instructions']['Vector'] and stats['instructions']['DMA']
        return output

    return run


def _kernel_data(model, size, seed):
    data = make_data(model, size + 1, np.float32)
    rng = np.random.default_rng(seed)
    for name in BINDING.reads:
        array = getattr(data, name)
        if array.dtype == np.float32:
            array[:] = rng.standard_normal(array.shape)
            array[-1] = np.nan
    data.contact_geom[:] = [0, 1]
    data.contact_cand[:] = np.arange(data.contact_cand.shape[1])
    data.contact_dist[:] = -.5
    data.contact_includemargin[:] = 0
    data.contact_geom[::2, 0, 1] = model.ngeom
    data.contact_cand[:, 1] = -1
    data.contact_pos[:, 1] = np.nan
    data.contact_dist[:, 3] = 0
    data.contact_geom[:, 4, 0] = -1
    data.contact_cand[:, 2] = 2**30 + 1
    return data


def _kernel_publish(model, launch, data, previous=(None, None), **options):
    from neuron_sim.io.state.batch_view_step import kernel as device

    size = len(options['frame'])
    options.setdefault('ready', np.ones(size, bool))
    expected = reference(model, data, nenv=size, previous=previous[1], **options)
    actual = device.batch_view_step(model, data, nenv=size, previous=previous[0], launch=launch, **options)
    for name in ('generation', 'frame', 'ready', 'committed', *BINDING.reads):
        got, want = (getattr(item.data if name in BINDING.reads else item, name) for item in (actual, expected))
        np.testing.assert_array_equal(got, want, strict=True, err_msg=name)
        assert not got.flags.writeable
    return actual, expected


def _compare(actual, expected):
    assert actual.keys() == expected.keys() == VIEW_AXES.keys()
    for name, want in expected.items():
        np.testing.assert_array_equal(actual[name], want, strict=True, err_msg=name)


def _read(pair, **selection):
    actual, expected = (item.read(**selection) for item in pair)
    _compare(actual, expected)
    return actual


@pytest.fixture(scope='module')
def initial(kernel_model, launch):
    data = _kernel_data(kernel_model, 7, 11)
    data.qpos[3] = np.nan
    data.cvel[3] = np.inf
    data.contact_dist[3, 2] = np.nan
    pair = _kernel_publish(kernel_model, launch, data, frame=np.arange(7) + 2**48,
                           ready=[True, True, False, True, True, True, True])
    data.qpos[:] = -111
    return pair


@pytest.mark.parametrize('selection', [
    {}, dict(env_ids=[]), dict(joint_ids=[]), dict(body_ids=[]), dict(slot_ids=[]),
    dict(joint_ids=[2, 1, 2], slot_ids=[2, 3, 2]), dict(joint_ids=[2], body_ids=[], slot_ids=[]),
    dict(env_ids=[6, 0, 3, 2, 6], body_ids=[3, 1, 3], slot_ids=[4, 2, 0, 1], joint_ids=[2, 0, 1, 0]),
])
def test_selections(initial, selection):
    view = _read(initial, **selection)
    for array in view.values():
        array[...] = 0


@pytest.mark.simulator
def test_versions(kernel_model, launch, initial):
    from neuron_sim.io.state.batch_view_step import kernel as device

    kernel = device.build(kernel_model)
    epoch = np.array([0, 0, 2**45, 1, 0, 0, 0])
    frame = np.array([2**48 + 1, 2**48 + 1, 0, 0, 2**48 + 5, 2**48 + 4, 2**48 + 7])
    versions = {name: (epoch.copy(), frame.copy()) for name in BINDING.reads}
    versions['qvel'][1][0] -= 1
    versions['contact_frame'][0][4] += 1
    data = _kernel_data(kernel_model, 7, 55)
    data.contact_cand[6, 2] = -1
    data.qpos[0] = np.nan
    current = _kernel_publish(kernel_model, launch, data, initial, generation=epoch, frame=frame,
                              field_versions=versions, ready=[True, True, True, False, True, True, True])
    view = _read(current, env_ids=[3, 2, 6, 0, 1, 4, 5, 6], slot_ids=[2, 0], joint_ids=[0, 2])
    assert view['committed'].tolist() == [False, True, True, False, False, False, False, True]
    assert not view['contact_valid'][2, 0] and view['frame'][0] == -1
    replay = _kernel_publish(kernel_model, launch, _kernel_data(kernel_model, 7, 99), current,
                             frame=np.full(7, 2**62))
    _read(replay, env_ids=[2, 3, 0], joint_ids=[1])
    assert device.build(kernel_model) is kernel


@pytest.mark.parametrize('size', [1, 129])
def test_tail(kernel_model, launch, size):
    data = _kernel_data(kernel_model, size, 71)
    data.contact_cand[0] = np.arange(5)
    data.contact_geom[0] = [1, 2]
    data.contact_dist[0] = -1
    pair = _kernel_publish(kernel_model, launch, data, frame=np.arange(size) + 65535)
    rows = [size - 1, 0, size // 2, size - 1, *range(size - 1, -1, -1)]
    view = _read(pair, env_ids=rows, joint_ids=[1, 0, 2], body_ids=[2, 0])
    assert view['contact_valid'][1].all()
    np.testing.assert_array_equal(view['qpos'][0, 0, :4], data.qpos[size - 1, 7:11])
    np.testing.assert_array_equal(view['xpos'][0, 0], data.xpos[size - 1, 2])


def test_empty_model(launch):
    model = put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    pair = _kernel_publish(model, launch, make_data(model, 1, np.float32), frame=[-1])
    _read(pair)


def test_empty_batch(kernel_model, launch):
    pair = _kernel_publish(kernel_model, launch, _kernel_data(kernel_model, 0, 12), frame=np.empty(0, np.int64))
    _read(pair)


def test_bounds(initial):
    for key, ids in [('env_ids', [7]), ('body_ids', [-1]), ('slot_ids', [5]), ('joint_ids', [1, True])]:
        with pytest.raises((ValueError, IndexError)):
            initial[0].read(**{key: ids})


@pytest.mark.simulator
def test_history_identity(kernel_model, initial):
    from neuron_sim.io.state.batch_view_step import kernel as device

    data = _kernel_data(kernel_model, 7, 31)
    with pytest.raises(ValueError, match='identity'):
        device.batch_view_step(kernel_model, data, nenv=6, frame=np.arange(6), ready=np.ones(6, bool),
                               previous=initial[0])
    with pytest.raises(ValueError, match='version'):
        device.batch_view_step(kernel_model, data, nenv=7, frame=np.arange(7), ready=np.ones(7, bool),
                               field_versions={})


def test_corrupt_request(initial):
    def swapped(kernel, *ports):
        objects = ports[2].copy()
        objects[..., 1] = 0
        return initial[0]._launch(kernel, *ports[:2], objects, ports[3])

    broken = replace(initial[0], _launch=swapped)
    with pytest.raises(AssertionError, match='body_ids'):
        _read((broken, initial[1]), body_ids=[2, 1], env_ids=[0, 1])


BODY = ('xpos', 'xquat', 'cvel')
CONTACT = ('contact_cand', 'contact_geom', 'contact_dist', 'contact_includemargin', 'contact_pos', 'contact_frame')
FIELDS = ('time', 'qpos', 'qvel', *BODY, *CONTACT)
COLUMNS = {'qpos': (range(7), range(7, 11), range(11, 12)),
           'qvel': (range(6), range(6, 9), range(9, 10))}


@pytest.fixture(scope='module')
def reference_model():
    return put_model(mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom type="plane" size="1 1 .1"/>
      <body><freejoint/><geom size=".2"/>
        <body><joint type="ball"/><geom size=".1"/></body>
      </body>
      <body><joint/><geom size=".1"/></body>
    </worldbody></mujoco>'''))


def _reference_data(model, dtype=np.float32, size=5, offset=0):
    data = make_data(model, size, dtype)
    for index, name in enumerate(FIELDS):
        array = getattr(data, name)
        array[:] = offset + 10000 * index + np.arange(array.size).reshape(array.shape)
    data.contact_cand[:] = np.arange(data.contact_cand.shape[1])
    data.contact_geom[:] = [1, 2]
    data.contact_geom[:, 2] = [3, 0]
    data.contact_cand[:, 1] = -1
    data.contact_dist[:, 3] = data.contact_includemargin[:, 3]
    data.contact_geom[::2, 0] = -1
    return data


def _reference_publish(model, data, nenv=4, number=1, **options):
    options.setdefault('ready', np.ones(nenv, bool))
    return batch_view_step(model, data, nenv=nenv, frame=np.full(nenv, number), **options)


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _check_row(view, index, data, row, joints, bodies, slots):
    _equal(view['time'][index], data.time[row])
    for name, columns in COLUMNS.items():
        width = max((len(columns[joint]) for joint in joints), default=0)
        for request, joint in enumerate(joints):
            values = np.zeros(width, dtype=data.dtype)
            addresses = np.full(width, -1, dtype=np.intp)
            for component, column in enumerate(columns[joint]):
                values[component] = getattr(data, name)[row, column]
                addresses[component] = column
            _equal(view[name][index, request], values)
            _equal(view[name + '_valid'][index, request], addresses != -1)
            _equal(view[name + '_adr'][index, request], addresses)
    for request, body in enumerate(bodies):
        assert view['body_valid'][index, request]
        for name in BODY:
            _equal(view[name][index, request], getattr(data, name)[row, body])
    for request, slot in enumerate(slots):
        active = slot not in (1, 3) and not (slot == 0 and row % 2 == 0)
        assert view['contact_valid'][index, request] == active
        for name in CONTACT:
            expected = getattr(data, name)[row, slot]
            if not active:
                expected = np.full_like(expected, -1 if name in ('contact_geom', 'contact_cand') else 0)
            _equal(view[name][index, request], expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cartesian_identity(reference_model, dtype, nenv):
    data = _reference_data(reference_model, dtype, nenv + 1)
    rows = [nenv - 1, 0, nenv - 1, nenv // 2]
    joints, bodies, slots = [2, 0, 1, 0], [3, 1, 0, 1], [2, 0, 3, 1, 2]
    snapshot = _reference_publish(reference_model, data, nenv)
    view = snapshot.read(env_ids=rows, joint_ids=joints, body_ids=bodies, slot_ids=slots)
    assert BINDING.reads == FIELDS and not BINDING.writes
    assert view.keys() == VIEW_AXES.keys()
    for name, ids in zip(('env_ids', 'joint_ids', 'body_ids', 'slot_ids'), (rows, joints, bodies, slots), strict=True):
        _equal(view[name], np.asarray(ids, dtype=np.intp))
    for index, row in enumerate(rows):
        _check_row(view, index, data, row, joints, bodies, slots)
    for name in FIELDS:
        _equal(getattr(snapshot.data, name), getattr(data, name)[:nenv])
        assert not np.shares_memory(getattr(snapshot.data, name), getattr(data, name))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_versions_hold_entire_row(reference_model, dtype):
    first = _reference_data(reference_model, dtype)
    second = _reference_data(reference_model, dtype, offset=300000)
    old = _reference_publish(reference_model, first)
    versions = {name: (np.zeros(4, int), np.full(4, 2)) for name in FIELDS}
    versions['qvel'][1][0] = 1
    versions['contact_frame'][0][2] = 1
    versions['xpos'][1][3] = 3
    current = _reference_publish(reference_model, second, number=2, field_versions=versions, previous=old)
    view = current.read(env_ids=[3, 1, 2, 0, 1])
    _equal(view['frame'], np.array([1, 2, 1, 1, 2]))
    _equal(view['committed'], np.array([False, True, False, False, True]))
    for index, row in enumerate([3, 1, 2, 0, 1]):
        _check_row(view, index, second if row == 1 else first, row, range(3), range(4), range(5))
    for name in FIELDS:
        _equal(getattr(old.data, name), getattr(first, name)[:4])


def test_refresh_expires_slot_and_detaches_copies(reference_model):
    data = _reference_data(reference_model)
    first = _reference_publish(reference_model, data)
    data.contact_cand[1, 2] = -1
    data.contact_pos[1, 2] = np.nan
    data.qpos[1] += 20
    second = _reference_publish(reference_model, data, number=2, previous=first)
    data.qpos[:] = -99
    view = second.read()
    assert first.read()['contact_valid'][1, 2] and not view['contact_valid'][1, 2]
    assert not view['contact_pos'][1, 2].any()
    assert np.all(view['contact_geom'][1, 2] == -1)
    _equal(view['qpos'][1, 0], first.read()['qpos'][1, 0] + 20)
    for array in view.values():
        array[...] = 0
    assert second.read()['qpos'][1, 0, 0] == 10032
    assert second.read()['frame'][1] == 2
    with pytest.raises(ValueError):
        second.data.qpos[1] = 0


def test_unready_reset_and_replay(reference_model):
    data = _reference_data(reference_model)
    first = _reference_publish(reference_model, data, number=7, ready=[False, True, True, True])
    second = _reference_publish(reference_model, data, number=0, previous=first, generation=[0, 1, 1, 0],
                                ready=[False, False, True, True])
    view = second.read()
    _equal(view['generation'], np.array([0, 1, 1, 0]))
    _equal(view['frame'], np.array([-1, -1, 0, 7]))
    _equal(view['ready'], np.array([False, False, True, True]))
    _equal(view['committed'], np.array([False, False, True, False]))
    for name in (*FIELDS, 'body_valid', 'contact_valid', 'qpos_valid', 'qvel_valid', 'qpos_adr', 'qvel_adr'):
        fill = -1 if name in ('contact_cand', 'contact_geom', 'qpos_adr', 'qvel_adr') else 0
        assert np.all(view[name][:2] == fill), name
    replay = _reference_publish(reference_model, _reference_data(reference_model, offset=200000), number=7,
                                previous=second)
    _equal(replay.committed, np.array([True, False, False, False]))
    for name in FIELDS:
        _equal(getattr(replay.data, name)[1:], getattr(second.data, name)[1:])


@pytest.mark.parametrize('key', ['env_ids', 'joint_ids', 'body_ids', 'slot_ids'])
def test_empty_selection(reference_model, key):
    view = _reference_publish(reference_model, _reference_data(reference_model)).read(**{key: []})
    axis = key.split('_')[0]
    for name, axes in VIEW_AXES.items():
        if axis in axes:
            assert view[name].shape[axes.index(axis)] == 0
    assert view['time'].size == (0 if key == 'env_ids' else 4)


def test_empty_batch_and_narrow_joints(reference_model):
    empty = _reference_publish(reference_model, _reference_data(reference_model, size=0), nenv=0).read()
    assert empty['qpos'].shape == (0, 3, 0)
    assert empty['contact_frame'].shape == (0, 5, 3, 3)
    view = _reference_publish(reference_model, _reference_data(reference_model)).read(joint_ids=[2, 1, 2])
    assert view['qpos'].shape == (4, 3, 4)
    assert view['qvel'].shape == (4, 3, 3)


def test_no_joints_or_contact_capacity():
    model = put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    view = _reference_publish(model, make_data(model, 4)).read()
    assert view['qpos'].shape == view['qvel'].shape == (4, 0, 0)
    assert view['contact_valid'].shape == (4, 0)
    assert view['contact_geom'].shape == (4, 0, 2)
    assert view['body_valid'].shape == (4, 1)


def test_row_versions_and_incomplete_refresh(reference_model):
    data = _reference_data(reference_model)
    first = batch_view_step(reference_model, data, nenv=4, frame=[4, 10, 2, 9], ready=np.ones(4, bool))
    second = batch_view_step(reference_model, _reference_data(reference_model, offset=200000), nenv=4,
                             frame=[5, 9, 3, 11], ready=[True, True, False, True], previous=first)
    view = second.read(env_ids=[2, 3, 0, 1, 2])
    _equal(view['frame'], np.array([2, 11, 5, 10, 2]))
    _equal(view['committed'], np.array([False, True, True, False, False]))
    _equal(view['time'], np.array([2, 200003, 200000, 1, 2], dtype=np.float32))


@pytest.mark.parametrize(('key', 'ids'), [('env_ids', [4]), ('joint_ids', [-1]), ('body_ids', [4]),
                                          ('slot_ids', [5]), ('env_ids', [1, True]), ('body_ids', [[2]])])
def test_invalid_selection(reference_model, key, ids):
    snapshot = _reference_publish(reference_model, _reference_data(reference_model))
    with pytest.raises((IndexError, ValueError)):
        snapshot.read(**{key: ids})


def test_reject_incomplete_metadata_or_incompatible_axes(reference_model):
    data = _reference_data(reference_model)
    with pytest.raises(ValueError, match='every state field'):
        _reference_publish(reference_model, data, field_versions={})
    with pytest.raises(ValueError, match='readiness'):
        _reference_publish(reference_model, data, ready=np.ones(5, bool))
    with pytest.raises(ValueError, match='xpos'):
        _reference_publish(reference_model, data.replace(xpos=data.xpos.swapaxes(1, 2)))
    with pytest.raises(ValueError, match='identity'):
        _reference_publish(reference_model, data, nenv=3, previous=_reference_publish(reference_model, data))

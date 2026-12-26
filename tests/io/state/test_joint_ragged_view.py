"""Independent scalar address checks for joint snapshots and restores, and both device paths compared with them."""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime.loader import compile_source, make_data, put_model
from neuron_sim.io.state.joint_ragged_view.reference import joint_ragged_view, restore_joint_ragged_view
from neuron_sim.types import Model, Option, make_data_class

State = make_data_class(('qpos', 'qvel'))


def _kernel_model(pos=0, vel=11):
    tables = dict(jnt_type=[3, 1, 0, 2], jnt_qposadr=[12, 2, 15, pos], jnt_dofadr=[0, 13, 4, vel])
    return Model(Option(), dict(njnt=4, nq=22, nv=16),
                 {name: np.array(values) for name, values in tables.items()}, {}, np.float32)


@pytest.fixture(scope='module')
def model():
    return _kernel_model()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.state.joint_ragged_view import kernel

    if request.param == 'nki':
        def simulate(model, batch):
            result, info = _conv.run_segment(model, batch, kernel.BINDING.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('joint_ragged_view', 'kernel')
            return result
        return simulate

    from tests.support.compiled import fresh

    compiler = fresh()
    launches = count()

    def compiled(model, batch):
        leaf = kernel.build(model)
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        chunks = {name: [] for name in leaf.writes}
        for args in leaf.batches(batch):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = compiler.instruction_counts(str(folder))
            assert stats['COPY_PREDICATED'] and stats['TENSOR_REDUCE']
            for name, output in zip(leaf.writes, outputs, strict=True):
                host = getattr(batch, name)
                assert output.dtype == (np.int32 if host.dtype == bool else host.dtype)
                if host.dtype == bool:
                    assert np.isin(output, [0, 1]).all()
                chunks[name].append(output.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
        return batch.replace(**{name: np.concatenate(parts)[:batch.nenv] for name, parts in chunks.items()})

    return compiled


def _input(nenv, mode):
    from neuron_sim.io.state.joint_ragged_view import kernel

    rng = np.random.default_rng(102 + nenv)

    def words(*shape):
        values = rng.normal(size=(nenv, *shape)).astype(np.float32)
        values.reshape(nenv, -1)[:, :6] = np.array([0x80000000, 0x7fc01234, 0x7f800000, 0xff800000,
                                                    0x00000001, 0x80000001], np.uint32).view(np.float32)
        return values

    state = State(nenv, np.float32, words(22), words(16))
    ids = np.tile([2, 1, 0], (nenv, 1))
    ids[1::3] = [3, 0, 1]
    ids[2::3] = [-1, 2, 3]
    pos = rng.random((nenv, 3, 7)) < .5
    vel = rng.random((nenv, 3, 6)) < .5
    if mode == 'read':
        ids[::2] = [2, 2, 1]
        pos = vel = False
    elif mode == 'invalid':
        ids[::2] = [-1, 4, 2147483647]
        ids[1::2] = [-2147483648, 3, -1]
        pos = vel = True
    elif mode == 'slots':
        pos = ids == 1
        vel = ids != 1
    elif mode in ('disjoint', 'pos_conflict', 'vel_conflict'):
        ids[::2] = [1, 1, 2]
        pos[::2, 0] = vel[::2, 0] = False
        pos[::2, 1] = vel[::2, 1] = True
        pos[::2, 0, ::2] = vel[::2, 0, ::2] = True
        pos[::2, 1, ::2] = vel[::2, 1, ::2] = False
        pos[::2, 0, 3] = mode == 'pos_conflict'
        vel[::2, 1, 2] = mode == 'vel_conflict'
        pos[::2, 2] = vel[::2, 2] = True
    elif mode == 'alias':
        ids[::2] = [3, 1, 2]
        ids[1::2] = [0, 1, 2]
        pos = vel = True
    return kernel.bind(state, ids, qpos_restore=words(3, 7), qvel_restore=words(3, 6),
                       qpos_mask=pos, qvel_mask=vel)


def _kernel_equal(actual, expected, name):
    assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype), name
    np.testing.assert_array_equal(actual.view(np.uint32) if actual.dtype == np.float32 else actual,
                                  expected.view(np.uint32) if expected.dtype == np.float32 else expected,
                                  err_msg=name)


def _check(model, batch, result):
    for env, ids in enumerate(batch.joint_ids):
        state = State(1, np.float32, batch.qpos[env:env + 1], batch.qvel[env:env + 1])
        slots = np.flatnonzero((ids >= 0) & (ids < model.njnt))
        view = joint_ragged_view(model, state, [0] * len(slots), ids[slots])
        masks = {}
        for name, width in (('qpos', 7), ('qvel', 6)):
            values = getattr(view, name)
            stop = values.shape[1]
            for suffix, reference, fill, dtype in (
                ('_adr', getattr(view, name + '_adr'), -1, np.int32),
                ('_valid', getattr(view, name + '_valid'), False, bool),
                ('_view', values, 0, np.float32),
            ):
                expected = np.full((len(ids), width), fill, dtype)
                expected[slots, :stop] = reference
                _kernel_equal(getattr(result, name + suffix)[env], expected, name + suffix)
            values[:] = getattr(batch, name + '_restore')[env, slots, :stop]
            masks[name + '_mask'] = getattr(batch, name + '_mask')[env, slots, :stop]
        try:
            expected = restore_joint_ragged_view(model, state, view, **masks)
            conflict = False
        except ValueError as error:
            assert 'conflicting joint writes' in str(error)
            expected, conflict = state, True
        assert result.conflict[env] == conflict
        for name in ('qpos', 'qvel'):
            _kernel_equal(getattr(result, name)[env], getattr(expected, name)[0], name)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('mode', ['read', 'invalid', 'slots', 'components', 'disjoint', 'pos_conflict', 'vel_conflict'])
def test_requests(run, model, nenv, mode):
    from neuron_sim.io.state.joint_ragged_view import kernel

    batch = _input(nenv, mode)
    before = {name: getattr(batch, name).tobytes() for name in kernel.BINDING.reads}
    result = run(model, batch)
    for name, original in before.items():
        assert getattr(batch, name).tobytes() == original
    _check(model, batch, result)


@pytest.mark.simulator
@pytest.mark.parametrize('model', [_kernel_model(pos=5), _kernel_model(vel=14)])
def test_overlapping_columns(run, model):
    batch = _input(7, 'alias')
    result = run(model, batch)
    assert result.conflict[0] and not result.conflict[1]
    _check(model, batch, result)


@pytest.mark.simulator
def test_reuse_and_permutation(run, model):
    from neuron_sim.io.state.joint_ragged_view import kernel

    leaf = kernel.build(model)
    batch = _input(129, 'pos_conflict')
    original = run(model, batch)
    order = np.random.default_rng(24).permutation(batch.nenv)
    shuffled = batch.replace(**{name: getattr(batch, name)[order] for name in leaf.reads})
    result = run(model, shuffled)
    for name in leaf.writes:
        _kernel_equal(getattr(result, name), getattr(original, name)[order], name)
    switched = _input(7, 'slots')
    _check(model, switched, run(model, switched))
    assert leaf is kernel.build(model)


@pytest.mark.simulator
def test_wrong_address_detected(run, model):
    batch = _input(7, 'components')
    wrong = run(_kernel_model(vel=10), batch)
    with pytest.raises(AssertionError, match='qvel_adr'):
        _check(model, batch, wrong)


@pytest.mark.simulator
def test_kernel_loaded_model(run):
    bodies = ''.join(f'<body><joint type="{kind}"/><geom size=".1"/></body>'
                     for kind in ('slide', 'free', 'hinge', 'ball'))
    model = put_model(compile_source(f'<mujoco><worldbody>{bodies}</worldbody></mujoco>'))
    data = make_data(model, 7, np.float32)
    data.qpos[:] = np.arange(data.qpos.size).reshape(data.qpos.shape)
    data.qvel[:] = -np.arange(data.qvel.size).reshape(data.qvel.shape)
    batch = _input(7, 'components').replace(qpos=data.qpos, qvel=data.qvel)
    _check(model, batch, run(model, batch))


Batch = make_data_class(('qpos', 'qvel', 'time', 'ctrl', 'qacc_warmstart'))
POSITION = ((12,), (2, 3, 4, 5), (15, 16, 17, 18, 19, 20, 21), (0,))
VELOCITY = ((0,), (13, 14, 15), (4, 5, 6, 7, 8, 9), (11,))


def _reference_model(**changes):
    tables = dict(jnt_type=[3, 1, 0, 2], jnt_qposadr=[12, 2, 15, 0], jnt_dofadr=[0, 13, 4, 11])
    tables.update(changes)
    return Model(Option(), dict(njnt=4, nq=22, nv=16),
                 {name: np.asarray(values) for name, values in tables.items()}, {}, np.float64)


def _batch(nenv=7, dtype=np.float32):
    rng = np.random.default_rng(28)

    def sample(width):
        return rng.normal(size=(nenv, width)).astype(dtype)

    return Batch(nenv, dtype, sample(22), sample(16), sample(1)[:, 0], sample(2), sample(16))


def _reference_equal(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _check_data(actual, expected):
    assert (actual.nenv, actual.dtype) == (expected.nenv, expected.dtype)
    for name, array in vars(expected).items():
        if isinstance(array, np.ndarray):
            _reference_equal(getattr(actual, name), array)


def _scalar_view(data, rows, joints, position=POSITION, velocity=VELOCITY):
    result = dict(env_ids=np.array(rows, dtype=np.intp), joint_ids=np.array(joints, dtype=np.intp))
    for field, columns in (('qpos', position), ('qvel', velocity)):
        width = max((len(columns[joint]) for joint in joints), default=0)
        shape = len(rows), width
        values = np.zeros(shape, dtype=data.dtype)
        valid = np.zeros(shape, dtype=bool)
        addresses = np.full(shape, -1, dtype=np.intp)
        for request, (row, joint) in enumerate(zip(rows, joints, strict=True)):
            for component, column in enumerate(columns[joint]):
                values[request, component] = getattr(data, field)[row, column]
                valid[request, component] = True
                addresses[request, component] = column
        result.update({field: values, field + '_valid': valid, field + '_adr': addresses})
    return result


def _check_view(view, expected):
    assert set(view._fields) == set(expected)
    for name, array in expected.items():
        _reference_equal(getattr(view, name), array)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,rows,joints', [
    (0, [], []), (7, [], []), (1, [0, 0], [3, 0]), (7, [5, 2, 0], [1, 3, 0]),
    (1, [0] * 4, [2, 3, 0, 1]), (129, [128, 0, 127, 128, 6], [0, 1, 2, 3, 2]),
])
def test_scalar_round_trip(dtype, nenv, rows, joints):
    model, data = _reference_model(), _batch(nenv, dtype)
    before = _batch(nenv, dtype)
    expected = _scalar_view(before, rows, joints)
    view = joint_ragged_view(model, data, rows, joints)
    _check_view(view, expected)
    _check_data(data, before)
    changed = data.replace(qpos=-data.qpos, qvel=-data.qvel)
    restored = restore_joint_ragged_view(model, changed, view)
    wanted = before.replace(qpos=-before.qpos, qvel=-before.qvel)
    for row, joint in zip(rows, joints, strict=True):
        for column in POSITION[joint]:
            wanted.qpos[row, column] = before.qpos[row, column]
        for column in VELOCITY[joint]:
            wanted.qvel[row, column] = before.qvel[row, column]
    _check_data(restored, wanted)
    _check_view(joint_ragged_view(model, restored, rows, joints), expected)
    _check_view(view, expected)
    _reference_equal(changed.qpos, -before.qpos)
    _reference_equal(changed.qvel, -before.qvel)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_loaded_model(dtype):
    source = '<mujoco><worldbody>' + ''.join(
        f'<body><joint type="{kind}"/><geom size=".1"/></body>' for kind in ('free', 'slide', 'ball', 'hinge')
    ) + '</worldbody></mujoco>'
    model = put_model(compile_source(source))
    data = make_data(model, 2, dtype)
    data.qpos[:] = np.arange(26).reshape(2, 13)
    data.qvel[:] = -np.arange(22).reshape(2, 11)
    rows, joints = [1, 0, 1, 0], [3, 0, 2, 1]
    expected = _scalar_view(data, rows, joints, (range(7), (7,), range(8, 12), (12,)),
                            (range(6), (6,), range(7, 10), (10,)))
    view = joint_ragged_view(model, data, rows, joints)
    _check_view(view, expected)
    _check_data(restore_joint_ragged_view(model, data, view), data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pos,vel', [(True, False), (False, True), (False, False), (True, True)])
def test_selective_restore(dtype, pos, vel):
    model, data = _reference_model(), _batch(dtype=dtype)
    rows, joints = [6, 0, 2, 6], [1, 2, 0, 3]
    view = joint_ragged_view(model, data, rows, joints)
    view.qpos.fill(np.nan)
    view.qvel.fill(-np.inf)
    wanted = _batch(dtype=dtype)
    for row, joint in zip(rows, joints, strict=True):
        if pos:
            for column in POSITION[joint]:
                wanted.qpos[row, column] = np.nan
        if vel:
            for column in VELOCITY[joint]:
                wanted.qvel[row, column] = -np.inf
    result = restore_joint_ragged_view(model, data, view, qpos_mask=pos, qvel_mask=vel)
    _check_data(result, wanted)
    _check_data(data, _batch(dtype=dtype))


def test_no_joints():
    model = put_model(compile_source('<mujoco/>'))
    data = make_data(model, 7)
    view = joint_ragged_view(model, data, [], [])
    _check_view(view, _scalar_view(data, [], []))
    _check_data(restore_joint_ragged_view(model, data, view), data)


def test_restore_rechecks_environment():
    model, data = _reference_model(), _batch()
    view = joint_ragged_view(model, data, [0, 6], [1, 2])
    view.qpos.fill(100)
    target = _batch(6)
    with pytest.raises(IndexError):
        restore_joint_ragged_view(model, target, view)
    _check_data(target, _batch(6))


def test_repeat_reads_disjoint_writes():
    model, data = _reference_model(), _batch()
    rows = np.array([4, 4, 4], dtype=np.uint32)
    joints = np.array([1, 1, 0])
    view = joint_ragged_view(model, data, rows, joints)
    expected = _scalar_view(data, rows, joints)
    rows[:] = joints[:] = 0
    _check_view(view, expected)
    view.qpos[0] = -0.0
    view.qpos[1] = 42
    view.qvel[1] = 99
    view.qvel[2] = -7
    mask = np.array([[True, False, True, False], [False, True, False, False], [False, True, True, True]])
    result = restore_joint_ragged_view(model, data, view, qpos_mask=mask, qvel_mask=[False, True, True])
    wanted = _batch()
    wanted.qpos[4, [2, 4]] = -0.0
    wanted.qpos[4, 3] = 42
    wanted.qvel[4, 13:16] = 99
    wanted.qvel[4, 0] = -7
    _check_data(result, wanted)
    _check_data(data, _batch())


@pytest.mark.parametrize('rows,joints,error', [
    ([-1], [0], IndexError), ([7], [1], IndexError), ([0], [-1], IndexError), ([1], [4], IndexError),
    ([2], np.array([2**64 - 1], dtype=np.uint64), IndexError), ([True, 2], [1, 3], ValueError),
    ([0], [False], ValueError), ([1.0], [0], ValueError), ([1], [2.5], ValueError),
    ([[1]], [0], ValueError), ([1], 0, ValueError), ([1, 2], [0], ValueError),
])
def test_invalid_identity(rows, joints, error):
    with pytest.raises(error):
        joint_ragged_view(_reference_model(), _batch(), rows, joints)


@pytest.mark.parametrize('changes', [
    dict(jnt_type=[3, -1, 0, 2]), dict(jnt_type=[3, 4, 0, 2]), dict(jnt_type=[3., 1., 0., 2.]),
    dict(jnt_qposadr=[12, -1, 15, 0]), dict(jnt_qposadr=[12, 19, 15, 0]),
    dict(jnt_dofadr=[0, 14, 4, 11]), dict(jnt_dofadr=[0, 13, 4]),
])
def test_invalid_layout(changes):
    with pytest.raises(ValueError):
        joint_ragged_view(_reference_model(**changes), _batch(), [0, 6], [0, 1])


@pytest.mark.parametrize('changes,joints,mask', [
    ({}, [3, 1, 1], {}), ({}, [3, 1, 1], dict(qpos_mask=[True, True, False])),
    (dict(jnt_qposadr=[12, 2, 15, 5]), [0, 1, 3], {}),
    (dict(jnt_dofadr=[0, 13, 4, 14]), [0, 1, 3], {}),
])
def test_conflict_is_atomic(changes, joints, mask):
    model, data = _reference_model(**changes), _batch()
    view = joint_ragged_view(model, data, [0, 2, 2], joints)
    view.qpos.fill(31)
    view.qvel.fill(32)
    with pytest.raises(ValueError, match='conflict'):
        restore_joint_ragged_view(model, data, view, **mask)
    _check_data(data, _batch())


@pytest.mark.parametrize('name', ['qpos_adr', 'qvel_adr', 'qpos_valid', 'qvel_valid', 'qpos', 'qvel', 'joint_ids'])
def test_invalid_snapshot(name):
    model, data = _reference_model(), _batch()
    view = joint_ragged_view(model, data, [0, 5], [2, 1])
    view.qpos.fill(100)
    if name in ('qpos', 'qvel'):
        view = view._replace(**{name: getattr(view, name).astype(np.float64)})
    elif name == 'joint_ids':
        view.joint_ids[1] = 3
    else:
        getattr(view, name)[1, 0] = 0
    with pytest.raises(ValueError):
        restore_joint_ragged_view(model, data, view)
    _check_data(data, _batch())


@pytest.mark.parametrize('mask', [1, [True], [[True, False]], [1, 0]])
def test_invalid_velocity_mask(mask):
    model, data = _reference_model(), _batch()
    view = joint_ragged_view(model, data, [1, 2], [0, 2])
    view.qpos.fill(33)
    with pytest.raises(ValueError, match='mask'):
        restore_joint_ragged_view(model, data, view, qvel_mask=mask)
    _check_data(data, _batch())

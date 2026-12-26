"""Run identical contact sequences through the NKI and compiled trn2 simulators."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.core.contact_slip_view.reference import contact_slip_view as reference
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_slip_view.reference import contact_slip_view
from tests.support import compiled


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom size="1"/>
      <body><freejoint/><geom size="1"/><geom size=".3" pos="1 0 0"/></body>
      <body><freejoint/><geom size="1"/>
        <body pos="1 0 0"><joint/><geom size=".5"/></body>
      </body>
    </worldbody></mujoco>'''))


def _launch(kernel, fields, level, folder):
    from neuron_sim.contact.core.contact_slip_view import kernel as device

    batches = []
    for index, args in enumerate(kernel.batches(fields)):
        if level == 'nki':
            result = kernel.simulate_batch(*args)
        else:
            compiler = compiled.namespace()
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, result = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(path),
                                                     simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
        for mask in (result[0], result[6]):
            assert mask.dtype == np.int32 and np.isin(mask, [0, 1]).all()
        batches.append(result)
    return device.unpack(fields, batches)


def _check(actual, expected):
    for result, target in ((actual[:-1], expected[:-1]), (actual.pairs, expected.pairs)):
        for value, truth in zip(result, target, strict=True):
            assert value.shape == truth.shape and value.dtype == truth.dtype
            if truth.dtype != np.float32:
                np.testing.assert_array_equal(value, truth)
                continue
            error = np.abs(value.astype(float) - truth)
            ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(truth.astype(float)) + 1))
            assert ratio.max(initial=0) <= 1
    for array in actual[1:-1]:
        assert not array[~expected.active].view(np.uint32).any()


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv,frames', [
    ('rolling', 1, 1), ('offset', 7, 1), ('reverse', 3, 2), ('same_body', 1, 1),
    ('frame', 5, 2), ('history', 7, 5), ('reset', 129, 2), ('full', 129, 2), ('empty', 1, 1),
])
def test_motion(model, level, case, nenv, frames, tmp_path):
    from neuron_sim.contact.core.contact_slip_view import kernel as device

    kernel = device.build(model)
    data = loader.make_data(model, nenv, np.float32)
    size = data.contact_cand.shape[1]
    data.contact_cand[:, 0] = 0
    data.contact_geom[:, 0] = [1, 4]
    data.contact_pos[:, 0] = [3, 4, 5]
    data.contact_frame[:] = np.eye(3)
    data.cvel[:, 1] = [2, 0, 1, 3, 4, 5]
    data.cvel[:, 3] = [-1, 2, 3, -2, 1, 4]
    data.subtree_com[:, 1:] = [[3, 2, 5], [2, 4, 5], [9, 9, 9]]
    force = np.full((nenv, size, 6), np.nan, np.float32)
    force[:, 0] = [100, -2, 3, 7, 8, 9]
    generation = np.full(nenv, 2**48, np.int64)
    reset = np.zeros(nenv, bool)
    dt = np.float32(.125)
    expected = actual = None
    rng = np.random.default_rng(161)
    for step in range(frames):
        if case == 'rolling':
            data.contact_geom[:, 0] = [0, 1]
            data.cvel[:, 1] = [0, 0, 3, 6, 0, 0]
        elif case == 'same_body':
            data.contact_geom[:, 0] = [1, 2]
        elif case == 'reverse':
            data.cvel[:, 3, 5] = 4 + step * 14
        elif case == 'frame' and step:
            data.contact_frame[:, 0] = [[1, 0, 0], [0, .6, .8], [0, -.8, .6]]
            force[:, 0, 1:3] = [1.2, 3.4]
        elif case == 'history':
            data.contact_cand[:] = -1
            pairs = ([[1, 4], [0, 1], [4, 1]], [[4, 1], [1, 4], [0, 1]], [[1, 4]], [], [[4, 1]])[step]
            for slot, pair in enumerate(pairs):
                data.contact_cand[:, slot] = slot
                data.contact_geom[:, slot] = pair
                data.contact_pos[:, slot] = [3, 4, 5 + slot]
                force[:, slot, 1:3] = [-2, slot + 1]
                force[:, slot, [0, 3, 4, 5]] = 0
        elif case == 'reset':
            data.cvel[:, 3, 5] = np.arange(nenv) + 12
            if step:
                generation[127] += 1
                generation[1] += 2**48
                reset[[0, 128]] = True
        elif case == 'full':
            data.contact_cand[:] = np.arange(size)
            data.contact_geom[:] = np.array([[0, 1], [4, 1], [1, 4], [2, 3]])[rng.integers(4, size=(nenv, size))]
            for array in (data.cvel, data.subtree_com, data.contact_pos, force):
                array[:] = rng.uniform(-1, 1, array.shape)
            data.contact_frame[:] = np.linalg.qr(rng.normal(size=data.contact_frame.shape))[0]
            dt = np.float32(.013)
        elif case == 'empty':
            data.contact_cand[:] = -1
            for array in (data.cvel, data.contact_frame, data.contact_pos, force):
                array[:] = np.nan
        args = data, force, dt, generation
        expected = reference(model, *args, previous=expected.pairs if step else None, reset=reset)
        fields = device.pack(*args, previous=actual.pairs if step else None, reset=reset)
        actual = _launch(kernel, fields, level, tmp_path / str(step))
        _check(actual, expected)
        if case in ('rolling', 'same_body'):
            np.testing.assert_array_equal(actual.slip, 0)
            np.testing.assert_array_equal(actual.pairs.work, 0)
        elif case == 'offset':
            np.testing.assert_array_equal(actual.velocity[0, 0], [[1, 4, 9], [-2, 4, 2]])
        elif case == 'reverse':
            assert actual.power[0, 0] == (-21 if step == 0 else 21)


@pytest.mark.simulator
def test_motion_with_a_body_table(model):
    """A body table names other geom ids than the model's: ids 0 and 1 stand for bodies 1 and 3 here."""
    from neuron_sim.contact.core.contact_slip_view import kernel as device

    nenv = 3
    table = np.array([1, 3], np.int32)
    data = loader.make_data(model, nenv, np.float32)
    size = data.contact_cand.shape[1]
    data.contact_cand[:, 0] = 0
    data.contact_geom[:, 0] = [0, 1]
    data.contact_pos[:, 0] = [3, 4, 5]
    data.contact_frame[:] = np.eye(3)
    data.cvel[:, 1] = [2, 0, 1, 3, 4, 5]
    data.cvel[:, 3] = [-1, 2, 3, -2, 1, 4]
    data.subtree_com[:, 1:] = [[3, 2, 5], [2, 4, 5], [9, 9, 9]]
    force = np.zeros((nenv, size, 6), np.float32)
    force[:, 0] = [100, -2, 3, 7, 8, 9]
    generation = np.zeros(nenv, np.int64)
    dt = np.float32(.125)
    kernel = device.build(model, geom_bodyid=table)
    assert kernel is device.build(model, geom_bodyid=list(table))
    assert kernel is not device.build(model)
    expected = reference(model, data, force, dt, generation, geom_bodyid=table)
    actual = _launch(kernel, device.pack(data, force, dt, generation), 'nki', None)
    _check(actual, expected)
    np.testing.assert_array_equal(actual.pairs.key, [[env, 0, 1] for env in range(nenv)])
    np.testing.assert_array_equal(actual.velocity[0, 0], [[1, 4, 9], [-2, 4, 2]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(scope='module')
def reference_model():
    return loader.put_model(mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody>
      <geom size="1"/>
      <body><freejoint/><geom size="1"/></body>
      <body><freejoint/><geom size="1"/>
        <body pos="1 0 0"><joint/><geom size=".5"/></body>
      </body>
    </worldbody></mujoco>'''))


def inputs(model, dtype, nenv=1):
    data = loader.make_data(model, nenv, dtype)
    data.contact_cand[:, 0] = 0
    data.contact_geom[:, 0] = [1, 2]
    data.contact_frame[:] = np.eye(3)
    return dict(model=model, data=data, local_force=np.zeros((*data.contact_cand.shape, 6), dtype),
                dt=dtype(.25), generation=np.zeros(nenv, np.int64))


def test_rolling(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.contact_geom[0, 0] = [0, 1]
    data.subtree_com[0, 1] = [2, 0, 0]
    data.cvel[0, 1] = [0, 0, 3, 0, 6, 0]
    args['local_force'][0, 0] = [11, -4, 5, 0, 1, 2]
    result = contact_slip_view(**args)
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.pairs.work, [0])


def test_offset_both_sides(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.contact_geom[0, 0] = [1, 3]
    data.contact_pos[0, 0] = [3, 4, 5]
    data.subtree_com[0, 1:] = [[3, 2, 5], [2, 4, 5], [9, 9, 9]]
    data.cvel[0, 1] = [2, 0, 1, 3, 4, 5]
    data.cvel[0, 3] = [-1, 2, 3, -2, 1, 4]
    result = contact_slip_view(**args)
    np.testing.assert_array_equal(result.velocity[0, 0], [[1, 4, 9], [-2, 4, 2]])
    np.testing.assert_array_equal(result.slip[0, 0], [0, 0, -7])
    assert result.approach[0, 0] == 3
    assert result.spin[0, 0] == -3


def test_common_rigid_motion(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.subtree_com[0, 1:3] = [[2, 0, 0], [0, 3, 0]]
    data.cvel[0, 1:3] = [[0, 0, 2, 1, 6, 3], [0, 0, 2, -5, 2, 3]]
    data.contact_pos[0, 0] = [4, 5, 6]
    args['local_force'][:] = 7
    result = contact_slip_view(**args)
    np.testing.assert_array_equal(result.velocity[0, 0], [[-9, 10, 3]] * 2)
    for field in result[2:-1]:
        np.testing.assert_array_equal(field, 0)


def test_spin_only(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.contact_frame[0, 0] = np.eye(3)[[2, 0, 1]]
    data.cvel[0, 1:3, 2] = [-2, 3]
    data.contact_pos[0, 0, 2] = 4
    args['local_force'][:] = 8
    result = contact_slip_view(**args)
    assert result.spin[0, 0] == 5
    np.testing.assert_array_equal(result.slip, 0)
    np.testing.assert_array_equal(result.power, 0)


def test_sliding_frame_change_and_reversal(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.cvel[0, 2, 3:] = [2, 3, -4]
    for geom, frame, force, sign in [([1, 2], np.eye(3), [7, -2, 5], 1),
                                    ([1, 2], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], [7, 5, 2], 1),
                                    ([2, 1], np.diag([-1, -1, 1]), [7, -2, -5], -1)]:
        data.contact_geom[0, 0] = geom
        data.contact_frame[0, 0] = frame
        args['local_force'][0, 0, :3] = force
        result = contact_slip_view(**args)
        assert result.approach[0, 0] == -2
        np.testing.assert_array_equal(result.slip[0, 0], [0, sign * 3, -sign * 4])
        assert result.power[0, 0] == -26
        np.testing.assert_array_equal(result.pairs.key, [[0, 1, 2]])
        args['previous'] = result.pairs
    np.testing.assert_array_equal(result.pairs.work, [-19.5])


def test_multipoint_reorder_end_restart(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.cvel[0, 2, 4] = 2
    data.cvel[0, 2, 2] = 1
    data.contact_cand[0, :3] = [0, 1, 2]
    data.contact_geom[0, :3] = [[1, 2], [0, 2], [1, 2]]
    data.contact_pos[0, :3, 0] = [1, 2, 3]
    args['local_force'][0, :3, 1] = [-2, 3, -4]
    first = contact_slip_view(**args).pairs
    np.testing.assert_array_equal(first.key, [[0, 0, 2], [0, 1, 2]])
    np.testing.assert_array_equal(first.count, [1, 2])
    np.testing.assert_array_equal(first.power, [12, -26])
    for field in (data.contact_geom, data.contact_pos, data.contact_cand, args['local_force']):
        field[0, :3] = field[0, [2, 0, 1]]
    second = contact_slip_view(**args, previous=first).pairs
    np.testing.assert_array_equal(second.work, [6, -13])
    data.contact_cand[0, 1:3] = -1
    third = contact_slip_view(**args, previous=second).pairs
    np.testing.assert_array_equal(third.count, [0, 1])
    np.testing.assert_array_equal(third.power, [0, -20])
    np.testing.assert_array_equal(third.work, [6, -18])
    data.contact_cand[:] = -1
    last = contact_slip_view(**args, previous=third).pairs
    np.testing.assert_array_equal(last.key, [[0, 1, 2]])
    np.testing.assert_array_equal(last.work, [-18])
    data.contact_cand[0, 0] = 0
    np.testing.assert_array_equal(contact_slip_view(**args, previous=last).pairs.work, [-5])
    np.testing.assert_array_equal(first.work, [3, -6.5])


def test_generation_and_reset(reference_model, dtype):
    args = inputs(reference_model, dtype, 129)
    data = args['data']
    data.cvel[:, 2, 4] = np.arange(1, 130)
    args['local_force'][:, 0, 1] = -4
    first = contact_slip_view(**args).pairs
    args['generation'][127] += 1
    reset = np.zeros(129, bool)
    reset[[0, 128]] = True
    second = contact_slip_view(**args, previous=first, reset=reset).pairs
    expected = -np.arange(1, 130)
    expected[1:127] *= 2
    np.testing.assert_array_equal(second.work, expected)
    np.testing.assert_array_equal(second.key[:, 0], np.arange(129))
    np.testing.assert_array_equal(first.generation, 0)
    args['generation'][127] = 0
    with pytest.raises(ValueError, match='stale'):
        contact_slip_view(**args, previous=second)


def test_empty_and_poison_padding(reference_model, dtype):
    args = inputs(reference_model, dtype)
    data = args['data']
    data.contact_cand[:] = -1
    for field in (data.contact_frame, data.contact_pos, args['local_force'], data.cvel):
        field[:] = np.nan
    result = contact_slip_view(**args)
    for field in result[:-1]:
        np.testing.assert_array_equal(field, 0)
    assert result.pairs.key.shape == (0, 3)
    assert contact_slip_view(**inputs(reference_model, dtype, 0)).pairs.work.size == 0


def test_oblique_assembled_contact(dtype):
    source = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><geom size="1"/>
      <body pos=".9 1.2 0"><freejoint/><geom size="1"/></body>
    </worldbody></mujoco>''')
    state = mujoco.MjData(source)
    state.qvel[:3] = [2, 1, 3]
    mujoco.mj_forward(source, state)
    model = loader.put_model(source)
    data = contact_assemble.run(model, loader.put_data(source, [state], model, dtype))
    load = np.array([[[100, -2, -3, 0, 0, 0]]], dtype=dtype)
    result = contact_slip_view(model, data, load, .5, [0])
    np.testing.assert_array_equal(result.active, [[True]])
    normal, tangent, bitangent = data.contact_frame[0, 0].astype(np.float64)
    speed = state.qvel[:3]
    approach = -normal @ speed
    slip = speed + normal * approach
    power = (-2 * tangent - 3 * bitangent) @ speed
    expected = np.r_[approach, slip, power, power / 2]
    actual = np.r_[result.approach[0, 0], result.slip[0, 0], result.power[0, 0], result.pairs.work]
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    ratio = np.max(np.abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1


def test_full_batch_precision(reference_model, dtype):
    args = inputs(reference_model, dtype, 129)
    data = args['data']
    slots = data.contact_cand.shape[1]
    data.contact_cand[:] = np.arange(slots)
    data.contact_geom[:] = [1, 2]
    data.cvel[:, 2, 4] = np.linspace(.1, 2.3, 129)
    args['local_force'][:, :, 1] = np.linspace(-1.3, -.2, slots)
    args['dt'] = dtype(.013)
    speed = data.cvel[:, 2, 4].astype(np.float64)
    power = speed[:, None] * args['local_force'][:, :, 1].astype(np.float64)
    total = power.sum(axis=1)
    ratios = []

    def check(actual, reference, steps=1):
        assert actual.dtype == dtype and actual.shape == reference.shape
        error = np.abs(actual.astype(np.float64) - reference)
        bound = 16 * np.finfo(dtype).eps * steps * (np.abs(reference) + 1)
        ratios.append(np.max(error / bound))
        assert ratios[-1] <= 1

    for step in range(1, 9):
        result = contact_slip_view(**args)
        np.testing.assert_array_equal(result.active, True)
        np.testing.assert_array_equal(result.pairs.count, np.full(129, slots))
        check(result.slip[..., 1], np.broadcast_to(speed[:, None], power.shape))
        check(result.power, power)
        check(result.pairs.power, total)
        check(result.pairs.work, total * float(args['dt']) * step, step)
        args['previous'] = result.pairs


@pytest.mark.parametrize('field,value', [('dt', 0), ('dt', -1), ('dt', np.inf), ('dt', np.nan),
                                         ('generation', [-1]), ('generation', [1.]), ('generation', [0, 1]),
                                         ('reset', [1]), ('reset', [True, False]),
                                         ('local_force', np.zeros((1, 1, 3)))])
def test_invalid_arguments(reference_model, field, value):
    args = inputs(reference_model, np.float64)
    args[field] = value
    with pytest.raises(ValueError):
        contact_slip_view(**args)


@pytest.mark.parametrize('field,value', [('contact_geom', [-1, 1]), ('contact_geom', [1, 4]),
                                         ('contact_geom', [1, 1]), ('contact_frame', 0)])
def test_invalid_active_data(reference_model, field, value):
    args = inputs(reference_model, np.float32)
    target = args[field] if field in args else getattr(args['data'], field)
    target[:] = value
    with pytest.raises(ValueError):
        contact_slip_view(**args)


@pytest.mark.parametrize('field,value', [('contact_pos', np.inf), ('local_force', np.nan), ('cvel', np.nan)])
def test_non_finite_active_data_holds_the_environment(reference_model, field, value):
    """Non-finite inputs of an active slot are a diverged environment, not a caller error: the operator holds it
    (its docstring and ``hold_rows``): every slot inactive and zero, no pair record."""
    args = inputs(reference_model, np.float32)
    target = args[field] if field in args else getattr(args['data'], field)
    target[:] = value
    result = contact_slip_view(**args)
    for values in result[:-1]:
        np.testing.assert_array_equal(values, 0)
    assert result.pairs.key.shape == (0, 3)


def test_body_table_names_other_ids(reference_model, dtype):
    """With ``geom_bodyid`` the slots hold ids of that table: the motion is the same, the keys name the ids."""
    args = inputs(reference_model, dtype)
    data = args['data']
    data.contact_pos[0, 0] = [3, 4, 5]
    data.subtree_com[0, 1:] = [[3, 2, 5], [2, 4, 5], [9, 9, 9]]
    data.cvel[0, 1] = [2, 0, 1, 3, 4, 5]
    data.cvel[0, 2] = [-1, 2, 3, -2, 1, 4]
    args['local_force'][0, 0] = [11, -4, 5, 0, 1, 2]
    by_model = contact_slip_view(**args)
    data.contact_geom[0, 0] = [0, 1]
    by_table = contact_slip_view(**args, geom_bodyid=np.array([1, 2]))
    for value, truth in zip(by_table[:-1], by_model[:-1], strict=True):
        np.testing.assert_array_equal(value, truth)
    np.testing.assert_array_equal(by_model.pairs.key, [[0, 1, 2]])
    np.testing.assert_array_equal(by_table.pairs.key, [[0, 0, 1]])
    np.testing.assert_array_equal(by_table.pairs.work, by_model.pairs.work)


@pytest.mark.parametrize('table,pair', [([1, 2], [1, 2]), ([1, 4], [0, 1]), ([-1, 2], [0, 1]),
                                        ([[1, 2]], [0, 1]), ([1., 2.], [0, 1])])
def test_invalid_body_table(reference_model, table, pair):
    args = inputs(reference_model, np.float64)
    args['data'].contact_geom[0, 0] = pair
    with pytest.raises(ValueError):
        contact_slip_view(**args, geom_bodyid=np.array(table))

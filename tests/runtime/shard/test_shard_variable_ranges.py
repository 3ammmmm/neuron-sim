import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, layout_contact, layout_tendon_path, loader
from neuron_sim.runtime.shard.shard_variable_ranges import plan_variable_ranges


def _model(xml):
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco>{xml}</mujoco>'))


@pytest.fixture(scope='module')
def model():
    return _model('''
        <worldbody>
          <geom type="plane" size="1 1 .1" condim="1"/>
          <geom type="plane" size="1 1 .1" condim="3"/>
          <site name="top" pos="0 0 1"/>
          <body><joint type="slide" range="-1 1"/><geom size=".1" condim="1"/><site name="end"/></body>
        </worldbody>
        <tendon>
          <spatial><site site="top"/><site site="end"/></spatial>
          <spatial><site site="end"/><site site="top"/></spatial>
        </tendon>''')


CONTACTS = [spec.name for spec in layout_contact.FIELDS if spec.name.startswith('contact_')]
ROWS = [spec.name for spec in layout_constraint.FIELDS if spec.name.startswith('efc_')]
FIELDS = ['ncon', *CONTACTS, *ROWS, *(spec.name for spec in layout_tendon_path.FIELDS)]


def _sample(model, size, dtype, phase):
    data = loader.make_data(model, size, dtype)
    for number, name in enumerate(FIELDS):
        values = getattr(data, name)
        values[:] = np.arange(values.size).reshape(values.shape) + 10000 * (number + 1)
    data.efc_id[:] = layout_constraint.make_constraint_layout(model).efc_id
    data.efc_type[:] = layout_constraint.make_constraint_layout(model).efc_type
    for env in range(size):
        pattern = (env + phase) % 4
        first, second = bool(pattern & 1), bool(pattern & 2)
        data.contact_cand[env] = [0 if first else -1, 1 if second else -1]
        data.ncon[env] = first + second
        data.efc_active[env] = [False, first, first, *([second] * 4)]
        lengths = [(0, 0), (3, 1), (1, 3), (4, 4)][pattern]
        data.ten_wrapadr[env] = [0, lengths[0]]
        data.ten_wrapnum[env] = lengths
        data.wrap_obj[env, 0] = [-1, -2]
    return data


def _blank(data, size):
    return {name: np.full((size, *getattr(data, name).shape[1:]), False if name == 'efc_active' else -77,
                          dtype=getattr(data, name).dtype)
            for name in FIELDS}


def _reference(data):
    expected = _blank(data, data.nenv)
    for env in range(data.nenv):
        for name in ('ncon', 'ten_wrapadr', 'ten_wrapnum'):
            expected[name][env] = getattr(data, name)[env]
        for names, valid in ((CONTACTS, data.contact_cand[env] >= 0), (ROWS, data.efc_active[env])):
            for name in names:
                expected[name][env, valid] = getattr(data, name)[env, valid]
        for start, length in zip(data.ten_wrapadr[env], data.ten_wrapnum[env], strict=True):
            for point in range(start, start + length):
                row, side = divmod(point, 2)
                expected['wrap_obj'][env, row, side] = data.wrap_obj[env, row, side]
                xyz = slice(3 * side, 3 * side + 3)
                expected['wrap_xpos'][env, row, xyz] = data.wrap_xpos[env, row, xyz]
    return expected


def _execute(plan, data):
    shard = _blank(data, plan.physical_envs)
    for group in (plan.counts, plan.contacts, plan.rows, plan.tendons, plan.points):
        for move in group.transfers:
            env = move.global_env
            if group.mask:
                mask = getattr(data, group.mask)[env]
                slots = np.flatnonzero(mask >= 0 if group.mask == 'contact_cand' else mask)
                if group.count:
                    assert len(slots) == getattr(data, group.count)[env]
                windows = [move.window(slot, 1) for slot in slots]
            elif group.offset:
                windows = [move.window(start, count) for start, count in zip(
                    getattr(data, group.offset)[env], getattr(data, group.count)[env], strict=True)]
            else:
                windows = [(move.source, move.target)]
            for name, width in group.fields:
                source = getattr(data, name).reshape(-1, width)
                target = shard[name].reshape(-1, width)
                for read, write in windows:
                    target[write.start:write.stop] = source[read.start:read.stop]
    return shard


@pytest.mark.parametrize('size', [1, 7, 128, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shard_and_restore(model, size, dtype):
    order = np.random.default_rng(23).permutation(size)
    mappings = [list(zip(batch, range(1, 2 * len(batch), 2), strict=True)) for batch in np.array_split(order, 3)]
    plans = [plan_variable_ranges(model, size, 128, iter(mapping)) for mapping in mappings]
    for phase in (0, 2):
        data = _sample(model, size, dtype, phase)
        expected = _reference(data)
        restored = _blank(data, size)
        for plan, mapping in zip(plans, mappings, strict=True):
            shard = _execute(plan, data)
            local = _blank(data, 128)
            assert set(plan.padding) == set(range(128)) - {target for _, target in mapping}
            for name in FIELDS:
                for source, target in mapping:
                    local[name][target] = expected[name][source]
                    restored[name][source] = shard[name][target]
                np.testing.assert_array_equal(shard[name], local[name], err_msg=name)
        for name in FIELDS:
            np.testing.assert_array_equal(restored[name], expected[name], err_msg=name)


def test_local_references(model):
    plan = plan_variable_ranges(model, 8, 3, [(6, 1)])
    assert plan.contact_efc_address == (2, 3)
    assert (plan.contacts.count, plan.contacts.mask, plan.rows.mask) == ('ncon', 'contact_cand', 'efc_active')
    assert (plan.points.offset, plan.points.count) == ('ten_wrapadr', 'ten_wrapnum')
    assert (plan.contacts.capacity, plan.rows.capacity, plan.points.capacity) == (2, 7, 8)
    shard = _execute(plan, _sample(model, 8, np.float32, 0))
    rows, = plan.rows.transfers
    start = plan.contact_efc_address[1]
    assert rows.source.start + start + rows.flat_delta == 7 + start
    np.testing.assert_array_equal(shard['efc_id'][1, start:start + 4], 1)
    assert shard['contact_cand'][1, 1] == 1
    np.testing.assert_array_equal(shard['ten_wrapadr'][1], [0, 1])


def test_same_totals_different_distribution(model):
    plan = plan_variable_ranges(model, 4, 2, [(1, 1), (2, 0)])
    data = _sample(model, 4, np.float32, 0)
    data.efc_active[1, :2] = False
    data.efc_active[2, 3:6] = False
    shard = _execute(plan, data)
    np.testing.assert_array_equal(shard['ncon'], [1, 1])
    np.testing.assert_array_equal(shard['contact_cand'], [[-77, 1], [0, -77]])
    np.testing.assert_array_equal(np.nonzero(shard['efc_active'])[1], [6, 2])
    np.testing.assert_array_equal(shard['ten_wrapnum'], [[1, 3], [3, 1]])
    np.testing.assert_array_equal(shard['ten_wrapadr'], [[0, 1], [0, 3]])


def test_empty_layout():
    plan = plan_variable_ranges(_model(''), 0, 0, [])
    assert plan.padding == plan.contact_efc_address == ()
    for group in (plan.contacts, plan.rows, plan.tendons, plan.points):
        assert group.capacity == 0 and not group.transfers


def test_disabled_constraints():
    model = _model('''<option><flag constraint="disable"/></option><worldbody>
        <geom type="plane" size="1 1 .1"/><body><freejoint/><geom size=".1"/></body></worldbody>''')
    plan = plan_variable_ranges(model, 1, 1, [(0, 0)])
    assert plan.contact_efc_address == (-1,)
    assert plan.rows.transfers[0].window(0, 0) == (range(0), range(0))


@pytest.mark.parametrize('cap', [None, 3])
def test_heightfield_window(cap):
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    model = _model(custom + '''<asset><hfield name="hill" nrow="101" ncol="101" size="10 10 1 .1"/></asset>
        <worldbody><geom type="hfield" hfield="hill"/><body><freejoint/><geom size=".05"/></body></worldbody>''')
    plan = plan_variable_ranges(model, 2, 1, [(1, 0)])
    assert plan.contacts.capacity == (8 if cap is None else cap)
    assert plan.rows.capacity == 4 * plan.contacts.capacity


@pytest.mark.parametrize('mapping', [
    [(0, 1), (2, 1)], [(1, 0), (1, 1)], [(-1, 0)], [(0, -1)], [(3, 0)], [(0, 2)],
    [(False, 0)], [(1, np.bool_(True))], [(0.5, 1)], [(1, 0.0)],
])
def test_bad_mapping(model, mapping):
    with pytest.raises((TypeError, ValueError)):
        plan_variable_ranges(model, 3, 2, mapping)


@pytest.mark.parametrize('name', ['contacts', 'rows', 'points'])
def test_interval_boundaries(model, name):
    group = getattr(plan_variable_ranges(model, 5, 3, [(4, 1)]), name)
    move, = group.transfers
    size = group.capacity
    assert move.window(0, size) == (range(4 * size, 5 * size), range(size, 2 * size))
    assert move.window(size, 0) == (range(0), range(0))
    for offset, count in [(-1, 1), (0, -1), (size + 1, 0), (size, 1), (1, size), (0, np.uint64(2**64 - 1))]:
        with pytest.raises(ValueError):
            move.window(offset, count)

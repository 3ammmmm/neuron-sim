import mujoco
import numpy as np
import pytest

from neuron_sim.contact.slots import contact_candidate_provenance as provenance
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


def _model(cap=2, dim=3, dtype=np.float32, terrain=False, empty=False):
    asset = '<asset><hfield name="grid" nrow="21" ncol="21" size="5 5 1 .1"/></asset>' if terrain else ''
    ground = 'type="hfield" hfield="grid"' if terrain else 'type="plane" size="5 5 .1"'
    body = '' if empty else f'''<body><freejoint/>
        <geom type="capsule" size=".1 .2" pos="-1 0 0"/>
        <geom type="sphere" size=".1" condim="{dim}"/>
        <geom type="capsule" size=".2 .4" pos="1 0 0"/>
    </body>'''
    xml = f'''<mujoco>{asset}<custom><numeric name="max_contact_points" data="{cap}"/></custom>
        <worldbody><geom {ground} condim="1"/>{body}</worldbody></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(dtype)


def _data(model, rows):
    data = loader.make_data(model, len(rows), model.dtype)
    data.pair_hit[:] = True
    data.cand_dist[:] = rows
    for values in (data.cand_pos, data.cand_frame):
        values[:] = np.arange(values.size).reshape(values.shape)
    return data


def test_static_family_pair_and_input_offsets():
    model = _model()
    table = provenance.build(model)
    assert table.layout is make_contact_layout(model)
    assert table.sources == (
        provenance.Source(0, 'plane_sphere', 0, 0, 0, (0, 2), 3),
        provenance.Source(1, 'plane_capsule', 0, 1, 0, (0, 1), 3),
        provenance.Source(2, 'plane_capsule', 1, 1, 1, (0, 1), 3),
        provenance.Source(3, 'plane_capsule', 2, 2, 0, (0, 3), 3),
        provenance.Source(4, 'plane_capsule', 3, 2, 1, (0, 3), 3),
    )


def test_hfield_variable_windows():
    model = _model(terrain=True)
    table = provenance.build(model)
    assert len(table.sources) == 8 + 18 + 32
    assert table.layout.ncon_max == 2
    for pair, (start, width) in enumerate(((0, 8), (8, 18), (26, 32))):
        for local in range(width):
            source = table.sources[start + local]
            assert (source.pair, source.pair_local, source.candidate) == (pair, local, start + local)
            assert source.family_local == start + local - (8 if pair else 0)
    data = _data(model, [[1] * 57 + [-1]])
    trace = table.recover(data, _contact_compact.compact(model, data))
    assert trace.contacts == ((table.sources[57], None),)


def test_explicit_pair_margin_and_integer_hits():
    xml = '''<mujoco><worldbody><geom name="ground" type="plane" size="1 1 .1"/>
        <body><freejoint/><geom name="ball" size=".1"/></body></worldbody>
        <contact><pair geom1="ball" geom2="ground" margin=".125"/></contact></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)
    data = _data(model, [[.0625], [.125], [.0625]])
    data.pair_hit[2] = False
    got = _contact_compact.compact(model, data)
    inputs = data.replace(pair_hit=data.pair_hit.astype(np.int32))
    trace = provenance.build(model).recover(inputs, got)
    assert trace.contacts[0][0].geom == (0, 1)
    np.testing.assert_array_equal(trace.candidate_slot, [[0], [-1], [-1]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_actual_assembly(dtype):
    model = _model(cap=5, dtype=dtype)
    data = loader.make_data(model, 2, dtype)
    data.geom_xmat[:] = np.eye(3)
    data.geom_xpos[0, 1:, 2] = .05
    data.geom_xpos[1, 1:, 2] = 3
    result = contact_assemble.run(model, data)
    trace = provenance.build(model).recover(result, result)
    assert [source.geom for source in trace.contacts[0] if source] == [(0, 2), (0, 1), (0, 3)]
    assert trace.contacts[1] == (None,) * 5
    np.testing.assert_array_equal(trace.candidate_slot[1], -1)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reorder_overflow_and_environment_identity(nenv):
    model = _model()
    table = provenance.build(model)
    rows = [[-4, -1, -2, 1, -5], [1, -6, -3, -4, 1]]
    for phase in range(2):
        order = (np.arange(nenv) + phase) % 2
        data = _data(model, np.array(rows)[order])
        got = _contact_compact.compact(model, data)
        trace = table.recover(data, got)
        np.testing.assert_array_equal(trace.candidate_slot, np.array([[1, -2, -2, -1, 0], [-1, 0, -2, 1, -1]])[order])
        for env, row in enumerate(order):
            assert [source.candidate for source in trace.contacts[env]] == [[4, 0], [1, 3]][row]
        assert not trace.candidate_slot.flags.writeable


def test_empty_layout():
    model = _model(empty=True)
    data = loader.make_data(model, 2, model.dtype)
    table = provenance.build(model)
    assert table.sources == ()
    trace = table.recover(data, data)
    assert trace.contacts == ((), ())
    assert trace.candidate_slot.shape == (2, 0)


def test_zero_capacity_and_pair_gate():
    model = _model(cap=0)
    data = _data(model, [[-1, -1, -1, 0, -1]])
    data.pair_hit[0, 1] = False
    trace = provenance.build(model).recover(data, _contact_compact.compact(model, data))
    assert trace.contacts == ((),)
    np.testing.assert_array_equal(trace.candidate_slot, [[-2, -1, -1, -1, -2]])


def test_condim_holes_are_not_an_active_prefix():
    model = _model(cap=5, dim=6)
    data = _data(model, [[-3, 1, -2, 1, -4]])
    trace = provenance.build(model).recover(data, _contact_compact.compact(model, data))
    np.testing.assert_array_equal(trace.candidate_slot, [[4, -1, 1, -1, 3]])
    assert [source.candidate if source else None for source in trace.contacts[0]] == [None, 2, None, 4, 0]


def test_independent_dim_capacity_and_cross_group_swap():
    model = _model(cap=2, dim=6)
    data = _data(model, [[-.5, -1, -4, -3, -2]])
    got = _contact_compact.compact(model, data)
    table = provenance.build(model)
    np.testing.assert_array_equal(table.recover(data, got).candidate_slot, [[2, -2, 0, 1, -2]])
    got.contact_cand[0, [0, 2]] = got.contact_cand[0, [2, 0]]
    with pytest.raises(ValueError, match='condim'):
        table.recover(data, got)


def test_reject_missing_capped_entry_even_with_adjusted_count():
    model = _model()
    data = _data(model, [[-5, -3, -1, 1, 1]])
    got = _contact_compact.compact(model, data)
    got.contact_cand[0, 1] = -1
    got.ncon[0] = 1
    with pytest.raises(ValueError, match='occupancy'):
        provenance.build(model).recover(data, got)


def _substitute(data, got, slot, candidate):
    got.contact_cand[0, slot] = candidate
    for field in ('dist', 'pos', 'frame'):
        getattr(got, 'contact_' + field)[0, slot] = getattr(data, 'cand_' + field)[0, candidate]


@pytest.mark.parametrize('chosen', [1, 2])
def test_actual_tie_winner(chosen):
    model = _model()
    data = _data(model, [[-5, -3, -3, -1, 1]])
    got = _contact_compact.compact(model, data)
    _substitute(data, got, 1, chosen)
    trace = provenance.build(model).recover(data, got)
    assert trace.contacts[0][1].pair_local == chosen - 1
    assert trace.candidate_slot[0, 3 - chosen] == provenance.TRUNCATED


@pytest.mark.parametrize(('candidate', 'reason'), [
    (-2, 'outside'), (5, 'outside'), (-1, 'ncon'), (0, 'duplicate'), (3, 'unavailable'), (4, 'unavailable'),
])
def test_bad_source(candidate, reason):
    model = _model()
    data = _data(model, [[-5, -3, 1, -8, -7]])
    data.pair_hit[0, 2] = False
    got = _contact_compact.compact(model, data)
    got.contact_cand[0, 1] = candidate
    with pytest.raises(ValueError, match=reason):
        provenance.build(model).recover(data, got)


@pytest.mark.parametrize('field', ['pos', 'frame', 'dist'])
def test_reject_foreign_environment_record(field):
    model = _model()
    data = _data(model, [[-5, -3, 1, 1, 1], [-6, -4, 1, 1, 1]])
    got = _contact_compact.compact(model, data)
    record = getattr(got, 'contact_' + field)
    record[1] = record[0]
    with pytest.raises(ValueError, match='contact_' + field):
        provenance.build(model).recover(data, got)


@pytest.mark.parametrize('field', ['geom', 'dim'])
def test_reject_wrong_static_record(field):
    model = _model()
    data = _data(model, [[-5, -3, 1, 1, 1]])
    got = _contact_compact.compact(model, data)
    getattr(got, 'contact_' + field)[0, 1] += 1
    with pytest.raises(ValueError, match='contact_' + field):
        provenance.build(model).recover(data, got)


def test_reject_shallower_whole_record():
    model = _model()
    data = _data(model, [[-5, -3, -1, 1, 1]])
    got = _contact_compact.compact(model, data)
    _substitute(data, got, 1, 2)
    with pytest.raises(ValueError, match='depth'):
        provenance.build(model).recover(data, got)

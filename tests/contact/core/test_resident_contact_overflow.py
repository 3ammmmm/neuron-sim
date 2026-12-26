"""Exact count-only probes: synthetic validity, no geometric collision replay."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.resident_contact_overflow import host as resident_contact_overflow
from neuron_sim.runtime import flags, layout, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.hfield.narrowphase_hfield_sphere import reference as narrowphase_hfield_sphere
from tests.support import compiled

CONTACTS = ('contact_dist', 'contact_pos', 'contact_frame', 'contact_cand', 'contact_geom', 'contact_dim',
            'contact_includemargin', 'contact_friction', 'contact_solref', 'contact_solreffriction', 'contact_solimp')
STATUS = ('ncon', 'flags', 'overflow_count')
POSE = ('geom_xpos', 'geom_xmat')


def _model(geoms, cap=None, terrain=False):
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    asset = '<asset><hfield name="hill" nrow="21" ncol="21" size="5 5 1 .1"/></asset>' if terrain else ''
    ground = 'type="hfield" hfield="hill"' if terrain else 'type="plane" size="5 5 .1"'
    body = f'<body><freejoint/>{geoms}</body>' if geoms else ''
    source = mujoco.MjModel.from_xml_string(f'<mujoco>{custom}{asset}<worldbody><geom {ground} condim="1"/>'
                                            f'{body}</worldbody></mujoco>')
    return loader.put_model(source)


def _check(model, slots):
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    result = resident_contact_overflow.build(model)
    program = _resident_plan.build(model, result.plan)
    official = contact_assemble.build(model).steps
    assert result.layout.ncon_max == slots
    assert _contact_compact.BINDING.writes == CONTACTS + STATUS
    expected = (CONTACTS if slots else ()) + STATUS
    assert tuple(program.commits) == expected
    current = dict(result.plan.inputs)
    for step, leaf in zip(program.steps, official, strict=True):
        assert step.kernel is leaf
        assert step.inputs == {port: current[port] for port in leaf.input_names}
        assert tuple(step.outputs) == leaf.output_names
        assert not set(current.values()).intersection(step.outputs.values())
        current.update(step.outputs)
    assert program.commits == {port: program.steps[-1].outputs[port] for port in expected}
    fields = layout.table(model)
    for port, local in program.commits.items():
        assert result.plan.values[local] == port
        assert program.specs[local].shape == layout.field_shapes(fields[port], model)[0]
        assert program.specs[local].dtype == (np.float32 if fields[port].kind == 'real' else np.int32)
    counters = [name for module in layout.extensions() for name in getattr(module, 'COUNTERS', ())]
    assert result.counter_column == counters.index('contact_overflow')
    assert result.overflow_bit == 8
    assert 'ncon' not in result.plan.inputs
    return result


@pytest.mark.simulator
def test_empty_assembly():
    from neuron_sim.runtime import resident_plan as _resident_plan
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    model = _model('')
    result = resident_contact_overflow.build(model)
    assert result.layout.ncand == result.layout.ncon_max == 0
    assert result.pair_slots == result.pair_limits == result.truncated_dims == ()
    assert result.overflow_bit is result.counter_column is None
    assert not contact_assemble.build(model).steps
    assert result.plan == _resident_plan.Plan({}, {}, (), {})
    assert not _resident_plan.build(model, result.plan).commits


@pytest.mark.simulator
@pytest.mark.parametrize('cap,slots', [(None, 6), (8, 6), (6, 6), (5, 5), (1, 1), (0, 0)])
def test_pair_width_is_not_contact_capacity(cap, slots):
    model = _model('<geom type="capsule" size=".125 .25"/>' * 3, cap)
    result = _check(model, slots)
    assert result.layout.ncand == 6
    assert result.pair_slots == (slice(0, 2), slice(2, 4), slice(4, 6))
    assert result.pair_limits == (2, 2, 2)
    assert result.truncated_dims == ((3,) if slots < 6 else ())
    assert set(result.plan.inputs) == set(POSE + STATUS[1:])


@pytest.mark.simulator
@pytest.mark.parametrize('cap,dims,truncated', [(1, [1, 3], (1, 3)), (2, [1, 1, 3, 3], (3,)),
                                               (3, [1, 1, 3, 3, 3], (3,)), (4, [1, 1, 3, 3, 3, 3], ())])
def test_mixed_families_and_condim(cap, dims, truncated):
    model = _model('<geom type="capsule" size=".125 .25"/>' * 2 + '<geom size=".125" condim="1"/>' * 2, cap)
    result = _check(model, len(dims))
    assert result.pair_slots == (slice(0, 1), slice(1, 2), slice(2, 4), slice(4, 6))
    assert result.truncated_dims == truncated
    np.testing.assert_array_equal(result.layout.contact_dim, dims)


@pytest.mark.simulator
def test_hfield_unequal_windows():
    model = _model('<geom size=".125"/><geom size=".5"/>', 9, terrain=True)
    result = _check(model, 9)
    assert result.pair_slots == (slice(0, 8), slice(8, 26))
    assert result.layout.ncand == 26
    assert result.truncated_dims == (3,)


@pytest.mark.simulator
@pytest.mark.parametrize('cap,slots', [(None, 72), (60, 60), (4, 4)])
def test_hfield_pair_limit_does_not_resize_compaction(cap, slots):
    model = _model('<geom type="capsule" size=".25 .875"/>', cap, terrain=True)
    result = _check(model, slots)
    assert result.pair_slots == (slice(0, 72),)
    assert result.pair_limits == (mujoco.mjMAXCONPAIR,)
    assert result.truncated_dims == (() if cap is None else (3,))


@pytest.mark.simulator
def test_nested_versions():
    from neuron_sim.runtime import resident_plan as _resident_plan

    model = _model('<geom size=".125"/>' * 3, 2)
    child = resident_contact_overflow.build(model).plan
    first = {port: 'first_' + port for port in CONTACTS + STATUS}
    second = {port: 'second_' + port for port in CONTACTS + STATUS}
    values = {name: port for outputs in (first, second) for port, name in outputs.items()}
    previous = {port: first[port] for port in STATUS[1:]}
    stages = (_resident_plan.Stage('first', child, child.inputs, first),
              _resident_plan.Stage('second', child, child.inputs | previous, second))
    program = _resident_plan.build(model, _resident_plan.Plan(child.inputs, values, stages, second))
    assert program.steps[1].inputs == dict(geom_xpos='geom_xpos', geom_xmat='geom_xmat', **previous)
    assert program.commits == second == {port: program.steps[1].outputs[port] for port in CONTACTS + STATUS}
    assert not set(first.values()).intersection(program.commits.values())


@pytest.mark.simulator
def test_streamed_exit():
    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact

    model = _model('<geom size=".125"/>' * 257)
    result = _check(model, 257)
    final = result.plan.steps[-1]
    assert len(result.plan.steps) > 1
    assert final.target.regions == ('_contact_compact',)
    assert tuple(final.inputs) == _contact_compact.BINDING.reads
    assert final.inputs['pair_hit'] == result.plan.steps[0].outputs['pair_hit']
    assert final.inputs['cand_dist'] == result.plan.steps[-2].outputs['cand_dist']


def _simulate(program, state):
    for start in range(0, len(state['flags']), 128):
        rows = slice(start, start + 128)
        count = len(state['flags'][rows])
        physical = {}
        for step in program.steps:
            leaf = step.kernel
            args = []
            for port, shape, dtype in zip(leaf.input_names, leaf.shapes, leaf.dtypes, strict=True):
                local = step.inputs[port]
                if local not in physical:
                    batch = np.zeros(shape, dtype)
                    batch[:count] = state[local][rows].reshape(count, *shape[1:])
                    physical[local] = batch
                args.append(physical[local])
            for port, value in zip(leaf.output_names, leaf.simulate_batch(*args), strict=True):
                physical[step.outputs[port]] = value
        for port, local in program.commits.items():
            state[port][rows] = physical[local][:count].reshape(count, *program.specs[local].shape)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,cap', [(1, 0), (1, 2), (7, 3), (129, 2)])
def test_overflow_clear_twice_and_recover(nenv, cap):
    from neuron_sim.runtime import resident_plan as _resident_plan

    model = _model('<geom size=".125"/>' * 3, cap)
    result = _check(model, cap)
    program = _resident_plan.build(model, result.plan)
    data = loader.make_data(model, nenv, np.float32)
    state = {name: getattr(data, name).copy() for name in (*result.plan.inputs, *program.commits)}
    state['geom_xmat'][:] = np.eye(3)
    state['ncon'][:] = 17
    expected_flags = np.arange(nenv, dtype=np.int32) % 2 + 2
    expected_counts = np.arange(state['overflow_count'].size, dtype=np.int32).reshape(nenv, -1) + 2**25
    state['flags'][:] = expected_flags
    state['overflow_count'][:] = expected_counts
    for active in (3, 0, 0, 2, 3):
        hits = np.full(nenv, active)
        hits[1::2] = min(active, 1)
        state['geom_xpos'][:, 1:, 2] = np.where(np.arange(3) < hits[:, None], [.09, .06, .03], .5)
        _simulate(program, state)
        expected_flags[hits > cap] |= 1 << 8
        expected_counts[:, result.counter_column] += np.maximum(0, hits - cap).astype(np.int32)
        np.testing.assert_array_equal(state['ncon'], np.minimum(hits, cap))
        np.testing.assert_array_equal(state['flags'], expected_flags)
        np.testing.assert_array_equal(state['overflow_count'], expected_counts)
        if cap:
            for row, count in enumerate(hits):
                kept = state['contact_cand'][row]
                assert sorted(kept[kept >= 0]) == list(range(max(0, count - cap), count))


BIT = 1 << flags.bit('CONTACT_OVERFLOW')
COLUMN = flags.counter_index('contact_overflow')
WIDTHS = (1, 1, 2, 2, 4, 4)
EMPTY = (0,) * 6
FULL = (1, 1, 2, 2, 0, 0)
EXCESS = (3, 0, 4, 2, 5, 4)
CASES = {
    'empty': EMPTY,
    'under': (0, 1, 2, 0, 0, 0),
    'exact': FULL,
    'one_over': (1, 1, 2, 2, 0, 1),
    'no_borrow': (1, 0, 2, 0, 1, 0),
    'second_only': (0, 1, 0, 2, 0, 4),
    'both_groups': WIDTHS,
    'pair_only': (2, 0, 0, 3, 0, 0),
    'pair_and_group': EXCESS,
    'nonadjacent': (1, 1, 0, 0, 4, 4),
    'large_int': (2**25 + 3, 0, 1, 1, 3, 2),
    'one_family': (0, 0, 0, 0, 4, 4),
}


def _kernel_model(cap, kinds=('sphere', 'sphere', 'capsule', 'capsule', 'box', 'box'), *, terrain=False):
    asset = '<asset><hfield name="hill" nrow="9" ncol="9" size="1 1 1 .1"/></asset>' if terrain else ''
    floor = 'type="hfield" hfield="hill"' if terrain else 'type="plane" size="0 0 1"'
    setting = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    geoms, pairs = [], []
    for index, kind in enumerate(kinds):
        dim = 1 if len(kinds) != 6 or index % 2 == 0 else 3
        size = '.9' if terrain else '.1 .2 .3'
        geoms.append(f'<geom type="{kind}" name="g{index}" size="{size}"/>')
        pairs.append(f'<pair geom1="floor" geom2="g{index}" condim="{dim}"/>')
    xml = (f'<mujoco>{asset}{setting}<worldbody><geom name="floor" {floor}/>{"".join(geoms)}</worldbody>'
           f'<contact>{"".join(pairs)}</contact></mujoco>')
    return loader.put_model(loader.compile_source(xml)).cast(np.float32)


@pytest.fixture(params=(pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)))
def launch(request, tmp_path):
    def run(leaf, number, args):
        from tests.support import kernel_contract_checks as _testing

        if request.param == 'nki':
            with _testing.simulator_only():
                return leaf.simulate_batch(*args)
        compile_trn2 = compiled.namespace()['compile_trn2']
        folder = tmp_path / str(number)
        folder.mkdir()
        neff, result = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return result

    return run


def _history(model, nenv):
    data = loader.make_data(model, nenv, np.float32)
    data.flags[:] = (1 << 30) | 1
    data.flags[1::3] |= BIT
    data.flags[2::3] = 0
    counts = data.overflow_count
    counts[:] = 2**25 + 1 + np.arange(counts.size).reshape(counts.shape)
    counts[2::3] = 0
    return data


def _reference(model, data, raw, widths, cap, terrain):
    contact = make_contact_layout(model)
    assert sum(widths) == contact.ncand and len(widths) == contact.npair
    valid = np.zeros_like(data.cand_dist, dtype=bool)
    start = 0
    for pair, width in enumerate(widths):
        valid[:, start:start + width] = np.arange(width) < raw[:, pair, None]
        start += width
    if terrain:
        pos = np.zeros_like(data.cand_pos)
        pos[:, :, 0] = np.arange(contact.ncand)
        narrowphase_hfield_sphere._filter(valid, data.cand_dist, pos)
    numpy_ref = _contact_compact.compact(model, data.replace(pair_hit=np.ones_like(data.pair_hit),
                                                      cand_dist=np.where(valid, np.float32(-1), np.float32(1))))
    admitted = np.minimum(raw, np.asarray(widths, np.int32))
    if terrain:
        admitted = np.minimum(admitted, 50)
    totals = [admitted.sum(axis=1)]
    if len(widths) == 6:
        totals = [admitted[:, offset::2].sum(axis=1) for offset in (0, 1)]
    ncon = sum(total if cap is None else np.minimum(total, cap) for total in totals)
    loss = sum(totals) - ncon
    counts = data.overflow_count.copy()
    counts[:, COLUMN] += loss
    expected = dict(ncon=ncon, pair_dropped=raw.sum(axis=1) - sum(totals), contact_overflow=loss,
                    truncated=loss > 0, flags=data.flags | ((loss > 0) * BIT), overflow_count=counts)
    for name in ('ncon', 'flags', 'overflow_count'):
        np.testing.assert_array_equal(getattr(numpy_ref, name), expected[name], err_msg=name)
    return {name: value.astype(np.int32) for name, value in expected.items()}


def _kernel_check(actual, expected):
    assert actual.keys() == expected.keys()
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, strict=True, err_msg=name)


def _frames(launch, model, frames, widths=WIDTHS, cap=3, *, group=1, terrain=False):
    from neuron_sim.contact.core.resident_contact_overflow import kernel as device

    data = _history(model, len(frames[0]))
    leaf = device.build(model, group)
    number = 0
    for rows in frames:
        raw = np.asarray(rows, np.int32)
        expected = _reference(model, data, raw, widths, cap, terrain)
        state = SimpleNamespace(nenv=data.nenv, pair_count=raw, flags=data.flags, overflow_count=data.overflow_count)
        chunks = {name: [] for name in leaf.writes}
        for args in leaf.batches(state):
            result = launch(leaf, number, args)
            number += 1
            for name, tile in zip(leaf.writes, result, strict=True):
                chunks[name].append(tile.reshape(128 * group, *expected[name].shape[1:]))
        actual = {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}
        _kernel_check(actual, expected)
        data = data.replace(flags=actual['flags'], overflow_count=actual['overflow_count'], ncon=actual['ncon'])
    return actual, expected


@pytest.mark.parametrize('case', CASES)
def test_counts(launch, case):
    _frames(launch, _kernel_model(3), [[CASES[case]]])


@pytest.mark.parametrize('cap', [None, 0, 1, 5])
def test_model_capacity(launch, cap):
    _frames(launch, _kernel_model(cap), [[EMPTY, FULL, WIDTHS, EXCESS, EMPTY, FULL, WIDTHS]], cap=cap, group=4)


def test_no_pairs(launch):
    _frames(launch, _kernel_model(None, ()), [[()]], (), None)


@pytest.mark.parametrize('cap', [None, 37])
def test_heightfield_pair_filter(launch, cap):
    model = _kernel_model(cap, ('sphere',), terrain=True)
    _frames(launch, model, [[(0,), (49,), (50,), (51,), (128,)]], (128,), cap, terrain=True)


def test_cross_block(launch):
    model = _kernel_model(257, ('sphere',) * 521)
    rows = np.arange(521) < np.array([256, 257, 258, 511, 512, 513, 521])[:, None]
    _frames(launch, model, [rows], (1,) * 521, 257)


def test_two_frames_tail(launch):
    model = _kernel_model(3)
    model = replace(model, sizes={**model.sizes, 'noverflow': flags.counter_count() + 2})
    first = [WIDTHS, EMPTY, EXCESS, FULL] * 32 + [EXCESS]
    second = [EMPTY, EXCESS, WIDTHS, FULL] * 32 + [FULL]
    _frames(launch, model, [first, second])


def test_reject_corruption(launch):
    actual, expected = _frames(launch, _kernel_model(3), [[EXCESS]])
    for sign in (-1, 1):
        counts = actual['overflow_count'].copy()
        counts[:, COLUMN] += sign * actual['contact_overflow']
        with pytest.raises(AssertionError, match='overflow_count'):
            _kernel_check(dict(actual, overflow_count=counts), expected)
    with pytest.raises(AssertionError, match='flags'):
        _kernel_check(dict(actual, flags=actual['flags'] & BIT), expected)

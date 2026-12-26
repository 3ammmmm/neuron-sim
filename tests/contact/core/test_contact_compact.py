# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_driver_test.py (MuJoCo 4.1.0).
# Changes: direct candidate inputs.
"""Fixed slot and overflow contracts, independent of collision detection, in the reference and in the kernel.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.contact_compact.reference import assemble, compact
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.cases import contact_compact_cases as fixtures


@pytest.fixture(scope='module')
def replay(tmp_path_factory):
    path = tmp_path_factory.mktemp('inputs') / 'contacts.npz'
    fixtures.save_cases(path)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def check_outputs(names, tiles, replay, rows):
    from tests.support import kernel_contract_checks as _testing

    want = {key.removeprefix('expected_'): value[rows] for key, value in replay.items() if key.startswith('expected_')}
    assert set(names) == want.keys() - {'active', 'contact_overflow'}
    got = {}
    for name, tile in zip(names, tiles, strict=True):
        assert tile.shape[:2] == (128, 1) and tile.dtype == want[name].dtype, name
        got[name] = tile[:len(rows), 0].reshape(want[name].shape)
    column = flags.counter_index('contact_overflow')
    got['contact_overflow'] = got['overflow_count'][:, column] - replay['overflow_count'][rows, column]
    got['active'] = got['contact_cand'] >= 0
    _testing.assert_kernel_fields('narrowphase_plane_capsule', '*', got, want)


def test_packet_contract(replay):
    np.testing.assert_array_equal(replay['names'], fixtures.NAMES)
    assert replay['capacity'] == 8 < replay['cand_dist'].shape[1] == 10
    np.testing.assert_array_equal(replay['expected_ncon'], [4, 8, 8, 8])
    np.testing.assert_array_equal(replay['expected_contact_overflow'], [0, 0, 2, 2])
    assert replay['cand_dist'][3, 1] == replay['cand_dist'][3, 5]
    assert replay['expected_contact_cand'][3, -1] == 1 and 5 not in replay['expected_contact_cand'][3]
    for field in ('cand_pos', 'cand_frame'):
        assert not np.array_equal(replay[field][3, 1], replay[field][3, 5])


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('trn2_bir', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), list(zip(fixtures.NAMES, (1, 7, 129, 7), strict=True)))
def test_replay(backend, case, count, replay, tmp_path):
    import nki

    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from tests.support import kernel_contract_checks as _testing

    model = fixtures.load_model(replay['xml'])
    assert make_contact_layout(model).ncon_max == replay['capacity']
    built = _contact_compact.build(model, G=1)
    lanes = np.arange(count)
    rows = (list(replay['names']).index(case) + lanes + lanes // 128) % len(replay['names'])
    data = fixtures.pack(model, replay, rows)
    if backend == 'trn2_bir':
        compiler = compiled.fresh()
    for start, inputs in zip(range(0, count, 128), built.batches(data), strict=True):
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(built.function)(*inputs)
        else:
            neff, outputs = compiler.compile_trn2(built.function, *inputs, artifacts_dir=str(tmp_path / str(start)),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        check_outputs(built.output_names, outputs, replay, rows[start:start + 128])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['contact_cand', 'overflow_count'])
def test_cutoff_fault(replay, fault):
    import nki

    from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
    from tests.support import kernel_contract_checks as _testing

    rows = [3]
    model = fixtures.load_model(replay['xml'])
    built = _contact_compact.build(model, G=1)
    inputs = next(built.batches(fixtures.pack(model, replay, rows)))
    with _testing.simulator_only():
        outputs = nki.simulate(built.function)(*inputs)
    check_outputs(built.output_names, outputs, replay, rows)
    damaged = outputs[built.output_names.index(fault)].copy()
    if fault == 'contact_cand':
        damaged[0, 0, -1, 0] = 5
    else:
        damaged[0, 0, 0, flags.counter_index('contact_overflow')] -= 1
    with pytest.raises(AssertionError, match='contact_overflow|overflow_count' if fault == 'overflow_count' else fault):
        check_outputs(built.output_names, [damaged if name == fault else tile for name, tile in
                                          zip(built.output_names, outputs, strict=True)], replay, rows)


def model(pairs, cap=None, mixed=False):
    bodies, contacts = [], []
    for index in range(pairs):
        bodies.append(f'<body><freejoint/><geom name="c{index}" type="capsule" size=".1 .2"/></body>')
        dim = 1 if mixed and index % 3 == 1 else 3
        contacts.append(f'<pair geom1="p" geom2="c{index}" condim="{dim}" margin=".{index+1}" '
                        f'friction="{index+1} .2 .3 .4 .5" solref=".{index+1} 1"/>')
    limit = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    xml = (f'<mujoco>{limit}<default><geom contype="0" conaffinity="0"/></default>'
           f'<worldbody><geom name="p" type="plane" size="1 1 1"/>{"".join(bodies)}</worldbody>'
           f'<contact>{"".join(contacts)}</contact></mujoco>')
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def fixture(pairs, cap, mixed, size, mode):
    converted = model(pairs, cap, mixed)
    data = loader.make_data(converted, size, np.float32)
    layout, params = make_contact_layout(converted), make_contact_params(converted)
    rng = np.random.default_rng(124)
    data.pair_hit[:] = mode != 'none'
    data.cand_dist[:] = rng.integers(-4, 0, data.cand_dist.shape)
    if mode == 'partial' and pairs:
        data.pair_hit[:] = rng.random(data.pair_hit.shape) > .3
        data.cand_dist[1::3, ::3] = params.includemargin[::3]
        data.cand_dist[2::4, ::2] = np.nan
        data.pair_hit[::5] = False
    if mode == 'ties':
        for env in range(size):
            data.cand_dist[env] = -1
            data.cand_dist[env, env % layout.ncand] = np.nextafter(np.float32(-1), np.float32(-2))
    for value in (data.cand_pos, data.cand_frame):
        value[:] = rng.normal(size=value.shape)
    data.flags[:] = 0x41000003 | ((np.arange(size) % 2) << flags.bit('CONTACT_OVERFLOW'))
    data.overflow_count[:] = (1 << 25) + rng.integers(7, 93, data.overflow_count.shape)
    data.ncon[:] = 17
    expected = assemble(layout, params, data.cand_dist, data.cand_pos, data.cand_frame, data.pair_hit)
    delta = expected.pop('contact_overflow')
    expected['flags'] = data.flags | ((delta > 0).astype(np.int32) << flags.bit('CONTACT_OVERFLOW'))
    expected['overflow_count'] = data.overflow_count.copy()
    expected['overflow_count'][:, flags.counter_index('contact_overflow')] += delta
    if not pairs:
        expected['ncon'] = data.ncon
    return converted, data, expected


def check(actual, expected):
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(actual, name), value, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['all', 'partial', 'none'])
@pytest.mark.parametrize('size,group', [(1, 1), (256, 4)])
def test_fixed_slots(mode, size, group):
    from neuron_sim.contact.core.contact_compact import kernel
    from tests.support import kernel_contract_checks as _testing

    converted, data, expected = fixture(3, None, True, size, mode)
    with _testing.simulator_only():
        result = kernel.build(converted, group).simulate(data)
    check(result, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('cap,mode,size,group', [(8, 'ties', 128, 1), (12, 'partial', 256, 4),
                                                (20, 'ties', 129, 1), (2, 'partial', 7, 4),
                                                (0, 'all', 7, 1), (2, 'none', 1, 1)])
def test_capacity_selection(cap, mode, size, group):
    from neuron_sim.contact.core.contact_compact import kernel
    from tests.support import kernel_contract_checks as _testing

    converted, data, expected = fixture(cap // 2 + 2, cap, cap == 2, size, mode)
    with _testing.simulator_only():
        result = kernel.build(converted, group).simulate(data)
    check(result, expected)


@pytest.mark.simulator
def test_empty_preserves_state():
    from neuron_sim.contact.core.contact_compact import kernel
    from tests.support import kernel_contract_checks as _testing

    converted, data, expected = fixture(0, None, False, 7, 'none')
    with _testing.simulator_only():
        result = kernel.build(converted).simulate(data)
    check(result, expected)


@pytest.mark.simulator
def test_capacity_and_padding():
    import nki

    from neuron_sim.contact.core.contact_compact import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    converted, data, expected = fixture(3, 2, True, 7, 'partial')
    built = kernel.build(converted, 4)
    assert built.sbuf_peak == 4 * kernel.build(converted).sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='212984'):
        kernel.build(converted, 2000)
    inputs = [value.copy() for value in next(built.batches(data))]
    for value in inputs:
        value.reshape(512, -1)[7:] = -19
    with _testing.simulator_only():
        outputs = nki.simulate(built.function)(*inputs)
    expected['has_contact'] = expected['ncon'] > 0
    for name, output in zip(built.output_names, outputs, strict=True):
        np.testing.assert_array_equal(output.reshape(512, *expected[name].shape[1:])[:7], expected[name])


@pytest.mark.simulator
def test_scratch_charged_to_caller():
    import nki.language as nl

    from neuron_sim.contact.core.contact_compact import kernel
    from neuron_sim.runtime import conv as _conv

    converted, data, _ = fixture(3, 2, True, 1, 'partial')
    layout, params = make_contact_layout(converted), make_contact_params(converted)
    cx = _conv.Context(4)
    for name in dict.fromkeys(kernel.BINDING.reads + kernel.BINDING.writes):
        value = getattr(data, name)
        rows = 1 if name in ('flags', 'ncon', 'overflow_count') else value.shape[1]
        width = value.size // rows
        tile = cx.temp(rows + 1, width, nl.float32 if value.dtype.kind == 'f' else nl.int32)
        cx.fields[name] = tile.rows(1, rows)
    resident = cx.live
    kernel.emit_compact(cx, layout, params)
    assert cx.live == resident < cx.peak
    cx.temp(1, (_conv.CAPACITY - cx.peak) // (4 * cx.G) + 1)
    with pytest.raises(_conv.CapacityError, match='212984'):
        kernel.emit_compact(cx, layout, params)


@pytest.mark.compiled
@pytest.mark.parametrize('cap,pairs,mixed,group,mode', [(None, 3, True, 1, 'partial'), (2, 3, True, 4, 'partial'),
                                                        (8, 5, False, 1, 'ties'), (12, 7, False, 1, 'partial'),
                                                        (20, 11, False, 1, 'ties')])
def test_compiled_composition(cap, pairs, mixed, group, mode, tmp_path):
    from neuron_sim.contact.core.contact_compact import kernel

    converted, data, expected = fixture(pairs, cap, mixed, 128 * group, mode)
    built = kernel.build(converted, group)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(built.function, *next(built.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    expected['has_contact'] = expected['ncon'] > 0
    for name, output in zip(built.output_names, outputs, strict=True):
        np.testing.assert_array_equal(output.reshape(expected[name].shape), expected[name], err_msg=name)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _model(cap=None, plane=False):
    limit = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    capsule = '<body><freejoint/><geom name="c{}" type="capsule" size=".05 .4"/></body>'
    world = ''.join(capsule.format(index) for index in range(3))
    contact = ''
    if plane:
        world = '<geom type="plane" name="p" size="1 1 1"/>' + world
        pairs = ''.join(f'<pair geom1="p" geom2="c{index}" condim="{dim}" margin=".{index+1}" '
                        f'friction="{index+1} 1 1 1 1"/>' for index, dim in enumerate((3, 1, 3)))
        contact = f'<contact>{pairs}</contact>'
        world = '<default><geom contype="0" conaffinity="0"/></default><worldbody>' + world + '</worldbody>'
    else:
        world = '<worldbody>' + world + '</worldbody>'
    return loader.put_model(mujoco.MjModel.from_xml_string(f'<mujoco>{limit}{world}{contact}</mujoco>'))


@pytest.mark.parametrize('capacity,expected', [(None, [0, -1, 2, -1, 4, -1]), (2, [2, 4]), (0, [])])
def test_top_k_contacts(dtype, capacity, expected):
    model = _model(capacity)
    data = loader.make_data(model, 1, dtype)
    data.cand_dist[:] = [-1, 1, -4, 1, -2, 1]
    result = compact(model, data)
    np.testing.assert_array_equal(result.contact_cand, [expected])
    active = sum(slot >= 0 for slot in expected)
    np.testing.assert_array_equal(result.ncon, [active])
    np.testing.assert_array_equal(result.overflow_count[:, flags.counter_index('contact_overflow')], [3-active])


def test_mixed_groups(dtype):
    model = _model(2, plane=True)
    data = loader.make_data(model, 3, dtype)
    params = make_contact_params(model)
    data.cand_dist[:] = [[-1, -3, -1, -5, -3, -3], [-2, 1, -.5, .2, -7, -4], [2, 2, 2, 2, 2, 2]]
    data.pair_hit[1, 2] = False
    data.pair_hit[2] = False
    for values in (data.cand_pos, data.cand_frame):
        values[:] = 1 + np.arange(values.size).reshape(values.shape)

    result = assemble(make_contact_layout(model), params, data.cand_dist, data.cand_pos, data.cand_frame, data.pair_hit)
    indices = np.array([[2, 3, 1, 4], [2, 3, 0, 1], [2, 3, 0, 1]])
    active = np.array([[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]], bool)
    expected = dict(contact_cand=np.where(active, indices, -1), ncon=[4, 2, 0], contact_overflow=[2, 0, 0])
    for name in ('geom', 'dim', 'friction', 'includemargin', 'solref', 'solreffriction', 'solimp'):
        values = getattr(params, name)[indices]
        expected['contact_' + name] = values.astype(dtype if values.dtype.kind == 'f' else np.int32)
    for name, fill in [('dist', CONTACT_INACTIVE_DIST), ('pos', 0), ('frame', 0)]:
        values = getattr(data, 'cand_' + name)[np.arange(3)[:, None], indices].copy()
        values[~active] = fill
        expected['contact_' + name] = values
    testing.assert_fields(result, expected, 'contact_assemble', dtype=dtype)


def test_uncapped_invalid_slots(dtype):
    model = _model(plane=True)
    data = loader.make_data(model, 1, dtype)
    data.pair_hit[:] = [False, True, False]
    data.cand_dist[:] = [-1, 1, .2, -.5, -9, 1]
    result = compact(model, data)
    np.testing.assert_array_equal(result.contact_cand, [[-1, 3, -1, -1, -1, -1]])
    np.testing.assert_array_equal(result.contact_geom, [[[0, 2], [0, 2], [0, 1], [0, 1], [0, 3], [0, 3]]])
    np.testing.assert_array_equal(result.ncon, [1])
    assert not result.flags.any() and not result.overflow_count.any()


def test_accumulated_diagnostics(dtype):
    model = _model(1)
    data = loader.make_data(model, 3, dtype)
    data.cand_dist[:] = [[-2, 1, -1, 1, -3, 1], [-2, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]
    mask = 1 << flags.bit('CONTACT_OVERFLOW')
    data.flags[:] = [1, mask | 2, 4]
    data.overflow_count[:] = 7
    result = compact(model, compact(model, data))
    expected = np.full_like(data.overflow_count, 7)
    expected[0, flags.counter_index('contact_overflow')] += 4
    np.testing.assert_array_equal(result.overflow_count, expected)
    np.testing.assert_array_equal(result.flags, [mask | 1, mask | 2, 4])
    np.testing.assert_array_equal(result.ncon, [1, 1, 0])
    assert (data.overflow_count == 7).all()


def test_empty_model(dtype):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 3, dtype)
    assert compact(model, data) is data
    result = assemble(make_contact_layout(model), make_contact_params(model), data.cand_dist,
                      data.cand_pos, data.cand_frame, data.pair_hit)
    assert result['contact_frame'].shape == (3, 0, 3, 3)
    np.testing.assert_array_equal(result['contact_overflow'], [0, 0, 0])

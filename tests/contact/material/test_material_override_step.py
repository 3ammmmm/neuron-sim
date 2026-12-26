"""Material override: the same physical program across records and frames, and the reference against destination
geoms enumerated independently of the vectorized gather.
"""

from contextlib import nullcontext

import numpy as np
import pytest

from neuron_sim.contact.material.contact_material_step import reference as contact_material_step
from neuron_sim.contact.material.material_override_step import reference
from neuron_sim.contact.material.material_override_step import reference as material_override_step
from neuron_sim.contact.material.material_override_step import static as layout
from neuron_sim.contact.material.material_override_step.static import BINDING, TABLES
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.runtime import loader
from tests.contact.material.test_contact_material_step import _frame, _scene
from tests.io.randomization.test_randomize_step import _case, _compiled

DTYPES = pytest.mark.parametrize('dtype', [np.float32, np.float64])
FIELDS = ('geom_friction', 'geom_solref', 'geom_solimp', 'geom_material')
OWNERS = ((2, 1), (1, 0), (0, 1), (1, 0), (-1, -1), (2, 1))
equal = np.testing.assert_array_equal


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.contact.material.material_override_step import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(_scene(np.float32, explicit=False))
    program = device.build(model, nsource=3, nslot=2)
    assert device.BINDING is reference.BINDING is BINDING
    assert (program.reads, program.writes) == (BINDING.reads, BINDING.writes)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        program.simulate_batch = _compiled(program, tmp_path_factory.mktemp('override'))

    def compare(record, inputs, current=None, history=None, fault=None):
        expected = reference.run(model, record, current=current, **inputs)
        if history is not None:
            _check(expected, _enumerate(model, record, inputs, history))
        with _testing.simulator_only() if request.param == 'nki' else nullcontext():
            actual = program.run(record, current=current, **inputs)
        _check(actual, expected)
        for name in TABLES:
            np.testing.assert_array_equal(actual[name].view(np.uint32), expected[name].view(np.uint32), err_msg=name)
        if fault is not None:
            fault(actual)
            with pytest.raises(AssertionError, match='geom_friction'):
                _check(actual, expected)
        return actual

    return compare


@pytest.mark.parametrize('size', [1, 7, 129])
def test_committed_geometry(launch, size):
    case = _case(np.float32, size)
    case['env_ids'][-1] = 0xffffffff
    case['selected'][-1] = case['apply'][-1] = True
    result = launch(randomize_step(**case), _inputs(case, np.float32), history={})
    assert result['env_ids'][0] == 0xffffffff
    assert result['selected'][0].sum() == 5
    assert result['geom_friction'][0, 0, 0] != result['geom_friction'][0, 2, 0]


@pytest.mark.parametrize('mode', ['reorder', 'subset', 'restore', 'cancel', 'partial', 'no_bounce', 'reject'])
def test_feedback(launch, mode):
    size = 129 if mode in ('subset', 'reorder') else 7
    case = _case(np.float32, size)
    case['selected'][:] = case['apply'][:] = True
    frame = _inputs(case, np.float32)
    record = randomize_step(**case)
    history = {}
    first = launch(record, frame, history=history)
    order = np.roll(np.arange(size)[::-1], 3)
    previous = {name: value[order] for name, value in record.items()}
    case.update(current=previous, **{name: previous[name] for name in ('env_ids', 'episodes', 'counts')})
    case['apply'] = np.arange(size) % 3 != 1
    frame['env_ids'] = np.roll(case['env_ids'], 2)
    frame['slot_material'] += np.float32(.125)
    if mode == 'subset':
        frame['env_ids'] = frame['env_ids'][::2]
        frame['restore'] = frame['restore'][::2]
    elif mode == 'restore':
        frame['restore'][::2] = True
    elif mode == 'cancel':
        case['apply'][:] = False
    elif mode == 'partial':
        frame['slot_selected'][::2, 1] = False
        frame['slot_selected'][1::2, 0] = False
    elif mode == 'no_bounce':
        frame.pop('slot_material')
        history = None
    elif mode == 'reject':
        case['ranges']['mass_scale'][1] = -1
    second = randomize_step(**case)
    result = launch(second, frame, first, history)
    if mode in ('reject', 'cancel'):
        assert not result['selected'].any()
    else:
        assert result['selected'].any() and not result['selected'].all(axis=0).any()


@pytest.mark.parametrize('mode', ['group', 'source', 'model', 'defaults'])
def test_runtime_mapping(launch, mode):
    case = _case(np.float32)
    case['selected'][:] = case['apply'][:] = True
    inputs = _inputs(case, np.float32)
    record = randomize_step(**case)
    launch(record, inputs)
    if mode == 'group':
        inputs['group'] = 1 - inputs['group']
    elif mode == 'source':
        inputs['geom_source'] = np.roll(inputs['geom_source'], 1)
    elif mode == 'model':
        inputs['geom_source'][:] = -1
    else:
        inputs.pop('slot_selected')
        inputs.pop('restore')
        inputs.pop('slot_material')
    inputs['geom_material'] += np.float32(.25)
    launch(record, inputs)


@pytest.mark.parametrize('fault', ['stale', 'swap', 'broadcast'])
def test_detect_wrong_frame(launch, fault):
    case = _case(np.float32)
    case['selected'][:] = case['apply'][:] = True
    inputs = _inputs(case, np.float32)
    record = randomize_step(**case)
    first = launch(record, inputs)
    case.update(current=record, counts=record['counts'])

    def corrupt(output):
        table = output['geom_friction']
        if fault == 'stale':
            table[:] = first['geom_friction']
        elif fault == 'swap':
            table[:, [0, 1]] = table[:, [1, 0]]
        else:
            table[:] = table[0]

    launch(randomize_step(**case), inputs, first, fault=corrupt)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [0, 257])
def test_nki_grouped(size):
    from neuron_sim.contact.material.material_override_step import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(_scene(np.float32))
    case = _case(np.float32, size)
    inputs = _inputs(case, np.float32)
    record = randomize_step(**case)
    with _testing.simulator_only() if size else nullcontext():
        result = device.run(model, record, G=2, **inputs)
    _check(result, reference.run(model, record, **inputs))


@pytest.mark.simulator
def test_nki_dispatch_and_ids():
    from neuron_sim.contact.material.material_override_step import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(_scene(np.float32))
    case = _case(np.float32)
    case['env_ids'][:] += np.uint32(0x80000000)
    inputs = _inputs(case, np.float32)
    record = randomize_step(**case)
    program = device.build(model)
    bound = program.bind(record, **inputs)
    with _testing.simulator_only():
        state, info = _conv.run_segment(model, bound, BINDING.segment)
    assert info['executed'] == 'simulator'
    _check({name: getattr(state, name) for name in BINDING.writes}, reference.run(model, record, **inputs))
    mismatched = bound.replace(source_env_ids=bound.source_env_ids ^ np.uint32(1))
    assert not program.simulate(mismatched).selected.any()
    record['applied'][:] = False
    current = {name: getattr(state, name) for name in BINDING.writes}
    retained = program.bind(record, **inputs, current=current)
    mismatched = retained.replace(current_env_ids=retained.current_env_ids ^ np.uint32(1))
    cleared = program.simulate(mismatched)
    for name in TABLES:
        np.testing.assert_array_equal(getattr(cleared, name), getattr(bound, 'base_' + name), strict=True)
    record['env_ids'][0] = 42
    with pytest.raises(ValueError, match='missing'):
        program.bind(record, **inputs)


def _inputs(case, dtype):
    count = len(case['env_ids'])
    return dict(env_ids=case['env_ids'][::-1], geom_source=np.array([2, 1, 0, 1, -1, 2]),
                group=case['material']['group'], geom_material=np.arange(12, dtype=dtype).reshape(6, 2) / 32,
                slot_material=np.arange(count * 4, dtype=dtype).reshape(count, 2, 2) / 1024 + dtype(.25),
                slot_selected=np.ones((count, 2), bool), restore=np.zeros(count, bool))


def _enumerate(model, record, inputs, history):
    ids = inputs['env_ids']
    dtype = record['geom_friction'].dtype
    sources = np.broadcast_to(np.array(OWNERS, np.int32), (len(ids), 6, 2))
    expected = dict(env_ids=ids, geom_source=sources[..., 0], material_slot=sources[..., 1],
                    selected=np.zeros((len(ids), 6), bool), restore=inputs['restore'])
    for name in FIELDS:
        base = inputs[name] if name == 'geom_material' else getattr(model, name)
        expected[name] = np.broadcast_to(base, (len(ids), *base.shape)).astype(dtype)
    for dest, identity in enumerate(ids):
        row = record['env_ids'].tolist().index(identity)
        for geom, (source, slot) in enumerate(OWNERS):
            key = identity, geom
            if source < 0 or inputs['restore'][dest]:
                history.pop(key, None)
            elif record['applied'][row] and inputs['slot_selected'][row, slot]:
                expected['selected'][dest, geom] = True
                history[key] = {name: record[name][row, source].copy() for name in FIELDS[:-1]}
                history[key]['geom_material'] = inputs['slot_material'][row, slot].copy()
            for name, value in history.get(key, {}).items():
                expected[name][dest, geom] = value
    return expected


def _check(actual, expected):
    assert tuple(actual) == layout.BINDING.writes == tuple(expected)
    for name, value in expected.items():
        equal(actual[name], value, strict=True, err_msg=name)


@DTYPES
@pytest.mark.parametrize('size', [0, 1, 7, 129])
def test_commits_and_restore(dtype, size):
    assert material_override_step.BINDING is layout.BINDING
    model = loader.put_model(_scene(dtype, explicit=False))
    case = _case(dtype, size)
    inputs = _inputs(case, dtype)
    history = {}
    record = current = None
    rows = np.arange(size)
    for frame in range(5):
        if frame:
            case.update(current=record, counts=record['counts'], selected=rows % 3 != frame % 3)
            case['apply'] = case['selected'] & (rows % 4 != 2)
        record = randomize_step(**case)
        inputs['env_ids'] = np.roll(inputs['env_ids'], 2)
        inputs['slot_selected'][:, 0] = (rows + frame) % 3 != 1
        inputs['slot_material'] = inputs['slot_material'] + dtype(.03125)
        inputs['restore'] = (frame == 3) & (rows % 3 == 0)
        for array in record.values():
            array.flags.writeable = False
        expected = _enumerate(model, record, inputs, history)
        current = material_override_step.run(model, record, **inputs, current=current)
        _check(current, expected)
        for array in current.values():
            array.flags.writeable = False
        if frame == 2:
            saved = {name: value.copy() for name, value in current.items()}
        if frame == 3:
            subset = {**inputs, 'env_ids': inputs['env_ids'][::2], 'restore': inputs['restore'][::2]}
            replay = material_override_step.run(model, record, **subset, current=saved)
            _check(replay, {name: value[::2] for name, value in expected.items()})


@DTYPES
@pytest.mark.parametrize('reverse', [False, True])
def test_shared_floor_contacts(dtype, reverse):
    model, data, _ = _frame(_scene(dtype, explicit=False), dtype, [[.1] * 5, [.3] * 5, [.1] * 5])
    case = _case(dtype, 3)
    case['selected'][:] = case['apply'][:] = True
    inputs = _inputs(case, dtype)
    record = randomize_step(**case)
    actual = material_override_step.run(model, record, **inputs)
    _check(actual, _enumerate(model, record, inputs, {}))
    if reverse:
        data = data.replace(contact_geom=data.contact_geom[..., ::-1], contact_frame=-data.contact_frame)
    mixed = contact_material_step.run(model, data, geom_material=actual['geom_material'], restitution_rule='max')
    equal(mixed['active'].sum(axis=1), [5, 0, 5])
    for dest, row in ((0, 2), (2, 0)):
        for slot, ball in enumerate(range(1, 6)):
            equal(mixed['contact_geom'][dest, slot], [ball, 0] if reverse else [0, ball])
            winner = 0 if ball == 3 else 1
            equal(mixed['restitution'][dest, slot], inputs['slot_material'][row, winner, 0])
            threshold = inputs['slot_material'][row, winner, 1]
            if ball == 4:
                threshold = max(threshold, inputs['geom_material'][4, 1])
            equal(mixed['threshold'][dest, slot], threshold)


@DTYPES
@pytest.mark.parametrize('fault', ['stale', 'swapped', 'broadcast', 'unselected'])
def test_reject_wrong_mapping(dtype, fault):
    model = loader.put_model(_scene(dtype))
    case = _case(dtype, 7)
    inputs = _inputs(case, dtype)
    first = randomize_step(**case)
    history = {}
    before = material_override_step.run(model, first, **inputs)
    _check(before, _enumerate(model, first, inputs, history))
    case['apply'][3] = False
    case.update(current=first, counts=first['counts'])
    record = randomize_step(**case)
    result = material_override_step.run(model, record, current=before, **inputs)
    expected = _enumerate(model, record, inputs, history)
    _check(result, expected)
    friction = result['geom_friction']
    if fault == 'stale':
        friction[0] = before['geom_friction'][0]
    elif fault == 'swapped':
        friction[:, [0, 1]] = friction[:, [1, 0]]
    elif fault == 'broadcast':
        friction[-1] = friction[0]
    else:
        friction[3] = friction[0]
    with pytest.raises(AssertionError, match='geom_friction'):
        _check(result, expected)


@DTYPES
def test_model_only_and_no_bounce_source(dtype):
    model = loader.put_model(_scene(dtype))
    case = _case(dtype, 1)
    inputs = _inputs(case, dtype)
    inputs.pop('slot_material')
    record = randomize_step(**case)
    result = material_override_step.run(model, record, **inputs)
    equal(result['geom_material'][0], inputs['geom_material'], strict=True)
    inputs['geom_source'][:] = -1
    result = material_override_step.run(model, record, **inputs)
    assert not result['selected'].any()
    for name in FIELDS[:-1]:
        equal(result[name][0], getattr(model, name).astype(dtype), strict=True)


@DTYPES
@pytest.mark.parametrize('fault', ['duplicate', 'missing', 'geom', 'slot', 'mask', 'shape'])
def test_invalid_identity(dtype, fault):
    model = loader.put_model(_scene(dtype))
    case = _case(dtype, 7)
    record = randomize_step(**case)
    inputs = _inputs(case, dtype)
    if fault == 'duplicate':
        record['env_ids'][1] = record['env_ids'][0]
    elif fault == 'missing':
        inputs['env_ids'][0] = 90000
    elif fault == 'geom':
        inputs['geom_source'][0] = -2
    elif fault == 'slot':
        inputs['group'][1] = 2
    elif fault == 'mask':
        inputs['slot_selected'] = inputs['slot_selected'][:1]
    else:
        record['geom_solimp'] = record['geom_solimp'][:1]
    with pytest.raises(ValueError):
        material_override_step.run(model, record, **inputs)

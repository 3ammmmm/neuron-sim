"""Public resident randomization and per-environment MuJoCo replay."""

from copy import copy
from functools import partial

import mujoco
import numpy as np
import pytest

from neuron_sim.io.randomization.step_randomization import extensions
from neuron_sim.io.randomization.randomize_step_adapter import static as randomize_step_adapter
from neuron_sim.io.randomization.randomize_step.static import BINDING, INERTIA, MATERIAL
from neuron_sim.io.randomization.randomize_step.static import STATE as STREAM_STATE
from neuron_sim.io.randomization.randomize_step_adapter.static import RandomizeConfig
from tests.support.cases import randomization_sequence as sequence
from tests.support.cases.randomization_override_reference import FORWARD, STATE, _install
from tests.io.randomization.test_step_randomization_consumers import _contacts
from tests.support import extension_case_runner
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

DRIVES = ('ctrl', 'qfrc_applied')
PHYSICS = (*STATE, *FORWARD)


def test_resident_constant_order(monkeypatch):
    from neuron_sim.io.randomization.randomize_step import kernel as randomize_step
    settings = sequence.configuration(mujoco.MjModel.from_xml_string(sequence.SOURCE), np.float32, 0)
    reference = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    settings['inertia']['reference'] = reference
    config = RandomizeConfig(**settings)
    load = randomize_step._constants
    fills = []

    def capture(context, model):
        load(context, model)
        tile = context.fields['reference']
        assert tile.shape == reference.shape
        fills.extend((dest[1:], value) for op, dest, _, value in context.ops if op == 'fill' and dest[0] == tile.slot)

    monkeypatch.setattr(randomize_step, '_constants', capture)
    randomize_step._build(config, 1, randomize_step_adapter.BINDING)
    assert fills == [((row, row + 1, col, col + 1), value)
                     for row, vector in enumerate(reference) for col, value in enumerate(vector)]


def _reference(entry, *, config, model):
    counts = entry['randomize_counts'].view(np.uint32).astype(np.uint64)
    record = config.unpack(entry, env_ids=entry['randomize_env_ids'].view(np.uint32),
                           episodes=entry['randomize_episodes'].view(np.uint32),
                           counts=counts[:, 0] | (counts[:, 1] << 32))
    current = {name: getattr(record, name) for name in BINDING.writes}
    draw = sequence.randomize_step(seed=config.seed, channel=config.channel, ranges=config.ranges,
                                   material=config.material, inertia=config.inertia, current=current,
                                   counts=record.counts, env_ids=record.env_ids, episodes=record.episodes,
                                   selected=record.selected, apply=record.apply)
    data = sequence.loader.make_data(model, len(record.env_ids), np.float32)
    pose = sequence.kinematics.run(model, data.replace(qpos=entry['qpos']))
    com = sequence.body_override_com_pos.run(model, pose, draw)
    expected = config.pack(draw) | {name: getattr(com, name) for name in sequence.COM}
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    return expected, rules


def _case(size, seed, order_index):
    base = mujoco.MjModel.from_xml_string(sequence.SOURCE)
    settings = sequence.configuration(base, np.float32, seed)
    config = RandomizeConfig(**settings)
    events = sequence.events(size, seed)
    order = events['order'][:, order_index]
    history = sequence.randomize_step(**settings, selected=np.full(size, order_index != 0, bool),
                                      **{name: events[name] for name in ('env_ids', 'episodes', 'counts')})
    events = {name: value[order] for name, value in events.items()}
    events['counts'] = history['counts'][order]
    events['qacc_warmstart'].fill(0)
    events['reset'].fill(False)
    events['order'][:] = np.arange(size)[:, None]
    items = extensions(config, material=True)
    initial = config.pack({name: value[order] for name, value in history.items()})
    requests = [dict(randomize_selected=selected.copy(), randomize_apply=apply.copy())
                for selected, apply in zip(events['selected'].T, events['apply'].T, strict=True)]
    model = sequence.loader.put_model(base).cast(np.float32)
    return dict(name=f'randomization_{size}_{order_index}', capability='randomization', source=sequence.SOURCE,
                nenv=size, extensions=items, initial=initial, models={}, frames=requests,
                inputs={name: events[name] for name in (*STATE[:3], *DRIVES)}, read_inputs=['qacc_warmstart'],
                segments=tuple(item.binding.segment for item in items), outputs=(*initial, *sequence.COM),
                reference=partial(_reference, config=config, model=model)), events


def cases(capability, seed):
    if capability != 'randomization':
        raise ValueError('expected randomization')
    for size in (129, 128, 7, 1):
        for order_index in (0, 2):
            yield _case(size, seed, order_index)[0]


def _physics(actual, expected):
    table = metrics.Tolerances.load()
    for name in PHYSICS:
        segment = 'step' if name in STATE[:3] else 'forward'
        field = 'qacc' if name == 'qacc_warmstart' else name
        limits = table.lookup(segment, field, 'float32')
        yield metrics.check_array(name, actual[name], expected[name], *limits, np.float32)


def _c_step(base, entry, record, *, refresh=False):
    """Use the engine's geometry pairs, not BVH bounds in the old inertial frame."""
    result = {name: np.empty_like(entry[name] if name in STATE else entry['qvel']) for name in PHYSICS}
    for row in range(len(entry['time'])):
        local = copy(base)
        local.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        _install(local, record, row)
        data = mujoco.MjData(local)
        if refresh:
            mujoco.mj_setConst(local, data)
        for name in (*STATE, *DRIVES):
            setattr(data, name, entry[name][row])
        mujoco.mj_step(local, data)
        for name in PHYSICS:
            result[name][row] = getattr(data, name)
    return result


def _run_trajectory(case, events):
    sim, _ = extension_case_runner.warm_up(case)
    sim.reset()
    sim.write(**case['inputs'], **case['frames'][0])
    sim.forward()
    assert not any(event['kernel'] == 'randomize_step_adapter' for event in sim.accounting()['launches'])
    for name, value in sim.read(*case['initial']).items():
        assert value.tobytes() == case['initial'][name].tobytes(), name
    base = mujoco.MjModel.from_xml_string(case['source'])
    independent = {name: events[name] for name in (*STATE, *DRIVES)}
    for frame, (request, record) in enumerate(zip(case['frames'], sequence.frames(events, 0), strict=True)):
        sim.write(**request)
        entry = sim.read(*extension_case_runner._entry_fields(case))
        independent.update(_c_step(base, independent, record))
        expected, rules = case['reference'](entry)
        effective = {name: expected['randomize_' + name] for name in sequence.PARAMETERS}
        replay = _c_step(base, entry, effective)
        refreshed = _c_step(base, entry, effective, refresh=True)
        sample = extension_case_runner.measure(sim, case['nenv'], case['segments'])
        actual = sim.read(*case['outputs'], *PHYSICS)
        _contacts(base, entry, record, sim)
        if frame == 0 and case['nenv'] > 128:
            for group in (('body_mass',), sequence.MATERIAL):
                stale = effective | {name: entry['randomize_' + name] for name in group}
                wrong = _c_step(base, entry, stale)
                assert any(not row.ok for row in _physics(actual, wrong)), group
        checks = extension_case_runner.compare({name: actual[name] for name in expected}, expected, rules,
                                               case['nenv'])
        for port in ('randomize_body_inertia', 'randomize_reference_inertia'):
            zeros = expected[port] == 0
            assert actual[port][zeros].tobytes() == expected[port][zeros].tobytes(), (frame, port)
        for name in BINDING.writes:
            if record[name].dtype.kind != 'f':
                assert actual['randomize_' + name].tobytes() == record[name].tobytes(), name
        for name in STREAM_STATE:
            mask = record['applied'] if name in (*INERTIA, *MATERIAL) else record['selected']
            port = 'randomize_' + name
            assert actual[port][~mask].tobytes() == entry[port][~mask].tobytes(), name
        launches = sample['accounting']['launches']
        assert sum(step['segment'] == 'randomize_step_adapter' for step in sample['plan']['steps']) == 1
        assert [event['nenv'] for event in launches if event['kernel'] == 'randomize_step_adapter'] == [
            min(128, case['nenv'] - start) for start in range(0, case['nenv'], 128)]
        yield actual, independent, replay, refreshed, checks


@pytest.mark.parametrize('size', (129, 128, 7, 1))
@pytest.mark.parametrize('order_index', (0, 2))
def test_same_frame(size, order_index):
    case, events = _case(size, 0, order_index)
    for frame, result in enumerate(_run_trajectory(case, events)):
        actual, independent, replay, refreshed, checks = result
        ratios = {}
        for label, reference in (('trajectory', independent), ('replay', replay), ('setConst', refreshed)):
            rows = list(_physics(actual, reference))
            ratios[label] = {row.field: float(row.err / row.tol) for row in rows}
            if label == 'replay' or (label == 'trajectory' and frame == 0):
                for row in rows:
                    assert row.ok, (frame, row.line())

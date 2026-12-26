"""Continuous trajectories through the public resident step."""

from collections import defaultdict

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.coupling.pbd_rigid import pbd_rigid_ports, pbd_rigid_step
from neuron_sim.pbd.core import pbd_step_state
from tests.support.cases import pbd_rigid_sequence as sequence
from tests.coupling.pbd_rigid import test_pbd_rigid as replay
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

SIZES = (126, 127, 32, 63, 1, 7)


def _ports(data, index):
    edges, joint = sequence.topology(data, index)
    plan = pbd_step_state.Plan(joint['node_id'], edges['endpoints'], mode='frame',
                               iterations=edges['iterations'], warm_start=True)
    distance = tuple(edges[key] for key in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'))
    state = pbd_step_state.bind(plan, edges['timestep'], data['position'], data['velocity'], edges['acceleration'],
                                edges['inv_mass'], edges['valid'], {'distance': distance})
    fields = {key: joint[key] for key in ('rigid_id', 'iterations', 'body_inv_mass', 'inv_inertia', 'body_valid',
                                        'link_id', 'generation', 'weights', 'local_anchor', 'compliance',
                                        'constraint_valid')}
    ports = pbd_rigid_ports.bind_joint(state, data['position'], xpos=data['xpos'], xquat=data['xquat'],
                                      predicted_xpos=data['xpos'], predicted_xquat=data['xquat'],
                                      link_nodes=joint['node_id'][joint['bindings']],
                                      link_bodies=joint['rigid_id'][joint['body_id']], **fields)
    return state, ports, data['selected'][:, index].astype(bool)


def _rigid(row):
    return dict(qpos=np.concatenate((row['xpos'], row['xquat']), axis=-1)[:, 0],
                qvel=np.concatenate((row['body_velocity'], row['omega']), axis=-1)[:, 0])


def _free(row, held):
    """qpos and qvel of ``row`` with the body of the ``held`` rows moved on by one free Euler step."""
    result = _rigid(row)
    moved = _rigid(dict(row, **sequence.free_pose(row, np.float32(.5))))
    result['qpos'] = np.where(held[:, None], moved['qpos'], result['qpos'])
    return result


def _disabled(values, rows):
    """``values`` with the program outputs of ``rows`` (bool) as a row that does not step (held or disabled) shows
    them, as on cpu: the node state and the PBD history and scratch keep their values, the other outputs read zero
    (-1 for ``pr_claimed_slot``). ``qpos``, ``qvel`` and ``time`` are left as given."""
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident

    result = dict(values)
    for name, value in values.items():
        if not name.startswith('pr_') or name in resident._KEPT or name.startswith('pr_distance_old_'):
            continue
        value = np.array(value, copy=True)
        value[rows] = resident._CLEARED_DEFAULTS.get(name, 0)
        result[name] = value
    return result


def _outputs(row):
    result = _rigid(row)
    for key in (*sequence.STATE, 'multiplier', 'previous_multiplier', 'material_anchor', 'link_impulse',
                'link_angular_impulse', 'body_impulse', 'angular_impulse'):
        result['pr_' + key] = row[key]
    result['pr_load'] = row['xfrc_applied']
    for index in range(sequence.ROUNDS):
        result[f'pr_delta_multiplier_{index}'] = row['delta_multiplier'][:, index]
        result[f'pr_multiplier_{index}'] = row['multiplier_history'][:, index]
    for name, key, dtype in (('active', 'active', np.float32), ('claimed_slot', 'claimed_slot', np.float32),
                             ('distance_claimed_slot', 'distance_slot', np.int32),
                             ('distance_old_valid', 'distance_valid', np.int32),
                             ('distance_initial_multiplier', 'distance_seed', np.float32),
                             ('distance_old_multiplier', 'distance_multiplier', np.float32)):
        result['pr_' + name] = row[key].astype(dtype)[..., None]
    return result


def _inputs(count, seed, fixed):
    data = sequence.inputs(count, seed)
    data['reset'].fill(0)
    if fixed:
        data['inv_mass'][:, 1] = 0
        data['velocity'][:, 1] = 0
    return data


def _case(count, seed, fixed):
    data = _inputs(count, seed, fixed)
    previous = dict(pr_load=np.full((count, 1, 6), .375, np.float32),
                    pr_multiplier=np.full((count, 2, 3), -.125, np.float32),
                    pr_distance_old_multiplier=np.full((count, 2, 1), .25, np.float32),
                    pr_body_velocity=data['body_velocity'], pr_omega=data['omega'])
    item, initial = pbd_rigid_step.resident_extension(*_ports(data, 0), old_outputs=previous)
    frames = [dict(pr_enabled=np.zeros_like(initial['pr_enabled']))]
    for index in range(len(sequence.ORDER)):
        current = pbd_rigid_step.resident_inputs(item.runner, *_ports(data, index))
        frames.append({key: value for key, value in current.items()
                       if key == 'pr_enabled' or not np.array_equal(value, initial[key])
                       or index and key in frames[-1]})
    # the leading frame is disabled everywhere: the body takes one free Euler step and the trajectory starts there,
    # with no link history (a disabled row drops it, as on cpu). A paused row shows a disabled row's outputs and
    # resumes with no link history.
    start = dict(data, **sequence.free_pose(data, np.float32(.5)))
    trajectory = []
    for index, row in enumerate(sequence.frames(start, free_hold=True, drop_paused_links=True)):
        paused = ~data['selected'][:, index].astype(bool)
        trajectory.append(_disabled(dict(_outputs(row), **_free(row, paused)), paused))
    outputs = (*trajectory[0], 'time')

    def reference(entry):
        index = int(entry['time'][0] / .5) - 1
        if index < 0:
            result = _disabled({name: entry[name] for name in trajectory[0]}, np.ones(count, bool))
            result.update(_rigid(start))
        else:
            result = trajectory[index].copy()
        result['time'] = entry['time'] + np.float32(.5)
        exact = {'time', 'pr_active', 'pr_claimed_slot', 'pr_distance_claimed_slot', 'pr_distance_old_valid'}
        rules = {key: dict(kind='exact' if key in exact or (index < 0 and key not in ('qpos', 'qvel')) else 'float')
                 for key in result}
        return result, rules

    return dict(name=f'shared_{count}_fixed_{int(fixed)}', capability='pbd_rigid', source=sequence.SOURCE,
                nenv=count, extensions=(item,), initial=initial, inputs=_rigid(data), frames=frames,
                segments=(item.binding.segment, 'pbd_rigid_hold', 'pbd_rigid_clear', 'pbd_rigid_exchange_sweep',
                          'pbd_rigid_reaction'),
                models={}, outputs=outputs, reference=reference)


def cases(capability, seed):
    if capability != 'pbd_rigid':
        raise ValueError('expected pbd_rigid')
    for index, count in enumerate(SIZES):
        yield _case(count, seed + index, index % 2 == 1)


def test_full_batches(monkeypatch):
    for count, seed, fixed in ((256, 0, False), (128, 1, True), (129, 949, True)):
        _check_batches(monkeypatch, count, seed, fixed)


def _check_batches(monkeypatch, count, seed, fixed):
    from neuron_sim.coupling.pbd_rigid import pbd_rigid_resident as resident
    from neuron_sim.runtime import device as _device

    case = _case(count, seed, fixed)
    sim, allocations = extension_case_runner.warm_up(case)
    assert allocations['bytes'] > 0
    sim.step(1)
    sim.reset()
    sim.write(**case['inputs'])
    item, = case['extensions']
    runtime, session = _device._runtime()
    data = _inputs(count, seed, fixed)
    ledger = [{} for _ in range(count)]
    compliance = np.zeros_like(data['compliance'])
    peaks = defaultdict(float)
    # the rows that stepped in the previous frame (the leading frame is disabled everywhere)
    stepped = np.zeros(count, bool)

    def forbidden(*args, **kwargs):
        pytest.fail('host transfer or allocation inside resident step')

    for number, frame in enumerate(case['frames']):
        sim.write(**frame)
        entry = sim.read(*extension_case_runner._entry_fields(case))
        expected, rules = case['reference'](entry)
        with monkeypatch.context() as guard:
            for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer',
                           'allocate_tensor'):
                guard.setattr(type(session), method, forbidden)
            guard.setattr(runtime.NrtpyTensor, 'numpy', forbidden)
            sim.step(1)
        assert not sim.accounting()['host_copies']
        segment, = (step for step in launcher.last_run()['steps'] if step['segment'] == item.binding.segment)
        assert segment['uploads'] == segment['bytes_in'] == 0
        calls = {}
        for event in segment['launches']:
            assert event['executed'] == 'chip' and event['seconds'] > 0 and event['sbuf_peak'] > 0
            calls.setdefault(event['path'], []).append(event['nenv'])
        batches = [min(count - start, 128) for start in range(0, count, 128)]
        for stage in item.runner.plan.steps:
            assert calls['exchange/' + stage.name] == batches
        if count % 128:
            for name in item.binding.writes:
                assert calls[f'commit/{name}/0'] == [count % 128]
        actual = sim.read(*case['outputs'])
        extension_case_runner.compare(actual, expected, rules, count)
        held = ~entry['pr_enabled'][:, 0, 0].astype(bool)
        committed = pbd_rigid_step.read_state(sim)
        # a disabled row keeps its node state and its PBD history and scratch, drops its link history and reads a
        # disabled row's values (zero, -1 for pr_claimed_slot) everywhere else, as on cpu
        for name in item.runner.plan.outputs:
            if name in resident._DROPPED:
                assert not committed[name][held].any(), name
            elif name in resident._KEPT or name.startswith('pr_distance_old_'):
                assert committed[name][held].tobytes() == entry[name][held].tobytes(), name
            else:
                assert (committed[name][held] == resident._CLEARED_DEFAULTS.get(name, 0)).all(), name
        if number:
            edges, joint = sequence.topology(data, number - 1)
            meta = replay._identities(edges, joint)
            old = dict(multiplier=entry['pr_multiplier'],
                       distance_multiplier=entry['pr_distance_old_multiplier'][..., 0])
            claims = replay._recover(ledger, meta, edges, np.zeros(count, bool), ~held, old, compliance)
            # a disabled row drops its link claims (its link history) and keeps its distance claims
            for env in np.flatnonzero(held):
                ledger[env] = {key: slot for key, slot in ledger[env].items() if len(key) == 3}
            prior = claims['previous_multiplier'].astype(np.float32)
            assert actual['pr_previous_multiplier'][~held].tobytes() == prior[~held].tobytes()
            state = {name: entry['pr_' + name].astype(float) for name in sequence.STATE}
            # a row that did not step in the previous frame shows no exchange pose; its body is qpos and qvel
            pose = dict(xpos=entry['qpos'][:, None, :3], xquat=entry['qpos'][:, None, 3:],
                        body_velocity=entry['qvel'][:, None, :3], omega=entry['qvel'][:, None, 3:])
            for name, value in pose.items():
                state[name][~stepped] = value[~stepped]
            target, sweeps, body = replay._closed_form(state, edges, joint, claims['distance_seed'])
            live = ~held[:, None] & meta['active']
            for sweep in range(sequence.ROUNDS):
                replay._solve(peaks, body['system'][:, sweep][live], body['rhs'][:, sweep][live],
                              actual[f'pr_delta_multiplier_{sweep}'][live], body['delta_multiplier'][:, sweep][live],
                              sweep + 1)
            coeff = sweeps[-1]['coefficient'][live]
            rhs = sweeps[-1]['rhs'][live] + coeff * sweeps[-2]['multiplier'][live]
            replay._solve(peaks, coeff[:, None, None], rhs[:, None], actual['pr_distance_old_multiplier'][live],
                          target['distance_multiplier'][live, None], edges['iterations'])
        stepped = ~held


@pytest.mark.parametrize('fault', ['slot', 'clear', 'double'])
def test_reject_bad_commit(fault):
    case = _case(7, 943, False)
    index = {'slot': 2, 'clear': 3, 'double': 1}[fault]
    entry = dict(time=np.full(7, .5 * index, np.float32))
    expected, rules = case['reference'](entry)
    actual = {key: value.copy() for key, value in expected.items()}
    if fault == 'slot':
        actual['pr_previous_multiplier'] = actual['pr_previous_multiplier'][:, ::-1]
    elif fault == 'clear':
        # row 1 is paused in this frame: a stale load there is a fault, as it shows none on cpu
        actual['pr_load'][1] = .375
    else:
        actual['qvel'][:, :3] += .5 * actual['pr_body_impulse'][:, 0]
    field = {'slot': 'pr_previous_multiplier', 'clear': 'pr_load', 'double': 'qvel'}[fault]
    with pytest.raises(ValueError, match=field):
        extension_case_runner.compare(actual, expected, rules, 7)

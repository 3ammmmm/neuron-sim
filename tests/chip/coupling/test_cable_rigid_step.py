"""Continuous material-coordinate exchange on two independent unit-inertia hinges."""

from functools import partial
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as coupled
from neuron_sim.runtime import launcher, loader
from neuron_sim.sim import Sim
from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid.cable_rigid_step import reference as numpy_ref
from tests.support.cases import cable_rigid_sequence as sequence
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

DT = np.float32(.125)
XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/></custom>
<worldbody>
<body pos="-1.95 .04 -.07"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
<body pos="2 -.06 .04"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>'''
MATERIALS = {5: batch.Binding(.0625, .03125, 1.)}
EXCHANGE = tuple(name for name in sequence.cable_rigid_exchange.BINDING.writes if not name.endswith('_impulse')
                 or name == 'history_impulse')
OUTPUTS = ('qpos', 'qvel', 'time', 'qfrc_coupling', 'cable_restored', 'cable_old_ids', 'cable_arc',
           'cable_length', 'cable_segment_tension', 'cable_node_id', *('cable_' + name for name in EXCHANGE))
REQUIRED = ('cable_rigid_step', 'cable_handoff', 'cable_rigid_motion', 'cable_step_entry',
            'cable_rigid_settle', 'cable_rigid_apply', 'coupled_acceleration')


def _target(model, sample, index):
    state = batch.empty(len(sample['arc']), 1, 5, np.float32)
    state.cable_id[:] = 5
    state.node_id[:] = np.arange(5) + 10 * index
    state.arc[:] = sample['arc'][..., ::2]
    state.position[:] = sample['position'][:, :, ::2]
    state.velocity[:] = sample['velocity'][:, :, ::2]
    state.fixed[..., [0, -1]] = True
    state.reference_length[:] = [.75, .875, 1., .9375]
    state.mass[:] = [.5, .75, 1., .625]
    state.temperature[:] = [.125, .375, .625, .875]
    state.momentum[..., 1] = [.25, -.25, .125, -.125]
    return grid.pack(model, state, length=np.full_like(state.mass, 1.625),
                     moving=np.ones((*state.cable_id.shape, 2), bool))


def _tension_rule(current):
    """Replay the signed multiplier increments of the three unilateral sweeps."""
    position = current['predicted_position'].copy()
    weights = (~current['fixed']).astype(np.float32)
    total = np.zeros_like(current['length'])
    terms = []
    for _ in range(3):
        positive, negative = np.empty_like(total), np.empty_like(total)
        for edge in range(total.shape[-1]):
            left, right = position[..., edge, :], position[..., edge + 1, :]
            distance = np.hypot.reduce(right - left, axis=-1)
            direction = (right - left) / distance[..., None]
            combined = weights[..., edge] + weights[..., edge + 1]
            limit = current['length'][..., edge]
            change = (distance - limit) / combined
            previous = total[..., edge]
            updated = np.maximum(0, previous + change)
            positive[..., edge] = np.where(updated > 0, distance / combined, 0)
            negative[..., edge] = np.where(updated > 0, -limit / combined, -previous)
            correction = direction * (updated - previous)[..., None]
            total[..., edge] = updated
            left += weights[..., edge, None] * correction
            right -= weights[..., edge + 1, None] * correction
        terms.extend((positive / (DT * DT), negative / (DT * DT)))
    np.testing.assert_array_equal(total / (DT * DT), current['tension'])
    return dict(kind='sum', terms=terms, rounds=3)


def _reference(model, targets, drives, centers, mounts, entry):
    from neuron_sim.cable.core import cable_step_entry

    index = int(entry['time'][0] / DT)
    target = targets[index]
    old = cable_step_entry.unpack(model, targets[max(0, index - 1)], SimpleNamespace(
        restored=entry['cable_restored'], diagnostics=entry['cable_diagnostics']))
    current = numpy_ref._advance(model, target, MATERIALS, DT, old, entry['cable_committed'] < 0, drives[index])
    count = len(centers)
    quat = np.zeros((count, 3, 4), np.float32)
    quat[:, 0, 0] = 1
    quat[:, 1:, 0] = np.cos(entry['qpos'] / 2)
    quat[:, 1:, 3] = np.sin(entry['qpos'] / 2)
    omega = np.zeros_like(centers)
    omega[:, 1:, 2] = entry['qvel']
    stamp = np.full(count, index, np.int32)
    exchange = sequence.cable_rigid_exchange
    values = {name: current[name] for name in exchange.BINDING.reads[:6]}
    history = entry['cable_history_id'].copy()
    for slot, mount in enumerate(mounts[::-1] if index % 2 else mounts):
        assert np.all(entry['cable_connection_id'][:, slot] == mount.connection_id)
        if mount.end is not None:
            node = target['endpoint_id'][:, 0, mount.end]
            np.testing.assert_array_equal(entry['cable_target_node'][:, slot], node)
            changed = old['endpoint_id'][:, 0, mount.end] != node
            history[changed[:, None] & (history == mount.connection_id)] = -1
    values['history_id'] = history
    values.update(xpos=centers, xquat=quat, body_velocity=np.zeros_like(centers), omega=omega,
                  dt=DT, frame=stamp, arc_frame=stamp)
    result = exchange.run(**{name: values[name] if name in values else entry['cable_' + name]
                             for name in exchange.BINDING.reads})
    torque = result.body_torque[:, 1:, 2]
    speed = entry['qvel'] + DT * torque
    state = np.zeros_like(entry['cable_restored'])
    state[..., 0] = current['arc']
    state[..., 1:4] = current['position']
    state[..., 4:7] = current['velocity'] + DT * result.node_force * ~current['fixed'][..., None]
    for column, name in enumerate(('reference_length', 'mass', 'momentum', 'plastic_stretch',
                                   'internal_extension', 'temperature')):
        if name == 'momentum':
            state[..., :-1, 9:12] = current[name]
        else:
            state[..., :-1, column + (7 if column < 2 else 9)] = current[name]
    expected = dict(qpos=entry['qpos'] + DT * speed, qvel=speed, time=entry['time'] + DT,
                    qfrc_coupling=torque, cable_restored=state, cable_old_ids=entry['cable_new_ids'],
                    cable_arc=current['arc'], cable_node_id=current['node_id'].astype(np.int32),
                    cable_length=current['length'], cable_segment_tension=current['tension'])
    expected.update({'cable_' + name: getattr(result, name).astype(entry['cable_' + name].dtype)
                     for name in EXCHANGE})
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    rules['cable_segment_tension'] = _tension_rule(current)
    return expected, rules


def cases(capability, seed, counts=(1, 7, 17, 63, 128, 256)):
    if capability != 'cable_rigid':
        raise ValueError('expected cable_rigid')
    model = loader.put_model(loader.compile_source(XML))
    for case, count in enumerate(counts):
        data = sequence.inputs(count, False, seed + case)
        samples = list(sequence.frames(data))
        targets = [_target(model, samples[index], index) for index in (0, 5, 6, 15, 16, 19)]
        mounts = tuple(coupled.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                              **(dict(end=link) if case == 3 or (case == 2 and link == 1)
                                                 else dict(coordinate=float(data['coordinate'][0, link]))))
                       for link, identity in enumerate(data['connection_id'][0]))
        initial = dict(link_stiffness=data['stiffness'] / 4, link_damping=data['damping'])
        commands = coupled.ResidentFrames(model, targets[0], MATERIALS, mounts, **initial)
        frames, drives, requests = [], [], []
        for index, target in enumerate(targets):
            direction = -1 if index in (0, 1, 3, 4) else 1
            speed = direction * (.125 + case / 64)
            rest = 2.5 if index == 2 else [.0625 if item.end is not None else .375 + case / 64 for item in mounts]
            requests.append(dict(target=target, endpoints=mounts[::-1] if index % 2 else mounts,
                                 speed=speed, link_rest_length=rest))
            frames.append(commands.prepare(**requests[-1]))
            drive = {name: np.zeros_like(target['arc']) for name in ('inv_mass', 'bending_stiffness')}
            drive['inv_mass'].fill(1)
            drive.update({name: np.zeros_like(target['position']) for name in ('rest_position', 'external_force')})
            drive.update({name: np.zeros_like(target['mass']) for name in ('stiffness', 'damping', 'min_length')})
            drive.update(speed=np.full_like(target['mass'], speed),
                         max_length=np.full_like(target['mass'], np.finfo(np.float32).max))
            drives.append(drive)
        centers = np.pad(data['center'], ((0, 0), (1, 0), (0, 0)))
        yield dict(name=f'dual_reel_{count}', capability=capability, source=XML, nenv=count,
                   inputs=dict(qpos=data['phase'], qvel=data['spin']), extensions=commands.extensions,
                   initial=commands.seed, frames=frames, segments=REQUIRED, models={}, outputs=OUTPUTS,
                   mounts=mounts, controls=initial, requests=requests,
                   reference=partial(_reference, model, targets, drives, centers, mounts))


def _check_faults(entry, actual, expected, rules):
    faults = dict(cable_node_id=entry['cable_node_id'], cable_body_torque=np.zeros_like(actual['cable_body_torque']),
                  qvel=entry['qvel'] + 2 * DT * actual['qfrc_coupling'],
                  cable_history_impulse=actual['cable_history_impulse'] + DT * actual['cable_point_force'])
    for name, value in faults.items():
        with pytest.raises(ValueError, match=name):
            extension_case_runner.compare(actual | {name: value}, expected, rules, len(value))


def _transfers(before, after):
    return {key: after['totals'][key] - before['totals'][key] for key in ('bytes_in', 'bytes_out')}


def tail_trace(case):
    """Check a full batch followed by one row, including tail-only splice launches."""
    sim = Sim(XML, case['nenv'], 'trn')
    cable = coupled.enable(sim, case['requests'][0]['target'], MATERIALS, case['mounts'], **case['controls'])
    sim.write(**case['inputs'])
    fields = extension_case_runner._entry_fields(case)
    previous = sim.read(*fields)
    cable.prepare(**case['requests'][0])
    sim.step()
    sim.reset()
    sim.write(**case['inputs'])
    records = []
    for index, request in enumerate(case['requests']):
        before = sim.accounting()
        cable.prepare(**request)
        entry = sim.read(*fields)
        transfers = _transfers(before, sim.accounting())
        for name, value in (previous | case['frames'][index]).items():
            np.testing.assert_array_equal(entry[name], value, err_msg=name)
        expected, rules = case['reference'](entry)
        start = perf_counter()
        sim.step()
        wall = perf_counter() - start
        report = sim.accounting()
        assert report['host_copies'] == report['host_segments'] == 0
        assert 0 < report['totals']['seconds'] <= wall
        assert 0 < report['totals']['sbuf_peak'] <= 212984
        events = report['launches']
        assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in events)
        for kernel in REQUIRED[1:]:
            assert [item['nenv'] for item in events if item['kernel'] == kernel] == [128, 1]
        splices = [item for item in events if item['kernel'] == 'resident_splice']
        assert splices and all(item['nenv'] == 1 for item in splices)
        actual = sim.read(*OUTPUTS)
        checks = extension_case_runner.compare(actual, expected, rules, case['nenv'])
        snapshot = cable.read()
        np.testing.assert_array_equal(snapshot['velocity'], actual['cable_restored'][..., 4:7])
        np.testing.assert_array_equal(snapshot['node_id'], actual['cable_node_id'])
        fixed = request['target']['fixed']
        for name in ('position', 'velocity'):
            np.testing.assert_array_equal(snapshot[name][fixed], request['target'][name][fixed])
        if index == 1:
            _check_faults(entry, actual, expected, rules)
        previous = sim.read(*fields)
        readback = _transfers(report, sim.accounting())
        assert transfers['bytes_in'] > 0 and transfers['bytes_out'] > 0
        assert readback['bytes_out'] > 0 and readback['bytes_in'] == 0
        records.append(dict(wall_seconds=wall, entry=transfers, readback=readback, totals=report['totals'],
                            launches=events, max_ratio=max(item.get('max_ratio', 0) for item in checks.values()),
                            tension=actual['cable_tension'][-1].tolist(), left=actual['cable_left'][-1].tolist(),
                            torque=actual['qfrc_coupling'][-1].tolist()))
    return records


def test_public_tail():
    case = next(cases('cable_rigid', 5, (129,)))
    try:
        for _level in ('3', '4'):
            records = tail_trace(case)
            assert records[0]['left'] == [1, 2] and records[1]['left'] == [3, 0]
            assert all(all(record['tension']) and all(record['torque']) for record in records[:2])
            assert records[2]['tension'] == [0, 0] and records[2]['left'] == [0, 3]
            assert records[3]['left'].count(-1) == 1 and records[4]['left'] == [-1, -1]
            assert all(records[-1]['tension'])
    finally:
        launcher.set_recorder(None)

"""Public Euler and quadratic PIC, replayed from each actual frame entry."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
from neuron_sim.sim import Sim
from neuron_sim.mpm.core import mpm_step_state
from tests.support.cases import mpm_rigid_sequence as sequence
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

SOURCE = sequence.SOURCE.replace('<worldbody><body name="carrier"/>', '''
    <option timestep="0.125" gravity="0 0 0"/>
    <worldbody>
    <body><freejoint/><inertial pos="0 0 0" mass="8" diaginertia="32 32 32"/></body>
    <body><freejoint/><inertial pos="0 0 0" mass="12" diaginertia="24 24 24"/></body>''')
EXTRA = ('point', 'point_velocity', 'contact_version', 'merged_impulse', 'merged_moment', 'qfrc_coupling',
         'qpos', 'qvel', 'time')
STAGES = ('mpm_rigid_step', 'mpm_rigid_hold', 'mpm_rigid_motion', 'mpm_rigid_rebuild', 'mpm_rigid_exchange',
          'mpm_rigid_gather', 'mpm_rigid_keep', 'mpm_rigid_loads')


def _rotations(quats):
    result = np.empty((*quats.shape[:-1], 3, 3))
    for matrix, quat in zip(result.reshape(-1, 9), quats.astype(float).reshape(-1, 4), strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
    return result


def _force_terms(entry, result, state, owners, rotation):
    rows = np.arange(len(owners))
    terms = []
    for slot, bodies in enumerate(owners.T):
        nodes = entry['boundary_node'][:, slot]
        arm = state['point'][:, slot].astype(float) - state['rigid_xpos'][rows, bodies]
        for name, sign in (('free_velocity', 1), ('grid_velocity', -1)):
            mass = result['grid_mass'][rows, nodes].astype(float)
            force = result[name][rows, nodes] * (sign * mass / entry['dt'])[:, None]
            force[~entry['enabled'][:, slot]] = 0
            moment = np.matvec(rotation[rows, bodies-1].swapaxes(-1, -2), np.cross(arm, force))
            term = np.zeros((len(rows), 2, 6))
            term[rows, bodies-1] = np.concatenate((force, moment), axis=1)
            terms.append(term.reshape(len(rows), -1))
    return np.stack(terms)


def reference(entry):
    count = len(entry['dt'])
    pose = entry['qpos'].reshape(count, 2, 7)
    velocity = entry['qvel'].reshape(count, 2, 6)
    rotation = _rotations(pose[..., 3:])
    state = {name: entry[name].copy() for name in sequence.BODY}
    state['rigid_xpos'][:, 1:] = pose[..., :3]
    state['rigid_xquat'][:, 1:] = pose[..., 3:]
    state['body_velocity'][:, 1:] = velocity[..., :3]
    state['omega'][:, 1:] = np.matvec(rotation, velocity[..., 3:])
    owners = (entry['boundary_body_id'][..., None] == entry['rigid_id'][:, None]).argmax(axis=2)
    rows = np.arange(count)[:, None]
    points = state['rigid_xpos'][rows, owners] + np.matvec(_rotations(state['rigid_xquat'][rows, owners]),
                                                         entry['local_anchor'])
    state['point'] = np.where(entry['enabled'][..., None], points, 0.).astype(np.float32)
    result, rules = sequence.reference(entry | state)
    torque = np.matvec(rotation.swapaxes(-1, -2), result['angular_impulse'][:, 1:])
    impulse = np.concatenate((result['body_impulse'][:, 1:], torque), axis=2)
    updated = velocity.astype(float).copy()
    updated[..., :3] += impulse[..., :3] / entry['body_mass'][:, 1:, None]
    updated[..., 3:] += torque / entry['inertia'][:, 1:, 0, :1]
    next_pose = np.concatenate((result['rigid_xpos'][:, 1:], result['rigid_xquat'][:, 1:]), axis=2)
    result.update(point=state['point'], point_velocity=result['wall_velocity'],
                  contact_version=entry['contact_version'] + 1,
                  merged_impulse=result['body_impulse'], merged_moment=result['angular_impulse'],
                  qfrc_coupling=(impulse.reshape(count, -1) / entry['dt'][:, None]).astype(np.float32),
                  qvel=updated.reshape(count, -1).astype(np.float32), time=entry['time'] + entry['dt'],
                  qpos=next_pose.reshape(count, -1))
    rules.update({name: dict(kind='exact' if name in ('contact_version', 'time') else 'float') for name in EXTRA})
    rules['qfrc_coupling'] = dict(kind='sum', rounds=1, terms=_force_terms(entry, result, state, owners, rotation))
    return result, rules


def cases(capability, seed):
    model = loader.put_model(mujoco.MjModel.from_xml_string(SOURCE))
    extension = mpm_rigid_step.extension(model)
    for index, (mode, count) in enumerate((('shared', 128), ('release', 256), ('empty', 128), ('single', 128),
                                           ('frictionless', 128), ('separating', 128))):
        initial = sequence.initial(count, seed + index)
        for name in (*sequence.BODY, 'rigid_id', 'body_mass', 'inertia'):
            values = initial[name]
            values[1::2] = values[1::2, ::-1].copy()
        inputs = dict(qpos=np.concatenate((initial['rigid_xpos'], initial['rigid_xquat']), axis=2).reshape(count, -1),
                      qvel=np.concatenate((initial['body_velocity'], initial['omega']), axis=2).reshape(count, -1))
        initial['local_anchor'] = np.broadcast_to(np.array([[1, .25, .5], [-1, .25, -.5], [2, .25, 1.5]], np.float32),
                                                  initial['point'].shape).copy()
        if mode == 'single':
            initial['particle_valid'][:, 1] = False
        if mode == 'frictionless':
            initial['friction'].fill(0)
        if mode == 'separating':
            initial['particle_velocity'][..., 1] = 1
        if mode == 'shared':
            initial['enabled'][:, 1] = False
        if mode == 'empty':
            initial['enabled'].fill(False)
        nodes = sequence.next_inputs(initial, initial, 2)['boundary_node']
        frames = ({}, {'enabled': np.zeros_like(initial['enabled'])},
                  {'enabled': initial['enabled'].copy(), 'boundary_node': nodes})
        for name in (*sequence.BODY, 'rigid_id', 'body_mass', 'inertia', 'fixed'):
            values = initial[name]
            world = np.zeros_like(values[:, :1])
            if name == 'rigid_xquat':
                world[..., 0] = 1
            elif name == 'inertia':
                world[:] = np.eye(3)
            elif name in ('body_mass', 'fixed'):
                world.fill(1)
            initial[name] = np.concatenate((world, values), axis=1)
        yield dict(name=f'mpm_rigid_{mode}', capability=capability, source=SOURCE, nenv=count, models={},
                   extensions=(extension,), initial=initial, inputs=inputs, frames=frames, segments=STAGES,
                   outputs=sequence.OUTPUTS + EXTRA, reference=reference)


@pytest.fixture(scope='module')
def measured():
    case = next(cases('mpm_rigid', 17))
    count = case['nenv']
    sim = Sim(case['source'], nenv=count, device='trn', dtype=np.float32)
    layout = mpm_step_state.build(sim._model, count, np.float32)
    initial = case['initial'].copy()
    for name, shape in layout.shapes.items():
        if name not in initial:
            initial[name] = np.zeros(shape, layout.dtypes[name])
    anchors = initial.pop('local_anchor')
    mpm_rigid_step.enable(sim, initial, layout.axes, local_anchor=anchors)
    sim.write(**case['inputs'])
    fields = extension_case_runner._entry_fields(case)
    previous = sim.read(*fields)
    sim.step()
    sim.reset()
    sim.write(**case['inputs'])
    records = []
    for frame in case['frames']:
        sim.write(**frame)
        entry = sim.read(*fields)
        for name, value in (previous | frame).items():
            assert entry[name].tobytes() == value.tobytes(), name
        expected, rules = reference(entry)
        sample = extension_case_runner.measure(sim, count, STAGES)
        assert sample['accounting']['host_copies'] == 0
        previous = sim.read(*fields)
        actual = {key: previous[key] for key in case['outputs']}
        extension_case_runner.compare(actual, expected, rules, count)
        np.testing.assert_array_equal(actual['grid_mass'] > 0, expected['grid_mass'] > 0)
        records.append((entry, actual, expected, rules))
    return records


def test_refresh_and_crossing(measured):
    start, released, end = measured
    assert np.any(np.floor(start[0]['particle_position']) != np.floor(end[1]['particle_position']))
    for first, second in ((start, released), (released, end)):
        assert np.any((first[1]['grid_mass'] > 0) != (second[1]['grid_mass'] > 0))
        assert np.any(first[1]['grid_momentum'] != second[1]['grid_momentum'])


def test_release_reentry(measured):
    for index, (entry, actual, _, _) in enumerate(measured):
        if index == 1:
            for name in ('impulse', 'reaction', 'body_impulse', 'angular_impulse', 'qfrc_coupling'):
                np.testing.assert_array_equal(actual[name], 0.)
            np.testing.assert_array_equal(actual['grid_velocity'], actual['free_velocity'])
        else:
            assert np.all(np.count_nonzero(np.linalg.norm(actual['reaction'], axis=-1), axis=1) >= 2)
            assert np.any(actual['angular_impulse']) and np.any(actual['wall_velocity'])
            assert np.all(np.any(entry['particle_velocity'][:, :2] != actual['particle_velocity'][:, :2], axis=2))


@pytest.mark.parametrize('fault', ['grid_mass', 'particle_velocity', 'qvel', 'angular_impulse', 'plastic_ratio'])
def test_reject_corruption(measured, fault):
    entry, actual, expected, rules = measured[-1]
    if fault == 'grid_mass':
        wrong = measured[0][1][fault]
    elif fault == 'particle_velocity':
        wrong = entry[fault]
    elif fault == 'qvel':
        wrong = actual[fault] + (actual[fault] - entry[fault])
    else:
        wrong = np.zeros_like(actual[fault])
    with pytest.raises(ValueError, match=fault):
        extension_case_runner.compare(actual | {fault: wrong}, expected, rules, len(entry['time']))


@pytest.mark.parametrize('how', ['particle', 'body'])
def test_diverged_row_is_held(how):
    """On trainium the resident program holds a row with a NaN particle or body velocity as cpu does: it keeps its
    particles, material history and versions (contact_version does not advance), shows its contact points and
    loads as zero, its bodies take the free Euler step, and the other rows step as in a clean run (the host test,
    run on the chip)."""
    from tests.coupling.mpm_rigid import test_mpm_rigid_diverged as host

    host.test_diverged_row_is_held('trn', how)

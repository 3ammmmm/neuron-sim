"""Components: one offset hinge, one signed motor, one draw block per selection."""

import mujoco
import numpy as np

from neuron_sim.io.randomization.randomize_step.static import HISTORY, INERTIA, MATERIAL, PARAMETERS
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING, RandomizeConfig
from tests.io.randomization.test_randomize_step import _word
from tests.support.extension_case_runner import compare

OUTPUTS = (*BINDING.writes, 'mass_response', 'actuator_force', 'qfrc_actuator', 'pd_valid',
           'pd_last_error', 'pd_last_target_velocity', 'pd_last_force', 'qacc', 'qvel', 'qpos', 'time')


def initialize(nenv=129, seed=2967):
    """Return MuJoCo source, shared randomization config and initial write fields."""
    if nenv < 1:
        raise ValueError('empty batch')
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".0625" gravity="0 0 0"/>
      <worldbody><body><joint name="hinge" armature=".25"/>
        <inertial pos=".25 0 0" mass="2" diaginertia=".5 .5 .5"/>
        <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
      </body></worldbody><actuator><motor joint="hinge" gear="-2"/></actuator>
    </mujoco>''')
    material = {name: getattr(model, name).astype(np.float32) for name in MATERIAL}
    inertia = dict(body_mass=model.body_mass.astype(np.float32), body_ipos=model.body_ipos.astype(np.float32),
                   body_inertia=np.array([np.diag(row) for row in model.body_inertia], np.float32),
                   reference=np.zeros((2, 3), np.float32))
    ranges = dict(material_offset=np.zeros((1, 10, 2), np.float32),
                  mass_scale=np.array([[1, 1], [1.25, 2]], np.float32),
                  shape_scale=np.ones((2, 3, 2), np.float32), com_offset=np.zeros((2, 3, 2), np.float32))
    ranges['shape_scale'][1, 0, 1] = 1.5
    ranges['com_offset'][1, 0, 1] = .25
    config = RandomizeConfig(material=dict(group=np.array([0]), **material), inertia=inertia,
                             ranges=ranges, seed=seed, channel=17)
    rows = np.arange(nenv, dtype=np.uint32)
    record = dict(seed=np.full(nenv, seed, np.uint32), channel=np.full(nenv, config.channel, np.uint32),
                  env_ids=7001 + 103 * rows, episodes=rows % 5, counts=rows.astype(np.uint64) * (2**32 + 3),
                  words=np.zeros((nenv, config.width), np.uint32), history_start=np.zeros(nenv, np.uint64),
                  history_valid=np.zeros(nenv, bool), applied=np.zeros(nenv, bool), bad=np.zeros(nenv, bool))
    for name, bounds in ranges.items():
        record[name] = np.zeros((nenv, *bounds.shape[:-1]), np.float32)
    for name in (*MATERIAL, *INERTIA[:3]):
        baseline = material[name] if name in MATERIAL else inertia[name]
        record[name] = np.repeat(baseline[None], nenv, axis=0)
    record['reference_inertia'] = record['body_inertia'].copy()
    record['reference_inertia'][:, 1] += np.diag([0, .125, .125])
    inputs = config.pack(record)
    for name, value in dict(qpos=.125, qvel=-.25, pd_target_length=.5, pd_target_velocity=-.125,
                            pd_kp=12, pd_kd=3, actuator_force=0, pd_last_force=0,
                            pd_last_error=0, pd_last_target_velocity=0).items():
        inputs[name] = np.full((nenv, 1), value, np.float32)
    inputs.update(time=np.zeros(nenv, np.float32), pd_selected=np.ones((nenv, 1), bool),
                  pd_enabled=np.ones((nenv, 1), bool))
    return model, config, inputs


def frame_inputs(nenv=129):
    """Only write these controls between steps; keep the simulation state resident."""
    rows = np.arange(nenv)
    none = rows < 0
    edge = (rows == min(127, nenv - 1)) | (rows == 128)
    active = (rows % 3 == 1) | edge
    for selected, apply, load in ((active, active, 1.5), (edge, none, -2), (edge, edge, -2),
                                  (none, none, 0), (edge, edge, 1.5)):
        yield dict(randomize_selected=selected.copy(), randomize_apply=apply.copy(),
                   qfrc_applied=np.full((nenv, 1), load, np.float32))


def _commit(inputs):
    result = {name: inputs[name].copy() for name in BINDING.writes}
    record = {name.removeprefix('randomize_'): value for name, value in result.items()}
    selected, apply = inputs['randomize_selected'], inputs['randomize_apply']
    if np.any(apply & ~selected):
        raise ValueError('apply outside selection')
    record['applied'][:] = apply
    record['bad'][:] = False
    pair = record['counts'].view(np.uint32).astype(np.uint64)
    counts = pair[:, 0] | (pair[:, 1] << 32)
    address = dict(env_ids=record['env_ids'].view(np.uint32), episodes=record['episodes'].view(np.uint32),
                   counts=counts)
    for row in np.flatnonzero(selected):
        address.update(seed=int(record['seed'][row]) & 0xffffffff, channel=int(record['channel'][row]))
        words = record['words'][row].view(np.uint32)
        words[:] = [_word(address, row, index) for index in range(len(words))]
        record['history_valid'][row] = True
        record['history_start'][row] = record['counts'][row]
        end = (int(counts[row]) + len(words)) % 2**64
        record['counts'][row].view(np.uint32)[:] = end & 0xffffffff, end >> 32
        unit = (words >> 8).astype(float) / 2**24
        scale, stretch, offset = 1.25 + .75 * unit[11], 1 + .5 * unit[15], .25 * unit[21]
        record['mass_scale'][row] = 1, scale
        record['shape_scale'][row] = 1
        record['shape_scale'][row, 1, 0] = stretch
        record['com_offset'][row, 1, 0] = offset
        if apply[row]:
            mass, center = 2 * scale, .25 + offset
            transverse = scale * (1 + stretch**2) / 4
            central = np.diag([scale / 2, transverse, transverse])
            record['body_mass'][row, 1] = mass
            record['body_ipos'][row, 1, 0] = center
            record['body_inertia'][row, 1] = central
            record['reference_inertia'][row, 1] = central + mass * np.diag([0, center**2, center**2])
    return result


def reference(inputs):
    """Replay one actual step entrance; return extension_case_runner reference and rules."""
    result = _commit(inputs)
    mass = result['randomize_body_mass'][:, 1:2].astype(float)
    radius = result['randomize_body_ipos'][:, 1:2, 0].astype(float)
    moment = result['randomize_body_inertia'][:, 1:2, 2, 2].astype(float) + mass * radius**2 + .25
    dt, gear = .0625, -2.
    position, velocity, load, target, speed, kp, kd = (inputs[name].astype(float) for name in (
        'qpos', 'qvel', 'qfrc_applied', 'pd_target_length', 'pd_target_velocity', 'pd_kp', 'pd_kd'))
    error = target - gear * position
    damping = kd + dt * kp
    rhs = kp * error + kd * speed - damping * gear * (velocity + dt * load / moment)
    system = 1 + dt * damping * gear**2 / moment
    force = rhs / system
    acceleration = (gear * force + load) / moment
    next_velocity = velocity + dt * acceleration
    values = dict(mass_response=1 / moment[..., None], actuator_force=force, qfrc_actuator=gear * force,
                  pd_last_error=error, pd_last_target_velocity=speed, pd_last_force=force, qacc=acceleration,
                  qvel=next_velocity, qpos=position + dt * next_velocity, time=inputs['time'] + dt)
    result.update({name: value.astype(np.float32) for name, value in values.items()})
    result['pd_valid'] = np.ones_like(force, bool)
    floating = {*values, *('randomize_' + name for name in (*PARAMETERS[1:], *INERTIA))}
    floating -= {'time', 'pd_last_target_velocity'}
    rules = {name: dict(kind='float' if name in floating else 'exact') for name in result}
    rules['actuator_force'] = dict(kind='solve', matrix=system[..., None], rhs=rhs, rounds=1)
    rules['qacc'] = dict(kind='solve', matrix=moment[..., None], rhs=gear * force + load, rounds=1)
    return result, rules


def check_frame(inputs, actual):
    """Also require bitwise retention on the inactive part of mixed fields."""
    expected, rules = reference(inputs)
    checks = compare(actual, expected, rules, len(inputs['qpos']))
    for fields, mask in ((HISTORY, inputs['randomize_selected']), (INERTIA, inputs['randomize_apply'])):
        for field in fields:
            name = 'randomize_' + field
            if actual[name][~mask].tobytes() != inputs[name][~mask].tobytes():
                raise ValueError(f'{name}: inactive rows changed')
    for field in (*PARAMETERS[1:], *INERTIA):
        name = 'randomize_' + field
        fixed = expected[name] == 0
        fixed[:, 0] = True
        if field == 'shape_scale':
            fixed[:, 1, 1:] = True
        if actual[name][fixed].tobytes() != expected[name][fixed].tobytes():
            raise ValueError(f'{name}: fixed entries changed')
    return checks

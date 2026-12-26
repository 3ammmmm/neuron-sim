"""Identity-addressed randomization events and same-frame physics, not a Sim extension.

Initial fields and masks use the original ID order. order[:, frame] indexes
that order; each output[:, frame] follows the requested permutation. A reset
starts a new episode at the next unused word and commits before integration.
"""

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.io.randomization.randomize_step.static import BINDING, MATERIAL
from neuron_sim.rigid.core.body_override_com_pos import reference as body_override_com_pos
from neuron_sim.rigid.core.kinematics import reference as kinematics
from neuron_sim.contact.material.material_override_step import reference as material_override_step
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.support.cases.randomization_override_reference import FORWARD, PARAMETERS, STATE, randomization_override_step

SOURCE = '''<mujoco>
  <option timestep=".01" integrator="Euler" cone="elliptic"/>
  <default><geom solref=".03 1" solimp=".6 .85 .05 .5 2"/></default>
  <worldbody>
    <geom type="plane" size="2 2 .1" friction=".35 .005 .001"/>
    <body pos="0 0 .46" simple="false"><joint name="root" type="free" damping=".2"/>
      <inertial mass="2" pos=".01 0 0" diaginertia=".25 .375 .5"/>
      <geom type="sphere" size=".5" friction=".4 .004 .001"/>
      <geom type="sphere" size=".1" pos="0 0 1" friction=".5 .003 .001"/>
    </body>
  </worldbody>
  <actuator><motor joint="root" gear="0 1 0 0 0 0"/></actuator>
</mujoco>'''
COM = body_override_com_pos.BINDING.writes
OUTPUTS = (*BINDING.writes, 'reset', 'selected', 'apply', 'effective_start', 'effective_episode',
           *(f'entry_{name}' for name in (*STATE, *MATERIAL)), *COM, *FORWARD, *STATE)


def configuration(model, dtype, seed):
    material = {name: getattr(model, name).astype(dtype) for name in MATERIAL}
    material['group'] = np.array([1, 0, 1], np.int32)
    inertia = dict(body_mass=model.body_mass.astype(dtype), body_ipos=model.body_ipos.astype(dtype),
                   body_inertia=np.array([np.diag(row) for row in model.body_inertia], dtype),
                   reference=np.zeros((model.nbody, 3), dtype))
    offsets = np.zeros((2, 10, 2), dtype)
    offsets[:, :, 1] = [.5, .002, .001, .02, .3, .1, .1, .02, .1, .5]
    ranges = dict(material_offset=offsets, mass_scale=np.array([[1, 1], [.75, 2]], dtype),
                  shape_scale=np.tile(np.array([.75, 1.25], dtype), (2, 3, 1)),
                  com_offset=np.tile(np.array([-.1, .1], dtype), (2, 3, 1)))
    return dict(material=material, inertia=inertia, ranges=ranges, seed=seed, channel=0x90000011)


def events(nenv, seed, dtype=np.float32):
    rows = np.arange(nenv, dtype=np.uint32)
    ids = rows * 1009 + 0x80000017
    order = np.tile(np.arange(nenv)[:, None], (1, 7))
    order[:, 2:4] = np.random.default_rng(seed).permutation(nenv)[:, None]
    order[:, 4:6] = order[::-1, :1].copy()
    reset = np.zeros_like(order, bool)
    reset[:, 1] = rows % 4 == 0
    reset[:, 4] = rows % 5 == 2
    selected = reset.copy()
    selected[:, 0] = True
    selected[:, 1] |= rows % 3 == 1
    selected[:, 2] = rows % 3 != 2
    selected[:, 5] = rows % 2 == 0
    apply = selected.copy()
    apply[:, 2] &= rows % 5 != 1
    qpos = np.tile(np.array([0, 0, .46, 1, 0, 0, 0], dtype), (nenv, 1))
    qpos[1::3, 2] = 1
    qvel = np.tile(np.array([1, -.3, -.8, .4, -.5, .7], dtype), (nenv, 1))
    qvel[:, 0] += rows / 128
    return dict(env_ids=ids, episodes=rows % 7 + 0x80000000, order=order, reset=reset, selected=selected,
                apply=apply, counts=np.resize(np.array([2**64-5, 2**32-1, 2**63+13, 0], np.uint64), nenv),
                qpos=qpos, qvel=qvel, time=rows.astype(dtype) / 8, qacc_warmstart=np.full_like(qvel, .25),
                ctrl=(rows[:, None] % 7 + 1).astype(dtype),
                qfrc_applied=np.tile(np.array([25, 4, -10, 3, -4, 5], dtype), (nenv, 1)))


def _take(batch, rows):
    return {name: value[rows] for name, value in batch.items()}


def _draw(config, current, reset, **request):
    if not reset.any():
        return randomize_step(**config, **request, current=current)
    if np.any(reset & ~request['apply']):
        raise ValueError('reset requires a committed draw')
    fresh = randomize_step(**config, **_take(request, reset))
    old = randomize_step(**config, **_take(request, ~reset), current=_take(current, ~reset))
    merged = {}
    for name, value in fresh.items():
        merged[name] = np.empty((len(reset), *value.shape[1:]), value.dtype)
        merged[name][reset], merged[name][~reset] = value, old[name]
    return merged


def frames(inputs, seed):
    """Yield independent snapshots; effective_* tracks commits, not draw-only history."""
    base = mujoco.MjModel.from_xml_string(SOURCE)
    dtype = inputs['qpos'].dtype
    model = loader.put_model(base).cast(dtype)
    config = configuration(base, dtype, seed)
    size = len(inputs['env_ids'])
    data = loader.make_data(model, size, dtype)
    previous = {name: inputs[name] for name in ('env_ids', 'counts', *STATE, 'ctrl', 'qfrc_applied')}
    for name in PARAMETERS:
        source = config['material'] if name in MATERIAL else config['inertia']
        previous[name] = np.broadcast_to(source[name], (size, *source[name].shape))
    episodes = inputs['episodes']
    record = tables = None
    last = np.arange(size)
    for frame, order in enumerate(inputs['order'].T):
        if not np.array_equal(np.sort(order), np.arange(size)):
            raise ValueError('expected an environment permutation')
        rows = np.argsort(last)[order]
        last = order
        previous = _take(previous, rows)
        ids = previous['env_ids']
        reset, selected, apply = (inputs[name][order, frame] for name in ('reset', 'selected', 'apply'))
        if record is None and (not apply.all() or reset.any()):
            raise ValueError('initial frame must commit all rows without reset')
        episodes = episodes[rows] + reset
        for name in STATE:
            previous[name][reset] = base.qpos0 if name == 'qpos' else 0
        current = None if record is None else _take(record, rows)
        record = _draw(config, current, reset, env_ids=ids, episodes=episodes, counts=previous['counts'],
                       selected=selected, apply=apply)
        if frame == 0:
            effective_start, effective_episode = record['history_start'], episodes
        else:
            effective_start = np.where(record['applied'], record['history_start'], effective_start[rows])
            effective_episode = np.where(record['applied'], episodes, effective_episode[rows])
        tables = material_override_step.run(base, record, env_ids=ids, geom_source=np.arange(base.ngeom),
                                            group=config['material']['group'], current=tables,
                                            geom_material=np.zeros((base.ngeom, 2), dtype))
        pose = kinematics.run(model, data.replace(qpos=previous['qpos'].copy()))
        com = body_override_com_pos.run(model, pose, record)
        response = randomization_override_step(base, ids, selected, previous, record)
        snapshot = dict(**record, reset=reset, selected=selected, apply=apply,
                        effective_start=effective_start, effective_episode=effective_episode)
        snapshot.update({f'entry_{name}': previous[name] for name in STATE})
        snapshot.update({f'entry_{name}': tables[name] for name in MATERIAL})
        snapshot.update({name: getattr(com, name) for name in COM})
        snapshot.update({name: response[name] for name in (*FORWARD, *STATE)})
        previous = response
        yield {name: value.copy() for name, value in snapshot.items()}


def reference(inputs, seed=0):
    history = list(frames(inputs, seed))
    values = {name: np.stack([step[name] for step in history], axis=1) for name in OUTPUTS}
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in values.items()}
    return values, rules


def cases(capability, seed):
    for nenv in (128, 129):
        yield dict(name=f'randomization_sequence_{nenv}', capability=capability, nenv=nenv, source=SOURCE,
                   segments=('randomize_step', 'body_override_com_pos', 'material_override_step'), models={},
                   inputs=events(nenv, seed), outputs=OUTPUTS, reference=lambda inputs: reference(inputs, seed))

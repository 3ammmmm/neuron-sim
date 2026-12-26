"""Continuous cone steps and independently initializable public-step batches."""

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import launcher
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.step_friction_cone import FrictionConeSim
from neuron_sim.solver.core.cone_step.static import ConeGroups
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.solver.core.cone_step.reference import cone_step
from neuron_sim.types import Data
from tests.support.cases.cone_step_reference import TABLE, metrics, mjref

STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
SOLVE = ('qacc', 'efc_force', 'qfrc_constraint')
KEYS = ('efc_type', 'efc_id')
BOUNDS = ((2, 5), (5, 9))
OUTPUTS = ('qpos', 'qvel', 'time', 'ncon', 'efc_active', 'efc_force', 'qfrc_constraint')


def model_for(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 -32" timestep=".00390625" cone="elliptic" jacobian="dense"
              solver="Newton" iterations="4" ls_iterations="5"><flag island="disable"/></option>
      <default><joint type="slide"/><geom size=".125" friction=".0625 .005 .0001"/></default>
      <worldbody>
        <geom type="plane" size="4 4 .1"/>
        <body><joint axis="1 0 0"/><joint axis="0 1 0"/><joint axis="0 0 1"/>
          <geom mass="1" contype="0" conaffinity="1"/></body>
        <body pos="1 0 0"><joint axis="1 0 0"/><joint axis="0 1 0" range="-1 1"/><joint axis="0 0 1"/>
          <geom mass="2" contype="0" conaffinity="1" condim="4" friction=".09375 .01 .001"/></body>
      </worldbody></mujoco>''')
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def initial(nenv, dtype):
    qpos = np.zeros((nenv, 6), dtype)
    qpos[:, 2::3] = .12109375, .1220703125
    return qpos


def drive(step, nenv, dtype):
    force = np.zeros((nenv, 6), dtype)
    if step == 0:
        force[:, :] = 192, -96, 0, -256, 128, 0
    if step in (2, 4):
        force[:, :2] = np.array([-384, 192]) * (1 if step == 2 else -1)
    for body, start in enumerate((6, 7)):
        if start <= step < start + 5:
            force[:, 3 * body + 2] = (body + 1) * (256 if step == start else -128)
    return force


@dataclass
class Frame:
    entry: dict
    data: Data
    groups: ConeGroups
    replay: list[mujoco.MjData]


def check_keys(sim):
    layout = make_constraint_layout(sim._model)
    for name, actual in sim.read(*KEYS).items():
        np.testing.assert_array_equal(actual, np.broadcast_to(getattr(layout, name), actual.shape), err_msg=name)


def collision(model, entry, env):
    source = mujoco.MjData(model)
    for name, values in entry.items():
        setattr(source, name, values[env])
    mujoco.mj_fwdPosition(model, source)
    if entry['qpos'].dtype == np.float32:
        source.geom_xpos[:] = source.geom_xpos.astype(np.float32)
        source.geom_xmat[:] = source.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, source)
    return source


def advance(sim, model):
    check_keys(sim)
    entry = sim.read(*STATE, 'qfrc_applied')
    with mjref.blocked() as blocked:
        sim.step()
    assert not blocked
    names = [item['segment'] for item in launcher.last_run()['steps']]
    assert names.count('cone_step') == 1 and names.index('cone_step') < names.index('integrate_euler')
    check_keys(sim)
    data = sim._data.replace(**sim.read(*sim._fields))
    solved = cone_step(sim._model.cast(data.dtype), data.replace(qacc_warmstart=entry['qacc_warmstart']))
    for name in SOLVE:
        np.testing.assert_array_equal(getattr(data, name), getattr(solved.data, name))
    replay = [collision(model, entry, env) for env in range(data.nenv)]
    return Frame(entry, data, solved.groups, replay)


def reset_subset(sim, ids):
    dtype = sim._data.dtype
    keep = np.setdiff1d(np.arange(sim._data.nenv), ids)
    before = sim.read(*sim._fields, env_ids=keep)
    qpos = initial(len(ids), dtype)
    qpos[:, 4] = np.where(np.arange(len(ids)) % 2, 1.001, -1.001)
    sim.reset(ids, qpos=qpos)
    check_keys(sim)
    for name, values in sim.read(*before, env_ids=keep).items():
        np.testing.assert_array_equal(values, before[name], err_msg=name)
    fresh = sim.read(*STATE, *SOLVE, 'efc_active', 'qfrc_applied', env_ids=ids)
    np.testing.assert_array_equal(fresh.pop('qpos'), qpos)
    for name, values in fresh.items():
        assert not values.any(), name


def sequence(dtype, nenv=1):
    model = model_for(dtype)
    sim = FrictionConeSim(model, nenv=nenv, dtype=dtype)
    sim.reset(qpos=initial(nenv, dtype))
    for step in range(-1, 15):
        sim.write(qfrc_applied=drive(step, nenv, dtype))
        yield model, advance(sim, model)
    if nenv > 1:
        reset_subset(sim, [nenv - 1, 0] if nenv > 2 else [0])
        yield model, advance(sim, model)


def _assemble(model, source, dtype):
    mujoco.mj_makeConstraint(model, source)
    mujoco.mj_projectConstraint(model, source)
    mujoco.mj_fwdVelocity(model, source)
    mujoco.mj_fwdActuation(model, source)
    mujoco.mj_fwdAcceleration(model, source)
    if dtype == np.float32:
        source.efc_b.fill(0)
        source.efc_force.fill(0)
        mjref.round_data_f32(source)


def _rows(source, mapping):
    order = np.full(source.nefc, -1, dtype=int)
    for index in np.flatnonzero(source.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
        assert source.efc_id[index] == 4
        order[index] = int(source.efc_J.reshape(source.nefc, -1)[index, 4] < 0)
    for slot, index in mapping.items():
        contact = source.contact[index]
        start, stop = BOUNDS[slot]
        np.testing.assert_array_equal(contact.geom, [0, slot + 1])
        assert contact.efc_address >= 0 and contact.dim == stop - start
        compact = contact.efc_address + np.arange(contact.dim)
        np.testing.assert_array_equal(source.efc_id[compact], index)
        order[compact] = np.arange(start, stop)
    assert np.all(order >= 0)
    return order


def check_solve(model, source, order, outputs, env):
    dtype = outputs['qacc'].dtype
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, dtype.name,
                                  qacc=outputs['qacc'][env], efc_force=outputs['efc_force'][env, order],
                                  qfrc_constraint=outputs['qfrc_constraint'][env])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()
    return max(report.err / report.tol for report in reports)


def check_frame(model, frame):
    data, groups = frame.data, frame.groups
    dtype = data.dtype
    np.testing.assert_array_equal(data.efc_id, np.tile([4, 4, 0, 0, 0, 1, 1, 1, 1], (data.nenv, 1)))
    kind = mujoco.mjtConstraint
    types = [kind.mjCNSTR_LIMIT_JOINT] * 2 + [kind.mjCNSTR_CONTACT_ELLIPTIC] * 7
    np.testing.assert_array_equal(data.efc_type, np.tile(types, (data.nenv, 1)))
    assert not data.efc_force[~data.efc_active].any()
    for slot, (start, stop) in enumerate(BOUNDS):
        rows = np.arange(start, stop)
        expected = np.pad(rows, (0, 6 - len(rows)), constant_values=-1)
        np.testing.assert_array_equal(groups.rows[:, slot], np.tile(expected, (data.nenv, 1)))
        np.testing.assert_array_equal(groups.active[:, slot], data.contact_cand[:, slot] >= 0)
        np.testing.assert_array_equal(groups.contact_dim[:, slot], stop - start)
        enabled = groups.active[:, slot, None] & (np.arange(5) < stop - start - 1)
        np.testing.assert_array_equal(groups.contact_friction[:, slot],
                                      np.where(enabled, data.contact_friction[:, slot], 0))
    np.testing.assert_array_equal(groups.valid, groups.rows >= 0)
    np.testing.assert_array_equal(groups.contact_cand, data.contact_cand)
    np.testing.assert_array_equal(groups.contact_geom, data.contact_geom)
    records = [mjref.contacts(model, source) for source in frame.replay]
    replay = [metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, contacts)
              for source, contacts in zip(frame.replay, records, strict=True)]
    fields = {name: getattr(data, name) for name in BINDING.writes}
    match = metrics.match_contacts(model, records, fields, 'contact_assemble', TABLE, dtype.name, dtype,
                                   params=True, pointwise=dtype == np.float64, replay=replay)
    for report in match.results:
        assert report.ok, report.line()
    assert not match.dropped and not data.overflow_count.any() and not data.flags.any()
    outputs = {name: getattr(data, name) for name in SOLVE}
    ratios = []
    for env, snapshot in enumerate(frame.replay):
        source = copy(snapshot)
        for name, values in frame.entry.items():
            np.testing.assert_array_equal(getattr(source, name), values[env], err_msg=f'replay {name}')
        mapping = match.slot_to_mj[env]
        assert set(mapping) == set(np.flatnonzero(data.contact_cand[env] >= 0))
        assert len(set(mapping.values())) == source.ncon == data.ncon[env]
        _assemble(model, source, dtype)
        order = _rows(source, mapping)
        np.testing.assert_array_equal(np.sort(order), np.flatnonzero(data.efc_active[env]))
        np.testing.assert_array_equal(data.efc_type[env, order], source.efc_type)
        testing.assert_fields({'efc_J': data.efc_J[env, order]},
                              {'efc_J': source.efc_J.reshape(source.nefc, model.nv)},
                              'constraint_assemble', dtype=dtype)
        ratios.append(check_solve(model, source, order, outputs, env))
        source.qacc[:] = data.qacc[env]
        mujoco.mj_Euler(model, source)
        testing.assert_fields({name: getattr(data, name)[env] for name in STATE},
                              {name: getattr(source, name) for name in STATE}, 'integrate_euler', dtype=dtype)
    return max(ratios)


def batch_sources(model, inputs):
    for env in range(len(inputs['time'])):
        source = collision(model, inputs, env)
        _assemble(model, source, np.float32)
        mapping = {contact.geom[1] - 1: index for index, contact in enumerate(source.contact)}
        yield source, _rows(source, mapping)


def reference(inputs):
    model = model_for(np.float32)
    size = len(inputs['time'])
    result = {name: np.empty_like(inputs[name]) for name in ('qpos', 'qvel', 'time')}
    result['ncon'] = np.empty(size, np.int32)
    result['efc_active'] = np.zeros((size, 9), bool)
    result['efc_force'] = np.zeros((size, 9), np.float32)
    result['qfrc_constraint'] = np.empty_like(inputs['qvel'])
    for env, (source, order) in enumerate(batch_sources(model, inputs)):
        mujoco.mj_fwdConstraint(model, source)
        result['ncon'][env] = source.ncon
        result['efc_active'][env, order] = True
        result['efc_force'][env, order] = source.efc_force
        result['qfrc_constraint'][env] = source.qfrc_constraint
        mujoco.mj_Euler(model, source)
        for name in ('qpos', 'qvel', 'time'):
            result[name][env] = getattr(source, name)
    rules = {name: dict(kind='float' if values.dtype == np.float32 else 'exact') for name, values in result.items()}
    return result, rules


def cases(capability, seed):
    """The chip comparison uses plain Sim, not the reference/simulator-only extension."""
    rng = np.random.default_rng(seed)
    entries = [frame.entry for _, frame in sequence(np.float32, 3)]
    samples = {name: np.concatenate([entry[name] for entry in entries])
               for name in ('qpos', 'qvel', 'time', 'qfrc_applied')}
    segments = ('contact_assemble', 'constraint_assemble', 'solve_newton', 'integrate_euler')
    for size in (128, 129):
        indices = rng.permutation(np.arange(size) % len(samples['time']))
        inputs = {name: values[indices] for name, values in samples.items()}
        yield dict(name=f'cone_sequence_{size}', capability=capability, nenv=size, source=model_for(np.float32),
                   inputs=inputs, outputs=OUTPUTS, reference=reference,
                   segments=segments, models=dict.fromkeys(segments, 'boxstack'))

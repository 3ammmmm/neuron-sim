"""Same-frame C soft rows and independent sliding-contact speed floors.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.material.material_response_step import reference as response
from neuron_sim.contact.material.material_response_step import static as contract
from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.sim import Sim
from tests.solver.core.test_iterative_step_state import assemble, scene
from tests.support.cases.material_step_reference import ROWS, TABLE, material_case, metrics, mjref

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])
equal = np.testing.assert_array_equal
RULES = {'min': min, 'max': max, 'mean': lambda left, right: (left + right) / 2,
         'product': lambda left, right: left * right}
NEAR = .125 - 1 / 16384


def _frame(source, model, dtype, heights, speeds):
    states = []
    for height, speed in zip(heights, speeds, strict=True):
        state = mujoco.MjData(source)
        state.qpos[1] = dtype(height)
        state.qvel[:] = np.array([.375, speed], dtype)
        mujoco.mj_forward(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, dtype)
    data = contact_assemble.run(model, data.replace(contact_cand=np.full_like(data.contact_cand, -1)))
    soft = constraint_assemble.run(model, data)
    got = loader.get_data(model, soft)
    contacts = [mjref.contacts(source, state) for state in states]
    replay = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, record)
              for state, record in zip(states, contacts, strict=True)]
    match = metrics.match_contacts(source, contacts, got, 'contact_assemble', TABLE, data.dtype.name, data.dtype,
                                   params=True, pointwise=dtype == np.float64, replay=replay)
    rows = [mjref.efc(source, state, carried=True) for state in states]
    checks = metrics.match_rows(source, rows, contacts, got, match, 'constraint_assemble', TABLE,
                                data.dtype.name, data.dtype, fields=ROWS)
    assert match.results and checks
    for report in [*match.results, *checks]:
        assert report.ok, report.line()
    return data, soft, states


def _bind(model, data, table, rule):
    configured = step_extension.with_extensions(model, contract.extension(rule))
    return configured, launcher.bind_batch(configured, data, geom_material=table)


def _check(actual, expected):
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0.)
    assert ratio <= 1


@pytest.mark.parametrize('rule', RULES)
@pytest.mark.parametrize(('cone', 'dim'), [('elliptic', 1), ('elliptic', 6), ('pyramidal', 3)])
def test_batched_response(dtype, rule, cone, dim):
    source, _ = material_case(dtype, cone, (1, 1), condim=dim)
    model = loader.put_model(source)
    speeds = [-2, -2, .5, -1, -.5, -.125, -1]
    data, soft, states = _frame(source, model, dtype, [NEAR] * 3 + [.25, NEAR, .08, NEAR], speeds)
    table = np.array([[[.25, .125], [.75, .25]], [[.5, .25], [1, .125]], [[1, 0], [1, 0]],
                      [[.25, 0], [.5, 0]], [[1, .625], [.75, 0]], [[1, 0], [1, 0]], [[0, 0], [0, 0]]], dtype)
    configured, batch = _bind(model, data, table, rule)
    assert response.BINDING is contract.BINDING
    assert 'geom_material' in contract.BINDING.reads and 'cvel' in contract.BINDING.reads
    assert 'restitution_target' not in constraint_assemble.BINDING.reads
    assert 'restitution_target' in contract.RESPONSE.reads
    out = response.assemble(configured, batch)
    assert type(out) is type(batch)
    equal(batch.restitution_target, 0)
    equal(out.geom_material, table)
    for name in (*constraint_assemble.BINDING.writes, 'efc_type', 'efc_id', 'qvel', 'cvel', 'efc_force'):
        if name != 'efc_aref':
            equal(getattr(out, name), getattr(soft, name))
    for env, state in enumerate(states):
        left, right = table[env].astype(float)
        coefficient = RULES[rule](left[0], right[0]) if state.ncon else 0
        threshold = max(left[1], right[1]) if state.ncon else 0
        speed = state.qvel[1] if state.ncon else 0
        goal = -coefficient * speed if speed < -threshold else 0
        for name, value in dict(restitution=coefficient, threshold=threshold, normal_velocity=speed,
                                restitution_target=goal).items():
            equal(getattr(out, name)[env], value)
        if not goal:
            equal(out.efc_aref[env], soft.efc_aref[env])
            continue
        expected = state.efc_aref.copy()
        floor = (goal - speed) / source.opt.timestep
        if cone == 'pyramidal':
            expected += max(0, floor - expected.mean())
        else:
            expected[0] = max(expected[0], floor)
            equal(out.efc_aref[env, 1:], soft.efc_aref[env, 1:])
        _check(out.efc_aref[env], expected)
    equal(out.efc_aref[5], soft.efc_aref[5])
    assert out.efc_aref[1, 0] > soft.efc_aref[1, 0]
    equal(response.apply_response(configured, out).efc_aref, out.efc_aref)
    equal(response.assemble(configured, out).efc_aref, out.efc_aref)


@pytest.mark.parametrize('swapped', [False, True])
def test_priority_and_default(dtype, swapped):
    priorities = (1, 2) if swapped else (2, 1)
    source, _ = material_case(dtype, priorities=priorities, swapped=swapped)
    model = loader.put_model(source)
    data, soft, _ = _frame(source, model, dtype, [NEAR], [-2])
    default = response.assemble(model, data)
    for name in constraint_assemble.BINDING.writes:
        equal(getattr(default, name), getattr(soft, name))
    configured, batch = _bind(model, data, np.array([[[.5, .25], [.875, .125]]], dtype), 'min')
    reverse = batch.replace(contact_geom=batch.contact_geom[..., ::-1], contact_frame=-batch.contact_frame)
    for entry in (batch, reverse):
        out = response.assemble(configured, entry)
        equal(out.restitution_target, 1.75 if swapped else 1)
        equal(out.efc_aref[:, 0], (3.75 if swapped else 3) / source.opt.timestep)
        equal(out.efc_J, soft.efc_J)


def test_rebound_and_rule_switch(dtype):
    source, _ = material_case(dtype, priorities=(1, 1))
    base = loader.put_model(source)
    table = np.array([[[.25, 0], [.75, 0]]], dtype)
    for rule, coefficient in [('mean', .5), ('product', .1875)]:
        model = step_extension.with_extensions(base, contract.extension(rule))
        batch = None
        for height, speed in [(NEAR, -2), (NEAR, 1), (.25, -3), (NEAR, -4)]:
            data, soft, _ = _frame(source, base, dtype, [height], [speed])
            if batch is None:
                batch = launcher.bind_batch(model, data, geom_material=table)
            else:
                batch = batch.replace(**vars(data))
            batch = response.assemble(model, batch)
            goal = -speed * coefficient if height == NEAR and speed < 0 else 0
            equal(batch.restitution_target, goal)
            equal(batch.efc_aref[:, 0], (goal - speed) / source.opt.timestep if goal else soft.efc_aref[:, 0])


def test_projected_commit(dtype):
    source, _ = material_case(dtype, priorities=(1, 1))
    sim = Sim(source, nenv=2, dtype=dtype)
    table = np.array([[[.25, 0], [.75, 0]], [[.5, 0], [.25, 0]]], dtype)
    step_extension.enable(sim, contract.extension('max'), geom_material=table)
    table.fill(0)
    for speed in (-2, .25, -1):
        sim.write(qpos=np.array([[0, NEAR]] * 2, dtype), qvel=np.array([[0, speed]] * 2, dtype))
        sim.step()
        state = step_extension.read_state(sim)
        equal(state['normal_velocity'], speed)
        equal(state['restitution_target'][:, 0], max(-speed, 0) * np.array([.75, .5]))


def test_refresh_before_consumption(dtype):
    source, _ = material_case(dtype, priorities=(0, 0))
    base = loader.put_model(source)
    data, soft, _ = _frame(source, base, dtype, [NEAR] * 2, [-2, -2])
    table = np.array([[[.25, 0], [.75, 0]], [[.5, 0], [1, 0]]], dtype)
    model, batch = _bind(base, data, table, 'mean')
    first = response.assemble(model, batch)
    equal(first.restitution_target[:, 0], [1, 1.5])
    current, _, _ = _frame(source, base, dtype, [NEAR] * 2, [-4, .5])
    entry = first.replace(cvel=current.cvel, geom_material=table[::-1])
    refreshed = launcher.run_segment(model, entry, contract.BINDING.segment, device='reference')
    equal(refreshed.normal_velocity[:, 0], [-4, .5])
    equal(refreshed.restitution_target[:, 0], [3, 0])
    equal(first.restitution_target[:, 0], [1, 1.5])
    equal(refreshed.efc_aref, first.efc_aref)
    masked = refreshed.replace(efc_active=np.zeros_like(soft.efc_active), efc_aref=soft.efc_aref)
    equal(response.apply_response(model, masked).efc_aref, soft.efc_aref)


def test_capacity_reorder_and_noncontact(dtype):
    models = scene(dim=1)
    table = np.array([[[.25, 0], [.75, 0], [.5, 0], [1, 0]]], dtype)
    for heights in ([.1875, .21875, .21875], [.21875, .5, .1875], [.5, .5, .5]):
        state = assemble(models, heights, dtype, [[-2, -3, -4]])
        data = state.data
        model, batch = _bind(state.model, data, table, 'mean')
        out = response.assemble(model, batch)
        equal(out.efc_aref[:, :3], data.efc_aref[:, :3])
        equal(out.efc_active, data.efc_active)
        ids = out.contact_cand[0]
        if heights[0] == .1875:
            assert ids[0] == 0 and ids[1] in (1, 2)
        elif heights[0] == .21875:
            equal(ids, [2, 0])
        else:
            equal(ids, -1)
        for slot, candidate in enumerate(ids):
            row = 3 + slot
            assert out.efc_id[0, row] == slot
            if candidate < 0:
                assert out.efc_aref[0, row] == out.restitution_target[0, slot] == 0
                continue
            speed = -2 - int(candidate)
            goal = -speed * (.25 + table[0, candidate + 1, 0]) / 2
            assert out.restitution_target[0, slot] == goal
            assert out.efc_aref[0, row] == (goal - speed) / .125

# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: minimum-distance readout fixture.
"""Combine the single-source gather with the second solve_cg handoff."""

from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from neuron_sim.contact.slots.sensor_contact_match.reference import match
from neuron_sim.sensors.contact.sensor_contact_mindist.reference import mindist
from neuron_sim.types import SensorType
from tests.support.cases.cases import rebuild
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref
from tests.runtime.test_boxstack_trajectory import SEGMENTS
from tests.sensors.contact.test_contact_sensor_reduction_sources import _interval, _model, _states


def _reading(model, data, sensor_id):
    sensors = table(model, (SensorType.CONTACT,))
    matched = match(sensors, data.contact_geom, data.contact_cand >= 0)[:, sensors.sensor_id == sensor_id]
    valid, index = mindist(matched, data.contact_dist)
    assert valid.all()
    env = np.arange(data.nenv)
    slot = index[:, 0]
    address = make_constraint_layout(model).contact_efc_address[slot]
    assert (address >= 0).all() and data.efc_active[env, address].all()
    assert matched[env, 0, slot].all()
    np.testing.assert_array_equal(data.contact_dist[env, slot],
                                  np.where(matched[:, 0], data.contact_dist, np.inf).min(axis=1))
    fields = gather(valid, index, contact_force(model, data), data.contact_dist, data.contact_pos, data.contact_frame)
    return slot, tuple(field[:, 0] for field in fields)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_boxstack_second_solve(dtype):
    original, initial = rebuild(RECIPE)
    xml = ElementTree.parse(neuron_sim.asset(RECIPE.xml)).getroot()
    sensor = ElementTree.SubElement(xml, 'sensor')
    ElementTree.SubElement(sensor, 'contact', name='mindist', geom1='box0', geom2='box1', reduce='mindist',
                           data='dist pos')
    mjm = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding='unicode'))
    mjm.opt.solver, mjm.opt.integrator = original.opt.solver, original.opt.integrator
    mjm = mjref.with_options(mjm, CG.variants['validation'])
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    reference = mujoco.MjData(mjm)
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(original, signature))
    mujoco.mj_getState(original, initial, state, signature)
    mujoco.mj_setState(mjm, reference, state, signature)
    if dtype == np.float32:
        mjref.round_data_f32(reference)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [reference], model, dtype)
    for segment in (*SEGMENTS, *SEGMENTS[:SEGMENTS.index('solve_cg') + 1]):
        data = run_segment(model, data, segment, device='reference')
    slot, (force, dist, pos, frame) = _reading(model, data, mjm.sensor('mindist').id)

    mujoco.mj_step(mjm, reference)
    mujoco.mj_forward(mjm, reference)
    assert not reference.warning.number.any()
    pair = [mjm.geom(name).id for name in ('box0', 'box1')]
    np.testing.assert_array_equal(data.contact_geom[0, slot[0]], pair)
    contacts = reference.contact
    matched = np.flatnonzero((contacts.geom == pair).all(axis=1))
    assert matched.size
    distances = contacts.dist[matched].astype(dtype)
    nearest = matched[distances == distances.min()]
    if dtype == np.float64:
        nearest = nearest[:1]
        selected = contacts[nearest[0]]
        np.testing.assert_array_equal(reference.sensordata, np.r_[selected.dist, selected.pos])
    failures = []
    for source in nearest:
        contact = contacts[source]
        wrench = np.empty(6)
        mujoco.mj_contactForce(mjm, reference, source, wrench)
        checks = []
        for segment, field, actual, expected in (
            ('contact_assemble', 'contact_dist', dist, [contact.dist]),
            ('contact_assemble', 'contact_pos', pos, contact.pos[None]),
            ('contact_assemble', 'contact_frame', frame, contact.frame.reshape(1, 3, 3)),
            ('solve_cg@validation', 'efc_force', force, wrench[None]),
        ):
            limits = TABLE.lookup(segment, field, data.dtype.name)
            checks.append(metrics.check_array(field, actual, expected, *limits, dtype))
        if all(check.ok for check in checks):
            return
        failures.append([check.line() for check in checks if not check.ok])
    pytest.fail(f'no complete C minimum-distance record matched: {nearest=}, {failures=}')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('gap', [1., 2**-29, 0.], ids=['different-sources', 'rounding', 'exact-tie'])
def test_reduction_source(dtype, gap):
    mjm = _model(('mindist', 'maxforce'))
    states = list(_states(mjm, dtype, gap, swap_force=False))
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, states, model, dtype)
    slots, (force, dist, pos, frame) = _reading(model, data, mjm.sensor('mindist').id)
    for env, state in enumerate(states):
        near = state.sensordata[_interval(mjm, 'mindist')]
        strongest = state.sensordata[_interval(mjm, 'maxforce')]
        if gap == 1.:
            assert not np.array_equal(near[4:7], strongest[4:7])
        contacts = state.contact
        nearest = np.flatnonzero(contacts.dist == contacts.dist.min())
        source, = nearest[slot_of_contact(mjm, state, model)[nearest] == slots[env]]
        contact = contacts[source]
        wrench = np.empty(6)
        mujoco.mj_contactForce(mjm, state, source, wrench)
        if dtype == np.float64 or nearest.size == 1:
            np.testing.assert_array_equal(contact.pos, near[4:7])
        expected = np.r_[wrench, contact.dist, contact.pos, contact.frame]
        actual = np.r_[force[env], dist[env], pos[env], frame[env].ravel()]
        assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)

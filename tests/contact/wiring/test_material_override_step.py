"""material_override_step as a tool: committed material records installed into the attached material table."""

import numpy as np
import pytest

from neuron_sim import contact, ops
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.io.randomization.randomize_step.static import MATERIAL
from neuron_sim.sim import Sim
from tests.contact.material.test_contact_material_step import _scene
from tests.contact.material.test_material_override_step import _inputs
from tests.io.randomization.test_randomize_step import _case

NENV = 7
OTHERS = ('selected', 'restore', 'geom_friction', 'geom_solref', 'geom_solimp')


def attached(device='reference'):
    """A simulation with an attached material table, and one committed record per environment."""
    case = _case(np.float32, NENV)
    case['env_ids'] = np.arange(NENV, dtype=np.uint32)
    record = randomize_step(**case)
    inputs = _inputs(case, np.float32)
    inputs['restore'][1] = True
    table = np.broadcast_to(np.float32([.5, .375]), (NENV, 6, 2)).copy()
    sim = Sim(_scene(np.float32, explicit=False), NENV, device, np.float32)
    sim.attach(contact.Options(material=table))
    return sim, table, record, inputs


def check(sim, table, record, inputs, result):
    installed = sim.solver('contact').read('geom_material')['geom_material']
    # the wiring passes the attached table as the current state: unselected managed geoms keep its rows
    dtype = np.asarray(record['geom_friction']).dtype
    current = {'env_ids': np.arange(NENV), 'geom_material': np.asarray(table, dtype)}
    for name in MATERIAL:
        base = np.asarray(getattr(sim._model, name), dtype)
        current[name] = np.ascontiguousarray(np.broadcast_to(base, (NENV, *base.shape)))
    expected = ops.reference('material_override_step')(sim._model, record, current=current, **inputs)
    ids = inputs['env_ids'].astype(np.intp)
    unmanaged = inputs['geom_source'] < 0
    assert unmanaged.any() and expected['selected'].any() and expected['restore'].any()
    assert (expected['geom_material'][:, unmanaged] != table[ids][:, unmanaged]).any()
    np.testing.assert_array_equal(installed[ids], expected['geom_material'])
    np.testing.assert_array_equal(result['geom_material'], installed)
    for name in OTHERS:
        np.testing.assert_array_equal(np.asarray(result[name], expected[name].dtype), expected[name], err_msg=name)
    return installed


def test_material_override_step_installs_the_operator_rows():
    sim, table, record, inputs = attached()
    result = sim.tool('material_override_step', record=record, **inputs)
    installed = check(sim, table, record, inputs, result)
    sim.step()
    np.testing.assert_array_equal(sim.solver('contact').read('geom_material')['geom_material'], installed)


def test_material_override_step_needs_a_material_table():
    case = _case(np.float32, NENV)
    case['env_ids'] = np.arange(NENV, dtype=np.uint32)
    sim = Sim(_scene(np.float32, explicit=False), NENV, 'reference', np.float32)
    sim.attach(contact.Options())
    with pytest.raises(ValueError, match='attach a material table'):
        sim.tool('material_override_step', record=randomize_step(**case), **_inputs(case, np.float32))


@pytest.mark.simulator
def test_material_override_step_on_the_simulator():
    sim, table, record, inputs = attached('sim')
    result = sim.tool('material_override_step', record=record, **inputs)
    check(sim, table, record, inputs, result)


def test_material_override_step_refuses_a_bad_restitution():
    """A record that would install restitution 1.5 is refused before anything is written."""
    sim, table, record, inputs = attached()
    inputs['slot_material'] = inputs['slot_material'].copy()
    inputs['slot_material'][..., 0] = 1.5
    before = sim.solver('contact').read('geom_material')['geom_material']
    with pytest.raises(ValueError, match='material_override_step.*restitution 1.5'):
        sim.tool('material_override_step', record=record, **inputs)
    np.testing.assert_array_equal(sim.solver('contact').read('geom_material')['geom_material'], before)
    sim.step()

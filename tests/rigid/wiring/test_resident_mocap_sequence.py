"""resident_mocap_sequence as a term: each step sets the mocap poses of its sample, bitwise, before the step.

The term's values are compared with the operator run on the whole stored sequences, one physical step
per sample (``hold=False``), and with the selection written out in this file.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops, rigid
from neuron_sim.sim import Sim

STEPS = 3
XML = """<mujoco><worldbody>
  <body name="box" pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1"/></body>
  <body name="target0" mocap="true"/><body name="target1" mocap="true"/>
</worldbody></mujoco>"""


def case(nenv, device):
    mjm = mujoco.MjModel.from_xml_string(XML)
    ids = (mjm.body('target1').id, mjm.body('target0').id)
    rng = np.random.default_rng(1395 + nenv)
    pos = rng.normal(size=(nenv, STEPS, 2, 3)).astype(np.float32)
    quat = rng.normal(size=(nenv, STEPS, 2, 4))
    quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    sim = Sim(mjm, nenv, device)
    term = ops.Use('resident_mocap_sequence', pos_sequence=pos, quat_sequence=quat, body_ids=ids)
    sim.attach(rigid.Options(terms=(term,)))
    return mjm, ids, pos, quat, sim


def expected(mjm, ids, sequence, step):
    """The expected selection: the column of each body goes to that body's mocap address."""
    result = np.empty_like(sequence[:, step])
    for column, body in enumerate(ids):
        result[:, mjm.body(body).mocapid[0]] = sequence[:, step, column]
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_resident_mocap_sequence_term(nenv):
    from neuron_sim.rigid.core import resident_mocap_sequence as unit

    mjm, ids, pos, quat, sim = case(nenv, 'sim')
    direct = unit.simulate(sim._model, pos, quat, STEPS, body_ids=ids)
    for step in range(STEPS):
        sim.step()
        state = sim.read('mocap_pos', 'mocap_quat')
        for name, sequence, value in zip(('mocap_pos', 'mocap_quat'), (pos, quat), direct, strict=True):
            want = expected(mjm, ids, sequence, step)
            np.testing.assert_array_equal(state[name].view(np.uint32), value[:, step, 0].view(np.uint32),
                                          err_msg=name)
            np.testing.assert_array_equal(value[:, step, 0], want, err_msg=name)
    with pytest.raises(ValueError, match='sample'):
        sim.step()
    sim.reset()
    sim.step()
    np.testing.assert_array_equal(sim.read('mocap_pos')['mocap_pos'], expected(mjm, ids, pos, 0))


@pytest.mark.simulator
def test_resident_mocap_sequence_term_without_body_ids():
    """Left out, body_ids is None: the columns are in mocap address order."""
    from neuron_sim.rigid.core import resident_mocap_sequence as unit

    nenv = 3
    mjm = mujoco.MjModel.from_xml_string(XML)
    rng = np.random.default_rng(2207)
    pos = rng.normal(size=(nenv, STEPS, mjm.nmocap, 3)).astype(np.float32)
    quat = rng.normal(size=(nenv, STEPS, mjm.nmocap, 4))
    quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    sim = Sim(mjm, nenv, 'sim')
    sim.attach(rigid.Options(terms=(ops.Use('resident_mocap_sequence', pos_sequence=pos, quat_sequence=quat),)))
    direct = unit.simulate(sim._model, pos, quat, STEPS, body_ids=None)
    for step in range(STEPS):
        sim.step()
        state = sim.read('mocap_pos', 'mocap_quat')
        for name, sequence, value in zip(('mocap_pos', 'mocap_quat'), (pos, quat), direct, strict=True):
            np.testing.assert_array_equal(state[name].view(np.uint32), value[:, step, 0].view(np.uint32),
                                          err_msg=name)
            np.testing.assert_array_equal(value[:, step, 0], sequence[:, step], err_msg=name)


@pytest.mark.simulator
def test_resident_mocap_sequence_sample_follows_the_step_counter():
    """Writing a time neither skips nor repeats a sample; a step past the end leaves the counter as it is."""
    nenv = 2
    mjm, ids, pos, quat, sim = case(nenv, 'sim')
    sim.step()
    sim.write(time=np.full_like(sim.read('time')['time'], 1000.))
    sim.step()
    np.testing.assert_array_equal(sim.read('mocap_pos')['mocap_pos'], expected(mjm, ids, pos, 1))
    counter = sim.solver('rigid').read('resident_mocap_sequence_step')['resident_mocap_sequence_step']
    np.testing.assert_array_equal(counter, np.full(nenv, 2, np.uint64))
    sim.step(STEPS - 2)
    with pytest.raises(ValueError, match='sample'):
        sim.step()
    counter = sim.solver('rigid').read('resident_mocap_sequence_step')['resident_mocap_sequence_step']
    np.testing.assert_array_equal(counter, np.full(nenv, STEPS, np.uint64))


def test_resident_mocap_sequence_needs_the_simulator():
    with pytest.raises(NotImplementedError, match='resident_mocap_sequence'):
        case(1, 'reference')

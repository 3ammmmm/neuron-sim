"""The subtree momentum kernel on per-environment body records.

With ``ns.rigid.Options(body_override=...)`` the kernel reads the record mass and central inertia (and ``xmat``)
from the batch in place of the model's constants. The kernel is compared with the host reference on the same
records, in the NKI simulator and in the compiled program; a simulator Sim is compared with a cpu Sim.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim.rigid.core.body_override_com_pos.static import body_records
from neuron_sim.rigid.core.subtree_vel.static import BINDING
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.runtime import launcher, loader
from tests.rigid.test_body_records_reach import NENV, _id, _sensed_xml, _state
from tests.support import compiled as compiled_support

RTOL, ATOL = 1e-4, 1e-5
SENSED = ('subtree_linvel', 'subtree_angmom', 'sensordata')


def _tables(base, dtype):
    """Records that differ from the model: a heavier arm with a moved centre, a turned and heavier trunk."""
    tables = model_overrides(loader.put_model(base), NENV, dtype)
    trunk, arm = _id(base, 'base'), _id(base, 'arm')
    tables['body_mass'][0, arm] *= 2
    tables['body_ipos'][0, arm] += (.03, -.02, .01)
    turn = np.empty(9)
    mujoco.mju_quat2Mat(turn, np.array([.8, -.3, .2, .4]) / np.linalg.norm([.8, -.3, .2, .4]))
    turn = turn.reshape(3, 3)
    tables['body_inertia'][1, trunk] = turn @ np.diag([.02, .05, .06]) @ turn.T
    tables['body_mass'][1, trunk] = 3.1
    tables['body_ipos'][1, trunk] += (.02, .01, -.03)
    return {name: np.asarray(value, dtype) for name, value in tables.items()}


def _sim(device, dtype, tables=True):
    xml = _sensed_xml()
    base = mujoco.MjModel.from_xml_string(xml)
    options = [ns.rigid.Options(body_override=_tables(base, dtype))] if tables else []
    sim = ns.Sim(xml, NENV, device, dtype, options=options)
    qpos, qvel = _state(base, 911)
    sim.write(qpos=qpos.astype(dtype), qvel=qvel.astype(dtype))
    sim.forward()
    return sim


@pytest.mark.simulator
def test_kernel_reads_the_record_fields():
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel

    sim = _sim('cpu', np.float32)
    fields = body_records(sim._model)[1]
    kernel = subtree_vel.build(sim._model)
    assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
    assert kernel.input_names == ('cvel', 'xipos', 'xmat', 'subtree_com', fields[0], fields[2])
    plain = _sim('cpu', np.float32, tables=False)
    assert subtree_vel.build(plain._model).input_names is None


@pytest.mark.simulator
def test_simulator_kernel_matches_the_reference_on_records():
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel

    sim = _sim('cpu', np.float32)
    model, data = sim._model, sim._data
    expected = launcher.run_segment(model, data, BINDING.segment, device='reference')
    actual = launcher.run_segment(model, data, BINDING.segment, device='sim')
    for name in BINDING.writes:
        assert_allclose(getattr(actual, name), getattr(expected, name), rtol=RTOL, atol=ATOL, err_msg=name)
    # The model's constants give other values on these records: the record path is what makes them agree.
    constants = subtree_vel._build(model, 1).simulate(data)
    assert np.abs(constants.subtree_angmom - expected.subtree_angmom).max() > 1e-3


@pytest.mark.simulator
def test_simulator_sim_follows_the_records():
    """A simulator Sim with records and subtree sensors gives the cpu Sim's subtree momentum and readings."""
    want = _sim('cpu', np.float64).read(*SENSED)
    got = _sim('simulator', np.float32).read(*SENSED)
    for name in SENSED:
        assert_allclose(got[name], want[name], rtol=RTOL, atol=ATOL, err_msg=name)


@pytest.mark.compiled
def test_compiled_records_program(tmp_path):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel

    compiler = compiled_support.fresh()
    sim = _sim('cpu', np.float32)
    model, data = sim._model, sim._data
    kernel = subtree_vel.build(model)
    expected = launcher.run_segment(model, data, kernel.segment, device='reference')
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff is not None
    for name, array in zip(kernel.writes, outputs, strict=True):
        assert_allclose(array[:data.nenv, 0], getattr(expected, name), rtol=RTOL, atol=ATOL, err_msg=name)

"""``Sim.forward(env_ids=...)``: only the selected rows are recomputed, every other row keeps its stored bytes.

The selected rows must hold what a forward of the whole batch gives them, on every device; a NaN in a row that is
left out must not reach them; bad selections are refused before anything changes.
"""

import numpy as np
import pytest

from neuron_sim import randomize
from neuron_sim.errors import InvalidTypeError, OutOfRangeError
from neuron_sim.sim import Sim

XML = """
<mujoco>
  <option timestep="0.01" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      <body name="lower" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
        <site name="tip" pos="0.4 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator><position joint="shoulder" kp="10"/><motor joint="elbow"/></actuator>
  <sensor><framepos objtype="site" objname="tip"/><jointvel joint="elbow"/></sensor>
</mujoco>
"""

NENV = 5
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))
TOLERANCE = dict(rtol=1e-5, atol=1e-6)
# Fields a forward of this model computes from qpos, qvel and ctrl.
DERIVED = ("xpos", "xquat", "cvel", "sensordata", "actuator_force", "qfrc_actuator", "qacc")


def _moved(device, *, options=(), dtype=np.float32):
    """A Sim whose rows stepped with different controls, then got new qpos and qvel that no forward has seen."""
    sim = Sim(XML, NENV, device, dtype, options=options)
    ctrl = (np.arange(NENV * 2).reshape(NENV, 2) - 4).astype(dtype) / 8
    sim.write(ctrl=ctrl)
    sim.step(3)
    qpos = np.linspace(-1, 1, NENV * 2).reshape(NENV, 2).astype(dtype)
    qvel = np.linspace(2, -2, NENV * 2).reshape(NENV, 2).astype(dtype)
    sim.write(qpos=qpos, qvel=qvel)
    return sim


def _snapshot(sim):
    return sim.read(*sim.fields())


def _unchanged(after, before, rows):
    for name, value in before.items():
        assert after[name][rows].tobytes() == value[rows].tobytes(), name


def _matches(actual, expected, rows, names=None):
    for name in names or expected:
        got, want = actual[name][rows], expected[name][rows]
        if want.dtype.kind == "f":
            np.testing.assert_allclose(got, want, equal_nan=True, err_msg=name, **TOLERANCE)
        else:
            np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
def test_only_the_selected_rows_change(device):
    sim = _moved(device)
    before = _snapshot(sim)
    sim.forward(env_ids=[3, 1])
    after = _snapshot(sim)
    other = _moved(device)
    other.forward()
    expected = _snapshot(other)
    _unchanged(after, before, [0, 2, 4])
    _matches(after, expected, [1, 3])
    assert not np.array_equal(after["xpos"][[1, 3]], before["xpos"][[1, 3]])
    record = sim.last_run()
    assert record["nstep"] == 0 and record["device"] == other.last_run()["device"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_nan_row_left_out_stays_in_its_row(device):
    sim = _moved(device)
    qvel = sim.read("qvel", env_ids=[0])["qvel"]
    qvel[0, 1] = np.nan
    sim.write(env_ids=[0], qvel=qvel)
    before = _snapshot(sim)
    sim.forward(env_ids=[1, 2])
    after = _snapshot(sim)
    clean = _moved(device)
    clean.forward()
    _unchanged(after, before, [0, 3, 4])
    _matches(after, _snapshot(clean), [1, 2])
    for name in DERIVED:
        assert np.isfinite(after[name][[1, 2]]).all(), name


@pytest.mark.parametrize("device", DEVICES)
def test_attached_topic_state_goes_with_the_rows(device):
    options = [randomize.Options(mass=(0.5, 2.0), com=(-0.05, 0.05), seed=7)]
    sim = _moved(device, options=options)
    records = sim.solver("randomize").read()
    before = _snapshot(sim)
    sim.forward(env_ids=[4, 0])
    after = _snapshot(sim)
    other = _moved(device, options=options)
    other.forward()
    _unchanged(after, before, [1, 2, 3])
    _matches(after, _snapshot(other), [0, 4], names=(*DERIVED, "xipos", "subtree_com"))
    for name, value in sim.solver("randomize").read().items():
        np.testing.assert_array_equal(value, records[name], err_msg=name)


def test_repeated_and_unordered_ids_recompute_each_row_once():
    sim, other = _moved("cpu"), _moved("cpu")
    sim.forward(env_ids=[3, 1, 3])
    other.forward(env_ids=np.array([1, 3], np.uint32))
    actual, expected = _snapshot(sim), _snapshot(other)
    for name, value in expected.items():
        assert actual[name].tobytes() == value.tobytes(), name


def test_every_row_is_the_plain_forward():
    sim, other = _moved("cpu"), _moved("cpu")
    sim.forward(env_ids=np.random.default_rng(3).permutation(NENV))
    other.forward()
    actual, expected = _snapshot(sim), _snapshot(other)
    for name, value in expected.items():
        assert actual[name].tobytes() == value.tobytes(), name


def test_empty_selection_changes_nothing():
    sim = _moved("cpu")
    before, record = _snapshot(sim), sim.last_run()
    sim.forward(env_ids=[])
    _unchanged(_snapshot(sim), before, slice(None))
    assert sim.last_run() == record


def test_float64_rows():
    sim, other = _moved("cpu", dtype=np.float64), _moved("cpu", dtype=np.float64)
    before = _snapshot(sim)
    sim.forward(env_ids=[2])
    other.forward()
    after = _snapshot(sim)
    assert after["xpos"].dtype == np.float64
    _unchanged(after, before, [0, 1, 3, 4])
    _matches(after, _snapshot(other), [2])


def test_single_environment():
    sim = Sim(XML, 1)
    sim.write(qpos=np.array([[0.5, -0.25]], np.float32))
    other = Sim(XML, 1)
    other.write(qpos=np.array([[0.5, -0.25]], np.float32))
    sim.forward(env_ids=[0])
    other.forward()
    for name, value in _snapshot(other).items():
        assert _snapshot(sim)[name].tobytes() == value.tobytes(), name


@pytest.mark.parametrize("env_ids,error", [
    ([NENV], OutOfRangeError), ([-1], OutOfRangeError), ([0, NENV + 4], OutOfRangeError),
    ([[0]], InvalidTypeError), ([0.5], InvalidTypeError), ([True], InvalidTypeError), (1, InvalidTypeError),
])
def test_bad_selection_is_refused_before_anything_changes(env_ids, error):
    sim = _moved("cpu")
    before = _snapshot(sim)
    with pytest.raises(error):
        sim.forward(env_ids=env_ids)
    _unchanged(_snapshot(sim), before, slice(None))

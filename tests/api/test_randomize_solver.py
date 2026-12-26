"""ns.randomize: Solver.restore refuses files it did not write, restored rows draw on their own identity, and
payload refuses an inertia shape that is ambiguous with three rows."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.errors import InvalidArgumentError, StateError
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.io.randomization.randomize_step.static import STATE

BALL = """
<mujoco>
  <option timestep=".00390625" solver="Newton" iterations="2"><flag island="disable"/></option>
  <default><geom condim="1"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="ball" simple="false">
      <joint type="slide" axis="0 0 1"/>
      <inertial mass="2" pos="0 0 0" diaginertia="5 4 3"/>
      <geom name="ball_geom" size=".125"/>
    </body>
  </worldbody>
</mujoco>
"""

PAYLOAD = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="ball" pos="0 0 0.5">
      <freejoint/>
      <geom name="ball_geom" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 4
BODY = 1


def _sim(nenv=NENV, **options):
    sim = ns.Sim(BALL, nenv, "cpu", np.float64)
    sim.attach(randomize.Options(**({"mass": (0.8, 1.2), "friction": (-0.1, 0.1)} | options)))
    return sim


def _same(left, right, names=None):
    for name in names or left:
        assert left[name].dtype == right[name].dtype, name
        assert left[name].tobytes() == right[name].tobytes(), name


def _reference(solver, ids, episodes):
    config = solver.config
    every = np.ones(len(ids), dtype=bool)
    return randomize_step(material=config.material, inertia=config.inertia, ranges=config.ranges, seed=config.seed,
                          channel=config.channel, env_ids=np.asarray(ids, np.uint32),
                          episodes=np.asarray(episodes, np.uint32), counts=np.zeros(len(ids), np.uint64),
                          selected=every, apply=every)


def _npy(tmp_path, sim):
    path = tmp_path / "array.npy"
    np.save(path, np.arange(6.0))
    return path


def _state(tmp_path, sim):
    path = tmp_path / "state.bin"
    sim.save(path)
    return path


def _truncated(tmp_path, sim):
    path = tmp_path / "streams.npz"
    sim.solver("randomize").save(path)
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])
    return path


@pytest.mark.parametrize("make", [_npy, _state, _truncated], ids=["npy", "sim-save", "truncated-npz"])
def test_restore_refuses_a_file_it_did_not_write(tmp_path, make):
    sim = _sim()
    sim.reset([1, 3])
    path = make(tmp_path, sim)
    solver = sim.solver("randomize")
    before = solver.read()
    with pytest.raises(StateError, match="not written by"):
        solver.restore(path)
    _same(solver.read(), before)


def test_restore_of_a_missing_file_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        _sim().solver("randomize").restore(tmp_path / "missing.npz")


def test_a_row_restored_onto_another_row_draws_on_its_own_identity(tmp_path):
    source = _sim()
    source.reset([3])
    source.reset([3])
    saved = source.solver("randomize").read()
    path = tmp_path / "state.bin"
    source.save(path, labels=[10, 11, 12, 13])
    target = _sim()
    target.restore(path, labels=[13, 12, 11, 10])         # row 0 receives saved row 3
    solver = target.solver("randomize")
    after = solver.read()
    np.testing.assert_array_equal(after["env_ids"], np.arange(NENV, dtype=np.uint32))
    for name in ("episodes", "body_mass", "geom_friction"):
        np.testing.assert_array_equal(after[name][0], saved[name][3])
    target.reset([0])
    drawn = solver.read()
    np.testing.assert_array_equal(drawn["episodes"][0], saved["episodes"][3] + 1)
    # the next draw uses the destination identity (row 0), not the saved row's identity (row 3)
    _same({name: value[[0]] for name, value in drawn.items()}, _reference(solver, [0], [saved["episodes"][3] + 1]),
          STATE)
    source.reset([3])
    assert not np.array_equal(drawn["body_mass"][0], source.solver("randomize").read("body_mass")["body_mass"][3])


def _payload_sim(nenv):
    return ns.Sim(PAYLOAD, nenv, "cpu", np.float64, options=[ns.rigid.Options(body_override=True)])


def _tables(sim):
    return sim.solver("rigid").read("body_mass", "body_ipos", "body_inertia")


@pytest.mark.parametrize("inertia", [
    np.diag([1e-3, 2e-3, 3e-3]),                                       # symmetric: once taken as one tensor
    [[1e-3, 1e-3, 1e-3], [2e-3, 2e-3, 2e-3], [3e-3, 3e-3, 3e-3]],      # per-row moments
])
def test_payload_refuses_a_3_by_3_inertia_with_three_rows(inertia):
    sim = _payload_sim(3)
    before = _tables(sim)
    with pytest.raises(InvalidArgumentError, match="ambiguous"):
        randomize.payload(sim, "ball", 0.5, inertia=inertia)
    _same(_tables(sim), before)


def test_payload_with_three_rows_takes_tensors_or_shared_moments():
    moments = np.array([[1e-3, 1e-3, 1e-3], [2e-3, 2e-3, 2e-3], [3e-3, 3e-3, 3e-3]])
    base = np.asarray(_payload_sim(3)._model.body_inertia, np.float64)[BODY]
    tensors = randomize.payload(_payload_sim(3), "ball", 0.5, inertia=moments[:, :, None] * np.eye(3))
    np.testing.assert_allclose(np.diagonal(tensors["body_inertia"][:, BODY], axis1=-2, axis2=-1), base + moments,
                               rtol=1e-12)
    shared = randomize.payload(_payload_sim(3), "ball", 0.5, inertia=moments[1])
    np.testing.assert_allclose(np.diagonal(shared["body_inertia"][:, BODY], axis1=-2, axis2=-1),
                               np.broadcast_to(base + moments[1], (3, 3)), rtol=1e-12)
    # with two rows a (2, 3) array is per-row moments, as before
    rows = randomize.payload(_payload_sim(2), "ball", 0.5, inertia=moments[:2])
    np.testing.assert_allclose(np.diagonal(rows["body_inertia"][:, BODY], axis1=-2, axis2=-1), base + moments[:2],
                               rtol=1e-12)

"""Sim.clone copies whole environments; Sim.fork and ns.load make an independent Sim from a saved state."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidArgumentError, OutOfRangeError, ShapeError, StateError
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations

# A unit-mass slider with a filter actuator, so act is part of the state.
XML = """<mujoco><option gravity="0 0 0" timestep="0.5"/>
<worldbody><body name="block"><joint type="slide" name="axis"/><geom mass="1" size="0.1"/></body></worldbody>
<actuator><general joint="axis" dyntype="filter" dynprm="1"/></actuator></mujoco>"""

OTHER = """<mujoco><worldbody><body><freejoint/><geom size="0.1"/></body></worldbody></mujoco>"""

TRAJECTORY = ("qpos", "qvel", "act", "time")


def _rows(nenv, dtype=np.float32):
    """Row r holds values built from r, so every row differs from every other."""
    return (np.arange(1, nenv + 1, dtype=dtype) / 8)[:, None]


def _sim(nenv=4, device="cpu", extended=False):
    """A stepped batch whose rows all differ; with ``extended``, a declared ``memory`` field as well."""
    sim = Sim(XML, nenv, device=device)
    row = _rows(nenv, sim.dtype)
    if extended:
        enable(sim, ADVANCE, memory=4 * row)
    sim.write(qpos=-row, qvel=2 * row, act=3 * row, ctrl=-2 * row)
    sim.step(2)
    return sim


def _everything(sim):
    """Every batch field and every declared topic field, as copies."""
    return sim.read(*sim.fields()) | read_state(sim)


def _assert_rows(actual, expected, rows_actual, rows_expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name][rows_actual], value[rows_expected], strict=True, err_msg=name)


def _assert_same(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


# ------------------------------------------------------------------------------------------------- clone


@pytest.mark.parametrize("extended", [False, True], ids=["plain", "topic state"])
def test_clone_copies_every_field_of_the_source_rows(extended):
    sim = _sim(extended=extended)
    before = _everything(sim)
    sim.clone([0, 3], [1, 2])
    after = _everything(sim)
    _assert_rows(after, before, [1, 2], [0, 3])
    _assert_rows(after, before, [0, 3], [0, 3])


def test_clone_copies_one_source_onto_several_rows():
    sim = _sim()
    before = _everything(sim)
    sim.clone([2, 2, 2], [0, 1, 3])
    _assert_rows(_everything(sim), before, [0, 1, 2, 3], [2, 2, 2, 2])


def test_a_row_may_be_copied_onto_itself():
    sim = _sim()
    before = _everything(sim)
    sim.clone(np.array([0, 0]), np.array([0, 1]))
    _assert_rows(_everything(sim), before, [0, 1, 2, 3], [0, 0, 2, 3])


def test_clone_then_step_matches_the_source():
    sim = _sim()
    sim.clone([0], [3])
    sim.step(3)
    state = sim.read(*TRAJECTORY)
    _assert_rows(state, state, [3], [0])


@pytest.mark.parametrize("src, dst", [([0, 1], [1, 0]), ([0, 1], [1, 2])], ids=["swap", "chain"])
def test_a_row_that_is_read_and_overwritten_is_refused(src, dst):
    sim = _sim()
    before = _everything(sim)
    with pytest.raises(InvalidArgumentError, match="copied onto itself") as info:
        sim.clone(src, dst)
    assert isinstance(info.value, ValueError)
    _assert_same(_everything(sim), before)


def test_clone_argument_errors_change_nothing():
    sim = _sim()
    before = _everything(sim)
    with pytest.raises(ShapeError, match="same length") as info:
        sim.clone([0, 1], [2])
    assert isinstance(info.value, ValueError)
    with pytest.raises(InvalidArgumentError, match="at most once"):
        sim.clone([0, 1], [2, 2])
    with pytest.raises(OutOfRangeError, match="nenv is 4"):
        sim.clone([0], [4])
    with pytest.raises(OutOfRangeError):
        sim.clone([-1], [0])
    _assert_same(_everything(sim), before)


def test_clone_tells_every_topic_handle_which_rows_moved():
    """``Sim.clone`` calls ``cloned`` on each topic handle after the copy, with the rows copied onto themselves
    left out and the batch from before the copy; a clone of self-copies alone calls nothing."""
    sim = _sim()
    calls = []

    class Handle:
        def cloned(self, src, dst, previous):
            calls.append((src.tolist(), dst.tolist(), previous, sim._data))

    sim._solvers = {"probe": Handle()}
    before = sim._data
    sim.clone([0, 1, 0], [0, 2, 3])
    (src, dst, previous, current), = calls
    assert (src, dst) == ([1, 0], [2, 3])
    assert previous is before and current is sim._data and current is not before
    sim.clone([1], [1])
    assert len(calls) == 1


def test_empty_clone_changes_nothing():
    sim = _sim()
    before = _everything(sim)
    sim.clone([], [])
    _assert_same(_everything(sim), before)


def test_reset_after_clone_returns_the_destination_to_its_own_start():
    sim = Sim(XML, 3)
    start = 4 * _rows(3, sim.dtype)
    enable(sim, ADVANCE, memory=start)
    sim.write(qpos=np.full((3, 1), 0.7, sim.dtype))
    sim.step(2)
    sim.clone([0], [2])
    sim.reset([2])
    np.testing.assert_array_equal(read_state(sim)["memory"][2], start[2], strict=True)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"][2], np.zeros(1, sim.dtype), strict=True)


def test_clone_does_not_copy_reset_counts():
    sim = _sim()
    for _ in range(3):
        sim.reset([0])
    sim.clone([0], [1])
    seen = {}

    def record(sim, env_ids, start, episodes):
        seen.update(zip(env_ids.tolist(), episodes.tolist(), strict=False))
        return {}

    sim.reset([0, 1], policy=record)
    assert seen == {0: 4, 1: 1}


@pytest.mark.simulator
def test_clone_on_the_simulator_matches_cpu():
    results = []
    for device in ("cpu", "simulator"):
        sim = _sim(nenv=2, device=device)
        sim.clone([1], [0])
        sim.step()
        results.append(sim.read(*TRAJECTORY))
    _assert_same(results[1], results[0])


@pytest.mark.chip
def test_clone_on_trainium_copies_the_rows():
    sim = _sim(nenv=3, device="trainium")
    before = sim.read(*sim.fields())
    sim.clone([2], [0])
    _assert_rows(sim.read(*sim.fields()), before, [0, 1, 2], [2, 1, 2])


def test_read_and_fields_include_the_declared_topic_state():
    sim = _sim(extended=True)
    assert "memory" in sim.fields()
    state = read_state(sim)["memory"]
    np.testing.assert_array_equal(sim.read("memory")["memory"], state, strict=True)
    np.testing.assert_array_equal(sim.read("memory", env_ids=[2, 0])["memory"], state[[2, 0]], strict=True)
    assert "memory" not in _sim().fields()


# -------------------------------------------------------------------------------------------- fork, load


def _saved(tmp_path, extended=False, labels=None):
    sim = _sim(extended=extended)
    path = tmp_path / "state.bin"
    sim.save(path, labels=labels)
    return sim, path, _everything(sim)


def test_fork_returns_a_new_sim_with_the_saved_state(tmp_path):
    sim, path, saved = _saved(tmp_path)
    sim.step(5)
    moved = _everything(sim)

    branch = sim.fork(path)
    assert isinstance(branch, Sim) and branch is not sim
    assert (branch.nenv, branch.device, branch.dtype, branch.timestep) == (sim.nenv, sim.device, sim.dtype,
                                                                            sim.timestep)
    assert branch.mjmodel is sim.mjmodel
    _assert_same(branch.read(*TRAJECTORY), {name: saved[name] for name in TRAJECTORY})
    _assert_same(_everything(sim), moved)


def test_fork_and_its_template_never_share_state(tmp_path):
    sim, path, _ = _saved(tmp_path)
    branch = sim.fork(path)
    kept = _everything(sim)
    branch.step(3)
    branch.write(qpos=np.full((4, 1), 9, branch.dtype))
    branch.reset([1])
    _assert_same(_everything(sim), kept)

    kept = _everything(branch)
    sim.step(2)
    sim.write(ctrl=np.ones((4, 1), sim.dtype))
    sim.clone([0], [3])
    _assert_same(_everything(branch), kept)


def test_fork_steps_like_its_template_from_the_same_state(tmp_path):
    sim, path, _ = _saved(tmp_path)
    branch = sim.fork(path)
    sim.restore(path)
    sim.step(4)
    branch.step(4)
    _assert_same(branch.read(*TRAJECTORY), sim.read(*TRAJECTORY))


def test_fork_with_topic_state_and_labels(tmp_path):
    sim, path, saved = _saved(tmp_path, extended=True, labels=[10, 11, 12, 13])
    branch = sim.fork(path, labels=[13, 12, 11, 10])
    names = (*TRAJECTORY, "memory")
    _assert_rows({name: _everything(branch)[name] for name in names}, {name: saved[name] for name in names},
                 [0, 1, 2, 3], [3, 2, 1, 0])


def test_fork_keeps_its_own_reset_values(tmp_path):
    sim, path, _ = _saved(tmp_path, extended=True)
    branch = sim.fork(path)
    sim._set_initial("memory", np.array([0]), np.full((1, 1), 50, sim.dtype))
    branch.reset([0])
    sim.reset([0])
    assert read_state(sim)["memory"][0, 0] == 50
    assert read_state(branch)["memory"][0, 0] == 4 * _rows(4, sim.dtype)[0, 0]


def test_fork_rebinds_topic_handles(tmp_path):
    sim = Sim(XML, 2, options=[ns.contact.Options()])
    path = tmp_path / "state.bin"
    sim.save(path)
    branch = sim.fork(path)
    assert branch._solvers is not sim._solvers
    assert branch.solver("contact") is not sim.solver("contact")
    assert branch.solver("contact")._sim is branch
    assert sim.solver("contact")._sim is sim
    assert branch.solver("contact").options is sim.solver("contact").options


def test_fork_makes_its_own_entity_handles(tmp_path):
    sim, path, _ = _saved(tmp_path)
    handle = sim.entity("block")
    branch = sim.fork(path)
    assert branch.entities() == sim.entities() == ("block",)
    assert branch.entity("block") is not handle
    assert sim.entity("block") is handle


def _jelly_scene():
    """A plane and one MPM body, built on the cpu and stepped a little."""
    from neuron_sim import deformables as nd

    scene = ns.Scene(dt=1e-3, integrator="euler")
    scene.add_plane()
    jelly = scene.add_deformable("mpm", nd.Box((0.1, 0.1, 0.1)), material=nd.MpmElastic(youngs_modulus=1e5),
                                 name="jelly", pos=(0.0, 0.0, 0.15), resolution=0.025)
    sim = scene.build(nenv=2, device="cpu")
    jelly.advance(5)
    return jelly, sim


def test_fork_rebinds_deformable_handles(tmp_path):
    from neuron_sim.deformables.handles import DeformableEntity

    jelly, sim = _jelly_scene()
    path = tmp_path / "state.bin"
    sim.save(path)
    saved = jelly.get_positions()
    jelly.advance(20)
    moved = jelly.get_positions()
    assert not np.array_equal(moved, saved)

    for branch in (sim.fork(path), ns.load(path, like=sim)):
        handle = branch.entity("jelly")
        assert isinstance(handle, DeformableEntity)
        assert handle is not jelly and handle._sim is branch
        assert branch.entity("jelly") is handle
        assert "jelly" in branch.entities()
        assert sim.entity("jelly") is jelly and jelly._sim is sim
        np.testing.assert_array_equal(handle.get_positions(), saved)
        handle.advance(3)
        np.testing.assert_array_equal(jelly.get_positions(), moved)
        assert branch.fork(path).entity("jelly")._sim is not branch


def test_fork_errors(tmp_path):
    sim, path, _ = _saved(tmp_path)
    kept = _everything(sim)
    with pytest.raises(FileNotFoundError):
        sim.fork(tmp_path / "missing.bin")
    other = tmp_path / "other.bin"
    Sim(OTHER, 4).save(other)
    with pytest.raises(StateError, match="same model") as info:
        sim.fork(other)
    assert isinstance(info.value, ValueError)
    with pytest.raises(StateError):
        sim.fork(path, labels=[0, 0, 1, 2])
    _assert_same(_everything(sim), kept)


def test_ns_load_is_fork(tmp_path):
    sim, path, saved = _saved(tmp_path, extended=True)
    sim.step(3)
    loaded = ns.load(path, like=sim)
    forked = sim.fork(path)
    assert loaded is not forked and loaded is not sim
    _assert_same(_everything(loaded), _everything(forked))
    _assert_same(loaded.read(*TRAJECTORY), {name: saved[name] for name in TRAJECTORY})


@pytest.mark.simulator
def test_fork_on_the_simulator(tmp_path):
    sim = _sim(nenv=2, device="simulator")
    path = tmp_path / "state.bin"
    sim.save(path)
    saved = sim.read(*TRAJECTORY)
    sim.step(2)
    branch = sim.fork(path)
    assert branch.device == "simulator"
    _assert_same(branch.read(*TRAJECTORY), saved)
    branch.step(2)
    _assert_same(branch.read(*TRAJECTORY), sim.read(*TRAJECTORY))


@pytest.mark.chip
def test_fork_on_trainium(tmp_path):
    sim = _sim(nenv=2, device="trainium")
    path = tmp_path / "state.bin"
    sim.save(path)
    saved = sim.read(*TRAJECTORY)
    sim.step(2)
    moved = sim.read(*TRAJECTORY)
    branch = sim.fork(path)
    _assert_same(branch.read(*TRAJECTORY), saved)
    branch.step(2)
    _assert_same(branch.read(*TRAJECTORY), moved)
    _assert_same(sim.read(*TRAJECTORY), moved)

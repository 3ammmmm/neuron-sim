"""ns.randomize.Options: the step switch, its draws on reset, its handle and its checkpoints."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.errors import (FieldError, InvalidArgumentError, InvalidTypeError, NotAttachedError, OptionsError,
                               StateError)
from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.io.randomization.randomize_step.static import STATE
from neuron_sim.runtime.plan import declarations
from neuron_sim.runtime.step_extension import read_state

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

SLIDER = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="cart"><joint type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body>
  </worldbody>
</mujoco>
"""

NENV = 4


def _sim(xml=BALL, nenv=NENV, device="cpu", dtype=np.float64, **options):
    sim = ns.Sim(xml, nenv, device, dtype)
    sim.attach(randomize.Options(**({"mass": (0.8, 1.2)} | options)))
    return sim


def _segments(sim):
    return [item.binding.segment for item in declarations(sim._model)]


def _reference(solver, ids, episodes):
    config = solver.config
    every = np.ones(len(ids), dtype=bool)
    return randomize_step(material=config.material, inertia=config.inertia, ranges=config.ranges, seed=config.seed,
                          channel=config.channel, env_ids=np.asarray(ids, np.uint32),
                          episodes=np.asarray(episodes, np.uint32), counts=np.zeros(len(ids), np.uint64),
                          selected=every, apply=every)


def _same(left, right, names=None):
    for name in names or left:
        assert left[name].dtype == right[name].dtype, name
        assert left[name].tobytes() == right[name].tobytes(), name


def test_attach_declares_the_draw_and_the_body_consumer():
    sim = _sim()
    assert _segments(sim) == ["randomize_step_adapter", "randomize_com_entry"]
    solver = sim.solver("randomize")
    assert isinstance(solver, randomize.Solver) and solver.topic == "randomize" and not solver.OPERATORS
    values = solver.read("episodes", "selected", "apply", "body_mass")
    np.testing.assert_array_equal(values["episodes"], np.zeros(NENV, np.uint32))
    assert not values["selected"].any() and not values["apply"].any()
    scale = values["body_mass"][:, 1] / 2.0
    assert np.all((scale >= 0.8) & (scale <= 1.2)) and np.unique(scale).size == NENV
    np.testing.assert_array_equal(values["body_mass"][:, 0], np.zeros(NENV))


def test_a_material_range_adds_the_material_consumer():
    sim = _sim(friction=(-0.2, 0.2))
    assert _segments(sim) == ["randomize_step_adapter", "randomize_com_entry", "randomize_material_entry"]
    friction = sim.solver("randomize").read("geom_friction")["geom_friction"]
    assert friction.shape == (NENV, sim._model.ngeom, 3)


def test_the_attach_draw_is_episode_zero_of_every_row():
    sim = _sim(com=(-0.01, 0.01), friction=(-0.1, 0.1), seed=5, channel=2)
    solver = sim.solver("randomize")
    expected = _reference(solver, np.arange(NENV), np.zeros(NENV))
    _same(solver.read(*STATE), expected, STATE)


def test_a_com_range_on_a_simple_body_gets_the_full_layout():
    """A free root body with its centre of mass at its origin compiles as simple; a com range still attaches.

    The attached model has the full mass-matrix layout, so the drawn centre of mass couples the body's
    translation and rotation in M.
    """
    free = BALL.replace(' simple="false"', '').replace('<joint type="slide" axis="0 0 1"/>', '<freejoint/>')
    sim = _sim(free, com=(0.05, 0.1))
    assert sim.mjmodel.dof_simplenum.any()
    assert sim._model.nC == 21 and not sim._model.dof_simplenum.any()
    sim.forward()
    mass = sim.read("M")["M"]
    assert mass.shape == (NENV, 21)
    # Row 3 (the first rotation dof) holds its coupling with the three translation dofs first.
    assert np.abs(mass[:, sim._model.M_rowadr[3]:sim._model.M_rowadr[3] + 3]).max() > 1e-3


def test_material_only_keeps_the_body_tables_of_the_model():
    sim = _sim(mass=None, friction=(-0.1, 0.1))
    values = sim.solver("randomize").read("body_mass", "body_ipos")
    np.testing.assert_array_equal(values["body_mass"], np.broadcast_to(sim._model.body_mass, (NENV, 2)))
    np.testing.assert_array_equal(values["body_ipos"], np.broadcast_to(sim._model.body_ipos, (NENV, 2, 3)))


def test_the_step_uses_the_drawn_mass():
    sim = _sim(SLIDER, nenv=3, mass=(0.5, 2.0), seed=8)
    mass = sim.solver("randomize").read("body_mass")["body_mass"][:, 1]
    sim.write(qfrc_applied=np.full((3, 1), 4.0))
    sim.step()
    np.testing.assert_allclose(sim.read("qvel")["qvel"][:, 0], 0.01 * 4.0 / mass, rtol=1e-10)
    np.testing.assert_array_equal(sim.solver("randomize").read("body_mass")["body_mass"][:, 1], mass)


def test_every_reset_draws_a_new_episode_for_the_reset_rows_only():
    sim = _sim(friction=(-0.1, 0.1))
    solver = sim.solver("randomize")
    before = solver.read()
    sim.reset([1, 3])
    after = solver.read()
    np.testing.assert_array_equal(after["episodes"], [0, 1, 0, 1])
    for name in STATE:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]])
    assert not np.array_equal(after["body_mass"][[1, 3]], before["body_mass"][[1, 3]])
    _same({name: value[[1, 3]] for name, value in after.items()}, _reference(solver, [1, 3], [1, 1]), STATE)
    sim.reset([1])
    np.testing.assert_array_equal(solver.read("episodes")["episodes"], [0, 2, 0, 1])
    sim.reset()
    np.testing.assert_array_equal(solver.read("episodes")["episodes"], [1, 3, 1, 2])
    assert not solver.read("selected")["selected"].any()


def test_the_new_values_reach_the_step_after_a_reset():
    sim = _sim(SLIDER, nenv=2, mass=(0.5, 2.0), seed=8)
    sim.reset([0])
    mass = sim.solver("randomize").read("body_mass")["body_mass"][:, 1]
    sim.write(qfrc_applied=np.full((2, 1), 4.0))
    sim.step()
    np.testing.assert_allclose(sim.read("qvel")["qvel"][:, 0], 0.01 * 4.0 / mass, rtol=1e-10)


def test_without_on_reset_a_reset_restores_the_attach_draw():
    sim = _sim(on_reset=False)
    solver = sim.solver("randomize")
    before = solver.read()
    sim.reset([0, 2])
    _same(solver.read(), before)


def test_without_on_reset_a_default_draw_after_each_reset_is_episode_one():
    sim = _sim(on_reset=False)
    solver = sim.solver("randomize")
    for _ in range(2):
        sim.reset([1])
        solver.draw([1])
        np.testing.assert_array_equal(solver.read("episodes")["episodes"], [0, 1, 0, 0])
    sim.reset([1])
    solver.draw([1], episode=5)
    np.testing.assert_array_equal(solver.read("episodes")["episodes"], [0, 5, 0, 0])


def test_draw_with_an_explicit_episode():
    sim = _sim(shape=(0.9, 1.1))
    solver = sim.solver("randomize")
    solver.draw([2], episode=7)
    _same(solver.read(*STATE, env_ids=[2]), _reference(solver, [2], [7]), STATE)
    solver.draw([2])
    np.testing.assert_array_equal(solver.read("episodes")["episodes"], [0, 0, 8, 0])
    solver.reset([0])
    np.testing.assert_array_equal(solver.read("episodes")["episodes"], [1, 0, 8, 0])
    with pytest.raises(InvalidArgumentError):
        solver.draw([0, 0])
    with pytest.raises(InvalidArgumentError):
        solver.draw([1], episode=-1)


def test_read_refuses_unknown_fields():
    solver = _sim().solver("randomize")
    with pytest.raises(FieldError, match="body_mas"):
        solver.read("body_mas")
    assert set(solver.read()) == set(solver.fields)
    assert solver.read("counts")["counts"].dtype == np.uint64


def test_save_and_restore_the_streams(tmp_path):
    sim = _sim(friction=(-0.1, 0.1))
    solver = sim.solver("randomize")
    sim.reset([1, 2])
    saved = solver.read()
    path = tmp_path / "streams.npz"
    solver.save(path)
    sim.reset()
    assert not np.array_equal(solver.read("body_mass")["body_mass"], saved["body_mass"])
    solver.restore(path)
    _same(solver.read(), saved, STATE)
    sim.reset([1])
    np.testing.assert_array_equal(solver.read("episodes")["episodes"][1], saved["episodes"][1] + 1)


def test_a_clone_keeps_each_row_its_own_identity(tmp_path):
    """sim.clone copies the record of the source row but not its environment identity (the row index)."""
    sim = _sim(friction=(-0.2, 0.2))
    solver = sim.solver("randomize")
    before = solver.read()
    sim.clone([0], [1])
    after = solver.read()
    np.testing.assert_array_equal(after["env_ids"], np.arange(NENV, dtype=np.uint32))
    for name in ("body_mass", "geom_friction", "episodes"):
        np.testing.assert_array_equal(after[name][1], before[name][0])
        np.testing.assert_array_equal(after[name][[0, 2, 3]], before[name][[0, 2, 3]])
    sim.step()                                           # two rows with one identity would be refused here
    np.testing.assert_array_equal(solver.read("env_ids")["env_ids"], np.arange(NENV, dtype=np.uint32))
    path = tmp_path / "streams.npz"
    solver.save(path)
    solver.restore(path)
    sim.reset([1])                                       # row 1 draws its own next episode
    drawn = solver.read()
    np.testing.assert_array_equal(drawn["episodes"][1], before["episodes"][0] + 1)
    assert not np.array_equal(drawn["body_mass"][1], drawn["body_mass"][0])
    _same({name: value[[1]] for name, value in drawn.items()}, _reference(solver, [1], [1]), STATE)


def test_restore_refuses_another_configuration(tmp_path):
    path = tmp_path / "streams.npz"
    _sim(seed=1).solver("randomize").save(path)
    other = _sim(seed=2).solver("randomize")
    before = other.read()
    with pytest.raises(StateError):
        other.restore(path)
    _same(other.read(), before)
    with pytest.raises(FileNotFoundError):
        other.restore(tmp_path / "missing.npz")


def test_sim_save_and_restore_across_two_separately_built_sims(tmp_path):
    source = _sim(friction=(-0.1, 0.1), seed=3)
    source.reset([1, 3])
    source.write(qpos=np.linspace(0.2, 0.5, NENV)[:, None])
    path = tmp_path / "state.npz"
    source.save(path)
    target = _sim(friction=(-0.1, 0.1), seed=3)
    target.restore(path)
    _same(read_state(target), read_state(source))
    np.testing.assert_array_equal(target.read("qpos")["qpos"], source.read("qpos")["qpos"])
    # the next draw of a restored row continues after the restored episode
    source.solver("randomize").draw([1])
    target.solver("randomize").draw([1])
    _same(read_state(target), read_state(source))


def _after_resets(rows_per_reset, **options):
    sim = _sim(friction=(-0.1, 0.1), seed=3, **options)
    for rows in rows_per_reset:
        sim.reset(rows)
    return sim


def test_a_reset_after_restore_continues_from_the_restored_episodes(tmp_path):
    source = _after_resets([[1, 3]])
    path = tmp_path / "state.bin"
    source.save(path)
    fresh = _sim(friction=(-0.1, 0.1), seed=3)
    ahead = _after_resets([[1], [1], [1], [0]])        # restores to an earlier episode
    for target in (fresh, ahead):
        target.restore(path)
    source.reset([1])
    for target in (fresh, ahead):
        target.reset([1])
        np.testing.assert_array_equal(target.solver("randomize").read("episodes")["episodes"], [0, 2, 0, 1])
        _same(read_state(target), read_state(source))


def test_a_reset_after_set_state_continues_from_the_restored_episodes():
    source = _after_resets([[1, 3]])
    state = source.get_state()
    target = _after_resets([[1], [1], [1]])
    target.set_state(state)
    source.reset([1, 3])
    target.reset([1, 3])
    np.testing.assert_array_equal(target.solver("randomize").read("episodes")["episodes"], [0, 2, 0, 2])
    _same(read_state(target), read_state(source))


def test_a_reset_of_a_fork_continues_from_the_file(tmp_path):
    source = _after_resets([[1, 3]])
    path = tmp_path / "state.bin"
    source.save(path)
    source.reset([1])                                   # the template moves on after the save
    source.reset([1])
    for branch in (source.fork(path), ns.load(path, like=source)):
        branch.reset([1])
        np.testing.assert_array_equal(branch.solver("randomize").read("episodes")["episodes"], [0, 2, 0, 1])
    np.testing.assert_array_equal(source.solver("randomize").read("episodes")["episodes"], [0, 3, 0, 1])


def test_a_repeated_reset_row_draws_one_new_episode():
    sim = _sim()
    sim.write(qpos=np.full((NENV, 1), 0.3))
    sim.reset([2, 0, 2])
    np.testing.assert_array_equal(sim.solver("randomize").read("episodes")["episodes"], [1, 0, 1, 0])
    np.testing.assert_array_equal(sim.read("qpos")["qpos"][:, 0], [0.0, 0.3, 0.0, 0.3])
    reference = _sim()
    reference.reset([2, 0])
    _same(read_state(sim), read_state(reference))


def test_body_override_together_with_the_switch_is_refused():
    sim = ns.Sim(BALL, NENV, "cpu", np.float64)
    with pytest.raises(OptionsError):
        sim.attach(ns.rigid.Options(body_override=True), randomize.Options(mass=(0.8, 1.2)))
    with pytest.raises(NotAttachedError):
        sim.solver("randomize")


@pytest.mark.parametrize("options, field", [
    ({}, "mass"),
    ({"mass": (1.2, 0.8)}, "mass"),
    ({"mass": (0.0, 1.0)}, "mass"),
    ({"mass": (0.8, np.nan)}, "mass"),
    ({"shape": (-1.0, 1.0)}, "shape"),
    ({"com": np.zeros((2, 3))}, "com"),
    ({"friction": np.zeros((2, 2))}, "friction"),
    ({"solref": (-0.1, 0.1)}, "solref"),
    ({"solimp": np.zeros((3, 2))}, "solimp"),
    ({"mass": (0.8, 1.2), "seed": -1}, "seed"),
    ({"mass": (0.8, 1.2), "channel": 2**32}, "channel"),
])
def test_bad_options_are_refused(options, field):
    with pytest.raises(OptionsError, match=rf"^randomize Options\.{field}: "):
        randomize.Options(**options)


@pytest.mark.parametrize("options, field", [
    ({"mass": (0.8, 1.2), "on_reset": "yes"}, "on_reset"),
    ({"mass": (0.8, 1.2), "seed": 1.5}, "seed"),
    ({"mass": (0.8, 1.2), "channel": True}, "channel"),
    ({"mass": ("a", "b")}, "mass"),
    ({"friction": ("a", 0.1)}, "friction"),
])
def test_options_of_the_wrong_type_are_refused(options, field):
    with pytest.raises(InvalidTypeError, match=rf"^randomize Options\.{field}: "):
        randomize.Options(**options)


@pytest.mark.parametrize("options, field", [
    ({"mass": (0.8, 1.2), "bodies": ["nope"]}, "bodies"),
    ({"mass": (0.8, 1.2), "bodies": [7]}, "bodies"),
    ({"mass": (0.8, 1.2), "bodies": ["ball", "ball"]}, "bodies"),
    ({"friction": (0, 0.1), "groups": np.zeros(3, np.int32)}, "groups"),
    ({"friction": (0, 0.1), "groups": np.array([0, -1])}, "groups"),
    # At most one group per geom: a label of 2**32 would wrap to group 0, and 10**6 would size the table by it.
    ({"friction": (0, 0.1), "groups": np.array([0, 2**32], np.uint64)}, "groups"),
    ({"friction": (0, 0.1), "groups": np.array([0, 10**6])}, "groups"),
    ({"friction": (0, 0.1), "groups": np.array([0, 2])}, "groups"),
])
def test_bad_options_are_refused_at_attach(options, field):
    sim = ns.Sim(BALL, NENV, "cpu", np.float64)
    with pytest.raises(OptionsError, match=rf"^randomize Options\.{field}: "):
        sim.attach(randomize.Options(**options))
    with pytest.raises(NotAttachedError):
        sim.solver("randomize")


@pytest.mark.parametrize("options, field", [
    ({"mass": (0.8, 1.2), "bodies": 1.5}, "bodies"),
    ({"mass": (0.8, 1.2), "bodies": np.float64(1.5)}, "bodies"),
    ({"mass": (0.8, 1.2), "bodies": [1.5]}, "bodies"),
    ({"friction": (0, 0.1), "groups": np.array([0.0, 1.0])}, "groups"),
])
def test_options_of_the_wrong_type_are_refused_at_attach(options, field):
    sim = ns.Sim(BALL, NENV, "cpu", np.float64)
    with pytest.raises(InvalidTypeError, match=rf"^randomize Options\.{field}: "):
        sim.attach(randomize.Options(**options))
    with pytest.raises(NotAttachedError):
        sim.solver("randomize")


def test_one_body_id_as_a_zero_dimensional_array_is_accepted():
    sim = _sim(bodies=np.array(1))
    assert sim.solver("randomize").read("body_mass")["body_mass"].shape[0] == NENV


@pytest.mark.parametrize("options", [{"com": (1e19, 1e20)}, {"shape": (1e19, 1e20)}])
def test_ranges_that_overflow_in_the_sim_dtype_are_refused_at_attach(options):
    # Finite in float32, but the drawn inertia (offset or scale squared) is not.
    sim = ns.Sim(BALL, NENV, "cpu", np.float32)
    with pytest.raises(OptionsError, match=r"^randomize Options\.(com|shape): .*float32"):
        sim.attach(randomize.Options(**options))


def test_a_draw_with_a_bad_row_writes_nothing(monkeypatch):
    sim = _sim(shape=(0.9, 1.1))
    solver = sim.solver("randomize")
    before = solver.read()
    real = randomize._packed_draw

    def one_bad_row(config, ids, episodes):
        packed = real(config, ids, episodes)
        packed["randomize_bad"] = packed["randomize_bad"].copy()
        packed["randomize_bad"][0] = True
        return packed

    monkeypatch.setattr(randomize, "_packed_draw", one_bad_row)
    with pytest.raises(InvalidArgumentError, match=r"env_ids \[1\]"):
        solver.draw([1, 3])
    _same(solver.read(), before)


def test_groups_draw_separately():
    sim = _sim(mass=None, friction=(-0.2, 0.2), groups=np.array([0, 1]))
    friction = sim.solver("randomize").read("geom_friction")["geom_friction"]
    assert not np.array_equal(friction[:, 0, 0], friction[:, 1, 0])
    shared = _sim(mass=None, friction=(-0.2, 0.2)).solver("randomize").read("geom_friction")["geom_friction"]
    np.testing.assert_array_equal(shared[:, 0, 0], shared[:, 1, 0])


@pytest.mark.simulator
def test_a_step_on_the_simulator_matches_the_cpu():
    options = {"mass": (0.8, 1.2), "friction": (0.0, 0.125), "seed": 4}
    cpu = _sim(device="cpu", dtype=np.float32, **options)
    simulator = _sim(device="simulator", dtype=np.float32, **options)
    for sim in (cpu, simulator):
        sim.reset([1, 2])
        positions = np.full((NENV, 1), 0.1171875, np.float32)
        positions[::3] = 0.25
        sim.write(qpos=positions, qvel=np.full_like(positions, -0.25))
        sim.step(2)
    _same(simulator.solver("randomize").read(*STATE), cpu.solver("randomize").read(*STATE), STATE)
    for name in ("qpos", "qvel"):
        np.testing.assert_allclose(simulator.read(name)[name], cpu.read(name)[name], rtol=1e-4, atol=1e-5)

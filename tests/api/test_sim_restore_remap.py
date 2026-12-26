"""Sim.restore(remap=True) and Sim.set_state(remap=True) into a model whose named elements were re-ordered."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidTypeError, StateError

MODEL = """
<mujoco>
  <option timestep="{timestep}"/>
  <worldbody>
    {bodies}
  </worldbody>
  <actuator>{motors}</actuator>
</mujoco>
"""
BODIES = {
    "left": '<body name="left" pos="0 0 1"><joint name="swing" type="hinge" axis="0 1 0" damping="0.05"/>'
            '<geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1" contype="0" conaffinity="0"/>'
            '</body>',
    "right": '<body name="right" pos="1 0 0"><joint name="slide" type="slide" axis="1 0 0" damping="0.1"/>'
             '<geom type="box" size="0.1 0.1 0.1" mass="2" contype="0" conaffinity="0"/></body>',
    "free": '<body name="free" pos="0 1 1"><freejoint name="loose"/>'
            '<geom type="sphere" size="0.1" mass="1" contype="0" conaffinity="0"/></body>',
}
MOTORS = {"swing": '<motor name="turn" joint="swing"/>', "slide": '<motor name="push" joint="slide"/>'}

ORDER = ("left", "right", "free")
REORDERED = ("free", "right", "left")
STATE = ("qpos", "qvel", "ctrl", "time")
NENV = 3


def _model(order=ORDER, motors=("swing", "slide"), timestep=0.01, renamed=False):
    xml = MODEL.format(timestep=timestep, bodies="".join(BODIES[name] for name in order),
                       motors="".join(MOTORS[name] for name in motors))
    if renamed:
        xml = xml.replace('name="slide"', 'name="glide"').replace('joint="slide"', 'joint="glide"')
    return xml


def _sim(order=ORDER, motors=("swing", "slide"), device="cpu", **kwargs):
    return ns.Sim(_model(order, motors, **kwargs), nenv=NENV, device=device)


def _moving(sim):
    """Give every row its own state and take a few steps."""
    nq, nv, nu = sim.mjmodel.nq, sim.mjmodel.nv, sim.mjmodel.nu
    qpos = np.tile(sim.mjmodel.qpos0, (NENV, 1)).astype(sim.dtype)
    qpos += (np.arange(NENV * nq).reshape(NENV, nq) / 64).astype(sim.dtype)
    sim.write(qpos=qpos, qvel=(np.arange(NENV * nv).reshape(NENV, nv) / 16).astype(sim.dtype),
              ctrl=(np.arange(NENV * nu).reshape(NENV, nu) / 8).astype(sim.dtype))
    sim.step(5)
    return sim


def _columns(sim, axis):
    """``{element name: column indices}`` of the qpos (``axis="qpos"``) or dof (``"dof"``) axis per joint."""
    model = sim.mjmodel
    names = sim.names("joint")
    sizes = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}
    result = {}
    for joint, name in enumerate(names):
        start = model.jnt_qposadr[joint] if axis == "qpos" else model.jnt_dofadr[joint]
        size = sizes[int(model.jnt_type[joint])][0 if axis == "qpos" else 1]
        result[name] = np.arange(start, start + size)
    return result


def _by_name(sim, state):
    """The state rearranged by joint and actuator name, so two layouts can be compared."""
    qpos, dof = _columns(sim, "qpos"), _columns(sim, "dof")
    motors = sim.names("actuator")
    return {
        **{f"qpos.{name}": state["qpos"][:, columns] for name, columns in qpos.items()},
        **{f"qvel.{name}": state["qvel"][:, columns] for name, columns in dof.items()},
        **{f"ctrl.{name}": state["ctrl"][:, [index]] for index, name in enumerate(motors)},
        "time": state["time"],
    }


def _assert_same(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


@pytest.fixture
def saved(tmp_path):
    source = _moving(_sim())
    path = tmp_path / "state.bin"
    source.save(path)
    return source, path, _by_name(source, source.read(*STATE))


def test_restore_with_remap_puts_every_element_back_by_name(saved):
    _, path, expected = saved
    target = _sim(REORDERED, ("slide", "swing"))
    target.restore(path, remap=True)
    _assert_same(_by_name(target, target.read(*STATE)), expected)


def test_set_state_with_remap_puts_every_element_back_by_name(saved):
    source, _, expected = saved
    target = _sim(REORDERED, ("slide", "swing"))
    target.set_state(source.get_state(), remap=True)
    _assert_same(_by_name(target, target.read(*STATE)), expected)


def test_a_remapped_restore_steps_like_the_source(saved):
    source, path, _ = saved
    target = _sim(REORDERED, ("slide", "swing"))
    target.restore(path, remap=True)
    source.step(10)
    target.step(10)
    first, second = _by_name(source, source.read(*STATE)), _by_name(target, target.read(*STATE))
    for name in first:
        np.testing.assert_allclose(second[name], first[name], rtol=1e-5, atol=1e-6, err_msg=name)


def test_without_remap_a_reordered_model_is_refused(saved):
    _, path, _ = saved
    target = _moving(_sim(REORDERED, ("slide", "swing")))
    before = target.read(*STATE)
    with pytest.raises(StateError, match="same model") as info:
        target.restore(path)
    assert isinstance(info.value, ValueError)
    _assert_same(target.read(*STATE), before)


def test_remap_on_an_unchanged_model_is_a_plain_restore(saved):
    _, path, _ = saved
    plain, remapped = _sim(), _sim()
    plain.restore(path)
    remapped.restore(path, remap=True)
    _assert_same(remapped.read(*STATE, "qacc_warmstart"), plain.read(*STATE, "qacc_warmstart"))


def test_remap_with_labels_and_selected(tmp_path):
    source = _moving(_sim())
    path = tmp_path / "state.bin"
    source.save(path, labels=[30, 31, 32])
    expected = _by_name(source, source.read(*STATE))
    target = _moving(_sim(REORDERED, ("slide", "swing")))
    before = _by_name(target, target.read(*STATE))
    target.restore(path, labels=[32, 31, 30], selected=np.array([True, False, True]), remap=True)
    after = _by_name(target, target.read(*STATE))
    for name in expected:
        np.testing.assert_array_equal(after[name][[0, 2]], expected[name][[2, 0]], strict=True, err_msg=name)
        np.testing.assert_array_equal(after[name][1], before[name][1], strict=True, err_msg=name)


def test_a_model_that_differs_only_in_physics_parameters_restores(saved):
    _, path, expected = saved
    target = _sim(timestep=0.02)
    with pytest.raises(StateError):
        target.restore(path)
    target.restore(path, remap=True)
    _assert_same(_by_name(target, target.read(*STATE)), expected)


def test_a_renamed_element_is_refused_and_changes_nothing(saved):
    _, path, _ = saved
    target = _moving(_sim(renamed=True))
    before = target.read(*STATE)
    with pytest.raises(StateError, match="remap=True needs") as info:
        target.restore(path, remap=True)
    assert isinstance(info.value, ValueError)
    _assert_same(target.read(*STATE), before)


def test_a_missing_element_is_refused(saved):
    _, path, _ = saved
    target = _sim(("left", "right"))
    with pytest.raises(StateError, match="remap=True needs"):
        target.restore(path, remap=True)


@pytest.mark.parametrize("remap", ["yes", 1, None])
def test_remap_must_be_a_bool(saved, remap):
    _, path, _ = saved
    target = _sim(REORDERED, ("slide", "swing"))
    with pytest.raises(InvalidTypeError, match="remap") as info:
        target.restore(path, remap=remap)
    assert isinstance(info.value, TypeError)
    with pytest.raises(InvalidTypeError, match="remap"):
        target.set_state(_sim().get_state(), remap=remap)


@pytest.mark.simulator
def test_remap_on_the_simulator(tmp_path):
    source = _moving(_sim(device="simulator"))
    path = tmp_path / "state.bin"
    source.save(path)
    expected = _by_name(source, source.read(*STATE))
    target = _sim(REORDERED, ("slide", "swing"), device="simulator")
    target.restore(path, remap=True)
    _assert_same(_by_name(target, target.read(*STATE)), expected)

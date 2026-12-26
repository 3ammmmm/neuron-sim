from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.integrators.integrate_euler import reference as euler
from neuron_sim.rigid.integrators.integrate_implicit import reference as implicit
from neuron_sim.types import DisableBit
from tests.support import compiled

DRIVES = {
    "s": '<motor joint="slide"/>',
    "i": '<general joint="slide" dyntype="integrator"/>',
    "f": '<general joint="slide" dyntype="filter" dynprm=".25" group="3"/>',
    "e": '<general joint="slide" dyntype="filterexact" dynprm=".125" actearly="true"/>',
    "c": '<general joint="slide" dyntype="integrator" ctrllimited="true" ctrlrange="-.25 .25"/>',
    "m": '<general joint="slide" dyntype="muscle" dynprm=".01 .04 0"/>',
}


def _frame(order, mode, count, variant):
    drives = "".join(DRIVES[key] for key in order)
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco>
        <option integrator="{mode}" timestep="0.00390625"/>
        <worldbody><body><joint name="slide" type="slide"/><geom size=".05" mass="1"/></body></worldbody>
        <actuator>{drives}</actuator></mujoco>""")
    if variant == "permuted":
        owners = np.flatnonzero(mjm.actuator_actnum)
        mjm.actuator_actadr[owners] = np.roll(mjm.actuator_actadr[owners], 1)
    if variant == "group":
        mjm.opt.disableactuator = 1 << 3
    if variant == "off":
        mjm.opt.disableflags |= int(DisableBit.ACTUATION)
    model = loader.put_model(mjm).cast(np.float32)
    np.testing.assert_array_equal(model.actuator_actadr, mjm.actuator_actadr)
    np.testing.assert_array_equal(model.actuator_actnum, mjm.actuator_actnum)
    assert model.opt.disableactuator == mjm.opt.disableactuator
    states = []
    for env in range(count):
        state = mujoco.MjData(mjm)
        state.ctrl[:] = ((env * 17 + np.arange(mjm.nu) * 71) % 509 - 254) / 256
        state.act[:] = ((env * 7 + np.arange(mjm.na) * 43) % 251 + 1) / 256
        state.act_dot[:] = -100 - env - np.arange(mjm.na)
        mujoco.mj_forward(mjm, state)
        states.append(state)
    frame = loader.put_data(mjm, states, model, np.float32)
    stale = -100 - np.arange(count)[:, None] - np.arange(mjm.na)
    reference = np.array([state.act_dot for state in states], dtype=np.float32)
    return model, frame.replace(act_dot=stale.astype(np.float32)), reference


def _execute(level, kernel, args, folder):
    from tests.support import kernel_contract_checks as _testing

    if level == "nki":
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    else:
        compiler = compiled.fresh()
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    return dict(zip(kernel.output_names, outputs, strict=True))


@pytest.mark.parametrize("level", [pytest.param("nki", marks=pytest.mark.simulator),
                                   pytest.param("trn2", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("order,mode,count,group,variant", [
    ("sifsci", "Euler", 1, 1, "mixed"),
    ("sfisei", "implicitfast", 7, 1, "permuted"),
    ("esifsi", "Euler", 129, 1, "permuted"),
    ("fsicf", "implicitfast", 257, 2, "group"),
    ("isfse", "Euler", 13, 4, "group"),
    ("ss", "implicitfast", 9, 1, "stateless"),
    ("", "Euler", 3, 1, "empty"),
    ("fsi", "implicitfast", 5, 1, "off"),
    ("smmsif", "Euler", 11, 1, "muscle"),
])
def test_handoff(level, order, mode, count, group, variant, tmp_path):
    from neuron_sim.actuation.core import resident_act_derivative_pack as pack
    from neuron_sim.actuation.core.actuation import kernel as original
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from tests.support import kernel_contract_checks as _testing

    model, data, reference = _frame(order, mode, count, variant)
    producer = pack.build(model, group)
    assert producer is pack.build(model, group)
    consumer, numpy_ref = (integrate_euler, euler) if mode == "Euler" else (integrate_implicit, implicit)
    integrator = consumer.build(model, group)
    expected = actuation.run(model, data)
    advanced = numpy_ref.run(model, expected)
    assert ("act_dot" in producer.input_names) == (variant == "off")
    assert ("act_dot" in producer.output_names) == ("act_dot" in integrator.input_names) == bool(model.na)
    physical = 128 * group
    batches = range((count + physical - 1) // physical)
    for batch, inputs, previous in zip(batches, producer.batches(data), integrator.batches(data), strict=True):
        indices = batch * physical + np.arange(physical)
        indices[indices >= count] = 0
        actual = _execute(level, producer, inputs, tmp_path / f"produce{batch}")
        want = {name: getattr(expected, name)[indices] for name in producer.output_names}
        flat = {name: array.reshape(physical, -1) for name, array in actual.items()}
        _testing.assert_kernel_fields("actuation", "*", flat, want)
        entry = dict(zip(integrator.input_names, previous, strict=True))
        entry.update({name: value for name, value in actual.items() if name in entry})
        if model.na:
            derivative = entry["act_dot"]
            assert derivative.shape == (128, group, model.na)
            assert derivative is actual["act_dot"]
            if variant == "muscle":
                _testing.assert_kernel_fields("actuation", "*", flat, {"act_dot": reference[indices]})
                source = original.build(model, group)
                assert source.input_names == producer.input_names
                raw = _execute(level, source, inputs, tmp_path / f"original{batch}")
                np.testing.assert_array_equal(derivative.view(np.uint32), raw["act_dot"].view(np.uint32))
            else:
                np.testing.assert_array_equal(derivative.view(np.uint32).reshape(physical, -1),
                                              reference[indices].view(np.uint32))
        result = _execute(level, integrator, tuple(entry.values()), tmp_path / f"consume{batch}")
        if model.na:
            _testing.assert_kernel_fields(integrator.segment, "*", {"act": result["act"].reshape(physical, -1)},
                                          {"act": advanced.act[indices]})
        else:
            assert "act" not in result
            np.testing.assert_array_equal(result["time"].ravel(), advanced.time[indices])

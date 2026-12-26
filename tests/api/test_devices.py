"""Public device names: cpu, simulator and trainium, their aliases, and the errors for wrong ones."""

import inspect

import numpy as np
import pytest

from neuron_sim.errors import DeviceError, Error, InvalidTypeError
from neuron_sim.sim import DEVICE_LABELS, DEVICES, Sim, device_code, device_label

XML = """
<mujoco>
  <worldbody>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom size=".1"/>
    </body>
    <body name="pendulum" pos="1 0 1">
      <joint name="swing" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".03"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("device", ["cpu", "reference", "twin", "CPU", "Reference"])
def test_cpu_names(device):
    sim = Sim(XML, device=device)
    assert sim.device == "cpu"


@pytest.mark.parametrize("device", [
    pytest.param("simulator", marks=pytest.mark.simulator),
    pytest.param("sim", marks=pytest.mark.simulator),
    pytest.param("Simulator", marks=pytest.mark.simulator),
])
def test_simulator_names(device):
    sim = Sim(XML, device=device)
    assert sim.device == "simulator"


@pytest.mark.chip
@pytest.mark.parametrize("device", ["trainium", "trn"])
def test_trainium_names(device):
    sim = Sim(XML, nenv=2, device=device)
    assert sim.device == "trainium"
    assert sim.nenv == 2
    sim.step()
    assert sim.read("qpos")["qpos"].shape == (2, 8)


@pytest.mark.parametrize("device", ["trainium", "trn", "TRAINIUM"])
def test_trainium_needs_float32(device):
    with pytest.raises(InvalidTypeError) as caught:
        Sim(XML, device=device, dtype=np.float64)
    assert isinstance(caught.value, TypeError)
    assert "trainium" in str(caught.value)
    assert "float32" in str(caught.value)


@pytest.mark.parametrize("device", ["simulator", "sim"])
def test_simulator_needs_float32(device):
    with pytest.raises(InvalidTypeError, match='device "simulator" requires float32'):
        Sim(XML, device=device, dtype=np.float64)


def test_cpu_allows_float64():
    sim = Sim(XML, device="cpu", dtype=np.float64)
    assert sim.dtype == np.dtype(np.float64)


@pytest.mark.parametrize("device", ["gpu", "cuda", "", "trainium2", None, 0])
def test_unknown_device(device):
    with pytest.raises(DeviceError) as caught:
        Sim(XML, device=device)
    error = caught.value
    assert isinstance(error, ValueError)
    assert isinstance(error, Error)
    text = str(error)
    assert text.startswith("Unknown device")
    for name in ("'cpu'", "'simulator'", "'trainium'"):
        assert name in text
    assert "twin" not in text


def test_device_code_table():
    for name, code in DEVICES.items():
        assert device_code(name) == code
        assert device_code(name.upper()) == code
    assert device_code("cpu") == device_code("reference") == device_code("twin") == "reference"
    assert device_code("simulator") == device_code("sim")
    assert device_code("trainium") == device_code("trn")
    assert len({device_code("cpu"), device_code("simulator"), device_code("trainium")}) == 3
    with pytest.raises(DeviceError, match="Unknown device 'tpu'"):
        device_code("tpu")


def test_device_label_table():
    assert device_label(device_code("cpu")) == "cpu"
    assert device_label(device_code("simulator")) == "simulator"
    assert device_label(device_code("trainium")) == "trainium"
    assert set(DEVICE_LABELS.values()) == {"cpu", "simulator", "trainium"}
    assert set(DEVICE_LABELS) == set(DEVICES.values())
    assert device_label("other") == "other"


def test_tables_are_read_only():
    with pytest.raises(TypeError):
        DEVICES["gpu"] = "reference"
    with pytest.raises(TypeError):
        DEVICE_LABELS["gpu"] = "gpu"


def test_default_device_is_cpu():
    parameter = inspect.signature(Sim).parameters["device"]
    assert parameter.default == "cpu"
    assert Sim(XML).device == "cpu"


def test_new_and_old_cpu_names_give_the_same_results():
    sims = [Sim(XML, nenv=2, device=device) for device in ("cpu", "twin", "reference")]
    for sim in sims:
        sim.step(5)
    first = sims[0].read("qpos", "qvel")
    for sim in sims[1:]:
        state = sim.read("qpos", "qvel")
        for name, value in first.items():
            np.testing.assert_array_equal(state[name], value, strict=True)


# ------------------------------------------------------------------------------------------------ one table

def test_sim_names_come_from_the_runtime_table():
    from neuron_sim.runtime import device_names

    for name, code in device_names.ALIASES.items():
        assert DEVICES[name] == code
    for code in device_names.CODES:
        assert DEVICES[code] == code
    assert dict(DEVICE_LABELS) == device_names.LONG_NAMES


# ------------------------------------------------------------------------------------------------ the old name

def test_old_cpu_name_is_an_input_alias_only():
    """'twin', the older name of the reference device, is still accepted but never produced or shown."""
    from neuron_sim.runtime import device_names

    assert device_names.canonical("cpu") == device_names.canonical("twin") == "reference"
    assert device_names.canonical("reference") == "reference"
    assert device_names.CODES == ("reference", "sim", "trn")
    assert "twin" not in device_names.CODES
    assert "twin" not in device_names.LONG_NAMES
    assert "twin" not in device_names.LONG_NAMES.values()
    assert "twin" not in DEVICE_LABELS
    assert "twin" not in device_names.EXPECTED
    assert Sim(XML, device="twin").device == "cpu"
    assert Sim(XML, device="twin")._device == "reference"


def test_docstrings_use_public_device_names():
    public = [(name, member) for name, member in vars(Sim).items() if not name.startswith("_")]
    for name, member in [("Sim", Sim), *public]:
        target = member.fget if isinstance(member, property) else member
        text = getattr(target, "__doc__", None) or ""
        assert "twin" not in text, name


@pytest.mark.parametrize("device,code", [("cpu", "reference"), ("CPU", "reference"), ("reference", "reference"),
                                         ("twin", "reference"), ("Simulator", "sim"), ("sim", "sim"),
                                         ("trainium", "trn"), ("TRN", "trn")])
def test_every_entry_point_reads_the_public_names(device, code):
    from neuron_sim.ops import registry
    from neuron_sim.runtime import device_names, launcher

    assert device_names.canonical(device) == code
    assert registry._internal(device) == code
    assert launcher._device(device) == code


@pytest.mark.parametrize("device", ["gpu", "tpu", "", None])
def test_operator_and_launcher_errors_use_the_public_names(device):
    from neuron_sim.ops import registry
    from neuron_sim.runtime import launcher

    for call in (registry._internal, launcher._device):
        with pytest.raises(ValueError) as caught:
            call(device)
        text = str(caught.value)
        for name in ("'cpu'", "'simulator'", "'trainium'"):
            assert name in text
        assert "twin" not in text

"""Device names in ``ns.ops``: the public names and aliases map to the three devices; anything else raises
``ns.errors.DeviceError``, which is also a ValueError. The name is checked before any role is imported, so no
toolchain and no device are needed.
"""

import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.ops import registry

OPERATOR = 'dynamics_query'


@pytest.mark.parametrize(('name', 'code'), [
    ('cpu', 'reference'), ('reference', 'reference'), ('CPU', 'reference'),
    ('simulator', 'sim'), ('sim', 'sim'), ('trainium', 'trn'), ('trn', 'trn'),
])
def test_device_names(name, code):
    assert registry._internal(name) == code


@pytest.mark.parametrize('device', ['gpu', 'cuda', '', None, 3])
def test_unknown_device_is_a_device_error(device):
    with pytest.raises(ns.errors.DeviceError, match='device must be') as info:
        registry._internal(device)
    assert isinstance(info.value, ValueError)
    assert isinstance(info.value, ns.errors.Error)


def test_run_unknown_device():
    with pytest.raises(ns.errors.DeviceError, match="not 'gpu'") as info:
        ops.run(OPERATOR, device='gpu')
    assert isinstance(info.value, ValueError)


def test_signature_unknown_device():
    with pytest.raises(ns.errors.DeviceError, match="not 'gpu'") as info:
        ops.signature(OPERATOR, 'gpu')
    assert isinstance(info.value, ValueError)


def test_device_entry_and_launch_unknown_device():
    with pytest.raises(ns.errors.DeviceError):
        ops.device_entry(OPERATOR, device='gpu')
    with pytest.raises(ns.errors.DeviceError):
        ops.launch(object(), device='gpu')

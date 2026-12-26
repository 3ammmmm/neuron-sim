from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from tests.solver.postconstraint.test_postconstraint_contact_wrench import FIELDS, SEGMENT, check_c, export

pytestmark = pytest.mark.chip


def chip(model, kernel, data):
    from neuron_sim.runtime import device as _device

    state = _device.DeviceData(data.nenv, np.float32, {}, {}, {})
    for name in kernel.reads:
        state.tensors[name] = []
    for batch in kernel.batches(data):
        for name, array in zip(kernel.reads, batch, strict=True):
            state.tensors[name].append(_device._upload_batch(array, name, None))
    state.fields['cfrc_ext'] = ((model.nbody, 6), np.dtype(np.float32))
    state.tensors['cfrc_ext'] = [None] * ((data.nenv + 127) // 128)
    launches = []
    _device._launch(model, state, kernel, launches)
    assert [item['nenv'] for item in launches] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    assert all(item['executed'] == 'chip' and item['kernel'] == kernel.segment for item in launches)
    actual = _device.read_field(state, 'cfrc_ext')
    assert np.isfinite(actual).all()
    return actual, launches


def compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(SEGMENT, '*', {'cfrc_ext': actual}, {'cfrc_ext': expected})


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    return export(tmp_path_factory.mktemp('contact-body-wrench') / 'packet')


@pytest.mark.parametrize('nenv', [1, 128, 129])
def test_body_wrench(frozen, nenv):
    """cfrc_ext from contact forces on the chip against the numpy reference and MuJoCo C, one launch per 128 rows."""
    from neuron_sim.contact.core import contact_body_wrench

    folder, numpy_ref, reference = frozen
    model = put_model(mujoco.MjModel.from_binary_path(str(folder / 'model.mjb')))
    kernel = contact_body_wrench.build(model)
    assert kernel.reads == FIELDS
    with np.load(folder / 'inputs.npz', allow_pickle=False) as packet:
        data = SimpleNamespace(nenv=nenv, **{name: packet[name][:nenv] for name in FIELDS})
    actual, launches = chip(model, kernel, data)
    assert len(launches) == (nenv + 127) // 128
    compare(actual, numpy_ref[:nenv])
    check_c(actual, reference[:nenv], None)

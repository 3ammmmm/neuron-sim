"""Height-field sphere contacts: the kernel in the NKI simulator and as a trn2 compiled program against the reference.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.narrowphase_hfield_sphere import reference as numpy_ref
from neuron_sim.contact.hfield.narrowphase_hfield_sphere import static
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.static import BINDING
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.support import compiled

SEGMENT = static.BINDING.segment
MODEL = 'quadruped'


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(BINDING.segment, 'quadruped') > 0


def _compare(outputs, expected):
    from tests.support import kernel_contract_checks as _testing

    reference = {name: getattr(expected, name) for name in static.BINDING.writes}
    _testing.assert_kernel_fields(SEGMENT, MODEL, outputs, reference)
    return {name: float(np.max(np.abs(outputs[name] - value))) for name, value in reference.items()}


@pytest.mark.simulator
def test_binding():
    from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(128, 1), (256, 4)])
def test_fields(nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, MODEL, nenv, group, 42)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, MODEL)


@pytest.mark.simulator
def test_windows():
    from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, MODEL, 7, 0)
    data.geom_xpos[:, 1:] = (0., 0., 1.)
    data.geom_xpos[:, 1] = [(0., 0., .001), (.07204, .08368, .003), (20.11, 20.005, 0.),
                            (20.2, 20., 0.), (.01, .02, -.07), (20.099, 19.999, 0.), (-20.1, -20., -.01)]
    data.cand_dist[:] = -.5
    data.cand_pos[:] = 23.
    data.cand_frame[:] = 17.
    data.pair_hit[1::2] = True
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    np.testing.assert_array_equal(actual.ncon, [2, 6, 2, 0, 2, 2, 2])
    np.testing.assert_array_equal(actual.contact_cand[1, :8], [0, 1, 2, -1, -1, 5, 6, 7])
    assert np.all(actual.cand_dist[5, 2:] == CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(actual.pair_hit, data.pair_hit)
    _compare({name: getattr(actual, name) for name in kernel.BINDING.writes}, expected)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity(SEGMENT, MODEL, group) > 0
    with pytest.raises(_conv.CapacityError):
        _testing.check_capacity(SEGMENT, MODEL, 64)


@pytest.mark.simulator
def test_large_window():
    from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel
    from neuron_sim.runtime import conv as _conv

    source = mujoco.MjModel.from_xml_string('''<mujoco>
      <asset><hfield name="hill" size="1 1 .2 .1" nrow="8" ncol="8"/></asset>
      <worldbody><geom type="hfield" hfield="hill"/><body><freejoint/><geom size="1"/></body></worldbody>
    </mujoco>''')
    with pytest.raises(_conv.CapacityError, match='mjMAXCONPAIR'):
        kernel.build(loader.put_model(source))


@pytest.mark.simulator
def test_wide_field():
    """A row wider than one matrix-engine product (512 columns) is split into column chunks."""
    from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel
    from tests.support import fixtures as testing
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string('''<mujoco>
      <asset><hfield name="hill" size="30 1 .2 .1" nrow="3" ncol="601"/></asset>
      <worldbody><geom type="hfield" hfield="hill"/><body><freejoint/><geom size=".04"/></body></worldbody>
    </mujoco>''')
    source.hfield_data[:] = np.tile(np.linspace(0., 1., 601), 3)
    state = testing.staged(source, testing.states(source, 4, 0), *static.STAGES)
    model = loader.put_model(source)
    data = loader.put_data(source, state, model, np.float32)
    # Columns past 512, on both sides of the chunk edge near column 512 (x = 21.2), mid field, and in the air.
    data.geom_xpos[:, 1] = [(25.03, .1, .2), (21.17, -.4, .18), (-1., 0., .11), (5., 0., 1.)]
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    assert np.all(actual.ncon[:3] > 0) and actual.ncon[3] == 0
    _compare({name: getattr(actual, name) for name in kernel.BINDING.writes}, expected)


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_outputs(tmp_path):
    from neuron_sim.contact.hfield.narrowphase_hfield_sphere import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, MODEL, 128, 0)
    built = kernel.build(model)
    expected = numpy_ref.run(model, data)
    simulated = built.simulate(data)
    _compare({name: getattr(simulated, name) for name in built.writes}, expected)
    compile_trn2 = compiled.namespace()['compile_trn2']
    neff, outputs = compile_trn2(built.function, *next(built.batches(data)), artifacts_dir=str(tmp_path),
                                 simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    result = {key: value.reshape(getattr(expected, key).shape)
              for key, value in zip(built.output_names, outputs, strict=True)}
    _compare(result, expected)

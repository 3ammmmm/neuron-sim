"""Post-solve accelerations and wrenches checked against the reference, simulated and compiled.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING
from neuron_sim.solver.postconstraint.rne_postconstraint import reference as numpy_ref

MODELS = ('humanoid', 'constraints', 'boxstack')
SEGMENT = BINDING.segment


@pytest.mark.simulator
def test_binding():
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel

    assert kernel.BINDING is numpy_ref.BINDING is BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, group, 110)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_program(name, tmp_path):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.compiled import fresh

    compiler = fresh()
    model, data = _testing.fixture(SEGMENT, name, 7, 110)
    program = kernel.build(model)
    neff, outputs = compiler.compile_trn2(program.function, *next(program.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    got = {field: value[:7, 0] for field, value in zip(BINDING.writes, outputs, strict=True)}
    expected = numpy_ref.run(model, data)
    _testing.assert_kernel_fields(SEGMENT, name, got, {field: getattr(expected, field) for field in got})


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['pendula', 'actuator', 'tendon', 'sensor'])
def test_other_layouts(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, 7, 1, 110)


def _compare(name, model, data):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model).simulate(data)
    got = {field: getattr(actual, field) for field in BINDING.writes}
    _testing.assert_kernel_fields(SEGMENT, name, got, {field: getattr(expected, field) for field in got})
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_full_and_empty_slots(name):
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 4, 110)
    contact = make_contact_layout(model)
    layout = make_constraint_layout(model)
    candidates = np.concatenate(list(contact.uncapped_candidates.values()))
    assert len(candidates) == contact.ncon_max
    pair_ids = np.full(contact.ncand, -1)
    for entries in contact.candidates.values():
        for pair, start, width in entries:
            pair_ids[start:start + width] = pair
    assert np.all(pair_ids >= 0)
    data.contact_cand[:] = candidates
    data.contact_geom[:] = contact.pair_geom[pair_ids[candidates]]
    data.contact_geom[0, ::2] = data.contact_geom[0, ::2, ::-1].copy()
    data.contact_frame[:] = np.eye(3)
    data.contact_pos[:] = (.125, -.25, .5)
    data.contact_friction[:] = .5
    data.contact_adhesion[:] = .25
    data.efc_force[:] = np.arange(layout.nefc_max) % 7 + 1
    data.efc_active[:] = True
    data.contact_cand[1] = -1
    data.contact_geom[2] = -1
    data.efc_active[3, layout.contact_efc_address] = False
    data.efc_active[:, :layout.ne] = False
    data.xfrc_applied[:] = 0
    for field in BINDING.writes:
        getattr(data, field).fill(np.nan)
    actual = _compare(name, model, data)
    assert np.any(actual.cfrc_ext[0])
    np.testing.assert_array_equal(actual.cfrc_ext[1:], 0.)


@pytest.mark.simulator
def test_current_pose_and_applied_force():
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, 'constraints', 7, 110)
    layout = make_constraint_layout(model)
    data.efc_active[:] = False
    data.efc_active[::2, :layout.ne] = True
    data.efc_force[:] = 2.
    data.xmat[..., 0, 0] += .25
    data.xfrc_applied[:, 1] = (1, 2, 3, 4, 5, 6)
    data.qacc[:] = .5
    _compare('constraints', model, data)

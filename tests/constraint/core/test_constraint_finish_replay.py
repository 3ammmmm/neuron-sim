"""Freeze pre-finish rows and independently staged C outputs in fixed-slot order."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.core.constraint_equality_joint import reference as constraint_equality_joint
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction
from neuron_sim.constraint.core.constraint_limit_joint import reference as constraint_limit_joint
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_constraint_assemble import _slide

INPUTS = ('qvel', 'efc_J', 'efc_pos', 'efc_margin', 'efc_pos_imp', 'efc_invweight',
          'efc_solref', 'efc_solimp', 'efc_active', 'efc_type', 'efc_id')
OUTPUTS = ('efc_D', 'efc_aref')


def freeze(path, dtype):
    mjm = _slide(.25, .5)
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.states(mjm, 4, seed=33)
    for source, position in zip(sources, (-1.125, 1.25, .00025, 0), strict=True):
        source.qpos[0] = position
    prepared = testing.staged(mjm, sources, 'mj_kinematics', 'mj_comPos', 'mj_tendon')
    rows = loader.put_data(mjm, prepared, model, dtype)
    for writer in (constraint_equality_joint, constraint_friction, constraint_limit_joint):
        rows = writer.run(model, rows)

    solved = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_referenceConstraint')
    reference = loader.put_data(mjm, solved, model, np.float64)
    np.testing.assert_array_equal(reference.efc_active.sum(axis=1), [state.nefc for state in solved])
    for name in ('efc_active', 'efc_type', 'efc_id'):
        np.testing.assert_array_equal(getattr(rows, name), getattr(reference, name))
    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    np.savez(path, mjb=mjb, **{name: getattr(rows, name) for name in INPUTS},
             **{name: getattr(reference, name) for name in OUTPUTS})


def rebuild(path):
    """Return (model, pre-finish data, C reference) from a packet alone."""
    with np.load(path, allow_pickle=False) as packet:
        mjm = mujoco.MjModel.from_binary_path('slide.mjb', assets={'slide.mjb': packet['mjb'].tobytes()})
        inputs = {name: packet[name] for name in INPUTS}
        reference = {name: packet[name] for name in OUTPUTS}
    dtype = inputs['qvel'].dtype
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, len(inputs['qvel']), dtype).replace(**inputs)
    return model, data, reference


@pytest.fixture(scope='module', params=(np.float32, np.float64))
def packet(tmp_path_factory, request):
    path = tmp_path_factory.mktemp('constraint_finish') / 'rows.npz'
    freeze(path, request.param)
    return path


def check(result, reference, active):
    testing.assert_fields({name: getattr(result, name)[active] for name in OUTPUTS},
                          {name: value[active] for name, value in reference.items()},
                          'constraint_assemble', dtype=result.dtype)


def test_finish_replay(packet):
    model, data, reference = rebuild(packet)
    result = constraint_assemble.finish(model, data)
    active = data.efc_active
    assert np.any(active[0] != active[1]) and np.any(~active)
    for name in OUTPUTS:
        common = active[0] & active[2]
        assert np.any(reference[name][0, common] != reference[name][2, common])
    check(result, reference, active)
    np.testing.assert_array_equal(result.efc_D[~active], 1 / data.dtype.type(1e-15))
    np.testing.assert_array_equal(result.efc_aref[~active], 0)


@pytest.mark.parametrize('field', OUTPUTS)
def test_reject_swapped_rows(packet, field):
    model, data, reference = rebuild(packet)
    result = constraint_assemble.finish(model, data)
    check(result, reference, data.efc_active)
    slots = []
    for kind in (ConstraintType.FRICTION_DOF, ConstraintType.FRICTION_TENDON):
        slot, = np.flatnonzero((data.efc_type[0] == kind) & data.efc_active[0])
        slots.append(slot)
    wrong = getattr(result, field).copy()
    wrong[0, slots] = wrong[0, slots[::-1]]
    with pytest.raises(AssertionError, match=f'^{field}: '):
        check(result.replace(**{field: wrong}), reference, data.efc_active)

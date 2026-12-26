"""Compare fixed slots against the complete C contact frame."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.contact.slots.test_contact_import_frame_behaviour import _model
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.contact.contact_import_env import _compare, _prepare

POSES = ((1.10, 1.14, 1.18), (1.10, 1.37, 1.18), (1.37, 1.14, 1.18),
         (1.10, 1.14, 1.37), (1.37, 1.37, 1.37), (2., 1.37, 1.18), (2., 2., 2.))


@dataclass
class Frame:
    source: mujoco.MjData
    slots: np.ndarray
    inputs: tuple
    expected: tuple


def _frames(monkeypatch, cone, dim, dtype):
    mjm = _model(cone, 1)
    mjm.pair_gap[:] = .125
    mjm.pair_dim[:] = dim
    mjm.body_pos[1:] = [[0, .1, 0], [0, 0, .1], [.1, 0, 0]]
    mjm, _, model, data = _prepare(monkeypatch, mjm, dtype)
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference.kernel_compare import metrics

    table = metrics.Tolerances.load()
    layout = make_contact_layout(model)
    constraint = make_constraint_layout(model)
    width = 10 if cone == 'pyramidal' else 6
    frames = []
    for pose in POSES:
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        records = mjref.contacts(mjm, source)
        forward, inverse = single_candidate_slot_map(layout, dim, records['geom'][None], [source.ncon])
        slots = forward[0]
        expected_slots = [mjm.geom(f'ball{slot}').id for slot in range(3)]
        np.testing.assert_array_equal(slots, [expected_slots.index(geom) for geom in records['geom'][:, 1]])
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(np.array(pose) < 2))
        candidates = np.where(inverse >= 0, np.arange(3, dtype=np.int32), -1)
        data, address = contact_import_frame(data.replace(contact_cand=candidates), [records], inverse,
                                             forward, layout.contact_dim)
        ids = np.arange(source.ncon)
        if source.ncon:
            _compare(source, data, address, slots, ids, 'narrowphase_sphere_sphere')
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
        match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                       table, data.dtype.name, dtype, params=True, replay=replay)
        for result in match.results:
            assert result.ok, result.line()
        assert match.count == np.count_nonzero(records['active'])

        geometry = np.zeros((3, 1), np.int32)
        geometry[slots] = 1
        indices = np.full((3, width), -1, np.int32)
        rows = np.full(constraint.nefc_max, np.nan, dtype)
        rows[:source.nefc] = source.efc_force
        data.efc_active.fill(False)
        data.efc_force.fill(np.nan)
        assert np.all(source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
        for record, slot in enumerate(slots):
            owned = np.flatnonzero(source.efc_id == record)
            assert bool(owned.size) == records['active'][record] == (pose[slot] != 1.37)
            assert address[0, slot] == (owned[0] if owned.size else -1)
            indices[slot, :owned.size] = owned
            fixed = constraint.contact_efc_address[slot] + np.arange(owned.size)
            data.efc_active[0, fixed] = True
            data.efc_force[0, fixed] = rows[owned]
        force = contact_force(model, data)[0]
        valid = (indices >= 0).astype(np.int32)
        normals = force[valid[:, 0] == 1, 0]
        assert np.all(normals > 0) and np.unique(normals).size == normals.size
        np.testing.assert_array_equal(force[valid[:, 0] == 0], 0)
        result = metrics.check_contact_force(mjm, source, force[slots], data.dtype.name, ids=ids)
        assert result.ok, result.line()
        if pose == POSES[1]:
            for neighbor in (0, 2):
                wrong = force.copy()
                wrong[1] = force[neighbor]
                assert not metrics.check_contact_force(mjm, source, wrong[slots], data.dtype.name, ids=ids).ok
        inputs = (candidates[0], address[0], data.contact_dim[0], data.contact_friction[0], rows)
        frames.append(Frame(source, slots, inputs, (geometry, indices, valid, force)))
    assert frames[0].inputs[1][2] != frames[1].inputs[1][2]
    return mjm, model, frames


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dim', [1, 3, 4, 6])
def test_double_reference(monkeypatch, cone, dim):
    _frames(monkeypatch, cone, dim, np.float64)


def _check(mjm, frames, actual):
    from tests.support.mujoco_reference.kernel_compare import metrics

    geometry, indices, valid, force = (tile.reshape(-1, *tile.shape[2:]) for tile in actual)
    for field, tile in enumerate((geometry, indices, valid)):
        np.testing.assert_array_equal(tile, np.stack([frame.expected[field] for frame in frames]), strict=True)
    assert force.dtype == np.float32
    np.testing.assert_array_equal(force[valid[..., 0] == 0], 0)
    worst = 0.
    for env, frame in enumerate(frames):
        ids = np.arange(frame.source.ncon)
        for record, slot in enumerate(frame.slots):
            _, scale = metrics.contact_force_terms(mjm, frame.source, record, frame.inputs[-1])
            error = metrics.contact_force_error(force[env, slot], frame.expected[3][slot], scale)
            assert error <= metrics.contact_force_tol('kernel')
        for rows in (None, frame.inputs[-1]):
            result = metrics.check_contact_force(mjm, frame.source, force[env, frame.slots], 'kernel',
                                                 ids=ids, efc_force=rows)
            assert result.ok, result.line()
            worst = max(worst, result.err)


@pytest.mark.simulator
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('nenv,dim', [(1, 3), (7, 1), (7, 4), (129, 6)])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_same_frame(monkeypatch, tmp_path, cone, nenv, dim, compiled):
    from neuron_sim.contact.core import contact_without_force_rows as device
    from tests.support import kernel_contract_checks as _testing

    mjm, model, scenes = _frames(monkeypatch, cone, dim, np.float32)
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    for step in range(2 if nenv == 1 else 1):
        frames = [scenes[(env + step) % len(scenes)] for env in range(nenv)]
        frames.extend([scenes[-1]] * (128 * group - nenv))
        args = [np.stack(values).astype(dtype).reshape(shape) for values, dtype, shape in
                zip(zip(*(frame.inputs for frame in frames), strict=True), kernel.dtypes, kernel.shapes, strict=True)]
        if compiled:
            actual, seconds, counts = compile_program(kernel, args, tmp_path / str(step))
        else:
            with _testing.simulator_only():
                actual = kernel.simulate_batch(*args)
        _check(mjm, frames, actual)

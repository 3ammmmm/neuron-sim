"""Replay solved frames with independent per-contact perturbations."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.rigid.core.postconstraint_adhesion import postconstraint_adhesion
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.core.test_postconstraint_multi_adhesion import _reference, _scene, _solve


def _frames(scene, dtype, count):
    base = mujoco.MjData(scene)
    _solve(scene, base, 'full', dtype)
    if count == 1:
        return [base]
    states = [copy.copy(base) for _ in range(8)]
    wall, = np.flatnonzero(base.contact.adhesion == 128)
    floor, = np.flatnonzero(base.contact.adhesion == 256)
    states[1].contact[wall].adhesion += 64
    states[2].contact[floor].adhesion += 64
    states[3].contact.adhesion[:] = 0
    states[4].actuator_force[0] += 64
    states[5].contact[floor].pos[1] = dtype(states[5].contact[floor].pos[1] + .25)
    row = base.contact[floor].efc_address
    states[6].efc_force[row] = dtype(base.efc_force[row] + 64)
    states[7].efc_force[:] = 0
    states[7].contact.adhesion[:] = 0
    for case in ('empty', 'pair', 'single', 'gap'):
        state = mujoco.MjData(scene)
        _solve(scene, state, case, dtype)
        states.append(state)
    gap = copy.copy(states[-1])
    gap.contact.adhesion[gap.contact.efc_address < 0] = 512
    states.append(gap)
    exact = copy.copy(base)
    exact.qpos[:3] = .21875
    mujoco.mj_forward(scene, exact)
    if mujoco.mj_isPyramidal(scene):
        exact.efc_force[:] = np.repeat(np.arange(1, exact.nefc // 2 + 1), 2)
    else:
        exact.efc_force[:] = 0
        exact.efc_force[exact.contact.efc_address] = [8, 16, 32]
    for field in (exact.subtree_com, exact.contact.frame, exact.contact.pos,
                  exact.contact.dist, exact.contact.friction):
        field[:] = field.astype(dtype)
    for pulls in ((128, 256), (128, 32), (16, 256), (0, 0)):
        state = copy.copy(exact)
        state.contact.adhesion[[wall, floor]] = pulls
        states.append(state)
    variants = len(states)
    while len(states) < count:
        state = copy.copy(states[len(states) % variants])
        if state.ncon:
            state.contact[0].adhesion += len(states)
        states.append(state)
    if count > 128:
        states[-1] = copy.copy(states[13])
        states[-1].contact[floor].adhesion = 512
    return states


def _batch(cone, count, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference.kernel_compare import metrics

    scene = _scene(cone)
    if dtype == np.float32:
        scene = mjref.round_model_f32(scene)
    model = loader.put_model(scene).cast(dtype)
    states = _frames(scene, dtype, count)
    data = loader.put_data(scene, states, model, dtype)
    records = [mjref.contacts(scene, state) for state in states]
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, record)
                  for state, record in zip(states, records, strict=True)]
    table = metrics.Tolerances.load()
    for level in (('float32', 'kernel') if dtype == np.float32 else ('float64',)):
        match = metrics.match_contacts(scene, records, loader.get_data(model, data), 'contact_assemble',
                                       table, level, dtype, params=True, replay=replay)
        for result in match.results:
            assert result.ok, result.line()

    address = np.full_like(data.contact_cand, -1)
    adhesion = np.zeros_like(data.contact_dist)
    force = np.full_like(data.efc_force, np.nan)
    for env, state in enumerate(states):
        slots = slot_of_contact(scene, state, model)
        assert np.all(slots >= 0) and len(np.unique(slots)) == state.ncon
        np.testing.assert_array_equal(data.contact_geom[env, slots], state.contact.geom)
        address[env, slots] = state.contact.efc_address
        adhesion[env, slots] = state.contact.adhesion
        force[env, :state.nefc] = state.efc_force
    reference = np.stack([_reference(scene, state) for state in states])
    numpy_ref = postconstraint_adhesion(model, data, adhesion)
    testing.assert_fields({'cfrc_ext': numpy_ref}, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=dtype)
    extras = {'efc_address': address, 'efc_force': force, 'contact_adhesion': adhesion}
    return model, data, extras, numpy_ref, reference


def _witness(values, reference):
    pad = values[:, 1]
    np.testing.assert_array_equal(values[13:17], reference[13:17])
    if len(values) > 128:
        np.testing.assert_array_equal(values[-1], reference[-1])
    np.testing.assert_array_equal(values[0], values[4])
    np.testing.assert_array_equal(values[7:9], 0)
    np.testing.assert_array_equal(values[11], values[12])
    np.testing.assert_array_equal(pad[5, 3:], pad[0, 3:])
    assert np.any(pad[5, :3] != pad[0, :3])
    for variant in (1, 2, 3, 6):
        delta = pad[variant] - pad[0]
        assert np.any(delta[:3]) and np.any(delta[3:])
    assert np.any(pad[1, 3:] != pad[2, 3:])


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_double_reference(cone):
    *_, numpy_ref, reference = _batch(cone, 17, np.float64)
    _witness(numpy_ref, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('count', [1, 17, 129])
def test_contact_adhesion(count, cone, compiled, tmp_path):
    import nki

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.material import contact_adhesion_body_force

    model, data, extras, numpy_ref, reference = _batch(cone, count, np.float32)
    group = (count + 127) // 128
    kernel = contact_adhesion_body_force.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * group) % count
    args = []
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        field = extras[name] if name in extras else getattr(data, name)
        args.append(field[lanes].astype(dtype).reshape(shape))
    if compiled:
        output, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel.function)(*args)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:count]
    got = {'cfrc_ext': actual}
    testing.assert_fields(got, {'cfrc_ext': reference}, 'rne_postconstraint', dtype=np.float32)
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': numpy_ref})
    if count > 1:
        _witness(actual, reference)

"""Frozen two-point solves, with independent changes to each point of the pair."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.postconstraint.test_two_point_body_wrench import _solve
from tests.constraint.contact_rows.test_pyramid_same_pair_distinct_lever_arms import _match
from tests.rigid.core.test_postconstraint_multi_adhesion import _compare, _reference


@pytest.fixture(params=['frictionless', 'pyramidal', 'elliptic'])
def family(request, monkeypatch):
    return request.param


def _batch(family, dtype, nenv):
    witness = build_witness(dtype)
    scene = witness.mjm
    pair = witness.source.contact.geom[0]
    scene.geom_contype[:] = scene.geom_conaffinity[:] = 0
    scene.geom_contype[pair] = scene.geom_conaffinity[pair] = 1
    scene.geom_size[pair[0], 1] = dtype(.08)
    if family == 'frictionless':
        scene.geom_condim[:] = 1
    elif family == 'elliptic':
        scene.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    kind = getattr(mujoco.mjtConstraint, 'mjCNSTR_CONTACT_' + family.upper())
    model = loader.put_model(scene).cast(dtype)
    base = _solve(witness, dtype, -4096, kind)
    split = base.contact[1].efc_address
    cases = ('both', 'first', 'second', 'moved', 'inactive', 'vacant', 'empty', 'rotated', 'load', 'partial')
    sources = []
    for case in cases[:nenv]:
        state = copy.copy(base)
        if case == 'first':
            state.efc_force[split:] = 0
        elif case == 'second':
            state.efc_force[:split] = 0
        elif case == 'moved':
            state.contact[1].pos[0] = dtype(state.contact[1].pos[0] + .25)
        elif case == 'rotated':
            frame = state.contact[1].frame.reshape(3, 3)
            frame[[0, 1]] = [frame[1].copy(), -frame[0]]
        elif case == 'load':
            state = _solve(witness, dtype, -8192, kind)
        elif case == 'partial' and split > 1:
            state.efc_force[-1] = 0
        sources.append(state)
    data = loader.put_data(scene, sources, model, dtype)
    mappings = _match(scene, model, data, sources)
    addresses = make_constraint_layout(model).contact_efc_address
    assert len(addresses) == 2
    for env, (state, mapping) in enumerate(zip(sources, mappings, strict=True)):
        assert sorted(mapping.values()) == [0, 1]
        first, second = sorted(mapping, key=mapping.get)
        case = cases[env]
        if case == 'inactive':
            state.contact[1].efc_address = -1
            start = addresses[second]
            data.efc_active[env, start:start + split] = False
            data.efc_force[env, start:start + split] = np.nan
        elif case == 'vacant':
            state.contact[0].efc_address = -1
            data.contact_cand[env, first] = -1
        elif case == 'empty':
            state.contact.efc_address[:] = -1
            data.contact_cand[env] = -1
        elif case == 'partial' and split > 1:
            row = addresses[second] + split - 1
            data.efc_active[env, row] = False
            data.efc_force[env, row] = np.nan
    local = contact_force(model, data.replace(efc_force=np.where(data.efc_active, data.efc_force, 0)))
    assert np.all(local[0, :, 0] > 0) and local[0, 0, 0] != local[0, 1, 0]
    numpy_ref = postconstraint_contact_wrench(model, data, local)
    expected = np.stack([_reference(scene, state) for state in sources])
    _compare(numpy_ref, expected, dtype)
    bodies = scene.geom_bodyid[pair]
    if nenv > 1:
        np.testing.assert_array_equal(expected[3, :, 3:], expected[0, :, 3:])
        for body in bodies:
            with pytest.raises(AssertionError, match='cfrc_ext:'):
                _compare(numpy_ref[3, body, :3], expected[0, body, :3], dtype)
        np.testing.assert_array_equal(expected[4:6], expected[1:3])
        np.testing.assert_array_equal(expected[6], 0)
    return model, data, numpy_ref, expected, bodies


def test_double_contact_float64(family):
    _batch(family, np.float64, 10)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_double_contact(family, nenv, compiled, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.core import double_contact_body_wrench
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference.kernel_compare import metrics

    model, data, numpy_ref, expected, bodies = _batch(family, np.float32, nenv)
    group = (nenv + 127) // 128
    kernel = double_contact_body_wrench.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(nenv) % data.nenv
    lanes = np.pad(lanes, (0, group * 128 - nenv), mode='edge')
    args = [np.ascontiguousarray(getattr(data, name)[lanes], dtype=dtype).reshape(shape)
            for name, dtype, shape in zip(kernel.reads, kernel.dtypes, kernel.shapes, strict=True)]
    if compiled:
        output, _, _ = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            output = kernel.simulate_batch(*args)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref[lanes]})
    _compare(actual, expected[lanes], np.float32)
    bounds = metrics.Tolerances.load().for_model('*').lookup('rne_postconstraint', 'cfrc_ext', 'kernel')
    result = metrics.check_array('cfrc_ext', actual, expected[lanes], *bounds, np.float32)
    assert result.ok and result.n == actual.size, result.line()
    np.testing.assert_array_equal(np.delete(actual, bodies, axis=1), 0)
    forces = expected[lanes, :, 3:]
    loaded = np.any(forces != 0, axis=-1)
    assert np.all(np.sum(actual[..., 3:] * forces, axis=-1)[loaded] > 0)
    if nenv > 1:
        np.testing.assert_array_equal(actual[3, :, 3:], actual[0, :, 3:])
        np.testing.assert_array_equal(actual[4:6], actual[1:3])
        np.testing.assert_array_equal(actual[6], 0)

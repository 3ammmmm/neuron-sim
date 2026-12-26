# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: compare only connect rows.
"""Connect equalities against MuJoCo C, including masked and shared-layout rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_equality_connect import reference as numpy_ref
from neuron_sim.constraint.core.constraint_equality_connect.reference import run
from neuron_sim.constraint.core.constraint_equality_connect.static import BINDING, STAGES, connect_table
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.types import ConeType, DisableBit, EqType, ObjType
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = BINDING.segment
MODEL = 'constraints'


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(1, 1), (7, 4), (128, 1), (129, 1), (256, 2)])
def test_against_reference(nenv, group):
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as connect
    from tests.support import kernel_contract_checks as _testing

    assert connect.BINDING is numpy_ref.BINDING is BINDING
    _testing.check_against_reference(SEGMENT, MODEL, nenv, group, 37)


def _mixed_case():
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, MODEL, 7, 18)
    _, ids, sites, ends, *_ = connect_table(model)
    assert 0 < len(sites) < len(ids)
    site_pos = data.site_xpos.copy()
    site_pos[:, ends[0][2]] += [0.25, -0.1, 0.3]
    site_pos[0, ends[0][2]] = site_pos[0, ends[1][2]]
    active = data.eq_active.copy()
    active[:, ids] = (np.arange(data.nenv)[:, None] + np.arange(len(ids))) % 2 == 0
    return model, data.replace(site_xpos=site_pos, eq_active=active, **{
        name: np.full_like(getattr(data, name), 7) for name in BINDING.writes})


@pytest.mark.simulator
def test_mixed_mask_and_row_ownership():
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as connect
    from tests.support import kernel_contract_checks as _testing

    model, data = _mixed_case()
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = connect.build(model).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, MODEL, {name: getattr(actual, name) for name in BINDING.writes},
                                  {name: getattr(expected, name) for name in BINDING.writes})
    outside = np.ones(data.efc_active.shape[1], dtype=bool)
    outside[connect_table(model)[0]] = False
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name)[:, outside], getattr(data, name)[:, outside])
        np.testing.assert_array_equal(getattr(data, name), True if name == 'efc_active' else 7)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, MODEL)


@pytest.mark.simulator
def test_disabled_family_preserves_rows():
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as connect
    from tests.support import kernel_contract_checks as _testing

    source = testing.model(MODEL)
    source.opt.disableflags |= DisableBit.EQUALITY
    model = loader.put_model(source)
    data = loader.put_data(source, testing.states(source, 1, 7), model, np.float32)
    data = data.replace(**{name: np.full_like(getattr(data, name), 3) for name in BINDING.writes})
    assert connect_table(model) is None and data.efc_pos.size
    with _testing.simulator_only():
        actual = connect.build(model).simulate(data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(data, name))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as connect
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, MODEL, 4) == 4 * _testing.check_capacity(SEGMENT, MODEL, 1)
    model, _ = _mixed_case()
    with pytest.raises(_conv.CapacityError, match='bytes/partition exceeds'):
        connect.build(model, 256)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, MODEL) > 0


@pytest.mark.compiled
def test_compiled_fields(tmp_path):
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as connect
    from tests.support import kernel_contract_checks as _testing

    compiler = compiled.fresh()
    model, data = _mixed_case()
    kernel = connect.build(model)
    expected = numpy_ref.run(model, data)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                          artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert neff is not None
    want = {name: getattr(expected, name)[:, kernel.rows] for name in BINDING.writes}
    got = {name: array[:data.nenv].reshape(want[name].shape).astype(want[name].dtype)
           for name, array in zip(kernel.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, MODEL, got, want)


@pytest.mark.parametrize("cone", list(ConeType))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["random", "site", "inactive"])
def test_constraints(cone, dtype, mode):
    mjm = testing.model("constraints")
    mjm.opt.cone = cone
    ids = np.flatnonzero(mjm.eq_type == EqType.CONNECT)
    site_eq = ids[mjm.eq_objtype[ids] == ObjType.SITE]
    assert site_eq.size and site_eq.size < ids.size
    mjm.site_pos[mjm.eq_obj2id[site_eq]] += [0.25, -0.1, 0.3]
    mjm.eq_solref[ids, 0] += 0.02 * np.arange(len(ids))
    mjm.eq_solimp[ids, 2] += 0.01 * np.arange(len(ids))
    sources = testing.states(mjm, 4, seed=27)
    rng = np.random.default_rng(19)
    for source in sources:
        if mode == "random":
            source.eq_active[:] = rng.integers(2, size=mjm.neq)
        else:
            source.eq_active[:] = False
            source.eq_active[site_eq] = mode == "site"
    m = put_model(mjm)
    expected = put_data(mjm, testing.staged(mjm, sources, "mj_forward"), m, dtype)
    d = expected.replace(**{name: np.full_like(getattr(expected, name), 7) for name in BINDING.writes})
    result = run(m, d)
    layout = make_constraint_layout(m)
    family = next(f for f in layout.families if f.name == "equality_connect")
    rows = family.rows
    assert rows.stop - rows.start == 3 * len(ids)
    outside = np.ones(layout.nefc_max, dtype=bool)
    outside[rows] = False
    for name in BINDING.writes:
        sentinel = True if name == "efc_active" else 7
        np.testing.assert_array_equal(getattr(d, name), sentinel)
        np.testing.assert_array_equal(getattr(result, name)[:, outside], sentinel)
    compared = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({name: getattr(result, name)[:, rows] for name in compared},
                          {name: getattr(expected, name)[:, rows] for name in compared},
                          BINDING.segment, "constraints", dtype)

    active = expected.efc_active[:, rows]
    eq = layout.efc_id[rows]
    bodies = np.stack((mjm.eq_obj1id[eq], mjm.eq_obj2id[eq]))
    sites = mjm.eq_objtype[eq] == ObjType.SITE
    bodies[:, sites] = mjm.site_bodyid[bodies[:, sites]]
    expected_weight = mjm.body_invweight0[bodies, 0].astype(dtype).sum(axis=0)
    np.testing.assert_array_equal(result.efc_invweight[:, rows], expected_weight * active)
    for name in ("solref", "solimp"):
        wanted = getattr(mjm, "eq_" + name)[eq].astype(dtype) * active[..., None]
        np.testing.assert_array_equal(getattr(result, "efc_" + name)[:, rows], wanted)
    np.testing.assert_array_equal(result.efc_pos_imp[:, rows][~active], 0)


@pytest.mark.parametrize("flag", [DisableBit.EQUALITY, DisableBit.CONSTRAINT])
def test_disable_equality(flag):
    mjm = testing.model("constraints")
    mjm.opt.disableflags |= flag
    m = put_model(mjm)
    d = put_data(mjm, testing.staged(mjm, testing.states(mjm, 1), "mj_forward"), m)
    assert not any(f.name == "equality_connect" for f in make_constraint_layout(m).families)
    assert run(m, d) is d


@pytest.mark.parametrize("connect", [False, True])
def test_site_distance(connect):
    equality = '<equality><connect site1="first" site2="second"/></equality>' if connect else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <site name="first" pos="0 4 0"/><body><joint type="slide" axis="0 0 1"/>
        <geom size="0.1"/><site name="second" pos="3 0 0"/></body>
        </worldbody>{equality}</mujoco>''')
    m = put_model(mjm)
    d = put_data(mjm, testing.staged(mjm, [mujoco.MjData(mjm)], *STAGES), m)
    result = run(m, d)
    if connect:
        np.testing.assert_array_equal(result.efc_pos, [[-3, 4, 0]])
        np.testing.assert_array_equal(result.efc_pos_imp, [[5, 5, 5]])
    else:
        assert result is d

"""Compare only tendon limit rows against MuJoCo's assembled constraints."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_limit_tendon import reference as limits
from neuron_sim.constraint.core.constraint_limit_tendon import reference as numpy_ref
from neuron_sim.constraint.core.constraint_limit_tendon import static
from neuron_sim.constraint.core.constraint_limit_tendon.static import STAGES
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.types import ConstraintType
from tests.support import compiled
from tests.support import fixtures as testing

SEGMENT = static.BINDING.segment
MODELS = ('pendula', 'tendon/tendon.xml')


@pytest.mark.simulator
def test_shared_binding():
    from neuron_sim.constraint.core.constraint_limit_tendon import kernel

    assert kernel.BINDING is static.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('nenv', (128, 256))
def test_against_reference(name, nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, name, nenv, 1, 42)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('group', (1, 4))
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, name) > 0


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', MODELS)
def test_compiled_sides(name, tmp_path):
    from neuron_sim.constraint.core.constraint_limit_tendon import kernel
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, 7, 17)
    model = model.cast(np.float32)
    rows, ids, _, bounds, _ = static.row_table(model)
    tendon = ids[0]
    lower, upper = bounds[:2]
    length, jac = data.ten_length.copy(), data.ten_J.copy()
    length[:, tendon] = [lower - 1, upper + 1, (lower + upper) / 2, lower, upper, lower - 1, upper + 1]
    jac[:, tendon] = np.arange(model.nv) + 1
    jac[-2:, tendon] = 0
    data = data.replace(ten_length=length, ten_J=jac,
                        **{key: np.full_like(getattr(data, key), 7) for key in kernel.BINDING.writes})
    expected = numpy_ref.run(model, data)
    np.testing.assert_array_equal(expected.efc_active[:, rows][:, :2],
                                  [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]])
    with _testing.simulator_only():
        program = kernel.build(model, G=4)
        simulated = program.simulate(data)
    want = {key: getattr(expected, key) for key in program.writes}
    _testing.assert_kernel_fields(SEGMENT, name, {key: getattr(simulated, key) for key in want}, want)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(program.function, *next(program.batches(data)), artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    want = {key: value[:, rows] for key, value in want.items()}
    actual = {key: tile.reshape(-1, *want[key].shape[1:])[:data.nenv]
              for key, tile in zip(want, outputs, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, name, actual, want)


def _check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    reference = testing.staged(mjm, sources, "mj_forward")
    want = loader.put_data(mjm, reference, model.cast(np.float64))
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, dtype=dtype)
    data = data.replace(**{name: np.full_like(getattr(data, name), 7) for name in limits.BINDING.writes})
    result = limits.run(model, data)
    layout = make_constraint_layout(model)
    rows = layout.efc_type == ConstraintType.LIMIT_TENDON
    if not np.any(rows):
        assert result is data
        return
    names = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({name: getattr(result, name)[:, rows] for name in names},
                          {name: getattr(want, name)[:, rows] for name in names},
                          limits.BINDING.segment, dtype=dtype)
    active = want.efc_active[:, rows]
    ids = layout.efc_id[rows]
    for name, const in (("efc_solref", model.tendon_solref_lim), ("efc_solimp", model.tendon_solimp_lim),
                        ("efc_invweight", model.tendon_invweight0)):
        mask = active if const.ndim == 1 else active[..., None]
        np.testing.assert_array_equal(getattr(result, name)[:, rows], np.where(mask, const[ids], 0))
    np.testing.assert_array_equal(result.efc_pos_imp[:, rows], result.efc_pos[:, rows] - result.efc_margin[:, rows])
    for name in limits.BINDING.writes:
        original = getattr(data, name)
        np.testing.assert_array_equal(original, np.full_like(original, 7))
        np.testing.assert_array_equal(getattr(result, name)[:, ~rows], original[:, ~rows])
    return active


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("cone", list(mujoco.mjtCone.__members__.values()))
def test_constraints(dtype, cone):
    mjm = testing.model("constraints")
    mjm.opt.cone = cone
    sources = testing.states(mjm, 3)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
    _check(mjm, sources, dtype)


@pytest.mark.parametrize("name", ["pendula", "tendon/tendon.xml"])
def test_public_model(name):
    mjm = testing.model(name)
    _check(mjm, testing.states(mjm, 4), np.float64)


def _fixed(margin, jacobian="dense", coef=1):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><option jacobian="{jacobian}"/><worldbody><body>
      <joint name="slide" type="slide" frictionloss=".01"/><geom size=".1"/>
    </body></worldbody><tendon>
      <fixed><joint joint="slide" coef="-2"/></fixed>
      <fixed limited="true" range="0 1" margin="{margin}"><joint joint="slide" coef="{coef}"/></fixed>
    </tendon></mujoco>""")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("margin,positions,expected", [
    (.25, [-.5, 1.5, .25, .75], [[True, False], [False, True], [False, False], [False, False]]),
    (.75, [.5], [[True, True]]),
])
def test_limit_sides(dtype, margin, positions, expected):
    mjm = _fixed(margin)
    sources = testing.states(mjm, len(positions))
    for source, position in zip(sources, positions, strict=True):
        source.qpos[:] = position
    np.testing.assert_array_equal(_check(mjm, sources, dtype), expected)


@pytest.mark.parametrize("jacobian,active", [("dense", False), ("sparse", True)])
def test_zero_jacobian(jacobian, active):
    mjm = _fixed(.25, jacobian, coef=0)
    sources = testing.staged(mjm, testing.states(mjm, 1), *STAGES)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model)
    reference, = testing.staged(mjm, sources, "mj_fwdPosition")
    assert np.count_nonzero(reference.efc_type[:reference.nefc] == ConstraintType.LIMIT_TENDON) == int(active)
    rows = make_constraint_layout(model).efc_type == ConstraintType.LIMIT_TENDON
    np.testing.assert_array_equal(limits.run(model, data).efc_active[:, rows], [[active, False]])


@pytest.mark.parametrize("disabled", ["limit", "constraint", "no_tendon"])
def test_no_rows(disabled):
    if disabled == "no_tendon":
        mjm = testing.model("tendon/no_tendon.xml")
    else:
        mjm = _fixed(.25)
        mjm.opt.disableflags |= getattr(mujoco.mjtDisableBit, "mjDSBL_" + disabled.upper())
    _check(mjm, testing.states(mjm, 1), np.float32)

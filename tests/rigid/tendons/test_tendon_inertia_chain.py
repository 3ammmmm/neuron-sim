"""Current tendon geometry feeds both inertia and motion bias."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.core.crb import reference as reference_crb
from neuron_sim.rigid.core.factor_m import reference as reference_factor
from neuron_sim.rigid.core.solve_m import reference as reference_solve
from neuron_sim.rigid.tendons.tendon import reference as reference_tendon
from neuron_sim.rigid.tendons.tendon_bias import reference as reference_bias
from tests.rigid.tendons.test_tendon_armature_crb_chain import _run


@pytest.fixture(scope='module')
def comparison():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import kernel_compare

        yield kernel_compare, kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})


def _model(fixed, spatial):
    return mujoco.MjModel.from_xml_string(f'''
    <mujoco><option jacobian="sparse" gravity="-1 0 -2"/><worldbody>
      <site name="anchor" pos="-.75 .25 -.5"/>
      <body>
        <joint name="rail" type="slide" axis="1 0 0"/>
        <joint name="ramp" type="slide" axis=".6 0 .8"/>
        <geom size=".1" mass="2"/><site name="tip" pos=".25 0 .25"/>
      </body>
    </worldbody><tendon>
      <fixed armature="{fixed}"><joint joint="rail" coef="-.75"/><joint joint="ramp" coef="1.25"/></fixed>
      <spatial armature="{spatial}"><site site="anchor"/><site site="tip"/></spatial>
    </tendon></mujoco>''')


def _frames(mjm, nenv):
    states, rigid = [], []
    for index in range(nenv):
        state = mujoco.MjData(mjm)
        state.qpos[:] = ((.125, -.25), (-.5, .375))[index % 2]
        state.qpos[0] += (index // 8) / 128
        state.qvel[:] = ((1, -.75), (0, 0), (2, -1.5), (-.25, 1))[index // 2 % 4]
        mujoco.mj_forward(mjm, state)
        baseline = np.empty(mjm.nv)
        mujoco.mj_rne(mjm, state, 0, baseline)
        rigid.append(baseline)
        states.append(state)
    return states, np.stack(rigid)


def _compare(comparison, mjm, states, actual, reference, record_property):
    kernel_compare, table = comparison
    runner = kernel_compare.runner
    for name in ('tendon', 'crb', 'tendon_bias', 'solve_m'):
        segment = kernel_compare.seglib.get(name)
        expected = [runner.snapshot(segment, mjm, state, None) for state in states]
        case = runner.Case(segment, name, '*', '', None, len(states), 0, 0, 1, mjm, mjm, states, expected, {})
        checks = runner.compare(case, actual, table, 'float32', np.float32)
        fields = set(segment.writes)
        if name == 'solve_m':
            fields.add('solve_m_residual')
        assert {check.field for check in checks} == fields
        checks += kernel_compare.kernel_vs_reference(case, actual, reference, table)
        for check in checks:
            assert check.ok, check.line()
            if check.tol:
                record_property(check.field, float(check.err / check.tol))


def _increment(actual, expected, baseline):
    bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(expected) + np.abs(baseline))
    ratio = np.max(np.abs(actual - (expected - baseline)) / bound)
    assert ratio <= 1, f'increment error/bound: {ratio}'
    return float(ratio)


def _materialize_alias(kernel):
    """Give BIR simulation a distinct HBM output for the zero-instruction bias leaf."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    leaf = kernel.function

    @nki.jit
    def readback(bias):
        result = leaf(bias)
        tile = nl.ndarray(result.shape, dtype=result.dtype, buffer=nl.sbuf)
        output = nl.ndarray(result.shape, dtype=result.dtype, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=tile, src=result)
        nisa.dma_copy(dst=output, src=tile)
        return output

    return replace(kernel, function=readback)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('fixed,spatial', [(0, 0), (2, 0), (0, 1.5), (2, 1.5)],
                         ids=['zero', 'fixed', 'spatial', 'both'])
def test_inertia_chain(comparison, level, nenv, fixed, spatial, tmp_path, record_property):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.core.factor_m import kernel as factor_m
    from neuron_sim.rigid.core.solve_m import kernel as solve_m
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.tendons.tendon_bias import kernel as tendon_bias

    STAGES = ((tendon, reference_tendon), (crb, reference_crb), (tendon_bias, reference_bias),
              (factor_m, reference_factor), (solve_m, reference_solve))
    mjm = _model(fixed, spatial)
    model = loader.put_model(mjm).cast(np.float32)
    states, rigid = _frames(mjm, nenv)
    entry = loader.put_data(mjm, states, model, np.float32)
    inputs = set().union(*(stage.BINDING.reads for stage, _ in STAGES))
    for stage, _ in STAGES:
        inputs.difference_update(stage.BINDING.writes)
    initial = loader.make_data(model, nenv, np.float32).replace(
        **{name: getattr(entry, name) for name in inputs}, qfrc_bias=rigid.astype(np.float32))
    data = reference = initial
    for stage, numpy_ref in STAGES:
        kernel = stage.build(model, G=1)
        if level == 'trn2' and stage is tendon_bias and kernel.input_names == ('qfrc_bias',):
            kernel = _materialize_alias(kernel)
        data = _run(kernel, data, level, tmp_path / kernel.segment)
        reference = numpy_ref.run(model, reference)
    actual = loader.get_data(model, data)
    _compare(comparison, mjm, states, actual, loader.get_data(model, reference), record_property)

    dense = comparison[0].runner.mjref.dense
    zero = _model(0, 0)
    unarmed, _ = _frames(zero, nenv)
    base = np.stack([dense(zero, state, 'M') for state in unarmed])
    mass = np.stack([dense(mjm, state, 'M') for state in states])
    bias = np.stack([state.qfrc_bias for state in states])
    jac = data.ten_J.astype(np.float64)
    delta = np.einsum('eti,t,etj->eij', jac, mjm.tendon_armature, jac)
    record_property('outer_product', _increment(delta, mass, base))
    record_property('mass_delta', _increment(actual['M'] - base, base + delta, base))
    record_property('bias_delta', _increment(data.qfrc_bias - initial.qfrc_bias, bias, rigid))
    assert np.all(rigid != 0) and np.all(base[:, 1, 0] != 0)
    if fixed or spatial:
        diagonal = actual['M'].copy()
        diagonal[:, 1, 0] = diagonal[:, 0, 1] = base[:, 1, 0]
        with pytest.raises(AssertionError, match='increment error'):
            _increment(diagonal - base, mass, base)
    if not spatial:
        np.testing.assert_array_equal(bias, rigid)
    else:
        with pytest.raises(AssertionError, match='increment error'):
            _increment(np.zeros_like(rigid), bias, rigid)
        if nenv > 1:
            np.testing.assert_array_equal(bias[2:4], rigid[2:4])
            np.testing.assert_array_equal(jac[0], jac[4])
            assert not np.array_equal(jac[0, 1], jac[1, 1])
            previous = initial.replace(**{name: np.roll(getattr(initial, name), 1, axis=0)
                                          for name in tendon.BINDING.reads})
            previous = _run(tendon.build(model), previous, level, tmp_path / 'previous')
            stale = initial.replace(ten_J=previous.ten_J)
            for stage, field, expected, baseline in ((crb, 'M', mass, base), (tendon_bias, 'qfrc_bias', bias, rigid)):
                wrong = _run(stage.build(model), stale, level, tmp_path / 'stale' / field)
                with pytest.raises(AssertionError, match='increment error'):
                    _increment(loader.get_data(model, wrong)[field] - baseline, expected, baseline)

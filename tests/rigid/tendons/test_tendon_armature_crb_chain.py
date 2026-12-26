"""Feed the current production tendon Jacobian directly into CRB."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.primitives.support.static import mass_indices
from neuron_sim.rigid.tendons.tendon.static import KERNEL_WRITES, STAGES
from neuron_sim.rigid.core.crb import reference as reference_crb
from neuron_sim.rigid.tendons.tendon import reference as reference_tendon
from tests.constraint.core.test_efc_jac import compile_program


def _model(kind, armature):
    path = ('<joint joint="turn" coef="-.5"/><joint joint="slide" coef="2"/>' if kind == 'fixed'
            else '<site site="start"/><site site="end"/>')
    return mujoco.MjModel.from_xml_string(f'''
    <mujoco><option jacobian="sparse"/><worldbody>
      <site name="start" pos="-.5 1 -.25"/>
      <body><joint name="turn"/><joint name="slide" type="slide" axis="1 0 0"/>
        <geom size=".08" pos=".3 .1 0"/><site name="end" pos=".5 1 .25"/>
      </body>
    </worldbody><tendon><{kind} armature="{armature}">{path}</{kind}></tendon></mujoco>''')


def _frames(mjm, model):
    states = [mujoco.MjData(mjm) for _ in range(2)]
    states[1].qpos[:] = (-.25, .125)
    entry = testing.staged(mjm, states, *STAGES)
    answers = testing.staged(mjm, entry, 'mj_tendon', 'mj_makeM')
    return loader.put_data(mjm, entry, model, np.float32), loader.put_data(mjm, answers, model, np.float64)


def _run(kernel, data, level, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    if level == 'nki':
        with _testing.simulator_only():
            return kernel.simulate(data)
    batches = []

    def compiled(leaf, *args):
        assert leaf is kernel
        outputs, _, counts = compile_program(leaf, args, folder / str(len(batches)))
        batches.append(counts)
        return outputs

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_conv.Kernel, 'simulate_batch', compiled)
        result = kernel.simulate(data)
    assert len(batches) == (data.nenv + 127) // 128
    return result


def _reject_mass(wrong, expected):
    with pytest.raises(AssertionError, match='^M:'):
        testing.assert_fields({'M': wrong}, {'M': expected}, 'crb', dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv', [7, 129])
@pytest.mark.parametrize('kind', ['fixed', 'spatial'])
def test_tendon_armature_crb_chain(kind, nenv, level, tmp_path):
    from neuron_sim.rigid.core.crb import kernel as crb
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    mjm = _model(kind, 2)
    zero = _model(kind, 0)
    model = loader.put_model(mjm).cast(np.float32)
    entry, golden = _frames(mjm, model)
    zero_model = loader.put_model(zero).cast(np.float32)
    _, unarmed = _frames(zero, zero_model)
    lower = mass_indices(model)[3]
    assert lower.size and np.all(golden.M[:, lower] != unarmed.M[:, lower])
    for expected, baseline in zip(golden.M, unarmed.M, strict=True):
        _reject_mass(baseline[lower].astype(np.float32), expected[lower])

    mass_kernel = crb.build(model, G=1)
    stages = ((tendon.build(model, G=1), reference_tendon, KERNEL_WRITES),
              (mass_kernel, reference_crb, crb.BINDING.writes))
    reads = set(tendon.BINDING.reads) | (set(crb.BINDING.reads) - set(KERNEL_WRITES))
    actual = loader.make_data(model, nenv, np.float32)
    for frame in range(2 if kind == 'spatial' else 1):
        order = np.full(nenv, frame)
        order[-1] = 1 - frame
        previous = actual
        actual = previous.replace(**{name: getattr(entry, name)[order] for name in reads})
        reference = actual
        for kernel, numpy_ref, fields in stages:
            actual = _run(kernel, actual, level, tmp_path / str(frame) / kernel.segment)
            reference = numpy_ref.run(model, reference)
            got = {name: getattr(actual, name) for name in fields}
            for expected in ({name: getattr(golden, name)[order] for name in fields},
                             {name: getattr(reference, name) for name in fields}):
                testing.assert_fields(got, expected, kernel.segment, dtype=np.float32)

        expected = golden.M[order]
        baseline = _run(crb.build(zero_model, G=1), actual, level, tmp_path / str(frame) / 'zero')
        testing.assert_fields({'M': baseline.M}, {'M': unarmed.M[order]}, 'crb', dtype=np.float32)
        _reject_mass(baseline.M, expected)
        diagonal = actual.M.copy()
        diagonal[:, lower] = 0
        _reject_mass(diagonal, expected)
        if frame:
            with pytest.raises(AssertionError, match='^ten_J:'):
                testing.assert_fields({'ten_J': previous.ten_J}, {'ten_J': golden.ten_J[order]},
                                      'tendon', dtype=np.float32)
            stale = _run(mass_kernel, actual.replace(ten_J=previous.ten_J), level, tmp_path / 'stale')
            _reject_mass(stale.M, expected)
            _reject_mass(stale.M[-1:], expected[-1:])

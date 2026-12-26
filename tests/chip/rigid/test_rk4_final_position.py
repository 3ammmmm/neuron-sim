import json

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_final_position.reference import rk4_final_position
from neuron_sim.types import JointType
from tests.support.chip_probe import Probe
from tests.rigid.integrators.test_rk4_final_position import _wrapper
from tests.rigid.integrators.test_rk4_final_position import _integrate

pytestmark = pytest.mark.chip

SEGMENT = 'integrate_rk4'
MODEL = 'pendula'
CASES = ('zero', 'translation', 'scalar', 'rotation', 'mixed')
SIZES = (128, 129)


def _setup(nenv):
    from neuron_sim.runtime import conv as _conv
    mjm = testing.model(MODEL)
    model = loader.put_model(mjm).cast(np.float32)
    assert set(model.jnt_type) == {JointType.FREE, JointType.BALL, JointType.HINGE, JointType.SLIDE}
    assert model.nq > model.nv and np.any(model.jnt_qposadr != model.jnt_dofadr)
    group = (nenv + 127) // 128
    function, context = _wrapper(model, group)
    context.instructions['DMA'] += 3
    shapes = ((128, group, 2, model.nq), (128, group, 1, model.nv))
    kernel = _conv.Kernel('rk4_final_position', ('states', 'increment'), ('qpos',), group,
                          context.instructions, context.peak, function, shapes)
    probe = Probe(kernel)
    assert probe.stats['neff_bytes'] > 0 and probe.stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    start = np.stack([state.qpos for state in testing.states(mjm, nenv, seed=24)]).astype(np.float32)
    return mjm, model, probe, start


def _packet(model, start, case):
    qpos = start.copy()
    increment = np.zeros((len(start), model.nv), np.float32)
    scale = np.linspace(.25, 1, len(start), dtype=np.float32)
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        weight = scale * (1 + dof / model.nv) * (-1 if dof % 2 else 1)
        if kind in (JointType.SLIDE, JointType.HINGE):
            if case in ('scalar', 'mixed'):
                increment[:, dof] = weight / 4
            continue
        if kind == JointType.FREE:
            if case in ('translation', 'mixed'):
                increment[:, dof:dof + 3] = weight[:, None] * [.5, -.125, .25]
            pos, dof = pos + 3, dof + 3
        qpos[:, pos:pos + 4] = [.5, .5, .5, .5]
        if case == 'mixed':
            qpos[1::2, pos:pos + 4] = [.75, -.5, .25, 1.]
        if case in ('rotation', 'mixed'):
            increment[:, dof:dof + 3] = weight[:, None] * [0, .5, -.25]
    if case == 'mixed':
        increment[1::7] = 0
    return qpos, increment


def _check(mjm, model, probe, start, case):
    from tests.support import kernel_contract_checks as _testing
    qpos, increment = _packet(model, start, case)
    group = probe.kernel.G
    lanes = np.arange(128 * group) % len(qpos)
    states = np.zeros(probe.kernel.shapes[0], np.float32)
    states[:, :, 0] = qpos[lanes].reshape(128, group, model.nq)
    probe.bind(states, increment[lanes].reshape(probe.kernel.shapes[1]))
    launches = probe.launch()
    assert len(launches) == 1 and launches[0] > 0
    output, = probe.read()
    assert output.shape == (128, group, 1, model.nq) and output.dtype == np.float32
    actual = output.reshape(-1, model.nq)[:len(qpos)]
    assert np.isfinite(actual).all()
    reference = _integrate(mjm, qpos, increment)
    numpy_ref = rk4_final_position(model, qpos, increment)
    _testing.assert_kernel_fields(SEGMENT, MODEL, {'qpos': actual}, {'qpos': numpy_ref})
    testing.assert_fields({'qpos': actual}, {'qpos': reference}, SEGMENT, MODEL, np.float32)
    testing.assert_fields({'qpos': numpy_ref}, {'qpos': reference}, SEGMENT, MODEL, np.float32)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    entry = testing._comparison_entry(table, SEGMENT, MODEL, 'qpos', reference)
    result = dict(case=case, executed='chip', launch_us=launches)
    for name, expected, tier in [('reference', numpy_ref.astype(np.float64), 'kernel'),
                                 ('MuJoCo_C', reference, 'float32')]:
        error = np.abs(actual - expected)
        scaled = np.max(error / (np.abs(expected) + entry['floor']))
        result[name] = dict(max_abs=error.max(), max_scaled=scaled, limit_ratio=scaled / entry[tier])
    return result


@pytest.fixture(scope='module', params=SIZES)
def replay(request):
    return _setup(request.param)


@pytest.mark.parametrize('case', CASES)
def test_final_position(replay, case):
    _check(*replay, case)


def _report():
    runs = []
    for nenv in SIZES:
        replay = _setup(nenv)
        _, model, probe, _ = replay
        runs.append(dict(nenv=nenv, G=probe.kernel.G, resources=probe.stats,
                         cases=[_check(*replay, case) for case in CASES]))
    return dict(target='trn2', core=0, model=MODEL, seed=24, nq=model.nq, nv=model.nv,
                field='integrate_rk4/qpos', reference='kernel', MuJoCo_C='float32',
                timing='Blocking nrtpy execute, excluding compilation, upload and readback', runs=runs)

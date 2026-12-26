from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.runtime import test_newton_stop_replay_reference as replay
from tests.support import fixtures as testing


def _two_rounds(group, widths):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_stop_commit as _newton_stop_commit

    cx = _conv.Context(group)

    def fields():
        return tuple(cx.temp(width, 1, dtype) for width, dtype in
                     zip(widths, (nl.float32, nl.float32, nl.int32), strict=True))

    state = fields()
    for _ in range(2):
        active = cx.temp(1, 1, nl.int32)
        _newton_stop_commit.emit(cx, active, state, fields())
    assert cx.peak == 4 * group * (3 * sum(widths) + 2) <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(qacc, force, niter, active1, qacc1, force1, niter1, active2, qacc2, force2, niter2):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (qacc, force, niter, active1, qacc1, force1, niter1, active2, qacc2, force2, niter2)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _newton_stop_commit.execute_ops(slots, ops)
        outputs = []
        for index in range(3):
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel


@pytest.fixture(scope='module')
def trajectory():
    model, batch, reference = replay.make_newton_stop_replay()
    mjm = replay._validation_model()
    sources = [mujoco.MjData(mjm) for _ in batch.qpos]
    for source, qpos in zip(sources, batch.qpos, strict=True):
        source.qpos[:] = qpos
    inputs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    trace = [{name: getattr(batch, name) for name in replay.FIELDS}]
    for limit in range(1, int(reference['solver_niter'].max()) + 1):
        mjm.opt.iterations = limit
        solved = loader.put_data(mjm, testing.staged(mjm, inputs, 'mj_fwdConstraint'), model)
        trace.append({name: getattr(solved, name) for name in replay.FIELDS})
    return trace, reference


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['sim', 'compiled'])
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 1), (129, 2)])
def test_two_round_replay(trajectory, nenv, group, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    trace, reference = trajectory
    widths = [field[0].size for field in trace[0].values()]
    kernel = _two_rounds(group, widths)
    lanes = np.zeros(128 * group, dtype=int)
    lanes[:nenv] = np.random.default_rng(142).permutation(np.arange(nenv) % 2)

    def pack(field):
        dtype = np.float32 if field.dtype.kind == 'f' else np.int32
        return field[lanes].astype(dtype).reshape(128, group, -1, 1)

    state = [pack(field) for field in trace[0].values()]
    for first in range(1, len(trace), 2):
        args = list(state)
        for step in (first, first + 1):
            active = step <= reference['solver_niter']
            args.append(pack(active))
            for value in trace[min(step, len(trace) - 1)].values():
                candidate = value.copy()
                candidate[~active] = -1000 - step
                args.append(pack(candidate))
        if compiled:
            folder = tmp_path / str(first)
            folder.mkdir()
            state, _, _ = compile_program(SimpleNamespace(function=kernel), args, folder)
        else:
            with _testing.simulator_only():
                state = nki.simulate(kernel)(*args)
        expected = trace[first + 1] if first + 1 < len(trace) - 1 else reference
        got = {name: result.reshape(-1, *expected[name].shape[1:])[:nenv]
               for name, result in zip(replay.FIELDS, state, strict=True)}
        want = {name: field[lanes[:nenv]] for name, field in expected.items()}
        replay.assert_newton_stop_replay(got, want, np.float32)
        for name, field in want.items():
            np.testing.assert_array_equal(got[name], field.astype(got[name].dtype), err_msg=name)

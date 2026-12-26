from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as numpy_ref
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state

FIELDS = ('qpos', 'qvel', 'act', 'time')


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state

    cx = _conv.Context(group)
    state = [cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1)]
    rates = [cx.temp(3, width) for width in (model.nv, model.nv, model.na)]
    destinations = []
    for row, weight in enumerate((0.5, 0.5, 1.0)):
        stage = _rk4_stage_state.emit(cx, model, *state, *(rate.rows(row, 1) for rate in rates),
                                      weight * model.opt.timestep)
        destinations.extend(tile.slot for tile in stage if tile.shape[1])
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    inputs = tuple(tile.slot for tile in (*state, *rates) if tile.shape[1])
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(first, second, third, fourth, fifth, sixth=None, seventh=None):
        args = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for arg, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[arg])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in destinations:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('name,nenv,group', [('pendula', 7, 1), ('actuator/general_dyntype.xml', 129, 2),
                                             ('humanoid', 1, 1)])
def test_three_stages(name, nenv, group, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model(name)
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(np.float32)
    initial = loader.put_data(mjm, testing.states(mjm, nenv, seed=91), model, dtype=np.float32)
    rng = np.random.default_rng(713)
    derivatives = []
    for stage in range(3):
        direction = initial.qvel if not stage else rng.normal(size=initial.qvel.shape).astype(np.float32)
        if stage and nenv > 1:
            direction[0] = 0
        derivatives.append((direction, rng.normal(size=initial.qvel.shape).astype(np.float32),
                            rng.uniform(2, 5, initial.act.shape).astype(np.float32)))
    lanes = np.arange(128 * group) % nenv
    arrays = [getattr(initial, field).reshape(nenv, 1, -1) for field in FIELDS]
    arrays.extend(np.stack(rates, axis=1) for rates in zip(*derivatives, strict=True))
    args = [array[lanes].reshape(128, group, *array.shape[1:]) for array in arrays if array.size]
    kernel, peak = _wrapper(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    outputs = iter(outputs)
    for stage in (1, 2, 3):
        expected = numpy_ref.run(model, initial, derivatives, stage)
        want = {field: getattr(expected, field) for field in FIELDS}
        got = {}
        for field, reference in want.items():
            if reference.size:
                output = next(outputs)
                assert output.shape == (128, group, 1, reference.size // nenv)
                got[field] = output.reshape(128 * group, -1)[:nenv].reshape(reference.shape)
            else:
                got[field] = np.empty_like(reference)
        testing.assert_fields(got, want, 'integrate_rk4', name, np.float32)
    assert next(outputs, None) is None


_TABLEAU = ((0.5,), (0, 0.5), (0, 0, 1))
_FIELDS = ("qpos", "qvel", "act", "time")


def _reference(mjm, initial, derivatives, row):
    timestep = float(initial.dtype.type(mjm.opt.timestep))
    position_rate, qacc, act_dot = (
        sum(weight * derivative[index].astype(np.float64) for weight, derivative in zip(row, derivatives, strict=True))
        for index in range(3)
    )
    qpos = initial.qpos.astype(np.float64)
    for position, velocity in zip(qpos, position_rate, strict=True):
        mujoco.mj_integratePos(mjm, position, velocity, timestep)
    return dict(qpos=qpos, qvel=initial.qvel.astype(np.float64) + timestep * qacc,
                act=initial.act.astype(np.float64) + timestep * act_dot,
                time=initial.time.astype(np.float64) + sum(row) * timestep)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("name", ["pendula", "humanoid", "actuator/general_dyntype.xml"])
def test_stages_from_step_start(name, nenv, dtype):
    mjm = testing.model(name)
    mjm.opt.timestep = 0.125
    if mjm.na:
        mjm.dof_dampingpoly[:] = 1
        mjm.actuator_actlimited[:] = True
        mjm.actuator_actrange[:] = [-0.1, 0.1]
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, testing.states(mjm, nenv, seed=790), model, dtype=dtype)
    original = {name: getattr(initial, name).copy() for name in _FIELDS}
    rng = np.random.default_rng(130)
    derivatives = []
    for stage, row in enumerate(_TABLEAU, start=1):
        position_rate = initial.qvel if stage == 1 else rng.normal(size=initial.qvel.shape).astype(dtype)
        if nenv > 1 and stage > 1:
            position_rate[0] = 0
        derivatives.append((position_rate, rng.normal(size=initial.qacc.shape).astype(dtype),
                            rng.uniform(2, 4, initial.act.shape).astype(dtype)))
        expected = _reference(mjm, initial, derivatives, row)
        output = _rk4_stage_state.run(model, initial, derivatives, stage)
        testing.assert_fields({field: getattr(output, field) for field in _FIELDS}, expected,
                              "integrate_rk4", model=name, dtype=dtype)
        for field in _FIELDS:
            np.testing.assert_array_equal(getattr(initial, field), original[field])
        for field in ("qacc_warmstart", "qacc", "act_dot", "ctrl"):
            assert getattr(output, field) is getattr(initial, field)

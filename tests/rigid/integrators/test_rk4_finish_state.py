from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state

FIELDS = ('qpos', 'qvel', 'act')


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_finish_state as _rk4_finish_state

    cx = _conv.Context(group)
    state = [cx.temp(1, width) for width in (model.nq, model.nv, model.na)]
    rates = [cx.temp(4, width) for width in (model.nv, model.nv, model.na)]
    input_bytes = cx.live
    outputs = _rk4_finish_state.emit(cx, model, *state, *rates)
    assert [tile.shape for tile in outputs] == [tile.shape for tile in state]
    assert cx.live == input_bytes + 4 * group * (model.nq + model.nv + model.na)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    inputs = tuple(tile.slot for tile in (*state, *rates) if tile.shape[1])
    destinations = tuple(tile.slot for tile in outputs if tile.shape[1])
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(first, second, third, fourth, fifth=None, sixth=None):
        args = (first, second, third, fourth, fifth, sixth)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[-1] else None
                 for index, shape in enumerate(shapes)]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in destinations:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return kernel, cx


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('name,nenv,group,zero', [('ball', 1, 1, False), ('pendula', 7, 1, False),
                                                  ('ball', 129, 2, False), ('ball', 7, 1, True)])
def test_finish(name, nenv, group, zero, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    if name == 'ball':
        mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="ball" name="j"/>
          <geom size="0.1"/></body></worldbody><actuator><general joint="j" dyntype="integrator"/>
          </actuator></mujoco>''')
    else:
        mjm = testing.model(name)
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(np.float32)
    initial = loader.put_data(mjm, testing.states(mjm, nenv, seed=156), model, dtype=np.float32)
    rng = np.random.default_rng(615)
    widths = (model.nv, model.nv, model.na)
    rates = [rng.normal(size=(nenv, 4, width)).astype(np.float32) for width in widths]
    if zero:
        for rate in rates:
            rate.fill(0)
    stages = [tuple(rate[:, stage] for rate in rates) for stage in range(4)]
    reference = _rk4_final_state.run(model, initial, stages)
    expected = {field: getattr(reference, field) for field in FIELDS}
    arrays = [getattr(initial, field)[:, None, :] for field in FIELDS]
    lanes = np.arange(128 * group) % nenv
    args = [array[lanes].reshape(128, group, *array.shape[1:]) for array in (*arrays, *rates) if array.size]
    kernel, cx = _wrapper(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    actual = {}
    nonempty = [field for field in FIELDS if expected[field].size]
    for field, output in zip(nonempty, outputs, strict=True):
        width = expected[field].shape[1]
        assert output.shape == (128, group, 1, width)
        actual[field] = output.reshape(-1, width)[:nenv]
    for field in FIELDS:
        if field not in nonempty:
            actual[field] = np.empty((nenv, 0), dtype=np.float32)
    _testing.assert_kernel_fields('integrate_rk4', name, actual, expected)

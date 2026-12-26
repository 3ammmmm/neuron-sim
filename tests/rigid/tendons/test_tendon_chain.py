"""Independent contact witnesses and simulator checks on the tendon chain models.
"""


import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import STAGES
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref
from tests.rigid.tendons.test_tendon import _CHAIN_OUT_OF_ORDER_XML, _IDLERS, _MOVING, _SLIDE

CASES = {'slide': (_SLIDE, 2, [0.], [-.5]), 'idlers': (_IDLERS, 2, [0.], [1.]),
         'moving': (_MOVING, 3, [0.] * 4, [-.195, 1.422, 1.193, 1.032]),
         'out_of_order': (_CHAIN_OUT_OF_ORDER_XML, 2, [-.373, .620, -.475, .972, -.808, 1.113, .015, .676], None)}


@pytest.mark.simulator
def test_prefix_ranks_preserve_node_order():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.rigid.tendons.tendon_chain import kernel as _tendon_chain
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    count = 5
    context = _conv.Context(1)
    inputs = context.temp(count, 1)
    work = _tendon_chain._Work(context)
    path = [inputs.rows(idx, 1) for idx in range(count)]
    sentinel = 2 * count + 1
    packed = work.pack(_tendon_chain._compact(work, path, work.const(path[0], 0), work.const(path[0], sentinel)))
    shapes, ops, dest = tuple(context.shapes), tuple(context.ops), packed.slot

    @nki.jit
    def pack_kernel(values):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=values)
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[dest])
        return result

    lane = np.arange(128)[:, None]
    ordinal = np.arange(count)
    nodes = np.where((lane >> ordinal) & 1, 2 * ordinal + 1 + (lane >> 5) % 2, 0)
    expected = np.asarray([list(row[row != 0]) + [sentinel] * (count - np.count_nonzero(row)) for row in nodes])
    with _testing.simulator_only():
        got = nki.simulate(pack_kernel)(nodes.astype(np.float32).reshape(shapes[0]))
    np.testing.assert_array_equal(got.reshape(nodes.shape), expected)


def _fixture(name, nenv):
    xml, count, all_on, skipped = CASES[name]
    source = mujoco.MjModel.from_xml_string(xml)
    states = []
    for values in (all_on, skipped):
        state = mujoco.MjData(source)
        if values is None:
            state.qpos[:] = source.key_qpos[0]
        else:
            state.qpos[-len(values):] = values
        states.append(state)
    states = testing.staged(source, states, *STAGES)
    contacts = testing.staged(source, states, 'mj_tendon')
    assert contacts[0].ten_wrapnum[0] == 2 + 2 * count
    assert contacts[1].ten_wrapnum[0] < 2 + 2 * count
    model = loader.put_model(source)
    data = loader.put_data(source, [states[idx % 2] for idx in range(nenv)], model, np.float32)
    return model, data


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
@pytest.mark.parametrize('nenv,group', [(7, 4), (1, 1), (129, 1)])
def test_chain_sim(name, nenv, group):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import kernel_contract_checks as _testing

    model, data = _fixture(name, nenv)
    kernel = tendon.build(model, group)
    assert 0 < kernel.sbuf_peak <= 212984
    reference = numpy_ref.run(model, data)
    with _testing.simulator_only():
        got = kernel.simulate(data)
    _testing.assert_kernel_fields('tendon', '*', {key: getattr(got, key) for key in kernel.writes},
                                 {key: getattr(reference, key) for key in kernel.writes})


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_kernel_contract(name, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    path = tmp_path / f'{name}.xml'
    path.write_text(CASES[name][0])
    _testing.check_against_reference('tendon', str(path), 7, 1, 79)
    _testing.check_padding('tendon', str(path))
    for group in (1, 4):
        assert _testing.check_capacity('tendon', str(path), group) > 0
    seconds = _testing.check_compiles('tendon', str(path))
    assert seconds > 0


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiled_chain(name, tmp_path):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from tests.support import compiled
    from tests.support import kernel_contract_checks as _testing

    model, data = _fixture(name, 7)
    kernel = tendon.build(model)
    compiler = compiled.fresh()
    _, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                       artifacts_dir=str(tmp_path), simulate_compiled=True)
    reference = numpy_ref.run(model, data)
    want = {key: getattr(reference, key) for key in kernel.writes}
    got = {key: array.reshape(128, *want[key].shape[1:])[:7]
           for key, array in zip(kernel.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields('tendon', '*', got, want)

"""C-checked contact frames through the model-bound material kernel.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.contact.material.material_response_step import reference
from neuron_sim.contact.material.material_response_step import static as contract
from neuron_sim.runtime import launcher, loader
from tests.contact.material.test_material_response_step import NEAR, RULES, _bind, _frame
from tests.solver.core.test_iterative_step_state import assemble, scene
from tests.support.cases.material_step_reference import material_case
from tests.support.chip_probe import resources

LEVELS = pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                              pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
equal = np.testing.assert_array_equal


def execute(module, model, data, compiled, folder, monkeypatch, group=1):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    program = module.build(model, group)
    binding = module.BINDING
    assert (program.segment, program.reads, program.writes) == (binding.segment, binding.reads, binding.writes)
    assert program is module.build(model, group) and program.sbuf_peak <= _conv.CAPACITY
    if not compiled:
        with _testing.simulator_only():
            if group == 1:
                result = launcher.run_segment(model, data, ops.unit_of(module), device='sim')
                assert launcher.last_run()['kernel_module'] == ops.label(ops.unit_of(module), 'kernel')
            else:
                result = program.simulate(data)
    else:
        from nki import _config

        from tests.support.compiled import compile_trn2

        chunks = {name: [] for name in binding.writes}
        for batch, args in enumerate(program.batches(data)):
            path = folder / f'{binding.segment}-{batch}'
            path.mkdir(parents=True)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,debug_info_writer'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
            stats = resources(path)
            assert stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            for name, output in zip(binding.writes, outputs, strict=True):
                chunks[name].append(output.reshape(128 * group, *getattr(data, name).shape[1:]))
        result = data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})
    assert type(result) is type(data)
    for name, value in vars(data).items():
        if name not in binding.writes:
            assert getattr(result, name) is value
    return result


def compare(binding, result, expected):
    for name in binding.writes:
        actual, want = getattr(result, name), getattr(expected, name)
        assert actual.shape == want.shape and actual.dtype == want.dtype == np.float32
        error = np.abs(actual.astype(float) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(float))))
        assert (ratio <= 1).all(), name
        equal(actual[want == 0], 0)


@pytest.mark.simulator
@LEVELS
@pytest.mark.parametrize('rule', RULES)
def test_batch_rule(rule, compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch

    assert dispatch.BINDING is contract.BINDING
    source, _ = material_case(np.float32, priorities=(1, 1))
    base = loader.put_model(source)
    speeds = [-2, -2, .5, -1, -.5, -4, -1]
    data, _, _ = _frame(source, base, np.float32, [NEAR] * 3 + [.25] + [NEAR] * 3, speeds)
    table = np.array([[[.25, .125], [.75, .25]], [[.5, .25], [1, .125]], [[1, 0], [1, 0]],
                      [[1, 0], [1, 0]], [[1, .625], [.75, 0]], [[.125, 0], [.5, 0]], [[0, 0], [0, 0]]], np.float32)
    model, batch = _bind(base, data, table, rule)
    batch.restitution_target.fill(99)
    out = execute(dispatch, model, batch, compiled, tmp_path, monkeypatch)
    compare(contract.BINDING, out, reference.run(model, batch))
    equal(batch.restitution_target, 99)
    equal(out.normal_velocity[:, 0], [-2, -2, .5, 0, -.5, -4, -1])
    equal(out.restitution_target[:, 0], [2 * RULES[rule](.25, .75), 2 * RULES[rule](.5, 1), 0, 0, 0,
                                         4 * RULES[rule](.125, .5), 0])


@pytest.mark.simulator
@LEVELS
@pytest.mark.parametrize('reverse', [False, True])
def test_priority(reverse, compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch

    source, _ = material_case(np.float32, priorities=(1, 2) if reverse else (2, 1), swapped=reverse)
    base = loader.put_model(source)
    data, _, _ = _frame(source, base, np.float32, [NEAR], [-2])
    model, batch = _bind(base, data, np.array([[[.5, .25], [.875, .125]]], np.float32), 'min')
    if reverse:
        batch = batch.replace(contact_geom=batch.contact_geom[..., ::-1], contact_frame=-batch.contact_frame)
    out = execute(dispatch, model, batch, compiled, tmp_path, monkeypatch, group=2)
    compare(contract.BINDING, out, reference.run(model, batch))
    equal(out.restitution_target, 1.75 if reverse else 1.)


@pytest.mark.simulator
@LEVELS
def test_capacity_and_order(compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch

    models = scene(dim=1)
    heights = [[.1875, .21875, .21875], [.21875, .5, .1875], [.5, .5, .5]]
    for dtype in (np.float64, np.float32):
        state = assemble(models, heights, dtype, [[-2, -3, -4]] * 3)
        ids = state.data.contact_cand
        assert ids[0, 0] == 0 and ids[0, 1] in (1, 2)
        equal(ids[1:], [[2, 0], [-1, -1]])
    table = np.array([[[.25, 0], [.75, 0], [.5, 0], [1, 0]]] * 3, np.float32)
    model, batch = _bind(state.model, state.data, table, 'mean')
    out = execute(dispatch, model, batch, compiled, tmp_path, monkeypatch)
    compare(contract.BINDING, out, reference.run(model, batch))
    equal(out.restitution_target[1:], [[2.5, 1], [0, 0]])


@pytest.mark.simulator
@LEVELS
def test_reimpact(compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material import contact_material_dispatch as dispatch

    source, _ = material_case(np.float32, priorities=(1, 1))
    base = loader.put_model(source)
    table = np.array([[[.25, 0], [.75, 0]], [[.5, 0], [1, 0]]], np.float32)
    batch = None
    for index, (height, speed) in enumerate([(NEAR, -2), (NEAR, 1), (.25, -3), (NEAR, -4)]):
        data, _, _ = _frame(source, base, np.float32, [height] * 2, [speed, speed])
        if batch is None:
            model, batch = _bind(base, data, table, 'mean')
        else:
            batch = batch.replace(**vars(data), geom_material=table[::-1])
        expected = reference.run(model, batch)
        batch = execute(dispatch, model, batch, compiled, tmp_path / str(index), monkeypatch)
        compare(contract.BINDING, batch, expected)
        equal(batch.restitution_target[:, 0], [[1, 1.5], [0, 0], [0, 0], [3, 2]][index])

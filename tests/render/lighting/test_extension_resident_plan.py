"""Resident admission and physical indexing, without a Trainium runtime."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.sim import Sim
from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.lighting.render_light_step import static as render_light_step
from tests.runtime.test_step_extension_behaviour import ADVANCE, SOLVE, XML, _build
from tests.runtime.test_step_extension_behaviour import implementations as implementations
from tests.constraint.core.test_efc_jac import compile_program

FRAME = XML.replace('<worldbody>', '<worldbody><camera resolution="1 1" pos="0 0 1"/><light pos="0 0 1"/>')
PASSES = (raster.BINDING, render_light_step.BINDING)
NAMES = tuple(item.segment for item in PASSES)


def history(model, G=1):
    from neuron_sim.runtime import resident_plan as resident

    kernel = _build(ADVANCE, model, G)
    inputs = {'qvel': 'qvel', 'memory': 'memory'}
    inner = resident.Plan(inputs, {'sum1': 'memory', 'sum2': 'memory'}, (
        resident.Stage('first', kernel, inputs, {'memory': 'sum1'}),
        resident.Stage('second', kernel, dict(inputs, memory='sum1'), {'memory': 'sum2'}),
    ), {'memory': 'sum2'})
    return resident.Plan(inputs, {'twice': 'memory', 'next_state': 'memory'}, (
        resident.Stage('nested', inner, inputs, {'memory': 'twice'}),
        resident.Stage('last', kernel, dict(inputs, memory='twice'), {'memory': 'next_state'}),
    ), {'memory': 'next_state'})


def solver(model, G=1):
    from neuron_sim.runtime import resident_plan as resident

    inputs = {name: name for name in SOLVE.binding.reads}
    outputs = {'qacc': 'accel', 'qfrc_constraint': 'force'}
    return resident.Plan(inputs, {'mid': 'memory', 'accel': 'qacc', 'force': 'qfrc_constraint'}, (
        resident.Stage('sum', _build(ADVANCE, model, G), {'qvel': 'qacc_smooth', 'memory': 'memory'},
                       {'memory': 'mid'}),
        resident.Stage('solve', _build(SOLVE, model, G), dict(inputs, memory='mid'), outputs),
    ), outputs)


def _fixture():
    model = step_extension.with_extensions(Sim(XML)._model, ADVANCE, SOLVE)
    data = SimpleNamespace(fields={name: ((1,), np.dtype('float32')) for name in ('qvel', 'memory', 'qacc',
                                                                                  'qacc_smooth', 'qfrc_constraint')})
    return model, data, ops.locate('slider_advance', 'kernel')


@pytest.mark.simulator
def test_nested_precedence():
    model, data, module = _fixture()
    module.build_resident = history
    module.build = lambda *args, **kwargs: pytest.fail('used single leaf')
    program = launcher._resident_kernel(model, data, ADVANCE.binding)
    assert [leaf.path for leaf in program.steps] == ['nested/first', 'nested/second', 'last']
    assert program.commits == {'memory': 'next_state'}
    assert launcher._resident_kernel(model, data, ADVANCE.binding) is program


@pytest.mark.simulator
def test_forward_admission():
    model, data, module = _fixture()
    module.build_resident = lambda *args, **kwargs: pytest.fail('advance on forward')
    ops.locate('slider_solve', 'kernel').build_resident = solver
    steps, programs = launcher._resident_steps(model, data, plan.forward_steps(plan.build_plan(model)))
    index, = programs
    assert steps[index].name == 'slider_solve'
    assert len(programs[index].steps) == 2


@pytest.mark.simulator
@pytest.mark.parametrize('bad', ['local', 'kernel', 'none', 'program'])
def test_bad_builder(bad):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime import resident_plan as resident

    model, data, module = _fixture()
    module.build_resident = lambda model, G: dict(local=_conv.LocalPlan(None), kernel=_build(ADVANCE, model),
                                                  none=None, program=resident.Program((), {}, {}, {}))[bad]
    with pytest.raises(TypeError, match='resident Plan'):
        launcher._resident_kernel(model, data, ADVANCE.binding)


@pytest.mark.simulator
def test_local_only():
    from neuron_sim.runtime import conv as _conv

    model, data, module = _fixture()
    module.build = lambda model, G: _conv.LocalPlan(None)
    with pytest.raises(launcher.MissingSegment, match='LocalPlan'):
        launcher._resident_kernel(model, data, ADVANCE.binding)


@pytest.mark.simulator
@pytest.mark.parametrize('bad', ['missing', 'extra', 'read', 'shape', 'dtype'])
def test_port_boundary(bad):
    model, data, module = _fixture()
    root = history(model)
    if bad == 'missing':
        root.outputs.clear()
    elif bad == 'extra':
        root.outputs['qacc'] = 'twice'
    elif bad == 'read':
        root.inputs['qacc'] = 'qacc'
    elif bad == 'shape':
        data.fields['memory'] = (2,), np.dtype('float32')
    else:
        data.fields['memory'] = (1,), np.dtype('int32')
    module.build_resident = lambda model, G: root
    with pytest.raises(ValueError, match='ports|memory'):
        launcher._resident_kernel(model, data, ADVANCE.binding)


@pytest.mark.simulator
@pytest.mark.parametrize('trim', [True, False])
def test_combined_frame(trim):
    from neuron_sim.render.lighting import render_light_resident

    def build(model):
        root = render_light_resident.build(model)
        if trim:
            for name in tuple(root.outputs):
                if name != 'raster_rgb':
                    del root.outputs[name]
        return root

    outputs = ('raster_rgb',) if trim else launcher.IMAGES
    chain = step_extension.ResidentChain(PASSES, outputs, ((NAMES, build),))
    sim = Sim(FRAME)
    step_extension.enable(sim, chain)
    data = SimpleNamespace(fields={name: (value.shape[1:], value.dtype) for name, value in vars(sim._data).items()
                                   if isinstance(value, np.ndarray)})
    steps, programs = launcher._resident_steps(sim._model, data, plan.build_plan(sim._model).steps)
    index, = programs
    assert steps[index].outputs == chain.outputs
    assert [leaf.path for leaf in programs[index].steps] == list(NAMES)
    assert set(programs[index].commits) == set(chain.outputs)


@pytest.mark.parametrize('names', [(NAMES[::-1],), (NAMES, NAMES), (('raster', 'raster'),)])
def test_bad_groups(names):
    chain = step_extension.ResidentChain(PASSES, groups=tuple((group, history) for group in names))
    with pytest.raises(ValueError, match='overlapping|consecutive'):
        step_extension.with_extensions(Sim(FRAME)._model, chain)


@pytest.mark.simulator
def test_interleaved_spans():
    from neuron_sim.render.lighting.shadow_resident import Span

    spans = [Span(1, 0, 3, 'blue'), Span(0, 0, 4, 'red'), Span(1, 3, 1, 'green')]
    assert list(launcher._pieces((2, 1, 2, 3), spans, 2)) == [
        ('blue', ((6, 0, 6), (18, 6, 3))), ('red', ((0, 0, 6), (12, 6, 6))), ('green', ((21, 0, 3),))]


@pytest.mark.simulator
@pytest.mark.parametrize('span', [lambda Span: Span(2, 0, 1, 'b'), lambda Span: Span(1, 1, 1, 'b'),
                                  lambda Span: Span(1, 0, 2, 'b'), lambda Span: Span(0, 0, 1, 'b')])
def test_reject_bad_coverage(span):
    from neuron_sim.render.lighting.shadow_resident import Span

    span = span(Span)
    with pytest.raises(ValueError, match='span'):
        list(launcher._pieces((2, 1, 1), [Span(0, 0, 1, 'a'), span], 1))


@pytest.mark.simulator
@pytest.mark.compiled
def test_group_splice(tmp_path):
    from neuron_sim.render.lighting.shadow_resident import Span

    spans = [Span(1, 0, 2, 'right'), Span(0, 0, 2, 'left')]
    (_, pieces), _ = launcher._pieces((2, 3), spans, 2)
    kernel = launcher._splice((128, 2, 3), np.dtype('int32'), 384, pieces)
    previous = np.arange(768, dtype=np.int32).reshape(1, -1)
    block = -np.arange(384, dtype=np.int32).reshape(1, -1)
    expected = previous.copy()
    expected.reshape(128, 2, 3)[:2, 1] = block.reshape(128, 3)[:2]
    args = previous, block
    np.testing.assert_array_equal(kernel.simulate_batch(*args), expected)
    compiled, _, _ = compile_program(kernel, args, tmp_path)
    np.testing.assert_array_equal(compiled, expected)

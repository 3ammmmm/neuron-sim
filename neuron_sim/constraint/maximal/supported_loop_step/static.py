"""Model-local advance for supported point-joint graphs."""

from dataclasses import replace

import numpy as np

from neuron_sim.constraint.maximal.maximal_loop_step import static as base
from neuron_sim.constraint.maximal.maximal_loop_step.static import LoopModel
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.step_extension import StepExtension, with_extensions
from neuron_sim.types import Binding, make_data_class

STAGES = ()
SEGMENT = 'supported_loop_step'


def loop_model(model) -> LoopModel:
    """Resolve the graph independently of the public model's body count."""
    graph = model if isinstance(model, LoopModel) else model.stat.get(SEGMENT)
    if not isinstance(graph, LoopModel):
        raise ValueError(f'expected LoopModel in stat[{SEGMENT!r}]')
    return graph


def _dimension(dim):
    if isinstance(dim, str):
        return lambda model: getattr(loop_model(model), dim)
    if callable(dim):
        return lambda model: dim(loop_model(model))
    return dim


def _ports(names):
    return tuple('loop_' + name for name in names)


BINDING = Binding(SEGMENT, _ports(base.BINDING.reads + ('resident',)), _ports(base.BINDING.writes + ('cycle',)))
FIELDS = tuple(FieldSpec('loop_' + spec.name, tuple(map(_dimension, spec.shape)), spec.kind,
                         SEGMENT, 'loop_' + spec.name, zero=spec.zero) for spec in base.FIELDS) + tuple(
    FieldSpec(name, (_dimension('nlink'),), 'bool', SEGMENT, name) for name in ('loop_resident', 'loop_cycle'))
ADVANCE = StepExtension(BINDING, 'advance', FIELDS)
LoopData = make_data_class(spec.name for spec in FIELDS)


def attach(model, graph: LoopModel):
    return with_extensions(replace(model, stat={**model.stat, SEGMENT: graph}), ADVANCE)


def layout(model, nenv, dtype):
    kinds = {'real': np.dtype(dtype), 'int': np.int32, 'bool': np.bool_}
    for spec in FIELDS:
        yield spec, (nenv, *field_shapes(spec, model)[0]), kinds[spec.kind]


def make_data(model, nenv, dtype):
    arrays = {spec.name: np.full(shape, spec.zero, kind) for spec, shape, kind in layout(model, nenv, dtype)}
    arrays['loop_xquat'][..., 0] = 1
    return LoopData(nenv, dtype, **arrays)

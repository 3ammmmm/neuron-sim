"""Quadratic PIC ports for a caller-owned composite advance.

The fused eight-neighbor MPM step is not a prefix of this chain. Geometry
and wall velocity are outputs here, even though the MPM step state lists them as inputs.
"""

import numpy as np

from neuron_sim.runtime import launcher, layout
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import static as rigid
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="mpm_rigid_ports",
    summary="Quadratic PIC ports that run grid rebuild, rigid exchange and gather as one caller-owned advance.",
    reference=(),
    kernel=(),
    static=(),
    host=("STAGES", "build", "run", "run_reference"),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = (rigid.REBUILD, rigid.BINDING, rigid.GATHER)
_WRITES = tuple(name for stage in STAGES for name in stage.writes)
_CLEAR = tuple(name for name in state.CLEAR if name not in _WRITES)


def build(model, segment='mpm_rigid_step'):
    """Declare one advance under the enclosing segment's module name."""
    return model.cache((__name__, segment), lambda: _declare(model, segment))


def _declare(model, segment):
    plan = state.build(model, 0)
    if plan.dimensions.nneighbor != 27:
        raise ValueError('quadratic exchange requires 27 neighbors')
    fields = plan.fields + rigid.FIELDS
    produced = set()
    inputs = set(plan.binding.reads) - {'grid_position', 'wall_velocity'}
    for stage in STAGES:
        inputs.update(set(stage.reads) - produced)
        produced.update(stage.writes)
    reads = tuple(spec.name for spec in fields if spec.name in inputs)
    return StepExtension(Binding(segment, reads, _WRITES + _CLEAR), 'advance', fields)


def run(model, data, dispatch):
    """Call dispatch(model, projected_data, binding) once per declared stage.

    The caller supplies current contacts, identities and aligned history.
    Only declared outputs can feed subsequent stages or replace batch fields.
    """
    extension = build(model)
    kinds = {'real': data.dtype, 'int': np.int32, 'bool': np.bool_}
    for spec in extension.state:
        value = getattr(data, spec.name)
        shape = (data.nenv, *layout.field_shapes(spec, model)[0])
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != kinds[spec.kind]:
            raise ValueError(f'invalid exchange field: {spec.name}')

    version = data.particle_version
    if (np.any(version < 0) or np.any(version == np.iinfo(np.int32).max)
            or np.any(data.grid_version != version) or np.any(data.response_version != version)):
        raise ValueError('expected committed particle, grid and response versions')
    target = version + 1
    if np.any(data.contact_version != target):
        raise ValueError('stale contact version')

    current = data
    for stage, stamp in zip(STAGES, ('grid_version', 'response_version', 'particle_version'), strict=True):
        ports = launcher._ports(model, current, stage)
        result = dispatch(model, ports, stage)
        current = launcher._commit(current, ports, result, stage, forward=False)
        if np.any(getattr(current, stamp) != target):
            raise ValueError(f'{stage.segment}: stale {stamp}')
    return current.replace(**{name: np.zeros_like(getattr(data, name)) for name in _CLEAR})


def run_reference(model, data):
    """Explicit exchange reference chain; never selected as a device fallback."""
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as numpy_ref

    calls = {rigid.REBUILD: numpy_ref.rebuild, rigid.BINDING: numpy_ref.run, rigid.GATHER: numpy_ref.gather}
    return run(model, data, lambda model, ports, stage: calls[stage](model, ports))

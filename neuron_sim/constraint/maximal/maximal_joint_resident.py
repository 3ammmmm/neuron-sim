"""One joint-step sweep over the explicitly declared maximal-coordinate population."""

from dataclasses import replace

import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.constraint.maximal.maximal_joint_step import kernel as maximal_joint_step
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.runtime.plan import declarations

OPERATOR = Operator(
    name="maximal_joint_resident",
    summary="Resident joint-step sweep over the declared maximal-coordinate population.",
    reference=(),
    kernel=("build", "constants", "plan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)


def _advance(model):
    items = [item for item in declarations(model) if isinstance(item, adapter.MaximalJointAdvance)]
    if len(items) != 1 or items[0].binding != adapter.BINDING or items[0].phase != 'advance':
        raise ValueError('expected one declared maximal joint advance')
    item = items[0]
    if not item.joints:
        raise NotImplementedError('maximal_free_motion: a maximal population without joints is not in the '
                                  'resident maximal joint program; use device "cpu" or "simulator"')
    return item


def constants(model, nenv):
    """Initial upload only: model clock and ordered geometry, not extension state."""
    geometry = maximal_joint_step._geometry(_advance(model).joints)
    return {'maximal_dt': np.full(nenv, model.opt.timestep, np.float32),
            'maximal_joints': np.broadcast_to(geometry, (nenv, *geometry.shape))}


def plan(model):
    """Typed child plan. The parent must provide extension ports, never base poses."""
    item = _advance(model)
    ports = {spec.name: resident.Tensor(layout.field_shapes(spec, model)[0],
                                        nl.float32 if spec.kind == 'real' else nl.int32)
             for spec in item.state}
    nbody, = ports['maximal_mass'].shape
    ports.update(maximal_dt=resident.Tensor(()), maximal_joints=resident.Tensor((len(item.joints), 21)))
    reads = tuple('maximal_' + name for name in BINDING.reads)
    writes = item.binding.writes
    kernel = model.cache(__name__, lambda: replace(maximal_joint_step.build(nbody, item.joints),
                                                  input_names=reads, output_names=writes))
    inputs = {name: name for name in reads}
    outputs = {name: 'next_' + name for name in writes}
    stage = resident.Stage(BINDING.segment, kernel, inputs, outputs.copy(), model=model, auxiliary=ports)
    return resident.Plan({name: ports[name] for name in reads},
                         {value: ports[name] for name, value in outputs.items()}, (stage,), outputs)


def build(model):
    """Build a standalone Program for Bound with extension-backed DeviceData.

    The resident plan's ordinary root resolver only knows layout.table. Resolve this single
    stage against its declared extension tensors instead, retaining leaf checks.
    """
    node = plan(model)
    stage, = node.steps
    specs = {**node.inputs, **node.values}
    leaf = resident._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs)
    return resident.Program((leaf,), specs, {name: name for name in node.values}, node.outputs)

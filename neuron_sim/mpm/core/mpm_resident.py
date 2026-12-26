"""One fixed-topology PIC frame over already resident MPM extension fields."""

from dataclasses import replace

import numpy as np

from neuron_sim.mpm.core import mpm_step_state
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_resident",
    summary="One fixed-topology PIC frame over already resident MPM extension fields.",
    reference=(),
    kernel=("build", "BINDING", "bind"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

# The binding of ``mpm_step_entry.kernel`` (the same value), built here so a host that only compares bindings
# never imports the kernel, the resident plan or their NKI toolchain.
BINDING = replace(mpm_step_state.BINDING, segment='mpm_step_entry')


def build(model):
    """Return a G=1 Program. Only physical ports need DeviceData handles.

    A model whose MPM step spans P > 1 partitions per environment gets the wide step (``mpm_step_entry.build``
    returns it); every value then carries its port's placement and the program launches once per 128 / P
    environments. With one partition per environment the program is today's.
    """
    from neuron_sim.mpm.core.mpm_step_entry import kernel as mpm_step_entry
    from neuron_sim.runtime import device as _device, resident_plan as _resident_plan

    layout = mpm_step_state.build(model, 1, np.float32)
    if layout.materials is not None:
        raise NotImplementedError('resident PIC does not support fiber ports')
    kernel = mpm_step_entry.build(model)
    ports = dict.fromkeys(kernel.input_names + kernel.output_names)
    fields = {
        name: _resident_plan.Tensor(layout.shapes[name][1:], _device._physical_dtype(layout.dtypes[name]),
                                    kernel.placement(name))
        for name in ports
    }
    # The kernel reads only the ports it uses (mpm_step_entry.UNREAD are left out); it writes every port.
    inputs = {name: name for name in kernel.input_names}
    commits = {name: 'next_' + name for name in kernel.output_names}
    specs = {name: fields[name] for name in inputs}
    specs.update({value: fields[name] for name, value in commits.items()})
    slots = {value: value for value in commits.values()}
    stage = _resident_plan.Stage(BINDING.segment, kernel, inputs, commits, auxiliary=fields)
    leaf = _resident_plan._leaf(stage, model, stage.name, inputs, commits, specs)
    return _resident_plan.Program((leaf,), specs, slots, commits, kernel.partitions)


def bind(model, data):
    """Bind once; repeated run() calls rotate history and replace all scratch."""
    from neuron_sim.runtime import resident_plan as _resident_plan

    return _resident_plan.Bound(build(model), data)

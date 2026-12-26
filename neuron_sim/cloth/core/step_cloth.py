"""Opt-in float32 cloth advance for public Sim schedules.

The public route is sim.attach(ns.cloth.Options(...)) and sim.solver('cloth'). enable() is the
lower-level function: it declares the same advance on a Sim with nothing else attached and gives no
solver handle.
"""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, step_extension
from neuron_sim.cloth.core.cloth_step_entry import host as cloth_step_entry_host
from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_step_entry
from neuron_sim.cloth.core import cloth_step_state as state

OPERATOR = Operator(
    name="step_cloth",
    summary="Opt-in float32 cloth advance for public Sim schedules.",
    reference=(),
    kernel=(),
    static=(),
    host=("ClothAdvance", "extension", "write_position", "reset_rows", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True, kw_only=True)
class ClothAdvance(step_extension.StepExtension):
    material: tuple


def extension(model, **parameters):
    """Declare a resident advance without capturing a batch or its history."""
    material = cloth_step_entry_host.bind_material(model, **parameters)
    fields = tuple(replace(spec, shape=layout.field_shapes(spec, model)[0]) for spec in state.FIELDS)
    return ClothAdvance(cloth_step_entry.BINDING, 'advance', fields, material=material)


def _resident_model(sim):
    for item in step_extension.declarations(sim._model):
        if isinstance(item, ClothAdvance) and sim._device == 'trn':
            return item.material[0]
    raise ValueError('expected a resident cloth extension')


def write_position(sim, position, *, env_ids=None):
    """Apply prescribed positions between complete device steps, retaining history."""
    model = _resident_model(sim)
    rows = sim._env_ids(env_ids)
    if (not isinstance(position, np.ndarray) or position.dtype != np.float32
            or position.shape != (len(rows), model.nnode, 3) or not np.isfinite(position).all()):
        raise ValueError('invalid cloth positions')
    sim._store(step_extension.qualified_names(sim, 'cloth').get('position', 'position'), rows, position)


def reset_rows(sim, env_ids):
    """Restore selected cloth rows from the material model, leaving rigid state alone."""
    model = _resident_model(sim)
    rows = np.unique(sim._env_ids(env_ids))
    if not rows.size:
        return
    names = state.STATE + state.SCRATCH
    stored = step_extension.qualified_names(sim, 'cloth')
    values = sim.read(*(stored.get(name, name) for name in names), env_ids=rows)
    current = model.data_class(len(rows), np.float32, **{name: values[stored.get(name, name)] for name in names})
    clean = state.restore(model, current, current.env_id)
    for name in names:
        sim._store(stored.get(name, name), rows, getattr(clean, name))


def enable(sim, model, snapshot, **parameters):
    """Bind a packed cloth snapshot; read committed fields with step_extension.read_state.

    Material parameters follow cloth_step_entry.host.bind_material. By default the cloth
    advances by the same timestep as the rigid integrator.
    """
    if (snapshot.dtype != np.float32 or not snapshot.nenv or not model.nnode
            or snapshot.dtype != sim._data.dtype or snapshot.nenv != sim._data.nenv):
        raise ValueError('cloth advancement requires node capacity and a matching nonempty float32 snapshot')
    state.unpack(model, snapshot)
    parameters.setdefault('dt', sim._model.opt.timestep)
    advance = extension(model, **parameters)
    binding = advance.binding
    initial = {name: getattr(snapshot, name) for name in binding.reads}
    if sim._device in ('reference', 'trn'):
        step_extension.enable(sim, advance, **initial)
        if sim._device == 'reference':
            sim._model = replace(sim._model, stat={**sim._model.stat, binding.segment: advance.material})
        return

    # The kernel modules need the kernel toolchain; only the simulator path below loads them.
    from neuron_sim.cloth.core.cloth_batch_state import kernel as cloth_batch_state
    from neuron_sim.cloth.core.cloth_step_entry import kernel as cloth_step_entry_kernel
    from neuron_sim.runtime import conv as _conv

    program = cloth_step_entry_kernel.build(cloth_batch_state.Bound(advance.material), G=1)

    def run(ports, launch):
        current = model.data_class(**vars(ports))
        result = program.run(current, launch)
        return ports.replace(**{name: getattr(result, name) for name in binding.writes})

    step_extension.enable(sim, advance, **initial)
    sim._model.cache((_conv.__name__, binding.segment, 1), lambda: _conv.LocalPlan(run))

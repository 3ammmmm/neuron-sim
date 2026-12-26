"""One resident cloth update on a validated cloth snapshot."""

from dataclasses import replace

import nki
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.loads.cloth_aero_load import kernel as cloth_aero_load
from neuron_sim.cloth.core.cloth_full_step import kernel as cloth_full_step
from neuron_sim.cloth.core.cloth_node_step import kernel as cloth_node_step
from neuron_sim.cloth.core.cloth_batch_state import kernel as batch
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_step_entry import host

BINDING = replace(state.BINDING, segment='cloth_step_entry')
_FACE = ('wind', 'density', 'normal_coeff', 'tangent_coeff', 'lame_lambda', 'lame_mu')


def bind(model, **parameters):
    """Freeze shared material-order parameters (``host.bind_material``) for the device launch."""
    return batch.Bound(host.bind_material(model, **parameters))


def _faces(cx, model, nodes):
    fields = cx.fields
    count = model.nface
    virtual = np.arange(3 * count).reshape(count, 3)
    order = batch._match(cx, fields['face_id'], batch._index(cx, count))
    endpoints = batch._flat(cx, fields['faces'])
    gather = batch._match(cx, endpoints, nodes)
    scatter = batch._match(cx, nodes, endpoints)
    cx.fields = {name: batch._take(cx, order, fields[name]) for name in _FACE}
    cx.fields['reference'] = batch._flat(cx, batch._take(cx, order, fields['reference']), 3)
    for name in ('position', 'velocity'):
        cx.fields[name] = batch._take(cx, gather, fields[name])
    corners = cloth_full_step._membrane(cx, virtual)
    cx.fields['active'] = cx.binary('fill', fields['density'], 1.)
    for name in cloth_aero_load.BINDING.writes:
        cx.fields[name] = cx.temp(3 * count if name == 'node_force' else count, 1 if name in ('area', 'valid') else 3)
    cloth_aero_load.emit(cx, virtual.tolist())
    wind = batch._take(cx, scatter, cx.fields['node_force'])
    membrane = batch._take(cx, scatter, corners)
    cx.fields = fields
    return corners, wind, membrane


def emit(cx, model):
    """Gather the current fans before evaluating any load or advancing any node."""
    fields = cx.fields
    nodes = batch._index(cx, model.nnode)
    live = batch._prefix(cx, nodes, fields['count'])
    loads = batch._emit_loads(cx)
    result = {}
    if model.nface:
        result['triangle_force'], external, membrane = _faces(cx, model, nodes)
    else:
        external = cx.binary('fill', fields['position'], 0.)
    if model.nseam:
        result.update(point_force=loads['seam_point_force'], seam_active=loads['seam_active'],
                      seam_damage=loads['seam_damage'])
        cx.issue('add', external, external, loads['seam_node_force'])
    result['external_force'] = external
    total = cx.binary('add', external, membrane) if model.nface else external
    if model.nhinge:
        result.update(bending_force=loads['hinge_force'], rest_angle=loads['hinge_rest_angle'])
        total = cx.binary('add', total, loads['hinge_node_force'])
    cx.fields = dict(fields, external_force=total, fixed=cx.select(live, fields['fixed'], 1.),
                     velocity=batch._choose(cx, live, fields['velocity'], 0.), target_position=fields['position'],
                     target_velocity=cx.binary('fill', fields['velocity'], 0.))
    empty = np.empty((0, 3), int)
    motion = cloth_node_step.emit(cx, (model.nnode, empty, empty))
    result.update(zip(cloth_node_step.BINDING.writes, motion, strict=True))
    result['velocity'] = batch._choose(cx, live, result['velocity'], fields['velocity'])
    cx.fields = fields
    return result


def build_resident(m, G=1):
    """Adapt the model-local material binding to the public device schedule."""
    from neuron_sim.runtime.plan import declarations
    from neuron_sim.cloth.core import cloth_resident

    material = next((item.material for item in declarations(m) if getattr(item, 'binding', None) == BINDING
                     and hasattr(item, 'material')), None)
    plan = cloth_resident.build(batch.Bound(material if material is not None else m.stat[BINDING.segment]), G)
    return cloth_resident.public_plan(plan)


def build(m, G=1):
    """LocalPlan with one fused two-port NKI leaf per physical batch."""
    model, params = (m if isinstance(m, batch.Bound) else bind(m)).model
    if not model.nnode:
        raise ValueError('cloth advancement requires node capacity')
    specs = batch._load_specs(model.binding)
    sizes = batch._specs(model.binding)
    specs.update(count=sizes['count'], mass=sizes['mass'], dt=sizes['mass'], damping=sizes['mass'])
    constants = dict(params)
    if model.nface:
        specs.update(face_id=sizes['face_id'], faces=sizes['faces'], reference=(model.nface, 9, False))
        constants['reference'] = model.reference[model.binding.initial.faces].reshape(model.nface, 9)
        for name in _FACE:
            specs[name] = (model.nface, 3 if name == 'wind' else 1, False)
    leaf = batch._program(BINDING.segment, G, specs, lambda cx: emit(cx, model), {'seam_active'})

    def run(data, launch=None):
        if type(data) is not model.data_class or data.dtype != np.float32 or not data.nenv:
            raise ValueError('expected nonempty float32 data from this cloth binding')
        values = {}
        for name, (rows, width, _) in specs.items():
            if name in constants:
                shape = (rows, width) if width != 1 else (rows,)
                values[name] = np.broadcast_to(np.broadcast_to(constants[name], shape), (data.nenv, *shape))
            else:
                values[name] = getattr(data, name)
        packed = batch._pack(specs, values, data.nenv)
        if launch is None:
            def launch(program, *args):
                return nki.simulate(program.function)(*args)
        updates = batch._run(leaf, packed, launch)
        committed = {}
        for name in BINDING.writes:
            old = getattr(data, name)
            committed[name] = (updates[name].reshape(old.shape).astype(old.dtype, copy=False)
                               if name in updates else old.copy())
        return data.replace(**committed)

    return _conv.LocalPlan(run)

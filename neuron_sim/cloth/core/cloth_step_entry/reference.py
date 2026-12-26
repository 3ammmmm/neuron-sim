"""Advance one cloth snapshot in current storage order, with material-indexed loads."""

from dataclasses import replace
from functools import partial

import numpy as np

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state
from neuron_sim.cloth.loads.cloth_aero_load.reference import cloth_aero_load
from neuron_sim.cloth.core.cloth_full_step.reference import _membrane
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step

BINDING = replace(state.BINDING, segment='cloth_step_entry')
_WIRING = 'cloth_step_entry.wiring'


def run(model, data):
    """Use the frozen parameters attached by step_cloth.enable.

    With a cloth selection (``model.stat[_WIRING]``, see ``neuron_sim.cloth.wiring``) the selected bending
    and membrane variants replace the crease and SVK forces of each row, the selected stitch variant
    replaces the stitch damage advance, ``cloth_applied_force`` is added
    to the external force and written back as zero, the selected integrator replaces the SVK membrane
    and ``cloth_node_step``, and the selection's state fields pass through.
    """
    mesh, params = model.stat[BINDING.segment]
    wiring = model.stat.get(_WIRING)
    extra = {} if wiring is None else {name: np.array(getattr(data, name)) for name in wiring.fields}
    bending = membrane = stitching = integrator = None
    if wiring is not None:
        bending, membrane = wiring.variant('bending'), wiring.variant('membrane')
        integrator = wiring.variant('integrator')
        if wiring.variant('stitch') is not None:
            stitching = partial(wiring.variant('stitch'), mesh, wiring, data, extra)
    current = mesh.data_class(**{name: value for name, value in vars(data).items() if name not in extra})

    def material(prefix):
        return {key.removeprefix(prefix): value for key, value in params.items()
                if key.startswith(prefix) and key != 'seam_coordinate'}

    updated, bend, stitch = cloth_batch_state.loads(
        mesh.binding, state.unpack(mesh, current), crease=material('hinge_'), seam=material('seam_'),
        stitch_force=stitching)
    result = state.pack(mesh, updated).replace(bending_force=bend.force, point_force=stitch.point_force,
                                               external_force=stitch.node_force)
    dt = np.broadcast_to(params['dt'], (mesh.nnode,))
    damping = np.broadcast_to(params['damping'], (mesh.nnode,))
    face_params = {}
    if mesh.nface:
        for name in ('wind', 'density', 'normal_coeff', 'tangent_coeff', 'lame_lambda', 'lame_mu'):
            shape = (mesh.nface, 3) if name == 'wind' else (mesh.nface,)
            face_params[name] = np.broadcast_to(params[name], shape)
    for row, count in enumerate(data.count):
        live = (slice(row, row + 1), slice(None, count))
        position, velocity = data.position[live], data.velocity[live]
        faces, order = data.faces[row], data.face_id[row]
        if bending is not None:
            bending(mesh, wiring, data, result, extra, row)
        if mesh.nface:
            reference = mesh.reference[mesh.binding.initial.faces[order]]
            values = {name: value[order] for name, value in face_params.items()}
            if membrane is not None:
                membrane(mesh, wiring, data, result, extra, row)
            elif integrator is None:
                result.triangle_force[row] = _membrane(reference, position[:, faces], values['lame_lambda'],
                                                        values['lame_mu'])[0]
            air = cloth_aero_load(position, velocity, faces, values['wind'][None], values['density'],
                                  values['normal_coeff'], values['tangent_coeff'])
            result.external_force[live] += air.node_force
        if 'cloth_applied_force' in extra:
            result.external_force[live] += extra['cloth_applied_force'][live]
        if integrator is not None:
            integrator(mesh, wiring, data, result, extra, row, dt[:count], damping[:count])
            continue
        motion = cloth_node_step(faces, result.triangle_force[row:row + 1], data.hinges[row],
                                 result.bending_force[row:row + 1], result.external_force[live], data.mass[live],
                                 position, velocity, data.fixed[live], position, dt[:count], damping[:count])
        for name, value in motion._asdict().items():
            getattr(result, name)[live] = value
    if 'cloth_applied_force' in extra:
        extra['cloth_applied_force'].fill(0)
    return data.replace(**{name: getattr(result, name) for name in BINDING.writes}, **extra)

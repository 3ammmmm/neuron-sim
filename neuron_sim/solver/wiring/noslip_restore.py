"""Contact-local restoration plans at the boundary between the main solve and the NoSlip pass.

``sim.tool('noslip_restore')`` returns the current frame (contact identities and the NoSlip inputs) as a
host batch to keep. ``sim.tool('noslip_restore', saved=frame, mask=mask, contact_state=names)`` returns
the ``NoslipRestore`` of ``noslip_restore.restore_noslip(model, saved, current, mask)``: for the
environments selected by ``mask`` (``(nenv,)`` bool) the source slot of each current contact in the saved
frame, ``-1`` for a contact to initialize and ``-2`` for rows left alone. The declared contact-major
extension fields named in ``contact_state`` are copied from the saved frame into the simulation for the
next step. Needs ``Options(noslip_iterations=n)``. The frame holds ``contact_geom`` in model geom ids (the
convex pieces of decomposed meshes), as the solve stores it, not the MJCF ids of ``sim.read``.
"""

import numpy as np

from neuron_sim.runtime import attach, launcher, layout, loader, plan, step_extension
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.solver.noslip import noslip_restore
from neuron_sim.solver.noslip.noslip_step.static import BINDING
from neuron_sim.solver.wiring import _read

_IDENTITY = ('contact_cand', 'contact_geom', 'contact_dim', 'contact_pos', 'contact_frame', 'contact_dist',
             'contact_includemargin', 'efc_active')


def _frame(sim, names):
    """A host batch of the simulation's model holding copies of ``names``; other fields are blank."""
    state = {spec.name for item in plan.declarations(sim._model) if isinstance(item, plan.StepExtension)
             for spec in item.state}
    names = tuple(dict.fromkeys(names))
    values = _read.read(sim, *(name for name in names if name not in state))
    if state.intersection(names):
        values.update((name, value) for name, value in step_extension.read_state(sim).items() if name in names)
    blank = launcher.bind_batch(sim._model, loader.make_data(sim._model, sim._data.nenv, sim._data.dtype),
                                **_blank_inputs(sim))
    return blank.replace(**values)


def _blank_inputs(sim):
    """Blank arrays for the inputs of declared render chains (raster_uv with texture), which bind_batch needs."""
    model, nenv, dtype = sim._model, sim._data.nenv, np.dtype(sim._data.dtype)
    kinds = {'real': dtype, 'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}
    return {spec.name: np.full((nenv, *layout.field_shapes(spec, model)[0]), spec.zero, kinds[spec.kind])
            for item in plan.declarations(model) if isinstance(item, RenderChain) for spec in item.inputs}


def run(sim, saved=None, mask=None, contact_state=()):
    if not sim.solver('solver').options.noslip_iterations:
        raise ValueError('noslip_restore: needs the NoSlip stage; attach ns.solver.Options(noslip_iterations=n)')
    contact_state = tuple(contact_state)
    if saved is None:
        return _frame(sim, (*_IDENTITY, *BINDING.reads, *contact_state))
    if mask is None:
        raise ValueError('noslip_restore: give mask, one bool per environment')
    current = _frame(sim, (*_IDENTITY, *BINDING.reads, *contact_state))
    result = noslip_restore.restore_noslip(sim._model, saved, current, mask, contact_state=contact_state)
    if contact_state:
        attach.write_state(sim, **{name: getattr(result.data, name) for name in contact_state})
    return result

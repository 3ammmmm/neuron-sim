"""Tool glue of ``cloth_attachment_binding``: ``sim.tool('cloth_attachment_binding', anchors=..., attachments=...)``.

Compiles a cloth-to-rigid attachment declaration (``Anchor`` and ``Attachment`` records of
``neuron_sim.coupling.cloth_rigid.cloth_attachment_binding``) for the body count of the simulation's
model. The cloth model is the one of the attached cloth-rigid link, or ``mesh`` when it is given
(for example before ``sim.attach``). ``binding.links(env_id)`` of the returned ``AttachmentBinding``
is the ``attachments`` mapping that ``ns.coupling.Link("cloth", "rigid", ...)`` and
``sim.solver('coupling').write(attachments=...)`` take. Nothing is written.
"""

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined

__all__ = ['run']


def _attached_mesh(sim):
    solver = sim.solver('coupling')
    if solver.pair != ('cloth', 'rigid'):
        raise ValueError(f'cloth_attachment_binding: without mesh= it needs the cloth-rigid coupling link; '
                         f'attached: {_joined.attached(solver)}')
    mesh, _ = sim._model.stat[ops.locate('cloth_step_entry', 'reference').BINDING.segment]
    return mesh


def run(sim, anchors, attachments, mesh=None):
    """Return ``cloth_attachment_binding.bind(mesh, nbody, anchors, attachments)`` for ``sim``."""
    if mesh is None:
        mesh = _attached_mesh(sim)
    return ops.locate('cloth_attachment_binding', 'host').bind(mesh, sim._model.nbody, anchors, attachments)

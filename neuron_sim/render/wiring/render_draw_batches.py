"""Calls render_draw_batches for the simulation's device and returns the reference's record on every device."""

from neuron_sim import ops


def run(device, *, visibility, mesh_id, material_id, draw_class, mesh_range):
    """``render_draw_batches`` of a ``render_visibility`` result and the static draw keys of its instances.

    On a device the operator returns its outputs by name; they are returned as the reference's
    ``RenderDrawBatches``, as on ``"reference"``.
    """
    result = ops.run('render_draw_batches', visibility, mesh_id, material_id, draw_class, mesh_range, device=device)
    if device == 'reference':
        return result
    record = ops.reference('render_draw_batches', 'RenderDrawBatches')
    return record(**{name: result[name] for name in record._fields})

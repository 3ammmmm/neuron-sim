"""Calls render_instance_delta for the simulation's device and returns the reference's record on every device."""

from neuron_sim import ops


def run(device, *, current, previous, reset=False):
    """``render_instance_delta`` of two packed instance frames (``InstanceFrame``) of the same views.

    Pass this call's ``current`` as the next call's ``previous``. On a device the operator also returns
    the next frame; only the ``RenderInstanceDelta`` is returned, as on ``"reference"``.
    """
    result = ops.run('render_instance_delta', current, previous, reset, device=device)
    return result if device == 'reference' else result[0]

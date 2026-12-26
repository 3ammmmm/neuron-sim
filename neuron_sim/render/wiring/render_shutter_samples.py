"""Rigid body poses of the simulation sampled over camera shutter intervals between two pose commits."""

from neuron_sim import ops
from neuron_sim.render.wiring.render_pose_sample import frame


def run(time, xpos, xquat, device, shutter_open, shutter_close, fractions, previous=None, reset=False,
        body_ids=None):
    """Return ``{'samples': ShutterSamples, 'frame': PoseFrame}``.

    ``samples`` is the reference's ``ShutterSamples`` record on every device: on a device the operator
    returns its outputs by name, and they are returned in that record. ``frame`` is the current commit;
    pass it back as ``previous`` on the next call. Without ``previous`` the current commit is its own
    history (no pair: the current poses are held).
    """
    current = frame(time, xpos, xquat, body_ids)
    samples = ops.run('render_shutter_samples', current, current if previous is None else previous, shutter_open,
                      shutter_close, fractions, reset=reset, device=device)
    if device != 'reference':
        record = ops.reference('render_shutter_samples', 'ShutterSamples')
        samples = record(**{name: samples[name] for name in record._fields})
    return {'samples': samples, 'frame': current}

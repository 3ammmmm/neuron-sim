"""tgs_stick in place of the friction update of the TGS sweeps: anchors that stick until the friction disk is cut.

The sweeps solve the contact normals; then, once per substep and contact in slot order, tgs_stick
integrates the tangential drift of the contact (by candidate id) and requests its cancellation within
the friction disk of the substep's normal impulse; tgs_apply_tangent applies the increment. The
anchors are the extra state ``tgs_stick_*`` (the operator's StickHistory), carried across substeps
and frames.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.solver.wiring import _tgs

STATE = _tgs.STICK


def step(state, args):
    """Tangential hook of the TGS solve: the tgs_contact_joint hook and ``done()`` with the anchors to keep."""
    data = state.data
    contact_id = _tgs.contact_ids(state)
    history = ops.reference('tgs_stick', 'StickHistory')
    kept = [history(data.tgs_stick_contact_id, data.tgs_stick_valid, data.tgs_stick_tangent, data.tgs_stick_offset)]
    stick, apply = ops.reference('tgs_stick'), ops.reference('tgs_apply_tangent')

    def tangential(linear, angular, xquat, arm, contacts, mass, inertia, frame, response, impulse, friction, valid,
                   duration):
        env = np.arange(len(valid))[:, None]
        parts = []
        for slot in range(valid.shape[1]):
            row = np.s_[:, slot:slot + 1]
            index = env, contacts[:, slot]
            velocity, spin = linear[index], angular[index]
            point = velocity + np.cross(spin, arm[:, slot])
            tangent = frame[row][..., 1:, :]
            result = stick(contact_id[row], valid[row], tangent, (point[:, 1] - point[:, 0])[:, None], response[row],
                           np.zeros_like(impulse[row][..., 1:]), impulse[row][..., 0], friction[row], duration,
                           kept[0])
            linear[index], angular[index], _ = apply(velocity, spin, mass[:, slot], inertia[:, slot], arm[:, slot],
                                                     tangent[:, 0], result.delta[:, 0], valid[:, slot])
            impulse[:, slot, 1:] = result.impulse[:, 0]
            parts.append(result.history)
        kept[0] = history(*(np.concatenate(field, axis=1) for field in zip(*parts, strict=True)))

    def done():
        values = dict(zip(('tgs_stick_contact_id', 'tgs_stick_valid', 'tgs_stick_tangent', 'tgs_stick_offset'),
                          kept[0], strict=True))
        return {name: np.asarray(value).astype(getattr(data, name).dtype) for name, value in values.items()}

    return tangential, done

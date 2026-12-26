"""Stored mocap trajectory played back one sample per physical step, before each step."""

import hashlib

import numpy as np

from neuron_sim.rigid.wiring.term_state import step_count


def _digest(array):
    return hashlib.blake2b(np.ascontiguousarray(array).tobytes(), digest_size=16).hexdigest()


def run(sim, step, pos_sequence, quat_sequence, body_ids=None, *, device):
    """Return ``mocap_pos`` and ``mocap_quat`` of the sample for the coming step of every environment, and the
    step counter after it (``step``).

    ``pos_sequence`` ``[nenv, samples, nmocap, 3]`` and ``quat_sequence`` ``[nenv, samples, nmocap, 4]``
    are float32; their mocap columns are in mocap address order, or in the order of ``body_ids``
    (every mocap body once) when it is given. ``body_ids`` is optional and defaults to None (mocap
    address order). The operator runs once on the whole stored sequences (one physical step per
    sample, ``hold=False``) and its output is kept with the model;
    each step takes, for every environment, the output of its step index: ``step``, the term's carried
    counter ``resident_mocap_sequence_step`` (steps since attach or the environment's last reset; not
    derived from the simulation time), so a reset environment starts again from sample 0. A step past the
    last sample raises ``ValueError`` and leaves the counter unchanged. The operator has a kernel only:
    simulator device; the reference and trainium devices raise ``NotImplementedError``.
    """
    if device != 'sim':
        raise NotImplementedError(f'rigid term resident_mocap_sequence: no entry on device {device!r}; '
                                  'it runs on the simulator device')
    from neuron_sim.rigid.core import resident_mocap_sequence as unit

    model = sim._model
    pos_sequence, quat_sequence = np.asarray(pos_sequence), np.asarray(quat_sequence)
    index, after = step_count(step)
    nenv = len(index)
    if pos_sequence.ndim != 4 or len(pos_sequence) != nenv or quat_sequence.shape[:2] != pos_sequence.shape[:2]:
        raise ValueError(f'expected pos_sequence [{nenv}, samples, nmocap, 3] and quat_sequence '
                         f'[{nenv}, samples, nmocap, 4]')
    samples = pos_sequence.shape[1]
    if np.any(index < 0) or np.any(index >= samples):
        raise ValueError(f'resident_mocap_sequence: step {int(index.max())} has no sample; '
                         f'the sequences hold {samples}')
    bodies = None if body_ids is None else tuple(body_ids)
    key = (__name__, pos_sequence.shape, quat_sequence.shape, _digest(pos_sequence), _digest(quat_sequence), bodies)
    mocap_pos, mocap_quat = model.cache(
        key, lambda: unit.simulate(model, pos_sequence, quat_sequence, samples, body_ids=bodies))
    rows = np.arange(nenv)
    return {'mocap_pos': mocap_pos[rows, index, 0], 'mocap_quat': mocap_quat[rows, index, 0], 'step': after}

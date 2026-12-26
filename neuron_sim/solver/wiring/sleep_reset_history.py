"""Binds the bodies of the sleep advance to sleep_reset_history and writes the committed history back."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.sleep_commit.reference import SleepState


def run(sim, xpos, xquat, qvel, qacc_warmstart, sleeping, body_island, quiet_time, wake_request, edges, valid,
        flags, *, env_ids=None, body_reset=None, target_xpos=None, target_xquat=None, target_qvel=None):
    """Reset the sleep history of the environments ``env_ids`` and of the bodies in ``body_reset``.

    ``body_reset`` is an ``(nenv, nbody)`` mask. Directly selected bodies take the target pose and
    twist (``target_*``, default the current values); every island the reset touches loses its quiet
    time, sleep flag and warm start. Environments held by a bad-state flag keep their history. The
    pending wake requests are the operator's stored wake history. Writes the pose, twist, warm start,
    sleep flag, island labels, quiet time and wake requests of the whole batch and returns the
    operator's ``ResetHistory``.
    """
    nenv, nbody = body_island.shape
    env_reset = np.zeros(nenv, bool)
    if env_ids is not None:
        env_reset[sim._env_ids(env_ids)] = True
    body_reset = np.zeros((nenv, nbody), bool) if body_reset is None else np.broadcast_to(
        np.asarray(body_reset, bool), (nenv, nbody)).copy()
    state = SleepState(xpos, xquat, qvel, qacc_warmstart, sleeping)
    target = SleepState(xpos if target_xpos is None else np.asarray(target_xpos, xpos.dtype),
                        xquat if target_xquat is None else np.asarray(target_xquat, xquat.dtype),
                        qvel if target_qvel is None else np.asarray(target_qvel, qvel.dtype),
                        qacc_warmstart, sleeping)
    frozen = (flags & (1 << bit('BAD_STATE'))) != 0
    result = ops.reference('sleep_reset_history')(
        state, target, body_island, quiet_time, wake_request, edges, valid,
        env_reset=env_reset, body_reset=body_reset, frozen=frozen)
    committed = result.state
    sim.solver('solver').write(
        xpos=committed.xpos, xquat=committed.xquat, qvel=committed.qvel, qacc_warmstart=committed.qacc_warmstart,
        sleeping=committed.sleeping, body_island=result.body_island.astype(body_island.dtype),
        quiet_time=result.quiet_time, wake_request=result.wake)
    return result

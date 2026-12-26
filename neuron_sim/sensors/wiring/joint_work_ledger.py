"""Per-joint mechanical power by force source and episode work: ``sim.query("joint_work_ledger", ...)``.

Binds ``qvel``, the generalized forces ``qfrc_actuator``, ``qfrc_passive``, ``qfrc_applied``, the body
wrenches ``xfrc_applied`` and the geometry they need (``xipos``, ``subtree_com``, ``cdof``). These belong
to one frame after ``sim.forward()``; right after ``sim.step()`` the velocity is the integrated one.
Keywords: ``dt`` (elapsed time, default the model timestep), ``state`` (the ``state`` of the previous
result: the caller carries it), ``valid``, ``done`` and ``reset_ids``.
"""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, qvel, qfrc_actuator, qfrc_passive, qfrc_applied, xfrc_applied, xipos, subtree_com, cdof, device,
        dt=None, state=None, valid=None, done=None, reset_ids=()):
    model = sim._model.cast(qvel.dtype)
    data = SimpleNamespace(nenv=len(qvel), dtype=qvel.dtype, qvel=qvel, qfrc_actuator=qfrc_actuator,
                           qfrc_passive=qfrc_passive, qfrc_applied=qfrc_applied, xfrc_applied=xfrc_applied,
                           xipos=xipos, subtree_com=subtree_com, cdof=cdof)
    return ops.run('joint_work_ledger', model, data, model.opt.timestep if dt is None else dt, state=state,
                   valid=valid, done=done, reset_ids=reset_ids, device=device)

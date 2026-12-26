"""External wake requests for the attached sleep advance, staged and acknowledged with a receipt.

``sim.tool('sleep_wake_receipt', step=steps, events=(WakeEvent(...), ...), receipt=receipt)`` stages the
due events with ``sleep_wake_receipt.prepare_wake`` on the current sleep state, ORs the staged mask into
the sleep input ``wake_request`` for the next step and returns the ``WakeBatch``. ``step`` is the absolute
step of each environment, ``(nenv,)``; ``env_id`` (default ``0 .. nenv-1``) and ``body_id`` (default the
column of each body) name the environments and bodies the events refer to. After ``sim.step()``,
``sim.tool('sleep_wake_receipt', staged=batch)`` acknowledges the events with ``WakeBatch.finish`` on the
step's sleep outputs and returns the new ``WakeReceipt``; ``completed`` (``(nenv,)`` bool, default all)
marks the environments whose step is committed. Needs ``Options(sleep=Sleep(...))``.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim.solver.sleep.sleep_wake_receipt import prepare_wake

_INPUTS = ('sleeping', 'fixed', 'reset', 'flags')
_OUTPUTS = ('flags', 'reset', 'wake_request', 'wake', 'active')


def run(sim, step=None, events=(), receipt=None, env_id=None, body_id=None, staged=None, completed=None):
    solver = sim.solver('solver')
    if solver.options.sleep is None:
        raise ValueError('sleep_wake_receipt: wakes bodies of the sleep advance; '
                         'attach ns.solver.Options(sleep=Sleep(...))')
    nenv = sim._data.nenv
    if staged is not None:
        result = SimpleNamespace(**solver.read(*_OUTPUTS))
        done = np.ones(nenv, dtype=np.bool_) if completed is None else completed
        return staged.finish(result, completed=done)
    if step is None:
        raise ValueError('sleep_wake_receipt: give step, the absolute step of each environment')
    data = SimpleNamespace(nenv=nenv, **solver.read(*_INPUTS))
    nbody = data.sleeping.shape[1]
    env_id = np.arange(nenv) if env_id is None else env_id
    body_id = np.tile(np.arange(nbody), (nenv, 1)) if body_id is None else body_id
    batch = prepare_wake(data, env_id, body_id, step, events, receipt=receipt)
    current = solver.read('wake_request')['wake_request']
    solver.write(wake_request=current | batch.wake_request)
    return batch

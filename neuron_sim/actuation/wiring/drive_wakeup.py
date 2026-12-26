"""drive_wakeup before each step: wake the sleeping islands that a changed drive command acts on.

Switched on with ``actuation.Options(terms=(ops.Use("drive_wakeup", transmission=T),))`` together with
the solver topic's sleep advance (``solver.Options(sleep=...)``). ``transmission`` is (nu, nbody) or
(nenv, nu, nbody) over the sleep bodies of that advance: a boolean support mask or signed weights, nonzero
where an actuator acts on a body. The optional constant ``enabled`` (nu,) or (nenv, nu) masks the drives
that are compared (default all).

Before each step the term compares ``ctrl`` with the command it saw last (actuation state
``drive_wakeup_reference``). A changed command of an enabled drive wakes every sleep body of the
islands it acts on: the sleep advance gets a wake request for them and their quiet time restarts at
zero. The reference then takes the command. ``drive_wakeup_primed`` is false until an environment's
first call, which seeds the reference from ``ctrl`` and wakes nothing; ``sim.reset`` clears it. An
environment with a non-finite control (or one above 1e10 after ctrlrange clamping) is compared as all-zero control, as
ordinary actuation applies it.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.layout import FieldSpec

NAME = 'drive_wakeup'
SEGMENT = 'actuation_drive_wakeup'
SLEEP = ('sleep_body_island', 'sleep_quiet_time', 'sleep_sleeping', 'sleep_edges', 'sleep_valid',
         'sleep_wake_request')


def carried():
    """The actuation state of the term: the last command per drive and the primed flag."""
    return step_extension.carried(SEGMENT, (
        FieldSpec('drive_wakeup_reference', ('nu',), 'real', SEGMENT, 'drive_wakeup_reference'),
        FieldSpec('drive_wakeup_primed', (1,), 'bool', SEGMENT, 'drive_wakeup_primed')))


def selected(terms):
    """Whether ``Options(terms=...)`` names drive_wakeup."""
    return any((item.name if isinstance(item, ops.Use) else item) == NAME for item in terms)


def _sleep_state(sim):
    try:
        sleep = sim.solver('solver')
    except (KeyError, ValueError):
        sleep = None
    if sleep is None or getattr(sleep.options, 'sleep', None) is None:
        raise ValueError('drive_wakeup: wakes the sleep advance of the solver topic; '
                         'attach solver.Options(sleep=...) together with actuation')
    return sleep.read(*SLEEP)


def entry(sim, device, ctrl, reference, primed, transmission, enabled=True):
    """Before-step glue: wake requests and quiet times of the sleep advance, and the committed reference.

    ``transmission`` has no default, so attaching ``terms=["drive_wakeup"]`` without it is refused.
    """
    if transmission is None:
        raise ValueError('drive_wakeup: transmission is None; give (nu, nbody) over the sleep bodies')
    state = _sleep_state(sim)
    from neuron_sim.actuation.wiring.chain import guarded_ctrl
    ctrl = guarded_ctrl(sim._model, ctrl)
    dtype = ctrl.dtype
    reset = ~primed[:, 0]
    arguments = dict(enabled=np.broadcast_to(np.asarray(enabled, dtype=bool), ctrl.shape),
                     body_island=state['sleep_body_island'], asleep=state['sleep_sleeping'],
                     edges=state['sleep_edges'], valid=state['sleep_valid'])
    transmission = np.asarray(transmission)
    if device == 'reference':
        if transmission.dtype != np.bool_:
            transmission = transmission.astype(dtype)
        result = ops.reference(NAME, 'run')(ctrl, reference.astype(dtype), transmission=transmission,
                                            quiet_time=state['sleep_quiet_time'].astype(dtype), reset=reset,
                                            **arguments)
    else:
        if transmission.dtype != np.bool_:
            transmission = transmission.astype(np.float32)
        result = ops.run(NAME, ctrl.astype(np.float32), reference.astype(np.float32), transmission=transmission,
                         quiet_time=state['sleep_quiet_time'].astype(np.float32), reset=reset, device=device,
                         **arguments)
    quiet = state['sleep_quiet_time']
    attach.write_state(sim, sleep_wake_request=state['sleep_wake_request'] | np.asarray(result.wake, dtype=bool),
                       sleep_quiet_time=np.asarray(result.quiet_time).astype(quiet.dtype).reshape(quiet.shape))
    return {'reference': np.asarray(result.reference).astype(reference.dtype).reshape(reference.shape),
            'primed': np.ones_like(primed)}

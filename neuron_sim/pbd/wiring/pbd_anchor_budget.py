"""Energy-budgeted point drives, projected as one more constraint of the PBD step just taken."""

import numpy as np

from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued, finite_rows, guard, merge


def entry(timestep, position, original_position, velocity, inv_mass, valid, enabled, balance, previous_anchor,
          current_anchor, device, **constants):
    """Run pbd_anchor_budget from the carried accounts and anchors; returns position, velocity and the accounts.

    The drives travel from ``previous_anchor`` to ``current_anchor`` during the step; afterwards the
    previous anchors of the stepped environments become ``current_anchor``, so the next step starts
    where this one ended. An environment with a non-finite node position, velocity or inverse mass, or a
    non-finite carried balance, keeps its state and accounts for the step, and so does one whose result is
    not finite: a diverged environment never writes a non-finite balance that would stop the others.
    """
    stepped, valid, nodes = guard(enabled, valid, position=position, original_position=original_position,
                                  velocity=velocity, inv_mass=inv_mass)
    counted = np.isfinite(balance).reshape(len(balance), -1).all(axis=1)
    stepped &= counted
    if not stepped.any():
        return {'position': position, 'velocity': velocity, 'balance': balance, 'previous_anchor': previous_anchor}
    accounts = np.where(counted.reshape((-1,) + (1,) * (np.ndim(balance) - 1)), balance, 0)
    step, start, carry, acceleration = continued(timestep, nodes['position'], nodes['original_position'])
    result = ops.run('pbd_anchor_budget', timestep=step, position=start, velocity=carry, acceleration=acceleration,
                     inv_mass=nodes['inv_mass'], valid=valid, balance=accounts.astype(balance.dtype),
                     previous_anchor=previous_anchor, current_anchor=current_anchor, device=device, **constants)
    stepped &= (np.isfinite(result.balance).reshape(len(balance), -1).all(axis=1)
                & finite_rows(valid, result.position, result.velocity))
    return {'position': merge(stepped, position, result.position),
            'velocity': merge(stepped, velocity, result.velocity),
            'balance': merge(stepped, balance, result.balance),
            'previous_anchor': merge(stepped, previous_anchor, current_anchor)}

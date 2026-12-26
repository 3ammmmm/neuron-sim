"""Binds the advance's entry state, element_pressure and inverse lumped mass to fem_mixed_pressure, one
environment at a time, as the advance option."""

from functools import partial

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device, refuse_loads
from neuron_sim.fem.wiring._stress import per_env, per_tet

CONSTANTS = ('bulk', 'shear', 'rounds')
EXTERNAL_LOAD = False


def run(inputs, bulk, shear, rounds):
    refuse_loads('fem_mixed_pressure', inputs, acceleration=True)
    mixed = partial(ops.run, 'fem_mixed_pressure', device=device(inputs))
    bulk, shear = per_tet(bulk, inputs), per_tet(shear, inputs)

    def call(row, dt):
        return mixed(inputs['reference'], inputs['tets'], inputs['position'][row], inputs['velocity'][row],
                     inputs['element_pressure'][row], bulk, shear, inputs['inv_mass'][row], dt, rounds,
                     inputs['valid'][row], inputs['fixed'][row])

    result = per_env(call, inputs, 'position', 'velocity', 'pressure')
    return dict(position=result['position'], velocity=result['velocity'], element_pressure=result['pressure'])

"""Mass-metered inlets after the MPM advance:
``Options(terms=(ops.Use('mpm_inlet_spawn', mass_rate=..., template=..., samples=...),))``.

The term runs after every step. Each inlet is supplied ``mass_rate`` (kg/s; (inlet,) shared by
every environment or (nenv, inlet)) over the model timestep and releases whole particles of its
template mass into free slots of the frame (``particle_valid`` False), in inlet order and slot
order, at the positions of ``samples`` ((inlet, period, 3) or (nenv, inlet, period, 3)), taken
cyclically from the added field ``inlet_cursor``. Mass not yet released stays in the added field
``inlet_remaining``. ``template`` maps frame fields to the released particles' values per inlet
(:mod:`neuron_sim.mpm.wiring._sources`): ``particle_mass``, ``reference_volume`` and
``particle_velocity`` are required, ``particle_valid`` False disables an inlet, positions come from
``samples``. Released particles get a new ``particle_id``; the frame is written for the whole
batch. Returns the operator's ``Result`` (released counts, supplied and released mass, momentum).
The NumPy reference runs on the host on every device.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.wiring import _resample, _sources
from neuron_sim.mpm.wiring.advance import environment_table

__all__ = ['run']

REQUIRED = ('particle_mass', 'reference_volume', 'particle_velocity')


def run(sim, mass_rate, template, samples):
    current, names, particles = _sources.frame(sim, 'mpm_inlet_spawn')
    fields = current.fields
    layout = _sources.layout(current)
    nenv, dtype = layout.nenv, layout.dtype
    rate = environment_table(mass_rate, nenv, dtype, 2)
    initial = _sources.template(current, names, template, rate.shape[1], 'mpm_inlet_spawn', REQUIRED,
                                exclude=('particle_position',))
    spawn = ops.reference('mpm_inlet_spawn')
    state = ops.reference('mpm_inlet_spawn', 'State')(
        particles, fields['inlet_remaining'], fields['inlet_cursor'].astype(np.int64))
    inlets = ops.reference('mpm_inlet_spawn', 'Inlets')(rate, initial, environment_table(samples, nenv, dtype, 4))
    result = spawn(layout, state, inlets, np.full(nenv, sim._model.opt.timestep, dtype))
    written = _sources.commit(current, result.state.particles, names, result.entry_inlet >= 0)
    _resample.write(current, **written, inlet_remaining=result.state.remaining,
                    inlet_cursor=result.state.cursor.astype(np.int32))
    return result

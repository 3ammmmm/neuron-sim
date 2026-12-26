"""Frame conversions shared by the MPM particle sources and sinks that run after the advance.

The source and sink operators take the frame as one ``Particles`` record
(:func:`neuron_sim.mpm.wiring._resample.pack`: ``volume`` is ``reference_volume``, ``material`` is
``material_id`` when attached, ``history`` holds the other per-particle fields) and return a new
record. :func:`template` builds the record of the particles an inlet or port releases from the
``template`` constant: a mapping from frame field names to values per inlet or port, ``(row, ...)``
shared by every environment or ``(nenv, row, ...)`` (any shape that broadcasts). Fields it does not
name take their neutral value: ``particle_valid`` True (the inlet or port is enabled),
``deformation_gradient`` identity, ``volume_ratio`` and ``plastic_ratio`` 1, every other field 0
(added fields: their documented initial value). :func:`commit` turns the new record back into frame
fields: released particles get a new ``particle_id`` above the environment's largest (or the
identity the operator carried), emptied slots -1, and ``port_start_position`` (when attached) is the
position each particle starts the next step from.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.mpm.core.mpm_layout import Layout
from neuron_sim.mpm.wiring import _resample
from neuron_sim.mpm.wiring import state as added_state

__all__ = ['OWN', 'commit', 'frame', 'layout', 'step_index', 'template']

OWN = tuple(name for name in added_state.PORT if added_state.ADDED[name][0][:1] == ('particle',))
_PARTICLES = ('particle_position', 'particle_velocity', 'particle_mass', 'reference_volume', 'particle_valid',
              'deformation_gradient', 'affine')


def frame(sim, name, exclude=()):
    """``(current, names, particles)``: the attached frame, its history columns and its record."""
    current = _resample.frame(sim, name)
    names = _resample.columns(current, exclude=(*OWN, *exclude))
    return current, names, _resample.pack(current, names)


def layout(current):
    """The ``mpm_layout.Layout`` of the attached frame."""
    sizes = current.layout.dimensions
    mass = current.fields['particle_mass']
    return Layout(len(mass), sizes.nparticle, sizes.grid_shape, sizes.nneighbor, mass.dtype)


def step_index(sim, time, dtype):
    """Index of the step just taken in each environment: simulation time over the model timestep."""
    dt = np.float64(np.dtype(dtype).type(sim._model.opt.timestep))
    time = np.broadcast_to(np.asarray(time, np.float64), (sim._data.nenv,))
    return np.rint(time / dt).astype(np.int64)


def _default(name):
    if name == 'deformation_gradient':
        return np.eye(3)
    if name in ('volume_ratio', 'plastic_ratio', 'particle_valid'):
        return 1
    if name in added_state.ADDED:
        value = added_state.ADDED[name][2]
        if isinstance(value, str) and value == 'identity':
            return np.eye(3)
        return 1 if isinstance(value, tuple) else value
    return 0


def template(current, names, given, rows, tool, required, exclude=()):
    """``Particles`` ``(nenv, rows)`` of the released particles from the ``template`` mapping ``given``."""
    fields = current.fields
    nenv, dtype = fields['particle_mass'].shape[0], fields['particle_mass'].dtype
    given = dict(given)
    allowed = set(_PARTICLES) | set(names) | ({'material_id'} if 'material_id' in current.added else set())
    allowed -= set(exclude)
    unknown = sorted(set(given) - allowed)
    missing = sorted(set(required) - set(given))
    if unknown or missing:
        raise ValueError(f'{tool}: template fields: missing {missing}, unknown {unknown}')

    def table(name, kind):
        tail = fields[name].shape[2:]
        value = np.asarray(given.get(name, _default(name)), kind)
        try:
            return np.ascontiguousarray(np.broadcast_to(value, (nenv, rows, *tail)))
        except ValueError:
            raise ValueError(f'{tool}: template {name}: expected ({rows}, ...) or ({nenv}, {rows}, ...) values '
                             f'of a {tail} field') from None

    Particles = ops.reference('mpm_cell_resample', 'Particles')
    if 'material_id' in current.added:
        material = table('material_id', np.int32)
    else:
        material = np.zeros((nenv, rows), np.int32)
    blocks = [table(name, dtype).reshape(nenv, rows, -1) for name in names]
    history = np.concatenate(blocks, axis=2) if blocks else np.zeros((nenv, rows, 0), dtype)
    return Particles(table('particle_position', dtype), table('particle_velocity', dtype),
                     table('particle_mass', dtype), table('reference_volume', dtype), material,
                     table('particle_valid', np.bool_), table('deformation_gradient', dtype),
                     table('affine', dtype), history)


def commit(current, particles, names, destination, identity=None):
    """Frame fields of the new record, keyed by name; ``destination`` marks the slots that were filled.

    ``identity`` is the ``particle_id`` the operator carried; without it filled slots get new ids.
    """
    fields = _resample.unpack(current, particles, names)
    old = current.fields
    if identity is None:
        fields['particle_id'] = _resample.fresh_ids(old['particle_id'], fields['particle_valid'], destination)
    else:
        ids = np.where(fields['particle_valid'], identity, -1)
        fields['particle_id'] = np.ascontiguousarray(ids, dtype=old['particle_id'].dtype)
    if 'port_start_position' in current.added:
        fields['port_start_position'] = np.where(destination[..., None], fields['particle_position'],
                                                 old['port_start_position'])
    return fields

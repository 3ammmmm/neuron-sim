"""Heat exchange through rigid-cloth-cable junctions after each step of the joined cloth-cable link.

A row of ``bindings`` (junction, 6) names one model body, three cloth node slots (as the cloth state lays them
out) and two flat cable node slots (cable * capacity + node) that bound one cable segment. The cloth and cable
temperatures are the cloth's ``cloth_temperature`` and the cable's ``cable_node_temperature``; the body
temperatures and the junction temperatures are state of the link, ``junction_body_temperature`` (env, body) and
``junction_temperature`` (env, junction), seeded by the constants ``body_temperature`` and
``junction_temperature``. All four are taken after the step and written back.

An environment whose cable diverged (``_joined.diverged``), whose cloth holds a non-finite temperature on a live
node slot, or whose body or junction temperatures are not all finite does not exchange: the operator sees a finite
stand-in for the row, and its cloth, cable, body and junction temperatures stay as they were. The other
environments exchange as usual; when every environment is such a row the term does not run. A non-finite
temperature on an empty cloth slot never reaches the operator and is written back as it is.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined
from neuron_sim.runtime import attach
from neuron_sim.runtime.layout import FieldSpec


def state(sim, constants):
    """The link state of the term, seeded by its constants ``body_temperature`` and ``junction_temperature``.

    ``bindings`` must be an integer (junction, 6) table and both temperatures finite and broadcastable to
    (env, body) and (env, junction); an OptionsError names the constant (and the row) otherwise.
    """
    from neuron_sim.errors import OptionsError

    missing = [name for name in ('bindings', 'body_temperature', 'junction_temperature') if name not in constants]
    if missing:
        raise OptionsError(f"coupling Options.terms: 'rigid_cloth_cable_heat' needs the constants {', '.join(missing)}")
    nenv, dtype, nbody = sim._data.nenv, sim._data.dtype, sim._model.nbody
    count = len(attach.constant('coupling', 'rigid_cloth_cable_heat', 'bindings', constants['bindings'],
                                integer=True, ndim=2, width=6))
    initial = {}
    for name, field, shape in (('body_temperature', 'junction_body_temperature', (nenv, nbody)),
                               ('junction_temperature', 'junction_temperature', (nenv, count))):
        # the operator takes finite temperatures only; only the term writes these fields, so a non-finite seed
        # would hold every row on every step
        value = attach.constant('coupling', 'rigid_cloth_cable_heat', name, constants[name], attach.FINITE,
                                shape=shape, env=True)
        initial[field] = _joined.real(value, shape, dtype)
    specs = tuple(FieldSpec(name, value.shape[1:], 'real', 'coupling', name) for name, value in initial.items())
    return specs, initial


def entry(sim, body, junction, device, *, bindings, weights, coordinate, conductance, rigid_capacity,
          cloth_capacity, cable_capacity, junction_capacity, body_temperature, junction_temperature, active=True,
          rigid_fixed=False, cloth_fixed=False, cable_fixed=False):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 6:
        raise ValueError('rigid_cloth_cable_heat: expected (junction, 6) bindings')
    _joined.check_slots('rigid_cloth_cable_heat', snapshot, bindings[:, 4:])
    bad = _joined.diverged(sim)
    if bad.all():
        return {'body': np.array(body, copy=True), 'junction': np.array(junction, copy=True), 'result': None}
    cloth = _joined.cloth_temperature(sim, 'rigid_cloth_cable_heat')
    grid = _joined.node_temperature(sim, 'rigid_cloth_cable_heat')
    dtype = cloth.dtype
    body_in, junction_in = np.asarray(body, dtype), np.asarray(junction, dtype)
    present = _joined.cloth_present(sim.solver('cloth').read('position', 'count'))
    finite = np.isfinite(cloth)
    bad = bad | ~(finite | ~present).all(axis=1) | ~np.isfinite(body_in).all(axis=1) \
        | ~np.isfinite(junction_in).all(axis=1)
    if bad.all():
        return {'body': np.array(body, copy=True), 'junction': np.array(junction, copy=True), 'result': None}
    # an empty cloth slot is never bound; a non-finite value there must not reach the operator
    empty = ~present & ~finite
    result = ops.run('rigid_cloth_cable_heat', _joined.stand_in(body_in, bad),
                     _joined.stand_in(np.where(empty, 0, cloth).astype(dtype), bad),
                     _joined.flat(_joined.stand_in(grid, bad)).astype(dtype), _joined.stand_in(junction_in, bad),
                     bindings, weights, coordinate, conductance, rigid_capacity, cloth_capacity, cable_capacity,
                     junction_capacity, dtype.type(sim._model.opt.timestep), active=active, rigid_fixed=rigid_fixed,
                     cloth_fixed=cloth_fixed, cable_fixed=cable_fixed, device=device)
    # a held environment keeps its cloth, cable, body and junction temperatures
    cloth_updated = np.where(empty, cloth, np.asarray(result.cloth.temperature, dtype))
    sim.solver('cloth').write(cloth_temperature=_joined.keep(cloth_updated, cloth, bad))
    updated = np.asarray(result.cable.temperature, grid.dtype).reshape(grid.shape)
    _joined.write_node_temperature(sim, _joined.keep(updated, grid, bad))
    return {'body': _joined.keep(np.asarray(result.rigid.temperature, dtype), body_in, bad),
            'junction': _joined.keep(np.asarray(result.junction_temperature, dtype), junction_in, bad),
            'result': result}

"""Declared per-particle term state across the tools that create, remove or move particles.

The split, merge, scene and open-boundary glue rewrites the SPH step fields of a slot, and the
evaporation and volume-source terms change masses and empty slots (``vacate``); the term
state declared per particle slot (``sph_restart.PER_PARTICLE``: ``concentration`` and its ledgers,
``component_mass``, ``enthalpy``, ``principal`` and ``rotation``, ``conformation`` and
``history_material``) follows here, so a slot never keeps the values of the particle it held before.

How a field follows the particles:

- amounts (``EXTENSIVE``: ``enthalpy``, ``component_mass``, ``cumulative_heat``,
  ``cumulative_exchange``) split in the mass ratio of the products (each of ``k`` children gets
  ``1/k`` of the parent's) and add up in a merge, so their totals are conserved and an amount per
  unit mass (a temperature from ``enthalpy``) is unchanged;
- values per unit mass (``PER_MASS``: ``concentration``, ``conformation``) are copied to the
  children and mass-averaged in a merge; a conformation whose ``history_material`` differs from
  the particle's material counts as the identity, as ``sph_viscoelastic_history`` reads it;
- the conductivity tensor (``principal``, ``rotation``) is copied to the children; a merge takes
  the eigen-decomposition of the mass-averaged tensor;
- ``history_material`` is copied from the parent; a merge labels its mixed conformation with the
  merge's material (both particles share it), so the history of either side is kept;
- a slot left vacant holds zero (``history_material`` -1).

A particle that starts new (an inlet birth, a scene point) takes ``NEWBORN`` values where one
exists: zero ledgers, the identity conformation and ``history_material`` -1. The other fields have
no neutral value and must be given (``required``).
"""

import numpy as np

from neuron_sim.sph.core.sph_split_merge.reference import APPLIED
from neuron_sim.sph.wiring.sph_restart import PER_PARTICLE

__all__ = ['EXTENSIVE', 'NEWBORN', 'PER_MASS', 'TENSOR', 'carry', 'declared', 'lineage', 'removed', 'renew',
           'required', 'vacate']

EXTENSIVE = ('enthalpy', 'component_mass', 'cumulative_heat', 'cumulative_exchange')
PER_MASS = ('concentration', 'conformation')
TENSOR = ('principal', 'rotation')
LABEL = ('history_material',)
# Fields with a value a new particle can start from, without data from the caller.
NEWBORN = ('cumulative_heat', 'cumulative_exchange', 'conformation', 'history_material')


def declared(solver, skip=()):
    """The per-particle term fields ``solver`` declares, in ``PER_PARTICLE`` order, without ``skip``."""
    return tuple(name for name in PER_PARTICLE if name in solver._terms and name not in skip)


def required(names):
    """The fields of ``names`` without a ``NEWBORN`` value."""
    return tuple(name for name in names if name not in NEWBORN)


def _vacant(name, value):
    return -1 if name in LABEL else 0


def _newborn(name, shape, dtype):
    if name == 'conformation':
        return np.broadcast_to(np.eye(3, dtype=dtype), shape)
    return np.full(shape, -1 if name in LABEL else 0, dtype)


def vacate(values, vacant):
    """``values`` with the slots ``vacant`` (E, N) set to the vacant value (zero, ``history_material`` -1)."""
    vacant = np.asarray(vacant, bool)
    return {name: np.where(vacant.reshape(vacant.shape + (1,) * (value.ndim - 2)), _vacant(name, value),
                           value).astype(value.dtype) for name, value in values.items()}


def removed(solver, valid, new_valid):
    """Write the vacant value of the declared per-particle term fields into the slots a term removed.

    ``valid`` and ``new_valid`` (E, N) are the particle flags before and after the term; a slot valid
    before and not after is vacated. Nothing is written when no slot is emptied or no such field is
    declared.
    """
    emptied = np.asarray(valid, bool) & ~np.asarray(new_valid, bool)
    names = declared(solver)
    if names and emptied.any():
        solver.write(**vacate(solver.read(*names), emptied))


def renew(values, born):
    """``values`` with the slots ``born`` (E, N) at their ``NEWBORN`` value; every field must have one."""
    born = np.asarray(born, bool)
    missing = required(values)
    if missing:
        raise ValueError(f'sph: new particles have no value for {", ".join(missing)}')
    result = {}
    for name, value in values.items():
        value = value.copy()
        value[born] = _newborn(name, value[born].shape, value.dtype)
        result[name] = value
    return result


def lineage(particle_id, valid, next_id, request, status, new_id, new_valid, split_count):
    """Where each slot's particle comes from after one ``sph_split_merge`` call.

    Inputs are the ids, flags and ``next_id`` before the call, the requests ``(E, R, 2)`` and their
    ``status`` ``(E, R)``, and the ids and flags after it. Returns ``(origin, partner, share)``, each
    ``(E, N)``: ``origin`` the old slot the particle descends from (-1 for a vacant slot),
    ``partner`` the old slot merged into it (-1 if none) and ``share`` the parent's mass fraction it
    received (1 for a kept or merged particle, ``1/split_count`` for each product of a split). The
    products of the applied splits take fresh ids from ``next_id`` in ascending parent id, as
    ``sph_split_merge`` gives them; a merge keeps the lower id.
    """
    particle_id, new_id = np.asarray(particle_id), np.asarray(new_id)
    valid, new_valid = np.asarray(valid, bool), np.asarray(new_valid, bool)
    request, status = np.asarray(request), np.asarray(status)
    origin = np.full(valid.shape, -1, np.intp)
    partner = np.full(valid.shape, -1, np.intp)
    share = np.zeros(valid.shape)
    for env in range(len(valid)):
        old = {int(particle_id[env, slot]): slot for slot in np.flatnonzero(valid[env])}
        new = {int(new_id[env, slot]): slot for slot in np.flatnonzero(new_valid[env])}
        for ident, slot in new.items():
            if ident in old:
                origin[env, slot], share[env, slot] = old[ident], 1
        splits = []
        for index in np.flatnonzero(status[env] == APPLIED):
            first, second = (int(value) for value in request[env, index])
            if second == -1:
                splits.append((first, index))
            else:
                partner[env, old[min(first, second)]] = old[max(first, second)]
        cursor = int(next_id[env])
        for parent, _ in sorted(splits):
            products = [old[parent], *(new[cursor + child] for child in range(split_count - 1))]
            origin[env, products] = old[parent]
            share[env, products] = 1 / split_count
            cursor += split_count - 1
    return origin, partner, share


def _tensor(principal, rotation):
    return (rotation * principal[..., None, :]) @ rotation.swapaxes(-1, -2)


def carry(values, mass, origin, partner, share, material=None):
    """The per-particle term ``values`` (old slots) moved to the new slots of ``lineage``.

    ``mass`` (E, N) is the mass before the call. ``material`` (E, N), the material ids before the
    call, makes a conformation whose ``history_material`` differs from it count as the identity
    in a merge, and labels the merged slot's ``history_material`` with that material. Returns new
    arrays with the dtypes of ``values``.
    """
    origin, partner = np.asarray(origin), np.asarray(partner)
    env = np.arange(len(origin))[:, None]
    present = origin >= 0
    merged = present & (partner >= 0)
    first = np.where(present, origin, 0)
    second = np.where(merged, partner, 0)
    mass = np.asarray(mass, np.float64)
    heavy = np.where(present, mass[env, first], 0.)
    light = np.where(merged, mass[env, second], 0.)
    total = heavy + light
    weight = np.divide(heavy, total, out=np.ones_like(total), where=merged & (total > 0))
    share = np.asarray(share, np.float64)

    def expand(array, like):
        return array.reshape(array.shape + (1,) * (like.ndim - 2))

    sources = {name: np.asarray(value) for name, value in values.items()}
    # What a merge mixes: a conformation whose history is another material counts as the identity.
    mixing = dict(sources)
    if material is not None and {'conformation', 'history_material'} <= sources.keys():
        stale = sources['history_material'] != np.asarray(material)
        mixing['conformation'] = np.where(stale[..., None, None], np.eye(3), sources['conformation'])
    result = {}
    for name, old in sources.items():
        dtype = old.dtype
        a, b = old[env, first], old[env, second]
        if name in EXTENSIVE:
            a, b = a.astype(np.float64), b.astype(np.float64)
            new = np.where(expand(merged, a), a + b, expand(share, a) * a)
        elif name in PER_MASS:
            a = a.astype(np.float64)
            left, right = (mixing[name][env, slot].astype(np.float64) for slot in (first, second))
            mixed = expand(weight, a) * left + expand(1 - weight, a) * right
            new = np.where(expand(merged, a), mixed, a)
        elif name in LABEL and material is not None:
            # The merged conformation is already mixed for the merge's material (both particles share it).
            new = np.where(merged, np.asarray(material)[env, first], a)
        else:
            new = a.copy()
        result[name] = np.where(expand(present, new), new, _vacant(name, new)).astype(dtype)
    if set(TENSOR) <= sources.keys() and merged.any():
        principal, rotation = (sources[name].astype(np.float64) for name in TENSOR)
        tensor = _tensor(principal, rotation)
        mixed = (weight[..., None, None] * tensor[env, first]
                 + (1 - weight)[..., None, None] * tensor[env, second])[merged]
        eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (mixed + mixed.swapaxes(-1, -2)))
        eigenvectors[np.linalg.det(eigenvectors) < 0, :, 0] *= -1
        result['principal'][merged] = np.maximum(eigenvalues, 0)
        result['rotation'][merged] = eigenvectors
    return result

"""Independent FEM snapshots. Mesh indices are local slots, identities are not."""

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.fem.material.fem_plasticity.reference import fem_plasticity
from neuron_sim.fem.material.fem_viscoelastic.reference import fem_viscoelastic
from neuron_sim.types import Binding, Data, make_data_class


def _mesh(reference, tets, interfaces):
    sides = {}
    for elem, nodes in enumerate(tets):
        for opposite in range(4):
            local = [slot for slot in range(4) if slot != opposite]
            key = tuple(sorted(nodes[local]))
            start, middle, end = reference[nodes[local]]
            volume = np.dot(np.cross(middle - start, end - start), reference[nodes[opposite]] - start)
            if not np.isfinite(volume) or volume == 0:
                raise ValueError('degenerate reference tetrahedron')
            if volume > 0:
                local.reverse()
            sides.setdefault(key, []).append((elem, local))
    if any(len(pair) > 2 for pair in sides.values()):
        raise ValueError('nonmanifold face')
    marked = {tuple(sorted(face)): index for index, face in enumerate(interfaces)}
    if len(marked) != len(interfaces) or any(len(sides.get(key, ())) != 2 for key in marked):
        raise ValueError('interfaces must be distinct shared faces')
    exterior = [pair[0] for pair in sides.values() if len(pair) == 1]
    links = [(key, pair[0][0], pair[1][0], marked.get(key)) for key, pair in sides.items() if len(pair) == 2]
    return exterior, [sides[key] for key in marked], links


def _field(name, *shape, kind='real'):
    return FieldSpec(name, shape, kind, 'state', name, zero=-1 if kind == 'int' else 0)


FIELDS = (
    _field('env_id', kind='int'),
    _field('node_id', 'nnode', kind='int'), _field('source_id', 'nnode', kind='int'),
    _field('reference', 'nnode', 3), _field('fixed', 'nnode', kind='bool'), _field('inv_mass', 'nnode'),
    _field('position', 'nnode', 3), _field('velocity', 'nnode', 3), _field('temperature', 'nnode'),
    _field('element_id', 'ntet', kind='int'), _field('tets', 'ntet', 4, kind='int'),
    _field('material_id', 'ntet', kind='int'), _field('plastic', 'ntet', kind='bool'),
    _field('parameters', 'ntet', 5), _field('history', 'ntet', 3, 3),
    _field('plastic_strain', 'ntet', 3, 3), _field('equivalent_plastic_strain', 'ntet'),
)
_NAMES = tuple(spec.name for spec in FIELDS)
FemBatch = make_data_class(_NAMES)
BINDING = Binding('fem_batch_state', _NAMES, _NAMES)
_HISTORY = ('history', 'plastic_strain', 'equivalent_plastic_strain')


def make_state(nenv, nnode, ntet, dtype=np.float64):
    """Allocate an empty batch. Fill env_id; -1 node and element IDs denote unused slots."""
    sizes = SimpleNamespace(nnode=nnode, ntet=ntet)
    kinds = {'real': dtype, 'int': np.int64, 'bool': bool}
    return FemBatch(nenv, dtype, **{
        spec.name: np.full((nenv, *field_shapes(spec, sizes)[0]), spec.zero, kinds[spec.kind]) for spec in FIELDS
    })


def _index(ids):
    slots = {int(key): slot for slot, key in enumerate(ids) if key >= 0}
    if np.any(ids < -1) or len(slots) != np.count_nonzero(ids >= 0):
        raise ValueError('invalid or duplicate identity')
    return slots


def _validate(data):
    if data.node_id.ndim != 2 or data.element_id.ndim != 2:
        raise ValueError('expected batched node and element identities')
    sizes = SimpleNamespace(nnode=data.node_id.shape[1], ntet=data.element_id.shape[1])
    for spec in FIELDS:
        array = getattr(data, spec.name)
        if array.shape != (data.nenv, *field_shapes(spec, sizes)[0]):
            raise ValueError(f'invalid shape: {spec.name}')
        if array.dtype.kind != {'real': 'f', 'int': 'i', 'bool': 'b'}[spec.kind]:
            raise TypeError(f'invalid dtype: {spec.name}')
    envs = _index(data.env_id)
    if len(envs) != data.nenv:
        raise ValueError('missing environment identity')
    for env in range(data.nenv):
        nodes = _index(data.node_id[env])
        _index(data.element_id[env])
        mass = data.inv_mass[env, data.node_id[env] >= 0]
        if not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError('invalid inverse mass')
        for slot in nodes.values():
            root = nodes.get(data.source_id[env, slot])
            if root is None or data.source_id[env, root] != data.node_id[env, root] or not np.array_equal(
                data.reference[env, slot], data.reference[env, root]
            ):
                raise ValueError('invalid split source or reference')
        active = data.element_id[env] >= 0
        cells = data.tets[env, active]
        if np.any(cells < 0) or np.any(cells >= sizes.nnode) or np.any(data.node_id[env, cells] < 0):
            raise ValueError('invalid tetrahedron node reference')
        _mesh(data.reference[env], cells, ())
        params = data.parameters[env, active]
        plastic = data.plastic[env, active]
        if (np.any(data.material_id[env, active] < 0) or not np.isfinite(params).all() or np.any(params < 0)
                or np.any(params[plastic, 1] == 0) or np.any(params[~plastic, 4] == 0)):
            raise ValueError('invalid material')
    return envs


def _copy(data):
    return data.replace(**{name: getattr(data, name).copy() for name in BINDING.writes})


def _parents(old, src, new, dst, elements):
    """Resolve fresh split copies of a node via their incident element, even on repeated splits."""
    nodes = _index(old.node_id[src])
    parents = {slot: nodes[key] for key, slot in _index(new.node_id[dst]).items() if key in nodes}
    for slot, parent in parents.items():
        if new.source_id[dst, slot] != old.source_id[src, parent]:
            raise ValueError('node identity changed source')
    for elem, key in enumerate(new.element_id[dst]):
        if key not in elements:
            continue
        before = old.tets[src, elements[key]]
        after = new.tets[dst, elem]
        if not np.array_equal(old.source_id[src, before], new.source_id[dst, after]):
            continue
        for slot, parent in zip(after, before, strict=True):
            root = new.source_id[dst, slot]
            if new.node_id[dst, slot] not in nodes and new.node_id[dst, slot] != root:
                if parents.setdefault(slot, parent) != parent:
                    raise ValueError('ambiguous split parent')
    return parents


def restore(saved, initial, reset=None):
    """Restore into a private copy of initial, whose topology and boundary mask win.

    source_id is the stable ID of the original node a split copy came from (self for
    unsplit nodes). New copies have fresh node IDs. Local corner order must be preserved
    to inherit history. New/reset environments retain initial values; changed
    elements start with zero history. Newly pinned nodes keep prescribed motion.
    """
    return _restore(saved, initial, reset, _validate(saved))


def _restore(saved, initial, reset, envs):
    _validate(initial)
    if saved.dtype != initial.dtype:
        raise TypeError('snapshot precision mismatch')
    if reset is None:
        reset = np.zeros(initial.nenv, bool)
    if not isinstance(reset, np.ndarray) or reset.shape != (initial.nenv,) or reset.dtype != bool:
        raise ValueError('expected boolean reset mask in destination order')
    result = _copy(initial)
    for dst, identity in enumerate(initial.env_id):
        if reset[dst] or identity not in envs:
            continue
        src = envs[identity]
        elements = _index(saved.element_id[src])
        parents = _parents(saved, src, result, dst, elements)
        for slot, parent in parents.items():
            result.temperature[dst, slot] = saved.temperature[src, parent]
            if not result.fixed[dst, slot] or saved.fixed[src, parent]:
                result.position[dst, slot] = saved.position[src, parent]
                result.velocity[dst, slot] = saved.velocity[src, parent]
        for key, elem in _index(result.element_id[dst]).items():
            previous = elements.get(key)
            corners = result.tets[dst, elem]
            compatible = (
                previous is not None
                and np.array_equal([parents.get(node, -1) for node in corners], saved.tets[src, previous])
                and np.array_equal(result.reference[dst, corners], saved.reference[src, saved.tets[src, previous]])
                and all(np.array_equal(getattr(result, name)[dst, elem], getattr(saved, name)[src, previous])
                        for name in ('material_id', 'plastic', 'parameters'))
            )
            for name in _HISTORY:
                getattr(result, name)[dst, elem] = getattr(saved, name)[src, previous] if compatible else 0
    return result


class FemStep(NamedTuple):
    state: Data
    stress: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def step(data, dt):
    """Advance mixed elements and free nodes. Stress is first Piola or small-strain J2.

    Parameters: lambda, mu, branch_lambda, branch_mu, tau for Maxwell;
    bulk, shear, yield_stress, hardening, zero for J2. Temperature is passive.
    """
    _validate(data)
    dt = np.asarray(dt, dtype=data.dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar dt')
    result = _copy(data)
    stress = np.zeros_like(data.history)
    local = np.zeros((*data.tets.shape, 3), data.dtype)
    nodal = np.zeros_like(data.position)
    for env in range(data.nenv):
        row = slice(env, env + 1)
        reference = data.reference[env]
        position = data.position[row]
        active = data.element_id[env] >= 0
        for plastic in (False, True):
            mask = active & (data.plastic[env] == plastic)
            if not mask.any():
                continue
            cells = data.tets[env, mask]
            params = data.parameters[env, mask].T
            if plastic:
                response = fem_plasticity(reference, cells, position - reference, *params[:4],
                                          data.plastic_strain[row, mask], data.equivalent_plastic_strain[row, mask])
                result.plastic_strain[row, mask] = response.plastic_strain
                result.equivalent_plastic_strain[row, mask] = response.equivalent_plastic_strain
                stress[row, mask] = response.stress
            else:
                response = fem_viscoelastic(reference, cells, position, data.history[row, mask], *params, dt)
                result.history[row, mask] = response.history
                stress[row, mask] = response.first_piola
            local[row, mask] = response.element_force
        motion = fem_nodal_step(data.tets[env, active], local[row, active], True, np.zeros_like(position),
                                data.inv_mass[row], data.fixed[row] | (data.node_id[row] < 0),
                                position, data.velocity[row], dt)
        nodal[row] = motion.internal_force
        result.position[row] = motion.position
        result.velocity[row] = motion.velocity
    return FemStep(result, stress, local, nodal)

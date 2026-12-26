"""Resolve wall ownership and advance both sides in one resident exchange."""

from collections import namedtuple
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.coupling.sph_rigid.sph_rigid_coupling import kernel as coupling
from neuron_sim.coupling.sph_rigid.sph_rigid_coupling.kernel import execute
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, execute_ops
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.static import BINDING

Exchange = namedtuple('Exchange', BINDING.writes)
_INT = coupling._INT | {'wall_id', 'wall_body_id'}


def emit(cx, model, constants):
    fields = cx.fields
    owner, = _gather(cx, fields['wall_id'], fields['wall_body_id'])
    fields['body_id'] = owner
    coupling.emit(cx, model, constants)
    cx.release(fields.pop('body_id'))


def build(nparticle, nsample, nwall, nbody, nslot, G=1):
    if any(type(size) is not int or size < 1 for size in (nparticle, nsample, nwall, nbody, nslot)):
        raise ValueError('expected positive physical capacities')
    spec = coupling._shapes(nparticle, nsample, nbody, nslot)
    spec.update(wall_id=(nsample,), wall_body_id=(nwall,))
    cx = _conv.Context(G)
    for name in (*BINDING.reads, 'boundary_density', 'density', 'pressure', 'pressure_force',
                 'viscosity_force', 'reaction', 'body_force', 'body_torque', 'bad_mass'):
        rows, *tail = spec[name] or (1,)
        cx.fields[name] = cx.temp(rows, prod(tail), nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
               wall_id, wall_body_id, xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
               smoothing_length, reference_density, pressure_coefficient, viscosity, dt, fixed, kinematic):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
                  wall_id, wall_body_id, xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
                  smoothing_length, reference_density, pressure_coefficient, viscosity, dt, fixed, kinematic)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def bind(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
         wall_id, wall_body_id, xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
         smoothing_length, reference_density, pressure_coefficient, viscosity, dt, fixed=False, kinematic=False):
    walls, owners = np.asarray(wall_id), np.asarray(wall_body_id)
    if (walls.shape != np.shape(boundary_valid) or owners.ndim != 2 or len(owners) != len(pos)
            or walls.dtype.kind not in 'iu' or owners.dtype.kind not in 'iu'):
        raise ValueError('expected integer wall_id (E,B) and wall_body_id (E,W)')
    data = coupling.bind(pos, vel, mass, fluid_density, valid, boundary_local, boundary_mass, boundary_valid,
                         np.zeros_like(walls), xpos, xquat, velocity, omega, body_mass, inertia, pair, pair_valid,
                         smoothing_length, reference_density, pressure_coefficient, viscosity, dt,
                         fixed=fixed, kinematic=kinematic)
    del data.body_id
    for env, sample in zip(*np.nonzero(boundary_valid), strict=True):
        wall = walls[env, sample]
        if not 0 <= wall < owners.shape[1]:
            raise ValueError('wall_id out of range')
        if not 0 <= owners[env, wall] < data.sizes[2]:
            raise ValueError('body_id out of range')
    data.wall_id = walls if walls.shape[1] else np.zeros((data.nenv, 1), np.int32)
    data.wall_body_id = owners if owners.shape[1] else np.zeros((data.nenv, 1), np.int32)
    return data


def run(*args, G=1, **kwargs):
    data = bind(*args, **kwargs)
    particles, samples, bodies, slots = (max(1, size) for size in data.sizes)
    leaf = build(particles, samples, data.wall_body_id.shape[1], bodies, slots, G=G)
    return Exchange(**execute(leaf, data, _conv.Kernel.simulate_batch))

"""Runtime material lookup and semi-implicit Boussinesq particle update."""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('sph_thermal_buoyancy',
                  ('pos', 'vel', 'mass', 'valid', 'temperature', 'material_id', 'materials',
                   'gravity', 'acceleration', 'dt'),
                  ('density_delta', 'buoyancy_acc', 'buoyancy_force', 'acceleration', 'pos', 'vel',
                   'active', 'bad_mass'))
_INT = ('valid', 'material_id', 'active', 'bad_mass')
_VECTORS = ('pos', 'vel', 'acceleration', 'buoyancy_acc', 'buoyancy_force')


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    if value.shape[1] == 1:
        return exponent
    finite = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', finite, exponent)
    cx.release(exponent)
    return finite


def _material(cx, ids, table):
    selected = cx.temp(ids.shape[0], 3)
    match = cx.temp(ids.shape[0], 1, nl.int32)
    cx.issue('fill', selected, selected, 0.)
    for index in range(table.shape[0]):
        cx.ops.append(('id_equal', match.ref(), ids.ref(), index))
        cx.ops.append(('lookup', selected.ref(), table.rows(index, 1).ref(), match.ref()))
        cx.instructions['Vector'] += 2
    cx.release(match)
    return selected


def _masks(cx, fields, material, active, bad_mass):
    mass = fields['mass']
    zero = cx.binary('fill', mass, 0.)
    good = _finite(cx, mass)
    positive = cx.binary('greater', mass, zero)
    cx.issue('mul', good, good, positive)
    cx.issue('mul', active, fields['valid'], good)
    cx.issue('sub', bad_mass, fields['valid'], active)
    cx.release(good)
    cx.issue('greater', positive, material.cols(1), zero)
    cx.issue('mul', active, active, positive)
    cx.release(positive)
    cx.release(zero)
    for value in (material, fields['temperature'], fields['pos'], fields['vel'], fields['acceleration']):
        finite = _finite(cx, value)
        cx.issue('mul', active, active, finite)
        cx.release(finite)
    gravity_ok = _finite(cx, fields['gravity'])
    cx.issue('mul_rows', active, active, gravity_ok)
    return gravity_ok


def emit(cx, model, constants):
    """Read resident inputs, replacing state field handles with new output slots."""
    fields = cx.fields
    particles = fields['mass'].shape[0]
    inputs = fields.copy()
    for name in BINDING.writes:
        fields[name] = cx.temp(particles, 3 if name in _VECTORS else 1, nl.int32 if name in _INT else nl.float32)
    material = _material(cx, inputs['material_id'], inputs['materials'])
    active = fields['active']
    gravity_ok = _masks(cx, inputs, material, active, fields['bad_mass'])
    fraction = cx.select(active, material.cols(0), 0.)
    temperature = cx.select(active, inputs['temperature'], 0.)
    cx.issue('sub', fraction, temperature, fraction)
    cx.release(temperature)
    beta = cx.select(active, material.cols(2), 0.)
    cx.issue('neg', beta, beta)
    cx.issue('mul', fraction, fraction, beta)
    cx.release(beta)
    density = cx.select(active, material.cols(1), 0.)
    cx.issue('mul', density, density, fraction)
    delta = fields['density_delta']
    cx.issue('fill', delta, delta, 0.)
    cx.issue('copy_if', delta, density, active)
    cx.release(density)
    cx.release(material)
    mass = cx.select(active, inputs['mass'], 0.)
    step = cx.binary('mul_rows', active, inputs['dt'])
    commit = cx.binary('fill', step, 0.)
    cx.issue('greater', commit, step, commit)
    for axis in range(3):
        buoyancy = fields['buoyancy_acc'].cols(axis)
        force = fields['buoyancy_force'].cols(axis)
        total = fields['acceleration'].cols(axis)
        gravity = cx.select(gravity_ok, inputs['gravity'].cols(axis), 0.)
        work = cx.binary('mul_rows', fraction, gravity)
        cx.release(gravity)
        cx.issue('fill', buoyancy, buoyancy, 0.)
        cx.issue('copy_if', buoyancy, work, active)
        cx.issue('mul', force, buoyancy, mass)
        cx.issue('fill', total, total, 0.)
        cx.issue('copy_if', total, inputs['acceleration'].cols(axis), active)
        cx.issue('add', total, total, buoyancy)
        rate = total
        for name in ('vel', 'pos'):
            state = fields[name].cols(axis)
            cx.issue('copy', state, inputs[name].cols(axis))
            base = cx.select(commit, state, 0.)
            cx.issue('mul', work, step, rate)
            cx.issue('add', work, base, work)
            cx.release(base)
            cx.issue('copy_if', state, work, commit)
            rate = work
        cx.release(work)
    cx.release(mass)
    cx.release(gravity_ok)
    cx.release(step)
    cx.release(commit)
    cx.release(fraction)


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'id_equal':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'lookup':
            dst = _conv._view(slots, dest)
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=_conv._view(slots, left).broadcast(2, dst.shape[2]),
                                        predicate=mask.broadcast(3, 3))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(nparticle, nmaterial, G=1):
    """Specialize capacities only; material rows are (T0, rho0, beta)."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nmaterial)):
        raise ValueError('expected positive particle and material capacities')
    cx = _conv.Context(G)
    sizes = {'materials': (nmaterial, 3), 'gravity': (1, 3), 'dt': (1, 1)}
    for name in BINDING.reads:
        shape = sizes.get(name, (nparticle, 3 if name in _VECTORS else 1))
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INT else nl.float32)
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        sources = (pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt)
        for idx, source in enumerate(sources):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def prepare(pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt):
    """Validate array shapes and broadcast shared tables without resolving particle IDs."""
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError('expected float32 pos (env, particle, 3)')
    nenv, particles = pos.shape[:2]
    table = np.asarray(materials, dtype=np.float32)
    if table.ndim not in (2, 3) or table.shape[-1] != 3 or not table.shape[-2]:
        raise ValueError('expected materials (material, 3) or (env, material, 3)')
    table = np.broadcast_to(table, (nenv, *table.shape[-2:]))
    ids = np.asarray(material_id)
    valid = np.asarray(valid, dtype=bool)
    if ids.dtype.kind not in 'iu' or ids.shape != (nenv, particles) or valid.shape != ids.shape:
        raise ValueError('expected integer material_id and valid (env, particle)')
    if any(not 0 <= index < table.shape[1] for index in ids[valid]):
        raise ValueError('active material_id out of range')
    dt = np.broadcast_to(np.asarray(dt, dtype=np.float32), (nenv,))
    if not np.isfinite(dt).all() or (dt < 0).any():
        raise ValueError('expected finite nonnegative dt')
    data = SimpleNamespace(nenv=nenv, pos=pos, valid=valid, material_id=ids, materials=table, dt=dt,
                           gravity=np.broadcast_to(gravity, (nenv, 3)), vel=np.asarray(vel),
                           acceleration=np.asarray(acceleration), mass=np.asarray(mass),
                           temperature=np.asarray(temperature))
    if data.vel.shape != pos.shape or data.acceleration.shape != pos.shape:
        raise ValueError('vel and acceleration must match pos')
    if data.mass.shape != valid.shape or data.temperature.shape != valid.shape:
        raise ValueError('mass and temperature must match valid')
    return data


def sph_thermal_buoyancy(pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt,
                         *, G=1):
    """Simulate one frame; pass returned pos and vel into the next frame."""
    data = prepare(pos, vel, mass, valid, temperature, material_id, materials, gravity, acceleration, dt)
    kernel = build(data.mass.shape[1], data.materials.shape[1], G)
    result = {name: np.empty(data.pos.shape if name in _VECTORS else data.mass.shape,
                             bool if name in _INT else np.float32) for name in kernel.writes}
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        for name, output in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
            target = result[name][start:start + width]
            target[:] = output.reshape(width, *target.shape[1:])[:len(target)]
    return result

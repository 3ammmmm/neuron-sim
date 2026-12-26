"""Resident thermal split and transactional Maxwell history update."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.thermal.mpm_aniso_expansion import kernel as mpm_aniso_expansion
from neuron_sim.mpm.thermal.mpm_thermo_relaxation import kernel as mpm_thermo_relaxation
from neuron_sim.mpm.material.mpm_viscoelastic_history.kernel import _masked, _op, execute_ops
from neuron_sim.mpm.thermal.mpm_thermo_visco.static import BINDING
from neuron_sim.types import make_data_class

ThermoVisco = namedtuple('ThermoVisco', BINDING.writes)
ParticleData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid(mpm_thermo_relaxation.Grid):
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def emit(cx, model, constants=()):
    fields = cx.fields
    enabled = cx.binary('copy', fields['particle_valid'])
    thermal, elastic, inverse = mpm_aniso_expansion._split(cx, enabled)
    cx.release(inverse)
    mpm_aniso_expansion._geometry(cx, enabled, fields['deformation_gradient'])

    keep = cx.binary('lt', fields['reset'], 1.)
    memory = cx.temp(*fields['internal_strain'].shape)
    _masked(cx, memory, fields['internal_strain'], keep)
    clock = cx.select(keep, fields['reduced_time'], 0.)
    cx.release(keep)
    valid = cx.temp(*enabled.shape)
    cx.fields = dict(fields, deformation_gradient=elastic, particle_valid=enabled, valid=valid,
                     internal_strain=memory, reduced_time=clock)
    mpm_thermo_relaxation.emit(cx, model)
    cx.fields = fields

    cx.issue('copy', fields['valid'], valid)
    _op(cx, 'choose', fields['internal_strain'], memory, valid)
    cx.issue('copy_if', fields['reduced_time'], clock, valid)
    _masked(cx, fields['thermal_gradient'], thermal, valid)
    _masked(cx, fields['elastic_gradient'], elastic, valid)
    _math._release(cx, enabled, thermal, elastic, memory, clock, valid)


class _ThermoKernel(_conv.Kernel):
    def simulate_batch(self, *args):
        outputs = super().simulate_batch(*args)
        if (outputs[self.writes.index('valid')] < 0).any():
            raise IndexError('active node index outside grid')
        return outputs


def build(m, G=1):
    if min(m.nparticle, m.nmaterial, m.nbranch, m.nknot, m.nnode, m.nslot) < 1:
        raise ValueError('positive grid and material dimensions required')
    cx = _conv.Context(G)
    widths = dict(deformation_gradient=9, reference_axes=9, expansion_coefficient=3,
                  thermal_gradient=9, elastic_gradient=9, internal_strain=9 * m.nbranch,
                  strain=9, second_piola=9, kirchhoff=9, branch_modulus=m.nbranch,
                  relaxation_time=m.nbranch, temperature_knots=m.nknot, shift_factors=m.nknot,
                  node_index=m.nslot, neighbor_valid=m.nslot, weight_gradient=3 * m.nslot,
                  slot_force=3 * m.nslot, grid_force=3)
    integers = ('material', 'node_index', 'particle_valid', 'neighbor_valid', 'reset', *BINDING.writes[-3:])
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = m.nmaterial if name in mpm_thermo_relaxation.TABLES else m.nnode if name == 'grid_force' else m.nparticle
        cx.fields[name] = cx.temp(rows, widths.get(name, 1), nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def kernel(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
               branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
               weight_gradient, particle_valid, neighbor_valid, reference_temperature, expansion_coefficient,
               reference_axes, reduced_time, reset):
        inputs = (deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
                  branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
                  weight_gradient, particle_valid, neighbor_valid, reference_temperature, expansion_coefficient,
                  reference_axes, reduced_time, reset)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _ThermoKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                         kernel, shapes[:count], dtypes)


def prepare(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
            branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
            weight_gradient, particle_valid, neighbor_valid, reference_temperature, expansion_coefficient,
            reference_axes, reduced_time=0, reset=False, *, nnode):
    model, state = mpm_thermo_relaxation.prepare(
        deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
        branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
        weight_gradient, particle_valid, neighbor_valid, nnode, reduced_time=reduced_time)
    restart = np.asarray(reset, bool)
    if restart.ndim == 1:
        restart = restart[:, None]

    def broadcast(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*material.shape, *tail))

    shared = mpm_thermo_relaxation.BINDING
    packed = {name: getattr(state, name) for name in shared.reads + shared.writes}
    data = ParticleData(state.nenv, state.dtype, **packed, reset=np.broadcast_to(restart, material.shape),
                        reference_temperature=broadcast(reference_temperature),
                        reference_axes=broadcast(reference_axes, 3, 3),
                        expansion_coefficient=broadcast(expansion_coefficient, 3),
                        thermal_gradient=np.empty_like(deformation_gradient),
                        elastic_gradient=np.empty_like(deformation_gradient),
                        nonpositive_stretch=np.empty_like(state.valid), invalid_frame=np.empty_like(state.valid))
    return Grid(**vars(model)), data


def run(*args, **kwargs):
    model, state = prepare(*args, **kwargs)
    result, _ = _conv.run_segment(model, state, BINDING.segment)
    return ThermoVisco(*(getattr(result, name) for name in BINDING.writes))

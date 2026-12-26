"""Project merged world impulses onto the current motion axes in SBUF."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.coupling.exchange.coupling_generalized_load.static import BINDING, Projection
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import make_data_class

_Data = make_data_class(BINDING.reads + BINDING.writes)
_INTEGER = ('body_id', 'source_id', 'valid', 'fixed', 'kinematic')


def _routes(cx, model):
    fields = cx.fields
    owners = fields['body_id']
    enabled = cx.binary('ge', fields['valid'], 1)
    for name in ('fixed', 'kinematic'):
        allowed = cx.binary('lt', fields[name], 1)
        cx.issue('mul', enabled, enabled, allowed)
        cx.release(allowed)
    projected = cx.binary('fill', enabled, 0.)
    paths = [cx.binary('fill', enabled, 0.) for _ in range(model.nv)]
    center = cx.binary('fill', fields['reference_point'], 0.)
    ones = cx.binary('fill', center, 1.)
    chains = body_dof_mask(model)
    groups = {}
    for body, root in enumerate(model.body_rootid):
        if any(chains[body]):
            groups.setdefault(int(root), []).append(body)
    for root, bodies in groups.items():
        selected = cx.binary('fill', enabled, 0.)
        for body in bodies:
            match = cx.binary('ge', owners, body)
            upper = cx.binary('le', owners, body)
            cx.issue('mul', match, match, upper)
            cx.issue('mul', match, match, enabled)
            cx.issue('add', selected, selected, match)
            for dof in np.flatnonzero(chains[body]):
                cx.issue('add', paths[dof], paths[dof], match)
            _math._release(cx, match, upper)
        cx.issue('add', projected, projected, selected)
        position = cx.binary('mul_rows', ones, fields['subtree_com'].rows(root, 1))
        for axis in range(3):
            cx.issue('copy_if', center.cols(axis), position.cols(axis), selected)
        _math._release(cx, position, selected)
    _math._release(cx, enabled, ones)
    fields['projected'] = cx.temp(*owners.shape, nl.int32)
    cx.issue('copy', fields['projected'], projected)
    for name, source in (('source_body_id', 'body_id'), ('projected_source_id', 'source_id')):
        fields[name] = cx.temp(*owners.shape, nl.int32)
        cx.issue('fill', fields[name], fields[name], -1)
        cx.issue('copy_if', fields[name], fields[source], projected)
    cx.release(projected)
    return center, paths


def emit(cx, model):
    fields = cx.fields
    if 'body_id' not in fields:
        for name, dtype in (('qfrc_coupling', nl.float32), ('dof_valid', nl.int32)):
            fields[name] = cx.temp(model.nv, 1, dtype)
            cx.issue('fill', fields[name], fields[name], 0)
        return
    center, paths = _routes(cx, model)
    if not paths:
        cx.release(center)
        return
    impulse = fields['linear_impulse']
    arm = cx.binary('sub', fields['reference_point'], center)
    moment = _math.emit_cross(cx, arm, impulse)
    cx.issue('add', moment, fields['angular_impulse'], moment)
    _math._release(cx, center, arm)
    total = cx.temp(model.nv, 1)
    valid = cx.temp(model.nv, 1, nl.int32)
    cx.issue('fill', total, total, 0.)
    cx.issue('fill', valid, valid, 0)
    for dof, path in enumerate(paths):
        axis = fields['cdof'].rows(dof, 1)
        angular = cx.binary('mul_rows', moment, axis.cols(0, 3))
        linear = cx.binary('mul_rows', impulse, axis.cols(3, 3))
        cx.issue('add', angular, angular, linear)
        work = cx.binary('add', angular.cols(0), angular.cols(1))
        cx.issue('add', work, work, angular.cols(2))
        contribution = cx.select(path, work, 0.)
        load = total.rows(dof, 1)
        active = valid.rows(dof, 1)
        for slot in range(path.shape[0]):
            cx.issue('add', load, load, contribution.rows(slot, 1))
            cx.issue('copy_if', active, fields['valid'].rows(slot, 1), path.rows(slot, 1))
        _math._release(cx, angular, linear, work, contribution, path)
    cx.release(moment)
    ones = cx.binary('fill', total, 1.)
    interval = cx.binary('mul_rows', ones, fields['dt'])
    cx.release(ones)
    fields['qfrc_coupling'] = prim_recip.emit_div(cx, total, interval)
    _math._release(cx, total, interval)
    fields['dof_valid'] = valid


def build(model, nslot=None, G=1):
    """Specialize topology and slot capacity, never slot ownership or poses."""
    slots = model.nbody if nslot is None else nslot
    if slots < 0 or not (slots or model.nv):
        raise ValueError('expected at least one slot or degree of freedom')
    cx = _conv.Context(G)
    reads = BINDING.reads if model.nv else BINDING.reads[1:]
    writes = BINDING.writes if model.nv else BINDING.writes[2:]
    if not slots:
        reads, writes = ('dt',), BINDING.writes[:2]
    sizes = {'cdof': (model.nv, 6), 'subtree_com': (model.nbody, 3), 'dt': (1, 1),
             'linear_impulse': (slots, 3), 'angular_impulse': (slots, 3), 'reference_point': (slots, 3)}
    types = []
    for name in reads:
        types.append(np.int32 if name in _INTEGER else np.float32)
        cx.fields[name] = cx.temp(*sizes.get(name, (slots, 1)), nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    def launch(inputs):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(cdof, subtree_com, body_id, source_id, linear_impulse, angular_impulse, reference_point,
               dt, valid, fixed, kinematic):
        return launch((cdof, subtree_com, body_id, source_id, linear_impulse, angular_impulse, reference_point,
                       dt, valid, fixed, kinematic))

    @nki.jit
    def stationary(subtree_com, body_id, source_id, linear_impulse, angular_impulse, reference_point,
                   dt, valid, fixed, kinematic):
        return launch((subtree_com, body_id, source_id, linear_impulse, angular_impulse, reference_point,
                       dt, valid, fixed, kinematic))

    @nki.jit
    def empty(dt):
        return launch((dt,))

    function = empty if not slots else kernel if model.nv else stationary
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(reads)], tuple(types), reads, writes)


def pack(model, cdof, subtree_com, body_id, source_id, linear_impulse, angular_impulse, reference_point,
         dt, valid, fixed=False, kinematic=False):
    count, slots = body_id.shape
    shape = (count, slots)
    if source_id.shape != shape or valid.shape != shape or valid.dtype != np.bool_:
        raise ValueError('expected identities and boolean validity per slot')
    if cdof.shape != (count, model.nv, 6) or subtree_com.shape != (count, model.nbody, 3):
        raise ValueError('invalid snapshot shape')
    vectors = linear_impulse, angular_impulse, reference_point
    if any(vector.shape != (*shape, 3) for vector in vectors):
        raise ValueError('expected xyz per slot')
    if any(array.dtype != np.float32 for array in (cdof, subtree_com, *vectors)):
        raise TypeError('expected float32 snapshot and impulses')
    step = np.broadcast_to(np.asarray(dt, np.float32), (count,))
    if any(not 0 < value < np.inf for value in step):
        raise ValueError('dt must be finite and positive')
    for ids in (body_id, source_id):
        if ids.dtype.kind != 'i' or any(not 0 <= value <= 2147483647 for value in ids[valid]):
            raise ValueError('expected nonnegative int32 identities on valid slots')
    for owners, mask in zip(body_id, valid, strict=True):
        bodies = owners[mask]
        if any(body >= model.nbody for body in bodies) or len(set(bodies)) != len(bodies):
            raise ValueError('expected distinct valid bodies in model')
    return _Data(count, cdof.dtype, cdof=cdof, subtree_com=subtree_com, body_id=body_id, source_id=source_id,
                 linear_impulse=linear_impulse, angular_impulse=angular_impulse, reference_point=reference_point,
                 dt=step, valid=valid, fixed=np.broadcast_to(np.asarray(fixed, bool), shape),
                 kinematic=np.broadcast_to(np.asarray(kinematic, bool), shape),
                 qfrc_coupling=np.empty((count, model.nv), np.float32), dof_valid=np.empty((count, model.nv), bool),
                 projected=np.empty_like(valid), source_body_id=np.empty_like(body_id),
                 projected_source_id=np.empty_like(source_id))


def unpack(data):
    return Projection(*(getattr(data, name) for name in BINDING.writes))


def run(model, *args, **kwargs):
    data = pack(model, *args, **kwargs)
    return unpack(build(model, data.body_id.shape[1]).simulate(data))

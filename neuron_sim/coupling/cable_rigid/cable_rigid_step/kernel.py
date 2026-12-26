"""Local NKI schedule. Only binding, physical batch padding and port routing run on the host."""

from functools import partial
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.cable.core import cable_step_entry
from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as cable_rigid_exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_step import static as contract
from neuron_sim.coupling.cable_rigid.cable_rigid_step.host import transact
from neuron_sim.coupling.exchange.coupling_generalized_load import kernel as coupling_generalized_load
from neuron_sim.coupling.exchange.coupling_history_reset import kernel as coupling_history_reset
from neuron_sim.coupling.exchange.coupling_point_motion import kernel as coupling_point_motion
from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as coupling_wrench_merge
from neuron_sim.coupling.wiring import cable_rigid_slider
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import make_data_class

BINDING = contract.BINDING
_Kick = make_data_class(('velocity', 'force', 'weight', 'fixed'))


def _kick_kernel(nodes, group, step):
    context = _conv.Context(group)
    velocity, force, weight, fixed = [context.temp(nodes, width) for width in (3, 3, 1, 1)]
    impulse = context.binary('scale', force, float(step))
    free = context.binary('sub', context.binary('fill', fixed, 1.), fixed)
    scale = context.binary('mul', weight, free)
    output = context.temp(nodes, 3)
    for axis in range(3):
        delta = context.binary('mul', impulse.cols(axis), scale)
        context.issue('add', output.cols(axis), velocity.cols(axis), delta)
    shapes, ops, slot = tuple(context.shapes), tuple(context.ops), output.slot
    context.instructions['DMA'] = 5

    @nki.jit
    def kernel(speed, load, inverse_mass, constrained):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((speed, load, inverse_mass, constrained)):
            nisa.dma_copy(dst=tiles[index], src=source)
        _conv.execute_ops(tiles, ops)
        result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[slot])
        return result

    return _conv.Kernel('cable_node_kick', ('velocity', 'force', 'weight', 'fixed'), ('velocity',), group,
                        context.instructions, context.slot_bytes, kernel, shapes[:4])


def _execute(program, data, launch):
    chunks = {name: [] for name in program.writes}
    names = program.output_names if program.output_names is not None else program.writes
    for args in program.batches(data):
        result = launch(program, *args)
        outputs = dict(zip(names, result if isinstance(result, tuple) else (result,), strict=True))
        for name, parts in chunks.items():
            template = getattr(data, name)
            physical = outputs[name] if name in outputs else np.empty(0, template.dtype)
            parts.append(physical.reshape(128 * program.G, *template.shape[1:]).astype(template.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def build(model, G=1):
    materials, endpoints, _ = model.stat[contract.CONFIG]
    dims = grid.dimensions(model)
    links, bodies = len(endpoints), model.nbody
    advance_program = cable_step_entry.build(model, G, nmaterial=len(materials))
    motion_program = coupling_point_motion.build((bodies, bodies), G)
    history_spec = coupling_history_reset.Spec(True, links, links, 8, 1)
    history_program = coupling_history_reset.build(history_spec, G)
    exchange_program = cable_rigid_exchange.build(dims.ncable, dims.capacity, links, bodies, G)
    merge_spec = (bodies, (('cable', False, bodies, 1),))
    merge_program = coupling_wrench_merge.build(merge_spec, G)
    project_program = coupling_generalized_load.build(model, bodies, G)
    kick_program = _kick_kernel(dims.ncable * dims.capacity, G, model.opt.timestep)

    def run(data, launch):
        execute = partial(_execute, launch=launch)

        def advance(model, target, bindings, step, old, reset, drive):
            packed = cable_step_entry.bind(model, target, bindings, step, previous=old, **drive)
            packed.masks[..., 1] = reset[:, None, None]
            return cable_step_entry.unpack(model, target, execute(advance_program, packed))

        def history(*args):
            spec, packed = coupling_history_reset.bind(*args)
            if spec != history_spec:
                raise ValueError('cable ledger capacity mismatch')
            return coupling_history_reset.execute(history_program, packed, launch)

        def exchange(packed):
            return cable_rigid_exchange.unpack(execute(exchange_program, packed))

        def merge(*args):
            spec, packed = coupling_wrench_merge.bind(*args)
            if spec != merge_spec:
                raise ValueError('cable wrench capacity mismatch')
            return coupling_wrench_merge.unpack(execute(merge_program, packed), spec)

        def project(*args):
            packed = coupling_generalized_load.pack(*args)
            return coupling_generalized_load.unpack(execute(project_program, packed))

        def kick(velocity, force, weight, fixed, step):
            packed = _Kick(data.nenv, data.dtype, velocity, force, weight, fixed)
            return execute(kick_program, packed).velocity

        motion = partial(coupling_point_motion.run, program=motion_program, launch=launch)
        leaves = SimpleNamespace(advance=advance, motion=motion, history=history, exchange=exchange, merge=merge,
                                 project=project, kick=kick, slider=partial(cable_rigid_slider.run, launch=launch))
        return transact(model, data, leaves)

    return _conv.LocalPlan(run)

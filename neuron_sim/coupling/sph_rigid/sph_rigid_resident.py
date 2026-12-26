"""Typed SPH/free-body exchange and the resident public solve plan."""

from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import Ports, bind_sph_rigid_ports
from neuron_sim.coupling.wiring import _finite, _keep
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.core.solve_m import kernel as solve_m
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as exchange
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.sph.boundary.sph_wall_heat.kernel import _gather, execute_ops
from neuron_sim.sph.core import sph_step_state as sph
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange.static import BINDING, STATE

OPERATOR = Operator(
    name="sph_rigid_resident",
    summary="Resident plan that runs the SPH and free-body exchange inside the full fluid step and public solve.",
    reference=(),
    kernel=("build", "SPH_HISTORY", "FRAME_OUTPUTS", "coupled", "Frame", "bind_frame"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="resident",
)

SPH_HISTORY = sph.STATE + sph.CACHE
FRAME_OUTPUTS = tuple(name for name in BINDING.writes if name not in STATE)


def _kernel(name, cx, reads, outputs):
    """A leaf of ``cx``: its first ``len(reads)`` slots are the reads, in order (at most 16)."""
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())
    count = len(reads)
    if not 1 <= count <= 16:
        raise ValueError(f'{name}: a leaf reads 1 to 16 ports, not {count}')
    cx.instructions['DMA'] = count + len(indices)

    @nki.jit
    def kernel(first, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None,
               ninth=None, tenth=None, eleventh=None, twelfth=None, thirteenth=None, fourteenth=None, fifteenth=None,
               sixteenth=None):
        args = (first, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth,
                thirteenth, fourteenth, fifteenth, sixteenth)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(name, reads, tuple(outputs), 1, cx.instructions, cx.slot_bytes, kernel,
                        shapes[:count], dtypes[:count])


def _motion(model, config):
    cx = _conv.Context(1)
    bodies, samples = model.nbody, config.nboundary
    reads = ('xipos', 'xquat', 'cvel', 'sph_owner', 'sph_wall_id', 'sph_local', 'sph_boundary_valid',
             'sph_material_params')
    center, quat, speed = cx.temp(bodies, 3), cx.temp(bodies, 4), cx.temp(bodies, 6)
    owner, wall = cx.temp(config.nwall, 1, nl.int32), cx.temp(samples, 1, nl.int32)
    local, valid = cx.temp(samples, 3), cx.temp(samples, 1, nl.int32)
    params = cx.temp(config.nparticle, config.nparam)
    spin, linear = (cx.binary('copy', speed.cols(start, 3)) for start in (0, 3))
    ids, = _gather(cx, wall, owner)
    fields = dict(body_id=ids, xpos=center, xquat=quat, velocity=linear, omega=spin,
                  boundary_local=local, boundary_valid=valid)
    exchange.coupling._samples(cx, fields)
    positions, velocities, spins = _gather(cx, owner, center, linear, spin)
    mass, inertia = cx.temp(bodies, 1), cx.temp(bodies, 9)
    fixed, kinematic = (cx.temp(bodies, 1, nl.int32) for _ in range(2))
    cx.issue('fill', kinematic, kinematic, 0)
    cx.issue('fill', inertia, inertia, 0.)
    for body in range(bodies):
        for tile, value in ((mass, float(model.body_mass[body])), (fixed, int(model.body_weldid[body] == 0))):
            row = tile.rows(body, 1)
            cx.issue('fill', row, row, value)
        for axis in range(3):
            element = inertia.rows(body, 1).cols(4 * axis)
            cx.issue('fill', element, element, float(model.body_inertia[body, axis]))
    viscosity = cx.temp(1, 1)
    cx.issue('fill', viscosity, viscosity, config.viscosity)
    outputs = dict(sph_boundary_pos=fields['boundary_pos'], sph_sample_velocity=fields['boundary_vel'],
                   sph_wall_center=positions, sph_wall_vel=velocities, sph_wall_omega=spins,
                   port_velocity=linear, port_omega=spin, port_body_mass=mass, port_inertia=inertia,
                   port_fixed=fixed, port_kinematic=kinematic, port_viscosity=viscosity,
                   port_reference_density=cx.binary('copy', params.cols(0)),
                   port_pressure_coefficient=cx.binary('copy', params.cols(1)))
    return _kernel('sph_rigid_motion', cx, reads, outputs)


def _hold(model, config):
    """The hold flag ``sph_finite`` of every environment, from the state at the start of the step.

    ``sph_finite`` is 1.0 where the step advances the environment and 0.0 where it holds it, as the host step
    (cpu and simulator) holds it (``sph_rigid_step._held``): a valid particle with a NaN or an Inf in its position
    or velocity (``sph_rigid_step.diverged``), or a NaN or an Inf in a body field of ``sph_rigid_step._BODIES``.
    A particle slot that is not valid (padding) does not count.
    """
    from neuron_sim.coupling.sph_rigid.sph_rigid_step import _BODIES

    cx = _conv.Context(1)
    shapes = dict(xipos=(model.nbody, 3), xquat=(model.nbody, 4), cvel=(model.nbody, 6), subtree_com=(model.nbody, 3),
                  cdof=(model.nv, 6), xpos=(model.nbody, 3), xmat=(model.nbody, 9))
    position, velocity = cx.temp(config.nparticle, 3), cx.temp(config.nparticle, 3)
    valid = cx.temp(config.nparticle, 1, nl.int32)
    bodies = [cx.temp(*shapes[name]) for name in _BODIES]
    parts = [_finite.masked(cx, position, valid), _finite.masked(cx, velocity, valid), *bodies]
    flag = _finite.finite_all(cx, parts)
    return _kernel('sph_rigid_hold', cx, ('sph_pos', 'sph_vel', 'sph_valid', *_BODIES), {'sph_finite': flag})


def _project(model):
    """Load the bodies with the exchange wrenches and solve the acceleration once.

    A held environment (``sph_finite`` 0, :func:`_hold`) puts no load on its bodies, and neither does one whose
    exchange force or torque, or the generalized load they give, holds a NaN or an Inf: its ``qfrc_constraint`` and
    impulses are zero and its ``qacc`` is the solve of ``qfrc_smooth`` alone, as the host step (cpu and simulator)
    gives such a row. The load is cleared with a select, not a product, since a NaN times zero is a NaN; a row the
    step advances whose load is finite gives the same bits as without the clear.
    """
    cx = _conv.Context(1)
    cx.model = model
    reads = ('port_body_force', 'port_body_torque', 'cdof', 'subtree_com', 'xipos', 'qLD', 'qLDiagInv',
             'qfrc_smooth', 'sph_dt', 'sph_finite')
    force, torque = cx.temp(model.nbody, 3), cx.temp(model.nbody, 3)
    cdof, com, center = cx.temp(model.nv, 6), cx.temp(model.nbody, 3), cx.temp(model.nbody, 3)
    factors, inverse = cx.temp(model.nC, 1), cx.temp(model.nv, 1)
    smooth, dt, held = cx.temp(model.nv, 1), cx.temp(1, 1), cx.temp(1, 1)
    total = _math.emit_apply_ft(cx, model, cdof, com, force, torque, center, range(model.nbody))
    # 1.0 in an environment the step advances whose load is finite on every degree of freedom and whose wrenches
    # are finite (a product of two 0/1 flags)
    finite = _finite.finite_all(cx, [total, force, torque])
    cx.issue('mul', finite, finite, held)
    load = cx.select(_finite.row_mask(cx, total, finite), total, 0.)
    acceleration = cx.binary('add', smooth, load)
    solve_m.emit_solve(cx, factors, inverse, acceleration, acceleration)
    impulses = []
    for source in (force, torque):
        impulse = cx.temp(model.nbody, 3)
        for axis in range(3):
            cx.issue('mul_rows', impulse.cols(axis), source.cols(axis), dt)
        impulses.append(cx.select(_finite.row_mask(cx, impulse, finite), impulse, 0.))
    return _kernel('sph_rigid_project', cx, reads, dict(qfrc_constraint=load, qacc=acceleration,
                   sph_impulse=impulses[0], sph_angular_impulse=impulses[1]))


def _tensor(spec):
    """The resident Tensor of a declared SPH link field (a FieldSpec with a concrete shape)."""
    return Tensor(tuple(int(dim) for dim in spec.shape), np.float32 if spec.kind == 'real' else np.int32)


def coupled(model, advance):
    """Use entry particles for both leaves, exporting only the full fluid advance and one RHS solve.

    A diverged environment is held as the host step (cpu and simulator) holds it (``sph_rigid_step._step``). The
    first leaf, ``sph_rigid_hold`` (:func:`_hold`), gives its flag ``sph_finite``. The project leaf puts no load
    on its bodies. The keep leaves ``sph_rigid_keep_<k>`` (``_keep.stages``) commit, in a held row, the SPH state,
    the other SPH step outputs and the wall ports as they were at the start of the step, and zero sample
    velocities and reactions; every other row commits what the step computed, with the same bits.
    """
    from neuron_sim.coupling.sph_rigid.sph_rigid_step import _WALL

    config = advance.config
    child = build(config.nparticle, config.nboundary, config.nwall, model.nbody, config.nboundary_pair)
    hold, motion, fluid, project = _hold(model, config), _motion(model, config), advance.kernel, _project(model)
    values, steps, outputs, inputs = {}, [], {}, {}

    def stage(leaf, sources, auxiliary):
        reads = {name: sources.get(name, name) for name in leaf.reads}
        writes = {name: 'new_' + name for name in leaf.writes}
        for source in reads.values():
            if source not in values:
                inputs[source] = source
        for port, target in writes.items():
            values[target] = auxiliary.get(port, port)
            if port in advance.binding.writes:
                outputs[port] = target
        steps.append(Stage(leaf.segment, leaf, reads, writes, auxiliary=auxiliary))

    stage(hold, {}, {'sph_finite': _keep.FLAG})
    extra = {name: child.inputs[name.removeprefix('port_')] for name in motion.writes if name.startswith('port_')}
    stage(motion, {}, extra)
    stage(fluid, outputs, {})
    sources = {name: 'sph_' + name for name in child.inputs}
    sources.update(xpos='xipos', xquat='xquat', boundary_local='sph_local', wall_body_id='sph_owner',
                   smoothing_length='sph_support', pair='sph_boundary_pair', pair_valid='sph_boundary_pair_valid',
                   fluid_density=outputs['sph_density'])
    sources.update({name.removeprefix('port_'): 'new_' + name for name in extra})
    targets = {name: 'exchange_' + name for name in child.outputs}
    values.update({target: child.values[child.outputs[name]] for name, target in targets.items()})
    steps.append(Stage('response', child, sources, targets))
    outputs['sph_sample_reaction'] = targets['reaction']
    loads = {'port_' + name: targets[name] for name in ('body_force', 'body_torque')}
    auxiliary = {name: values[target] for name, target in loads.items()}
    stage(project, dict(loads, sph_finite='new_sph_finite'), dict(auxiliary, sph_finite=_keep.FLAG))
    # A held row commits its SPH state, the other SPH step outputs and its wall ports as they were at the start of
    # the step, and zero sample velocities and reactions (sph_rigid_step._step on cpu and simulator).
    fields = {spec.name: spec for spec in advance.state}
    items = [(name, _tensor(fields[name]), name, outputs[name], name, None)
             for name in dict.fromkeys((*fluid.writes, *_WALL))]
    items += [(name, _tensor(fields[name]), name, outputs[name], None, 0.)
              for name in ('sph_sample_velocity', 'sph_sample_reaction')]
    for _name, *_, old, _fallback in items:
        if old is not None and old not in values:
            inputs[old] = old
    kept, local, committed = _keep.stages('sph_rigid_keep', items, 'new_sph_finite')
    steps.extend(kept)
    values.update(local)
    outputs.update(committed)
    return Plan(inputs, values, tuple(steps), outputs)


def build(nparticle, nsample, nwall, nbody, nslot):
    """Physical capacities as in exchange.build; pad empty axes with one disabled row.

    Export every result for same-frame consumers. Only STATE is feedback in
    exchange-only mode. Namespaced physical ports keep free-body COM snapshots
    independent of the public MuJoCo xpos/xquat fields, even for equal shapes.
    """
    kernel = exchange.build(nparticle, nsample, nwall, nbody, nslot, G=1)
    shapes = exchange.coupling._shapes(nparticle, nsample, nbody, nslot)
    shapes.update(wall_id=(nsample,), wall_body_id=(nwall,))
    specs = {name: Tensor(shapes[name], nl.int32 if name in exchange._INT else nl.float32)
             for name in BINDING.reads + BINDING.writes}
    inputs = {name: specs[name] for name in BINDING.reads}
    outputs = {name: 'exit_' + name for name in BINDING.writes}
    values = {local: specs[name] for name, local in outputs.items()}
    reads = {'exchange_' + name: name for name in inputs}
    writes = {'exchange_' + name: local for name, local in outputs.items()}
    leaf = replace(kernel, input_names=tuple(reads), output_names=tuple(writes))
    stage = Stage('exchange', leaf, reads, writes,
                  auxiliary={'exchange_' + name: spec for name, spec in specs.items()})
    return Plan(inputs, values, (stage,), outputs)


def _source(link):
    suffix = '' if link.channel is None else f'_{link.channel}'
    return f'f{link.frame}_' + link.source.replace('.', '_') + suffix


@dataclass(frozen=True)
class Frame:
    """Parent SSA wiring. SPH density and split material channels are required inputs.

    The SPH step owns the full particle update and its neighbor cache. Its packed
    LocalPlan is not an exchange leaf. Wrenches are already consumed inside
    exchange; neither a second rigid step nor an impulse accumulator is needed.
    """

    ports: Ports
    stage: Stage

    @property
    def next_state(self):
        return {link.target.removeprefix('next.'): _source(link).replace('_sph_', '_sph_exit_')
                for link in self.ports.next_state}


def bind_frame(frame, data, *, boundary_id, body_id, proposed=None):
    """Describe an exchange.bind snapshot without reading or computing device physics."""
    particles, samples, bodies, slots = data.sizes
    if boundary_id.shape != (data.nenv, samples) or body_id.shape != (data.nenv, bodies):
        raise ValueError('identity axes do not match exchange')
    ports = bind_sph_rigid_ports(frame, boundary_id=boundary_id, body_id=body_id,
                                 boundary_valid=data.boundary_valid[:, :samples], wall_id=data.wall_id[:, :samples],
                                 wall_body_id=data.wall_body_id)
    if proposed is not None:
        ports.check(proposed)
    child = build(max(1, particles), max(1, samples), data.wall_body_id.shape[1], max(1, bodies), max(1, slots))
    sources = {link.target: _source(link) for link in ports.current + ports.response}
    inputs = {name: sources['exchange.' + name] for name in child.inputs}
    prefix = f'f{ports.frame}_exchange'
    outputs = {name: prefix + '_' + name for name in child.outputs}
    return Frame(ports, Stage(prefix, child, inputs, outputs))

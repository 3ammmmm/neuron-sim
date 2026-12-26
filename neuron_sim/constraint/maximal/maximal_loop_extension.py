"""Opt-in recovery of an independent maximal-coordinate graph after integration.

The recovery method is ``'sweep'`` (supported_loop_step), ``'moving'`` (maxcoord_moving_loop: one simultaneous
mass-weighted solve, the graph's fixed and kinematic bodies are its moving supports) or ``'wake'``
(maximal_loop_velocity's rounds replaced by maxcoord_loop_wake, which also wakes and puts to sleep the
graph's dynamic islands).
"""

from dataclasses import replace

import numpy as np

from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="maximal_loop_extension",
    summary="Opt-in recovery of an independent maximal-coordinate graph after integration.",
    reference=(),
    kernel=(),
    static=(),
    host=("METHODS", "WAKE", "extension", "enable", "set_inputs", "layout"),
    device_entry=None,
    status="chip",
    internal=False,
)


METHODS = {'sweep': 'supported_loop_step', 'moving': 'maxcoord_moving_loop', 'wake': 'maxcoord_loop_wake'}
WAKE = ('angular_threshold', 'linear_threshold', 'regularization', 'sleep_duration')
_CONSTANTS = 'maxcoord_loop_wake'
# fields the variants add: method -> name -> (axis 'nbody' | 'nlink' | None, shape after it, kind, start value)
_FIELDS = {
    'moving': {'position_residual': ('nlink', (3,), 'real', 0), 'velocity_residual': ('nlink', (3,), 'real', 0),
               'correction': ('nlink', (3,), 'real', 0), 'degenerate': (None, (), 'bool', 0),
               'position_conflict': (None, (), 'bool', 0), 'velocity_conflict': (None, (), 'bool', 0)},
    'wake': {'qacc_warmstart': ('nbody', (6,), 'real', 0), 'sleeping': ('nbody', (), 'bool', 0),
             'quiet_time': ('nbody', (), 'real', 0), 'previous_valid': ('nlink', (), 'bool', 0),
             'body_island': ('nbody', (), 'int', -1), 'wake': ('nbody', (), 'bool', 0)},
}
# the variant's carried inputs: read and written every step
_CARRIED = {'moving': (), 'wake': ('qacc_warmstart', 'sleeping', 'quiet_time', 'previous_valid')}
# the sweep's outputs a variant does not produce; they keep their start values
_UNWRITTEN = {'moving': ('position_history', 'velocity_history', 'response', 'no_response'), 'wake': ()}


def _moving(model, data):
    """maxcoord_moving_loop on the loop state: the sweep's active edges, prescribed bodies as zero response."""
    from neuron_sim.constraint.maximal.maxcoord_moving_loop import reference as maxcoord_moving_loop
    from neuron_sim.constraint.maximal.maximal_loop_step.reference import _cycles

    graph = schema.loop_model(model)
    order = np.argsort(graph.joint_id)
    restore = np.argsort(order)
    enabled = data.loop_enabled[:, order]
    cycle, closure = _cycles(graph.nbody, graph.body_id[order], enabled)
    active = (cycle | (enabled & data.loop_resident[:, order]))[:, restore]
    prescribed = data.loop_fixed | data.loop_kinematic
    none = np.zeros((data.nenv, 0, 3), data.dtype)
    result = maxcoord_moving_loop.run(
        data.loop_xpos, data.loop_xquat, data.loop_velocity, data.loop_omega,
        np.where(prescribed, 0, data.loop_inv_mass), np.where(prescribed[..., None, None], 0, data.loop_inv_inertia),
        none, np.zeros((data.nenv, 0, 4), data.dtype), none, none, data.loop_local_anchor, active, graph.body_id,
        graph.position_iterations)
    return data.replace(
        loop_xpos=result.xpos, loop_xquat=result.xquat, loop_velocity=result.velocity, loop_omega=result.omega,
        loop_active=active, loop_cycle=cycle[:, restore], loop_closure=closure[:, restore],
        loop_history_id=np.where(active, graph.joint_id, -1),
        loop_history_body_id=np.where(active[..., None], graph.body_id, -1), loop_impulse=result.impulse,
        loop_position_residual=result.position_residual, loop_velocity_residual=result.velocity_residual,
        loop_correction=result.correction, loop_degenerate=result.degenerate,
        loop_position_conflict=result.position_conflict, loop_velocity_conflict=result.velocity_conflict)


def _wake(model, data):
    """supported_loop_step without velocity rounds, then maxcoord_loop_wake at the recovered pose.

    Masses and body-frame inertias are the inverses of the loop's; prescribed bodies take zero mass.
    """
    from neuron_sim.constraint.maximal.maxcoord_loop_wake import reference as maxcoord_loop_wake
    from neuron_sim.constraint.maximal.supported_loop_step import reference as supported_loop_step

    graph = schema.loop_model(model)
    constants = dict(model.stat[_CONSTANTS])
    swept = supported_loop_step.run(model, data)
    dynamic = (data.loop_inv_mass > 0) & ~data.loop_fixed & ~data.loop_kinematic
    inverse = np.where(dynamic[..., None, None], data.loop_inv_inertia, np.eye(3, dtype=data.dtype))
    if np.any(np.linalg.det(inverse) <= 0):
        raise ValueError("maxcoord_loop_wake: loop='wake' needs an invertible inv_inertia "
                         'for every body with inv_mass > 0')
    mass = np.divide(1, data.loop_inv_mass, out=np.zeros_like(data.loop_inv_mass), where=dynamic)
    inertia = np.linalg.inv(inverse)
    loads = np.zeros_like(data.loop_xpos)
    result = maxcoord_loop_wake.run(
        swept.loop_xpos, swept.loop_xquat, np.concatenate((swept.loop_velocity, swept.loop_omega), axis=-1),
        data.loop_qacc_warmstart, data.loop_sleeping, data.loop_quiet_time, mass, inertia, loads, loads,
        graph.body_id, data.loop_local_anchor, swept.loop_active, data.loop_previous_valid, model.opt.timestep,
        **constants, fixed=data.loop_fixed, kinematic=data.loop_kinematic)
    return swept.replace(
        loop_velocity=result.velocity.astype(data.dtype), loop_omega=result.omega.astype(data.dtype),
        loop_impulse=result.impulse, loop_qacc_warmstart=result.qacc_warmstart, loop_sleeping=result.sleeping,
        loop_quiet_time=result.quiet_time, loop_previous_valid=result.previous_valid,
        loop_body_island=result.body_island, loop_wake=result.wake)


def _count(name):
    return lambda model: getattr(schema.loop_model(model), name)


def _refused(method):
    def build(model, G=1):
        raise NotImplementedError(f'{METHODS[method]}: loop={method!r} runs on the host (devices cpu and '
                                  'simulator); the trainium loop program runs the sweep')

    return build


def extension(graph: schema.LoopModel, loop='sweep', wake=()) -> step_extension.StepExtension:
    """Bind directed endpoints and stable joint IDs to this model only.

    ``loop`` selects the recovery method (module docstring); ``wake`` holds the constants of ``'wake'``.
    """
    if not isinstance(graph, schema.LoopModel):
        raise TypeError('expected a LoopModel')
    if loop not in METHODS:
        raise ValueError(f'unknown loop method {loop!r}; expected {", ".join(METHODS)}')
    wake = dict(wake)
    if loop != 'wake' and wake:
        raise ValueError(f"loop wake constants are for loop='wake', not loop={loop!r}")
    if loop == 'sweep':
        return replace(schema.ADVANCE, static_config=((schema.SEGMENT, graph),))
    configured = ((schema.SEGMENT, graph),)
    if loop == 'wake':
        if tuple(sorted(wake)) != WAKE:
            raise ValueError(f"loop='wake' takes the constants {', '.join(WAKE)}; "
                             f"got {', '.join(sorted(wake)) or 'none'}")
        if graph.velocity_iterations:
            raise ValueError("maxcoord_loop_wake: loop='wake' replaces the velocity rounds by one solve; "
                             'the graph takes velocity_iterations=0')
        configured += ((_CONSTANTS, tuple((name, float(wake[name])) for name in WAKE)),)
    added = _FIELDS[loop]
    state = schema.FIELDS + tuple(
        FieldSpec('loop_' + name, (*(() if axis is None else (_count(axis),)), *tail), kind,
                  schema.SEGMENT, 'loop_' + name, zero=zero)
        for name, (axis, tail, kind, zero) in added.items())
    skipped = {'loop_' + name for name in _UNWRITTEN[loop]}
    carried = tuple('loop_' + name for name in _CARRIED[loop])
    binding = Binding(schema.SEGMENT, schema.BINDING.reads + carried,
                      tuple(name for name in schema.BINDING.writes if name not in skipped)
                      + tuple('loop_' + name for name in added))
    run = _moving if loop == 'moving' else _wake
    return step_extension.StepExtension(binding, 'advance', state, static_config=configured,
                                        implementation=plan.Implementation(binding, run, _refused(loop), host=True))


def _item(model):
    return next(item for item in plan.declarations(model)
                if isinstance(item, step_extension.StepExtension) and item.binding.segment == schema.SEGMENT)


def enable(sim, graph: schema.LoopModel, **inputs: np.ndarray):
    """Supply all loop_ read ports in graph slot order, including both edge masks."""
    if inputs.keys() != set(schema.BINDING.reads):
        raise ValueError(f'expected exactly {schema.BINDING.reads}')
    step_extension.enable(sim, extension(graph), **inputs)


def set_inputs(sim, **inputs: np.ndarray):
    """Update selected ports; omitted poses and velocities carry over from the last step."""
    graph = schema.loop_model(sim._model)
    item = _item(sim._model)
    unknown = inputs.keys() - set(item.binding.reads)
    if unknown:
        raise ValueError(f'not loop inputs: {sorted(unknown)}')
    for spec, shape, dtype in layout(item, graph, sim._data.nenv, sim._data.dtype):
        if spec.name in inputs:
            value = inputs[spec.name]
            if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                raise ValueError(f'{spec.name}: expected shape {shape} and dtype {dtype}')
    if sim._adapter:
        ids = sim._env_ids(None)
        for name, value in inputs.items():
            sim._store(name, ids, value)
    else:
        sim._data = sim._data.replace(**{name: value.copy() for name, value in inputs.items()})


def layout(item, graph, nenv, dtype):
    """Yield ``(spec, shape, dtype)`` of every loop field the declared item carries."""
    kinds = {'real': np.dtype(dtype), 'int': np.dtype(np.int32), 'bool': np.dtype(np.bool_)}
    for spec in item.state:
        yield spec, (nenv, *field_shapes(spec, graph)[0]), kinds[spec.kind]

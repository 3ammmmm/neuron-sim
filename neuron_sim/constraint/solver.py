"""Constraint topic: its option table, its options and its solver handle.

Equality, friction-loss, limit and contact rows are assembled by every rigid step from the model, so attaching
the topic with no graph changes nothing in the step. ``Options(graph=..., inputs=...)`` adds the
recovery of an independent maximal-coordinate point-joint graph after integration; ``inputs`` and the
handle's reads, writes and resets name that graph's state by port name without the ``loop_`` prefix.
``loop`` selects how the graph is recovered:

    loop='sweep'    supported_loop_step     ordered position and velocity sweeps (default)
    loop='moving'   maxcoord_moving_loop    one simultaneous mass-weighted solve per position round and
                                            one for the velocities; the graph's fixed and kinematic bodies
                                            are its moving supports (adds position_residual,
                                            velocity_residual, correction, degenerate, position_conflict,
                                            velocity_conflict; position_history, velocity_history,
                                            response and no_response are not written)
    loop='wake'     maxcoord_loop_wake      the velocity rounds replaced by one regularized solve that
                                            also wakes and puts to sleep the dynamic islands (graph
                                            velocity_iterations=0; constants in ``wake``; state
                                            qacc_warmstart, sleeping, quiet_time, previous_valid,
                                            body_island, wake)

What can be switched on besides the step (the host glue is in ``neuron_sim.constraint.wiring``, one module per
operator); ``Options(terms=...)`` has no ``before``, ``after`` or ``reset`` row in this topic yet:

- ``sim.query(name, ...)`` on the current state: ``constraint_row_view`` (``sources=``, ``capacity=``: rows, forces
  and generalized force of chosen constraint sources), ``equality_violation`` (``eq_ids=`` names or ids, default
  all: ``position``, ``rotation`` and ``rows`` of each equality, ``(nenv, k)``, from the rows of the last solved
  frame; every device) and ``mixed_contact_dim_force`` (generalized force of the contact rows alone; device
  ``"simulator"`` or ``"trainium"`` only, a ``"cpu"`` Sim raises ``NotImplementedError``).
- ``sim.tool(name, ...)`` on the loop graph of ``Options(graph=...)``: ``closed_loop_restore`` and
  ``loop_edge_restart`` (``action='save'`` returns a checkpoint, ``action='restore', saved=..., src_ids=...,
  dst_ids=...`` writes one back; an edge is active on a cycle or when enabled and resident, and resident
  edges keep their history), ``loop_constraint_history`` (``previous=(graph, state)``: plan of edge history
  transfers into the attached graph, any number of resident edges) and ``partition_closed_loop``
  (``before=``, ``after=`` shards: copy plan of a repartition). They hold the fields of ``loop='sweep'``;
  ``loop='moving'`` adds only outputs that every step rewrites, which are not saved or moved. With
  ``loop='wake'``, ``closed_loop_restore``, ``loop_edge_restart`` and ``partition_closed_loop`` raise
  ``NotImplementedError``, because its carried qacc_warmstart, sleeping, quiet_time and previous_valid are
  not part of a checkpoint or a move; ``loop_constraint_history`` only plans, writes nothing and works with
  every loop method.
- ``sim.tool(name, ...)`` on the population of ``ns.rigid.Options(maximal=...)``: ``maximal_joint_restart``
  (``action='save'|'restore'``, ``body_ids=``: checkpoint of xpos, xquat, velocity and omega by stable body
  ID; every joint kind and param without carried state, with the ordered or ``'iterated'`` sweep, and joint
  endpoints that form a forest, else ``ValueError``; restore not on device ``"trainium"``, where the
  population is resident) and ``maximal_shard_layout`` (``groups=``: shard partition and transfers of the
  step ports; not on device ``"trainium"``). Both refuse with ``NotImplementedError`` a population that
  carries joint or sweep state between steps: ``Joint('screw')``, ``Joint('rack')``, ``Joint('latch')``,
  hinge or slider ``params={'latch': True}``, ``Sweep(warmstart=True)``, ``Sweep(method='wake')`` or
  ``Sweep(method='breakable')``.

The maximal-coordinate body population is attached with ``ns.rigid.Options(maximal=ns.rigid.MaximalBodies(...,
joints=...))``; its joints are ``ns.constraint.Joint`` records (or an ``ns.constraint.Sweep`` of them), and a
joint kind switches on the operator that projects it in the ordered joint sweep of every step:

    Joint('point_line')    max_point_line            point on a line of body 0
    Joint('point_plane')   max_point_plane           point on a plane of body 0 (params local_normal)
    Joint('cylindrical')   maximal_cylindrical       slide plus spin about one axis
    Joint('universal')     maximal_universal_joint   anchors coincide, axes stay perpendicular
    Joint('planar')        maximal_planar            point in a plane, plane normals aligned (params local_frame)
    Joint('axis')          maximal_axis_alignment    axes aligned, twist free (params compliance)
    Joint('distance')      maximal_distance          distance link or soft spring (params target, target_speed,
                                                     compliance, damping, iterations)
    Joint('clearance')     maximal_clearance         distance kept within limits (params limits, compliance,
                                                     damping)
    Joint('bushing')       maximal_bushing           six-axis spring-damper load added before free motion
                                                     (params stiffness, damping)
    Joint('spring')        maximal_spring_link       axial spring-damper load added before free motion
                                                     (params rest_length, stiffness, damping, tension_only)
    Joint('gear')          maximal_gear_joint        couples two joints (params pair, hinge, ratio, reference,
                                                     pair_anchor)
    Joint('screw')         maximal_screw             slide locked to spin by a lead per turn (params lead,
                                                     reference; carries state angle)
    Joint('rack')          maximal_rack_joint        rack and pinion with backlash (params pair, pitch, sign,
                                                     reference, backlash, pair_anchor; carries state angle)
    Joint('differential')  maximal_differential      torque-limited coupling of three shafts (params pairs,
                                                     ratio, max_torque)
    Joint('latch')         maxcoord_latch            locks two frames together while input lock is set
                                                     (state locked, latch_ref_pos, latch_ref_quat)

Params of a base kind switch on its stops:

    Joint('hinge'|'slider', params={'limits': ...})  maximal_joint_limit         stops after the projection
    Joint('universal', params={'limits': ...})       max_universal_limits        bounded universal angles
    Joint('ball', params={'cone': ...})              maximal_swing_twist_limits  swing cone and twist range
                                                                                  after the sweep
    Joint('hinge'|'slider', params={'latch': True})  maximal_joint_latch         holds the free axis while
                                                                                  input lock is set (state
                                                                                  locked, latch_target)

The sweep itself: ``Sweep(joints, warmstart=True)`` switches on maximal_joint_warmstart, which replays the previous
step's joint impulses before the ordered sweep (ball, hinge, slider and fixed joints without params; state
``history_valid``, ``history_frame``, ``history_active``, ``history_impulse``). The lock command is written with
``sim.solver('rigid').write(lock=...)``; the carried state is read by the same names. ``Sweep(method=...)``
replaces the ordered sweep:

    Sweep(joints, method='iterated', iterations=n)  maximal_mixed_joint_step  n rounds of ball, hinge and
                                                    slider joints with stops and velocity motors (params
                                                    limits, reference, target_speed, max_force)
    Sweep(joints, method='wake', iterations=n,      maximal_wake_solve        the same joints; wakes and puts
          sleep={...})                                                        to sleep bodies touched by moving
                                                                              supports and replays the last
                                                                              step's impulses (sleep
                                                                              linear_threshold,
                                                                              angular_threshold,
                                                                              sleep_duration)
    Sweep(joints, method='breakable', iterations=n) maximal_breakable_joint   fixed joints that break for good
                                                                              under a load held too long
                                                                              (params limits, hold)

The state these methods carry is listed in the ``Sweep`` docstring. ``Sweep(joints, drift=ns.ops.Use('pgs_loop_drift',
beta=..., max_speed=..., iterations=...))`` replaces the beta drift term of the ordered sweep's ball joints: after the
integration pgs_loop_drift (solver topic) closes their anchor drift with split pseudo velocities.

These kinds and methods run on device ``"cpu"`` only; devices ``"simulator"`` and ``"trainium"`` refuse them by
name. Their operators, and ``maximal_motor`` that the iterated and wake sweeps run, are listed "reference only"
for that reason. Their kernels can still be tried by name: ``ns.ops.run(name, ..., device="simulator")`` when the
kernel has an array-level entry, otherwise ``ns.ops.build(name, ...)`` and ``ns.ops.launch(kernel, ...)``.

An operator outside these is called by name through ``ns.ops``.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.constraint.maximal import maximal_loop_extension
from neuron_sim.constraint.maximal.maximal_joint_step.static import Joint, Sweep
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.constraint.wiring import (closed_loop_restore, constraint_row_view, equality_violation,
                                           loop_constraint_history, loop_edge_restart, maximal_joint_restart,
                                           maximal_shard_layout, mixed_contact_dim_force, partition_closed_loop)
from neuron_sim.errors import OptionsError
from neuron_sim.runtime import attach, step_extension
from neuron_sim.runtime.attach import Stage

__all__ = ['OPERATORS', 'Joint', 'LoopModel', 'Options', 'Solver', 'Sweep']

_PREFIX = 'loop_'
LoopModel = schema.LoopModel

OPERATORS = {
    'closed_loop_resident': Stage('step', option='graph'),
    'constraint_assemble': Stage('step'),
    'constraint_contact_elliptic': Stage('step'),
    'constraint_contact_frictionless': Stage('step'),
    'constraint_contact_pyramidal': Stage('step'),
    'constraint_equality_connect': Stage('step'),
    'constraint_equality_joint': Stage('step'),
    'constraint_equality_tendon': Stage('step'),
    'constraint_equality_weld': Stage('step'),
    'constraint_friction': Stage('step'),
    'constraint_limit_joint': Stage('step'),
    'constraint_limit_tendon': Stage('step'),
    'maximal_ball_joint': Stage('step', option='graph'),
    'maximal_loop_extension': Stage('step', option='graph'),
    'maximal_loop_sweep': Stage('step', option='graph'),
    'maximal_loop_velocity': Stage('step', option='graph'),
    'maximal_position_projection': Stage('step', option='graph'),
    'supported_loop_step': Stage('step', option='graph'),
    'weld_rotation_jdotv': Stage('step'),
    'closed_loop_restore':
        Stage('tool', reads={'sim': 'sim'}, constants=('action', 'saved', 'src_ids', 'dst_ids'),
              entry=closed_loop_restore.run),
    'constraint_row_view':
        Stage('query', reads={'sim': 'sim', 'efc_force': 'data.efc_force', 'efc_J': 'data.efc_J',
                              'efc_active': 'data.efc_active', 'device': 'device'},
              constants=('sources', 'capacity'), entry=constraint_row_view.run),
    'equality_violation':
        Stage('query', reads={'sim': 'sim', 'efc_pos': 'data.efc_pos', 'efc_active': 'data.efc_active',
                              'device': 'device'},
              constants=('eq_ids',), entry=equality_violation.run),
    'loop_constraint_history':
        Stage('tool', reads={'sim': 'sim'}, constants=('previous',), entry=loop_constraint_history.run),
    'loop_edge_restart':
        Stage('tool', reads={'sim': 'sim'}, constants=('action', 'saved', 'src_ids', 'dst_ids'),
              entry=loop_edge_restart.run),
    'max_point_line': Stage('step', option='maximal', value="Joint('point_line')"),
    'max_point_plane': Stage('step', option='maximal', value="Joint('point_plane')"),
    'max_universal_limits': Stage('step', option='maximal', value="Joint('universal', params={'limits': ...})"),
    'maxcoord_latch': Stage('step', option='maximal', value="Joint('latch')"),
    'maxcoord_loop_wake': Stage('step', option='loop', value='wake'),
    'maxcoord_moving_loop': Stage('step', option='loop', value='moving'),
    'maximal_axis_alignment': Stage('step', option='maximal', value="Joint('axis')"),
    'maximal_breakable_joint': Stage('step', option='maximal', value="Sweep(method='breakable')"),
    'maximal_bushing': Stage('step', option='maximal', value="Joint('bushing')"),
    'maximal_clearance': Stage('step', option='maximal', value="Joint('clearance')"),
    'maximal_cylindrical': Stage('step', option='maximal', value="Joint('cylindrical')"),
    'maximal_differential': Stage('step', option='maximal', value="Joint('differential')"),
    'maximal_distance': Stage('step', option='maximal', value="Joint('distance')"),
    'maximal_fixed':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
    'maximal_free_motion':
        Stage('standalone', reason='selected through ns.rigid maximal joints and couplings, not through these options'),
    'maximal_gear_joint': Stage('step', option='maximal', value="Joint('gear')"),
    'maximal_hinge':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
    'maximal_joint_latch':
        Stage('step', option='maximal', value="Joint('hinge'|'slider', params={'latch': True})"),
    'maximal_joint_limit': Stage('step', option='maximal', value="Joint('hinge'|'slider', params={'limits': ...})"),
    'maximal_joint_resident':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
    'maximal_joint_restart':
        Stage('tool', reads={'sim': 'sim'}, constants=('action', 'body_ids', 'saved', 'src_ids', 'dst_ids'),
              entry=maximal_joint_restart.run),
    'maximal_joint_step':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
    'maximal_joint_warmstart': Stage('step', option='maximal', value='Sweep(warmstart=True)'),
    'maximal_loop_step':
        Stage('standalone', reason='loop recovery reuses its helpers; the operator itself never runs inside a step. '
                                   'On cpu it takes a LoopModel and its LoopData; on a device build it with '
                                   'ns.ops.build and launch it with ns.ops.launch'),
    'maximal_mixed_joint_step': Stage('step', option='maximal', value="Sweep(method='iterated')"),
    'maximal_motor':
        Stage('standalone', reason="run by the iterated and wake maximal sweeps (Sweep(method=...)); "
                                   'not selected on its own'),
    'maximal_planar': Stage('step', option='maximal', value="Joint('planar')"),
    'maximal_rack_joint': Stage('step', option='maximal', value="Joint('rack')"),
    'maximal_screw': Stage('step', option='maximal', value="Joint('screw')"),
    'maximal_shard_layout':
        Stage('tool', reads={'sim': 'sim'}, constants=('groups', 'G'), entry=maximal_shard_layout.run),
    'maximal_slider':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
    'maximal_spring_link': Stage('step', option='maximal', value="Joint('spring')"),
    'maximal_swing_twist_limits': Stage('step', option='maximal', value="Joint('ball', params={'cone': ...})"),
    'maximal_universal_joint': Stage('step', option='maximal', value="Joint('universal')"),
    'maximal_wake_solve': Stage('step', option='maximal', value="Sweep(method='wake')"),
    'mixed_contact_dim_force':
        Stage('query', reads={'sim': 'sim', 'contact_cand': 'data.contact_cand', 'contact_dim': 'data.contact_dim',
                              'efc_J': 'data.efc_J', 'efc_force': 'data.efc_force', 'device': 'device'},
              entry=mixed_contact_dim_force.run),
    'partition_closed_loop':
        Stage('tool', reads={'sim': 'sim'}, constants=('before', 'after', 'batches', 'target_model', 'topology'),
              entry=partition_closed_loop.run),
    'step_maximal_joint':
        Stage('standalone', reason='selected through ns.rigid.Options(maximal=...), not through these options'),
}


# Options fields a step row needs besides its option setting (read by the docs catalogue): the loop methods
# other than 'sweep' recover a graph, and 'wake' takes its constants.
TERM_STATE = {
    'maxcoord_loop_wake': ('graph', 'inputs', 'wake'),
    'maxcoord_moving_loop': ('graph', 'inputs'),
}


def _rigid_call(value):
    """The ``ns.rigid.Options`` call that switches on a row with ``option='maximal'`` and this ``value``."""
    if value.startswith('Sweep('):
        joints = 'ns.constraint.' + value.replace('Sweep(', 'Sweep(joints, ', 1)
    else:
        joints = f'(ns.constraint.{value},)'
    return f'ns.rigid.Options(maximal=ns.rigid.MaximalBodies(..., joints={joints}))'


def _refuse_rigid_rows(terms):
    """Refuse a term naming a row of the rigid maximal sweep with the rigid call that switches it on."""
    for item in terms or ():
        name = item.name if isinstance(item, ops.Use) else item
        try:
            name = ops.get(name).name
        except (ops.MissingOperator, TypeError):
            continue
        stage = OPERATORS.get(name)
        if stage is not None and stage.mode == 'step' and stage.option == 'maximal':
            raise OptionsError(f'constraint Options.terms: {name!r} runs inside the rigid step; '
                               f'select it with {_rigid_call(stage.value)}')


@dataclass(frozen=True)
class Options:
    """Constraint options.

    graph       a ``ns.constraint.LoopModel(nbody, body_id, joint_id, position_iterations,
                velocity_iterations)``: recover that maximal-coordinate graph after every step.
    inputs      initial arrays of every loop port, by port name without the ``loop_`` prefix
                (``xpos``, ``xquat``, ``velocity``, ...), the same names the handle reads and writes.
    terms       operator names (or ``ops.Use`` values) of the ``before``, ``after`` and ``reset``
                rows of ``OPERATORS`` to run with every step or after a reset; this topic has none yet.

    Queries and tools need no option: ``sim.query('constraint_row_view' | 'equality_violation' |
    'mixed_contact_dim_force', ...)``;
    with a ``graph`` attached, ``sim.tool('closed_loop_restore' | 'loop_edge_restart' |
    'loop_constraint_history' | 'partition_closed_loop', ...)``; with ``ns.rigid.Options(maximal=...)``,
    ``sim.tool('maximal_joint_restart' | 'maximal_shard_layout', ...)`` (see the module docstring).

    Rows with ``option='maximal'`` are switched on by the ``joints`` of ``ns.rigid.Options(maximal=...)``,
    not by these options (naming one in ``terms`` raises ``ValueError`` with that call): ``Joint('point_line')``,
    ``Joint('point_plane')``, ``Joint('cylindrical')``, ``Joint('universal')``, ``Joint('planar')``,
    ``Joint('axis')``, ``Joint('distance')``, ``Joint('clearance')``, ``Joint('bushing')``, ``Joint('spring')``,
    ``Joint('gear')``, ``Joint('screw')``, ``Joint('rack')``, ``Joint('differential')``, ``Joint('latch')``, the stops
    ``Joint('hinge'|'slider', params={'limits': ...})``, ``Joint('universal', params={'limits': ...})``,
    ``Joint('ball', params={'cone': ...})``, the latch ``Joint('hinge'|'slider', params={'latch': True})`` and
    the warm start ``Sweep(joints, warmstart=True)`` and the sweep methods ``Sweep(joints, method='iterated')``,
    ``Sweep(joints, method='wake', sleep=...)`` and ``Sweep(joints, method='breakable')`` (see the module
    docstring).

    loop        how the graph is recovered: ``'sweep'`` (supported_loop_step), ``'moving'``
                (maxcoord_moving_loop) or ``'wake'`` (maxcoord_loop_wake); a method other than
                ``'sweep'`` needs a graph and device ``"cpu"`` or ``"simulator"`` (on the host).
                With ``'wake'``, ``inputs`` may also give ``qacc_warmstart``, ``sleeping``, ``quiet_time``
                and ``previous_valid`` (zero otherwise).
    wake        the constants of ``loop='wake'``: ``regularization``, ``linear_threshold``,
                ``angular_threshold`` and ``sleep_duration``.
    """

    graph: schema.LoopModel | None = None
    inputs: Mapping[str, np.ndarray] = field(default_factory=dict)
    terms: tuple = ()
    loop: str = 'sweep'
    wake: Mapping[str, float] = field(default_factory=dict)

    topic = 'constraint'

    def __post_init__(self):
        attach.check_terms(self.topic, self.terms or ())      # one name or one ops.Use: refused, not split
        _refuse_rigid_rows(self.terms)
        if self.inputs and self.graph is None:
            raise OptionsError('constraint Options.inputs: inputs are the initial loop state and need a graph')
        if self.loop not in maximal_loop_extension.METHODS:
            raise OptionsError(f'constraint Options.loop: loop {self.loop!r}; expected one of '
                               f'{", ".join(maximal_loop_extension.METHODS)}')
        if self.loop != 'sweep' and self.graph is None:
            raise OptionsError(f'constraint Options.loop: loop={self.loop!r} recovers a graph and needs one')
        if self.wake and self.loop != 'wake':
            raise OptionsError("constraint Options.wake: wake constants are for loop='wake'")

    def attach(self, sim):
        """Build the constraint part of ``sim``; ``Sim.attach`` calls this.

        Parameters
        ----------
        sim : Sim
            The simulation being attached.

        Returns
        -------
        Attachment
            The constraint :class:`Solver` handle and, with a ``graph``, the loop recovery step extension
            and its initial ``inputs``.

        Raises
        ------
        NotImplementedError
            ``loop`` other than ``'sweep'`` on device ``"trainium"``.
        ValueError
            ``inputs`` does not name exactly the loop ports.
        """
        if self.graph is None:
            return attach.Attachment(solver=Solver(sim, self))
        if self.loop != 'sweep' and sim._device == 'trn':
            raise NotImplementedError(f'{maximal_loop_extension.METHODS[self.loop]}: loop={self.loop!r} is not '
                                      'in the loop program of device "trainium"; it runs on the host on '
                                      'devices "cpu" and "simulator"')
        extension = maximal_loop_extension.extension(self.graph, self.loop, self.wake)
        inputs = {_PREFIX + name: value for name, value in self.inputs.items()}
        optional = set(extension.binding.reads) - set(schema.BINDING.reads)
        if not set(schema.BINDING.reads) <= inputs.keys() <= set(extension.binding.reads):
            expected = ', '.join(name.removeprefix(_PREFIX) for name in schema.BINDING.reads)
            extra = ', '.join(sorted(name.removeprefix(_PREFIX) for name in optional))
            raise OptionsError(f'constraint Options.inputs: inputs must name exactly {expected}'
                               + (f' (and may name {extra})' if extra else ''))
        return attach.Attachment(solver=Solver(sim, self, extension), extensions=(extension,), initial=inputs)


class Solver(attach.Solver):
    """Handle of the constraint topic; state exists only when a loop graph is attached.

    ``read``, ``write`` and ``reset`` name the loop graph's ports without the ``loop_`` prefix. Without a
    graph every verb raises ``NotImplementedError``. ``Options.attach`` builds the handle; reach it with
    ``sim.solver('constraint')``.

    Parameters
    ----------
    sim : Sim
        The simulation the topic is attached to.
    options : Options
        The constraint options that were attached.
    extension : StepExtension, optional
        The loop recovery extension of ``options.graph``; None when no graph is attached.
    """

    topic = 'constraint'
    OPERATORS = OPERATORS

    def __init__(self, sim, options, extension=None):
        super().__init__(sim, options)
        fields = {}
        if extension is not None:
            for spec, shape, dtype in maximal_loop_extension.layout(extension, options.graph, sim._data.nenv,
                                                                    sim._data.dtype):
                fields[spec.name.removeprefix(_PREFIX)] = (shape[1:], np.dtype(dtype))
        self.fields = MappingProxyType(fields)

    def _names(self, verb, names):
        if self.options.graph is None:
            raise self._missing(verb)
        unknown = sorted(set(names) - set(self.fields))
        if unknown:
            raise ValueError(f'constraint solver: no field {", ".join(unknown)}; fields: {", ".join(self.fields)}')
        return tuple(names) or tuple(self.fields)

    def read(self, *fields, env_ids=None):
        """Return a copy of loop graph state.

        Parameters
        ----------
        *fields : str
            Port names without the ``loop_`` prefix, out of ``self.fields``; none reads them all.
        env_ids : sequence of int, optional
            Environments to read; None (default) reads all.

        Returns
        -------
        dict of str to ndarray
            Each field, environment axis first.

        Raises
        ------
        NotImplementedError
            No graph is attached.
        ValueError
            A name is not a field.
        """
        names = self._names('read', fields)
        state = step_extension.read_state(self._sim)
        ids = None if env_ids is None else self._sim._env_ids(env_ids)
        return {name: state[_PREFIX + name] if ids is None else state[_PREFIX + name][ids] for name in names}

    def write(self, env_ids=None, **fields):
        """Replace loop inputs of the whole batch for the following steps.

        Omitted poses and velocities carry over from the last step.

        Parameters
        ----------
        env_ids : None
            Must be None: a write replaces every environment.
        **fields : ndarray
            New values by port name without the ``loop_`` prefix, each of the field's full
            ``(nenv, ...)`` shape and dtype.

        Raises
        ------
        NotImplementedError
            No graph is attached, or ``env_ids`` is given.
        ValueError
            A name is not a loop input, or an array has the wrong shape or dtype.
        """
        self._names('write', fields)
        if env_ids is not None:
            raise NotImplementedError('constraint solver: write replaces the whole batch; env_ids is not available')
        maximal_loop_extension.set_inputs(self._sim, **{_PREFIX + name: value for name, value in fields.items()})

    def reset(self, env_ids=None):
        """Restore environments to their initial state, the loop graph state included.

        Parameters
        ----------
        env_ids : sequence of int, optional
            Environments to reset; None (default) resets all.

        Raises
        ------
        NotImplementedError
            No graph is attached.
        """
        self._names('reset', ())
        step_extension.reset(self._sim, env_ids)

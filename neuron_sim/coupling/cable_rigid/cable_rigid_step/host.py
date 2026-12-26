"""Explicit, model-local cable coupling for public float32 batches.

The public route is sim.attach(ns.coupling.Options(ns.coupling.Link("cable", "rigid", ...))) and
sim.solver('coupling'). enable() is the lower-level function: it declares the same coupling on a Sim
with nothing else attached and returns the Cable frame owner instead of a solver handle.
"""

from copy import copy
from dataclasses import replace

import numpy as np

from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.coupling.cable_rigid import cable_endpoint_binding as mounts
from neuron_sim.coupling.cable_rigid import cable_rigid_ports as ports
from neuron_sim.coupling.cable_rigid.cable_rigid_step import static as contract
from neuron_sim.coupling.exchange.coupling_history_reset.static import CableHistory
from neuron_sim.coupling.exchange.coupling_wrench_merge.static import Source
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.vector_math.reference import quat_inv, rotate
from neuron_sim.runtime import plan, step_extension
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.runtime.plan import Implementation
from neuron_sim.types import Binding

EndpointBinding = mounts.EndpointBinding
_SLIDER = 'cable_rigid_step.slider'


def _resident_only(*args, **kwargs):
    raise NotImplementedError('packed cable ports require a resident trainium batch')


def _extensions(model, links):
    from neuron_sim.coupling.cable_rigid import cable_rigid_resident as resident

    root = resident.public_plan(model, links)
    binding = Binding('cable_rigid_step', tuple(root.inputs), tuple(root.outputs))
    fields = {name: spec for name, spec in root.inputs.items() if name.startswith('cable_')}
    fields.update({name: root.values[value] for name, value in root.outputs.items() if name != 'qfrc_coupling'})
    state = [FieldSpec(name, spec.shape, 'int' if spec.dtype == np.int32 else 'real', 'coupling', name,
                       zero=-1 if name in ('cable_committed', 'cable_history_id') else 0)
             for name, spec in fields.items()]
    state.append(FieldSpec('qfrc_coupling', (model.nv,), 'real', 'coupling', 'qfrc_coupling'))
    impl = Implementation(binding, _resident_only, _resident_only, resident.build_resident)
    item = step_extension.StepExtension(binding, 'coupling', tuple(state), implementation=impl,
                                        static_config=(('cable_rigid.links', links),))
    return item, step_physics_hooks.coupled_acceleration()


class ResidentFrames:
    """Resident cable frame commands and mount addresses only; history stays in the resident plan."""

    def __copy__(self):
        """A copy with its own frames, settings and target, so preparing one never changes the other."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.frames = copy(self.frames)
        clone.settings = dict(self.settings)
        if 'target' in self.__dict__:
            clone.target = {name: value.copy() for name, value in self.target.items()}
        return clone

    def __init__(self, model, target, bindings, endpoints, *, rigid_ids=None, **controls):
        from neuron_sim.cable.core.cable_resident import Frames

        self.endpoints = tuple(endpoints)
        self.order = self.endpoints
        bodies = tuple(range(model.nbody) if rigid_ids is None else rigid_ids)
        self.slots = {key: slot for slot, key in enumerate(bodies)}
        if len(bodies) != model.nbody or len(self.slots) != model.nbody or not all(map(mounts._identity, bodies)):
            raise ValueError('expected distinct rigid identities including world')
        if not self.endpoints or len({item.connection_id for item in self.endpoints}) != len(self.endpoints):
            raise ValueError('expected distinct connections')
        ends = [(item.cable_id, item.end) for item in self.endpoints if item.end is not None]
        if len(set(ends)) != len(ends):
            raise ValueError('duplicate physical end')
        self.extensions = _extensions(model, len(self.endpoints))
        self.settings = dict(link_rest_length=1, link_stiffness=0, link_damping=0)
        self.frames = Frames(model, target, bindings, max_length=np.finfo(np.float32).max)
        self.seed = {'cable_' + name: value for name, value in self.frames.seed.items()}
        self.seed.update(self.prepare(target, **controls))

    def cloned(self, src, dst):
        """Copy the rows ``src`` of the cable controls and target, the link settings and the mount target onto
        rows ``dst`` (``Sim.clone``), so the next ``prepare`` binds a destination row like its source."""
        from neuron_sim.cable.core.cable_resident import _copy_rows

        self.frames.cloned(src, dst)
        nenv = self.frames.nenv
        settings = dict(self.settings)
        for name, value in self.settings.items():
            array = np.asarray(value)
            if array.ndim == 2 and array.shape[0] == nenv:      # one value per environment and link
                array = array.copy()
                array[dst] = array[src]
                settings[name] = array
        self.settings = settings
        if 'target' in self.__dict__:
            self.target = _copy_rows(self.target, src, dst)

    def prepare(self, target=None, *, endpoints=None, **controls):
        order = self.order if endpoints is None else tuple(endpoints)
        indices = [self.endpoints.index(item) for item in order]
        if sorted(indices) != list(range(len(self.endpoints))):
            raise ValueError('expected a permutation of the configured endpoints')
        settings = self.settings | {name: controls.pop(name) for name in self.settings if name in controls}
        shape = (self.frames.nenv, len(order))
        updates = {'cable_' + name[5:]: np.broadcast_to(np.asarray(value, np.float32), shape)[:, indices].copy()
                   for name, value in settings.items()}
        if target is not None:
            grid.validate(self.frames.model, target)
            if any(np.any(target[name] > np.iinfo(np.int32).max) for name in ('node_id', 'cable_id')):
                raise ValueError('exchange identities must fit int32')
        snapshot = target if target is not None else self.target
        address = {name: np.full(shape, -1, np.int32) for name in mounts.ADDRESS[:3] + ('body_id',)}
        address.update(coordinate=np.zeros(shape, np.float32), anchor=np.zeros((*shape, 3), np.float32))
        for link, item in enumerate(order):
            address['anchor'][:, link] = item.anchor
            address['target_cable'][:, link] = item.cable_id
            if item.rigid_id is not None:
                if item.rigid_id not in self.slots:
                    raise ValueError('unknown rigid ID')
                address['body_id'][:, link] = self.slots[item.rigid_id]
            if item.coordinate is not None:
                address['coordinate'][:, link] = item.coordinate
                address['connection_id'][:, link] = item.connection_id
                continue
            rows, slots = np.nonzero(snapshot['cable_id'] == item.cable_id)
            key = rows, slots, item.end
            nodes = snapshot['endpoint_id'][key]
            if item.rigid_id is None:
                if np.any((nodes >= 0) & (~snapshot['endpoint_fixed'][key] | snapshot['moving'][key])):
                    raise ValueError('expected a fixed world end')
                continue
            address['target_node'][rows, link] = nodes
            address['connection_id'][rows[nodes >= 0], link] = item.connection_id
        frame = self.frames.prepare(target, **controls)
        if target is not None:
            names = ('cable_id', 'endpoint_id', 'endpoint_fixed', 'moving')
            self.target = {name: target[name].copy() for name in names}
        self.settings, self.order = settings, order
        return updates | {'cable_' + name: value for name, value in (frame | address).items()}


def _keep(new, old, rows):
    """``new`` with the rows ``rows`` ((env,) bool) taken from ``old`` (an array or a scalar such as 0), in the
    dtype of ``new``; ``new`` itself when no row is chosen."""
    if not rows.any():
        return new
    new = np.array(new, copy=True)
    new[rows] = np.broadcast_to(np.asarray(old, new.dtype), new.shape)[rows]
    return new


def _snapshot(data, prefix, stored=None):
    """The cable grid ``prefix + name`` of ``data`` under the names of ``grid.AXES``; ``stored`` maps a
    declared field to the batch field it is kept under (``Sim.attach`` qualifies clashing names)."""
    stored = stored or {}
    return {name: getattr(data, stored.get(prefix + name, prefix + name)).copy() for name in grid.AXES}


class Cable:
    """Cable frame owner of one Sim. ``Sim.fork`` copies it and binds the copy to the branch."""

    def __init__(self, sim, endpoints):
        self._sim = sim
        self.endpoints = endpoints

    @property
    def sim(self):
        """The Sim this frame owner reads and writes."""
        return self._sim

    def __copy__(self):
        """A copy whose resident frame state (trainium) is its own, so a branch never changes this one."""
        clone = object.__new__(type(self))
        clone.__dict__.update(self.__dict__)
        if 'resident' in self.__dict__:
            clone.resident = copy(self.resident)
        return clone

    def _stored(self):
        """``{declared: field}`` of the coupling fields ``Sim.attach`` stores under a qualified name (another
        attached topic, such as MPM, declares ``grid_position`` too). Read on every call: the frame owner is
        made before ``Sim.attach`` settles the names, and ``Sim.fork`` binds a copy to the branch."""
        return step_extension.qualified_names(self._sim, 'coupling')

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone`` that made rows ``dst`` copies of rows ``src``. Only the resident frames
        (trainium) keep per-row values on the host; the host path keeps every control in the batch."""
        if 'resident' in self.__dict__:
            self.resident.cloned(src, dst)

    def read(self):
        if self._sim._device == 'trn':
            state = self._sim.read('cable_restored', 'cable_diagnostics')
            return self.resident.frames.read(state['cable_restored'], state['cable_diagnostics'])
        return _snapshot(self._sim._data, 'grid_', self._stored())

    def _old(self):
        """The last finite commit of every row (the ``old_`` grid of the host path) under the names of
        ``grid.AXES``; the fields it does not keep come from the ``grid_`` frame."""
        data, stored = self._sim._data, self._stored()
        return _snapshot(data, 'grid_', stored) | {
            name: getattr(data, stored.get('old_' + name, 'old_' + name)).copy() for name in contract.INPUT}

    def diverged(self):
        """``(env,)`` bool: the environments whose cable diverged (a NaN or an Inf on a live cable).

        Such an environment does not stop the others. On the host path (cpu and simulator) it is kept as it is:
        :meth:`read` returns its diverged grid, its link puts no load on its bodies or its cable, and
        :meth:`prepare` keeps its frame, also for a ``target`` that holds the row as it is. On trainium the
        resident program goes on stepping it from its diverged commit, so its bodies may take non-finite link
        loads; :meth:`prepare` binds a diverged row of ``target`` from the target it was last bound with. On
        every device :meth:`prepare` refuses a ``target`` row that holds a NaN or an Inf while the environment
        did not diverge. ``Sim.reset`` of the environment recovers it on every device.

        On the host path a body pose that is not finite (``xipos``, ``xquat``, ``cvel``, ``subtree_com``,
        ``cdof`` or ``xpos``) holds the row the same way: it keeps its grid, ledger and slider coordinates and
        puts no load on its bodies or its cable. It is not named here: it is the rigid state, not the cable's.
        """
        if self._sim._device == 'trn':
            return grid.nonfinite_rows(self.read())
        return grid.nonfinite_rows(self.read()) | grid.nonfinite_rows(self._old())

    def _bound_controls(self):
        """The ``min_length`` and ``max_length`` controls bound now: from the resident frames on trainium, from the
        batch's ``drive_`` fields on the host path; the defaults (0, +inf) before anything is bound."""
        if 'resident' in self.__dict__:
            return dict(self.resident.frames._controls)
        data, stored = self._sim._data, self._stored()
        names = {name: stored.get('drive_' + name, 'drive_' + name) for name in ('min_length', 'max_length')}
        return {name: getattr(data, field) for name, field in names.items() if hasattr(data, field)}

    def check_controls(self, target, controls, *, initial=False):
        """Check the controls of the link before any of them is written, the same on every device.

        ``link_rest_length``, ``link_stiffness`` and ``link_damping`` must be float values that broadcast to
        ``(env, link)`` and are finite in float32; ``link_stiffness`` and ``link_damping`` must be >= 0. Every
        other name is a cable frame control and is checked as ``ns.cable.Options`` checks it
        (``cable_step_state.check_controls``): known, broadcastable to its grid shape, finite (``max_length`` may
        be +inf), nonnegative where the cable step needs it and ``min_length <= max_length``, a bound given
        alone being compared with the bound other one. On device ``"reference"``, whose winch refuses the whole
        batch otherwise, every live segment of the grid must also have ``min_length <= length <= max_length``;
        the host path writes a ``max_length`` of +inf as the largest float32, as the link's default.

        Parameters
        ----------
        target : mapping or None
            The grid the controls are bound with; None checks them against the bound grid.
        controls : mapping
            The controls by name, as given.
        initial : bool
            True when the link is being declared: nothing is bound yet, so the bounds a control leaves out are
            the defaults.

        Raises
        ------
        OptionsError
            A control is unknown, does not convert or broadcast, or breaks its rule; the message names the
            control and the value.
        """
        from neuron_sim.errors import OptionsError, options_label

        label = f'{options_label("coupling", "links")}: cable-rigid link'
        nenv, links = self._sim._data.nenv, len(self.endpoints)
        names = tuple('link_' + name for name in contract.LINKS)
        unknown = sorted(name for name in controls if name not in names and name not in grid.CONTROLS)
        if unknown:
            raise OptionsError(f'{label}: unknown controls {unknown}; controls are '
                               f'{", ".join(grid.CONTROLS + names)}')
        for name in names:
            if name not in controls:
                continue
            try:
                with np.errstate(over='ignore'):
                    array = np.broadcast_to(np.asarray(controls[name], np.float32), (nenv, links))
            except (TypeError, ValueError, OverflowError):
                raise OptionsError(f'{label}: controls[{name!r}] must be float values that broadcast to '
                                   f'{(nenv, links)}, got {controls[name]!r}') from None
            bad = ~np.isfinite(array)
            nonnegative = name != 'link_rest_length'
            if nonnegative:
                bad |= array < 0
            if bad.any():
                rule = 'finite and nonnegative' if nonnegative else 'finite'
                raise OptionsError(f'{label}: controls[{name!r}] must be {rule} in float32, got '
                                   f'{array[bad].flat[0]!r}')
        if target is None:
            target = self.resident.frames._target if 'resident' in self.__dict__ else self.read()
        if not hasattr(target, 'keys') or not all(key in target for key in ('arc', 'length', 'node_id')):
            raise OptionsError(f'{label}: target must hold every cable step field by name, arc among them')
        kept = {} if initial else self._bound_controls()
        drive = {name: value for name, value in controls.items() if name in grid.CONTROLS}
        values = grid.check_controls(target, drive, label=label, kept=kept)
        if self._sim._device != 'reference':
            return
        # the reference winch (cable_winch) refuses the whole batch unless every live segment keeps its payout
        # length within its bounds; a segment is on the lower of two successive live slots
        low = values.get('min_length', kept.get('min_length', 0))
        high = values.get('max_length', kept.get('max_length', np.inf))
        length = np.asarray(target['length'], np.float32)
        nodes = np.asarray(target['node_id']) >= 0
        later = np.flip(np.logical_or.accumulate(np.flip(nodes, -1), axis=-1), -1)
        live = nodes[..., :-1] & later[..., 1:]
        if live.shape != length.shape:
            return                              # a grid of the wrong shape is refused when it is bound
        try:
            low, high = (np.broadcast_to(np.asarray(value, np.float32), length.shape) for value in (low, high))
        except ValueError:
            return
        wrong = live & ((length < low) | (length > high))
        if wrong.any():
            index = tuple(int(i) for i in np.argwhere(wrong)[0])
            raise OptionsError(f'{label}: on device "reference" every live segment needs min_length <= length <= '
                               f'max_length; environment {index[0]} cable slot {index[1]} segment {index[2]} has '
                               f'length {length[index]!r} outside [{low[index]!r}, {high[index]!r}]')

    def _inputs(self, target, endpoints, controls):
        model, count = self._sim._model, self._sim._data.nenv
        updates = {}
        if target is not None:
            grid.validate(model, target)
            if len(target['arc']) != count or target['arc'].dtype != np.float32:
                raise ValueError('expected one float32 grid per environment')
            for name in contract.INPUT:
                value = target[name]
                if name.endswith('_id'):
                    if (value > np.iinfo(np.int32).max).any():
                        raise ValueError('exchange identities must fit int32')
                    value = value.astype(np.int32)
                updates['grid_' + name] = value.copy()
        if endpoints is not None:
            order = tuple(self.endpoints.index(item) for item in endpoints)
            if sorted(order) != list(range(len(self.endpoints))):
                raise ValueError('expected a permutation of the configured endpoints')
            updates['link_order'] = np.broadcast_to(np.array(order, np.int32), (count, len(order))).copy()
        shapes = {spec.name: (count, *field_shapes(spec, model)[0])
                  for spec in contract.fields(model, len(self.endpoints))}
        for name, value in controls.items():
            key = name if name.startswith('link_') else 'drive_' + name
            if key not in contract.BINDING.reads or not (key.startswith('drive_') or key[5:] in contract.LINKS):
                raise ValueError(f'unknown cable control: {name}')
            with np.errstate(over='ignore'):
                value = np.broadcast_to(np.asarray(value, np.float32), shapes[key]).copy()
            if key == 'drive_max_length':
                # no upper bound: the largest float32, the link's default (the reference winch takes finite bounds)
                value[np.isposinf(value)] = np.finfo(np.float32).max
            updates[key] = value
        return updates

    def prepare(self, target=None, *, endpoints=None, **controls):
        """Optional grid change or controls. Link coefficients follow configured mount identities.

        ``target`` may hold the row of a diverged environment as it is (a grid from :meth:`read`, see
        :meth:`diverged`): that row keeps its frame on the host path; on trainium it is bound from the target it
        was last bound with. The same rule holds on every device: a row of ``target`` that holds a NaN or an Inf
        while the environment did not diverge is a user error, and the whole call is refused with a ValueError
        that names those environments; nothing is bound.

        The controls are checked first, on every device, as the link checks them when it is attached
        (:meth:`check_controls`); a control that breaks its rule binds nothing.

        Raises
        ------
        OptionsError
            A control is unknown, does not broadcast to its shape or breaks its rule (:meth:`check_controls`).
        ValueError
            A row of ``target`` holds a NaN or an Inf while its environment did not diverge.
        """
        self.check_controls(target, controls)
        if self._sim._device == 'trn':
            if target is not None:
                bad = grid.nonfinite_rows(target)
                if bad.any():
                    # the commit is read from the device only on this path
                    grid.refuse_nonfinite_target(bad & ~self.diverged(), 'coupling cable target')
                    target = grid.with_rows(target, self.resident.frames._target, bad)
            self._sim.write(**self.resident.prepare(target, endpoints=endpoints, **controls))
            return
        kept = None
        if target is not None:
            kept = self.diverged()
            grid.refuse_nonfinite_target(grid.nonfinite_rows(target) & ~kept, 'coupling cable target')
            if kept.any():
                # the checks see the row's last finite commit; the row's frame is put back below
                frame = self.read()
                target = grid.with_rows(target, self._old(), kept)
        updates = self._inputs(target, endpoints, controls)
        if kept is not None and kept.any():
            updates = grid.with_rows(updates, {'grid_' + name: frame[name] for name in contract.INPUT}, kept)
        stored = self._stored()
        self._sim._data = self._sim._data.replace(**{stored.get(name, name): value for name, value in updates.items()})


def enable(sim, target, bindings, endpoints, *, rigid_ids=None, **controls):
    """Declare before stepping. Use link_stiffness, link_damping and link_rest_length for mounts.

    The controls are checked first, on every device (:meth:`Cable.check_controls`, an OptionsError).
    """
    if sim._device == 'trn':
        cable = Cable(sim, tuple(endpoints))
        cable.check_controls(target, controls, initial=True)
        cable.resident = ResidentFrames(sim._model, target, bindings, cable.endpoints, rigid_ids=rigid_ids, **controls)
        step_extension.enable(sim, *cable.resident.extensions, **cable.resident.seed)
        return cable
    if sim._device not in ('sim', 'reference') or sim._data.dtype != np.float32:
        raise NotImplementedError('requires float32 on device cpu or simulator')
    model = sim._model
    endpoints = tuple(endpoints)
    rigid_ids = tuple(range(model.nbody) if rigid_ids is None else rigid_ids)
    if not endpoints or not bindings or len({item.connection_id for item in endpoints}) != len(endpoints):
        raise ValueError('expected materials and distinct connections')
    cable = Cable(sim, endpoints)
    cable.check_controls(target, controls, initial=True)
    defaults = {'inv_mass': 1, 'max_length': np.finfo(np.float32).max, 'link_rest_length': 1}
    initial = cable._inputs(target, endpoints, defaults | controls)
    initial.update({'old_' + name: initial['grid_' + name] for name in contract.INPUT})
    options = (tuple(bindings.items()), endpoints, rigid_ids)
    item = step_extension.StepExtension(contract.BINDING, 'coupling', tuple(contract.fields(model, len(endpoints))),
                                        static_config=((contract.CONFIG, options),))
    step_extension.enable(sim, item, step_physics_hooks.coupled_acceleration(), **initial)
    return cable


def _com_pass(model):
    """True when the model declares a centre-of-mass pass (any ``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=True)``): ``xipos`` then follows the per-environment record."""
    return any(isinstance(item, plan.StepExtension) and item.phase == 'replace_com_pos'
               for item in plan.declarations(model))


def _record_shift(model, data):
    """``body_ipos - ipos`` per environment and body, in body axes, where ``ipos`` is the record centre of mass.

    Mount anchors are measured from the model's centre of mass (``body_ipos``) and placed from ``xipos``. A
    centre-of-mass pass publishes ``xipos = xpos + R @ ipos`` with the record ``ipos``; adding this shift to an
    anchor keeps its tie point at ``xpos + R @ (body_ipos + anchor)``, on the body.
    """
    record = rotate(data.xipos - data.xpos, quat_inv(data.xquat))
    return (np.asarray(model.body_ipos, data.xipos.dtype)[None] - record).astype(data.xipos.dtype)


def _record_anchor(model, data, anchor, body_id):
    """``anchor`` ``(env, link, 3)`` moved by :func:`_record_shift` of each link's body slot (``body_id``, -1 for
    none); unchanged without a centre-of-mass pass."""
    if not _com_pass(model):
        return anchor
    shift = _record_shift(model, data)
    rows = np.broadcast_to(np.arange(len(anchor))[:, None], body_id.shape)
    mounted = body_id >= 0
    moved = anchor.copy()
    moved[mounted] = anchor[mounted] + shift[rows[mounted], body_id[mounted]]
    return moved


def _record_slider(model, data, slider):
    """The slider table the step uses (``cable_rigid_slider``): the table itself without a centre-of-mass pass.

    Under a pass (any ``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) each anchor, measured
    from the model's centre of mass like the mount anchors, is moved by :func:`_record_shift` of its body, so its
    tie point stays on the body. The table's inverse mass of a body is scaled by ``body_mass / m`` and its world
    inverse inertia ``A`` becomes ``G.T @ A @ G`` with ``G = sqrt(I0) @ inv(sqrt(I))``, where ``m`` is the record
    mass and ``I0`` and ``I`` are the model's and the record's central inertia in world axes at the body's
    current pose. A table that holds the model's inverses so holds the record's, and a zero (an immovable body)
    stays zero. The record mass and inertia are read from ``cinert``, which the pass writes from the records
    (the inertia to float32 rounding of its parallel-axis part); a body with no mass or inertia keeps its
    table values.
    """
    if not _com_pass(model):
        return slider
    from neuron_sim.primitives.vector_math.reference import quat_to_mat

    dtype = data.xipos.dtype
    table = dict(slider)
    table['anchor'] = _record_anchor(model, data, np.asarray(slider['anchor'], dtype),
                                     np.asarray(slider['body_id']))
    cinert = np.asarray(data.cinert, np.float64)
    mass = cinert[..., 9]                                                   # (env, body) record masses
    held = mass > 0
    offset = cinert[..., 6:9] / np.where(held, mass, 1)[..., None]          # record COM from the subtree COM
    about = np.empty((*mass.shape, 3, 3))
    rows, cols = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)
    about[..., rows, cols] = cinert[..., :6]
    about[..., cols, rows] = cinert[..., :6]
    parallel = (offset * offset).sum(-1)[..., None, None] * np.eye(3) - offset[..., :, None] * offset[..., None, :]
    record = about - mass[..., None, None] * parallel
    frame = quat_to_mat(np.asarray(model.body_iquat, np.float64))
    central = (frame * np.asarray(model.body_inertia, np.float64)[:, None, :]) @ frame.swapaxes(-1, -2)
    turn = quat_to_mat(np.asarray(data.xquat, np.float64))
    model_world = turn @ central[None] @ turn.swapaxes(-1, -2)
    base = np.asarray(model.body_mass, np.float64)[None]
    scaled = held & (base > 0)
    ratio = np.where(scaled, base / np.where(held, mass, 1), 1)
    table['body_inv_mass'] = (np.asarray(slider['body_inv_mass'], np.float64) * ratio).astype(dtype)
    first, first_axes = np.linalg.eigh(model_world)
    second, second_axes = np.linalg.eigh(record)
    tolerance = 1e-12 * np.maximum(first.max(axis=-1), 1)
    turned = scaled & (first.min(axis=-1) > tolerance) & (second.min(axis=-1) > tolerance)
    first = np.where(turned[..., None], first, 1)
    second = np.where(turned[..., None], second, 1)
    root = (first_axes * np.sqrt(first)[..., None, :]) @ first_axes.swapaxes(-1, -2)
    inverse_root = (second_axes / np.sqrt(second)[..., None, :]) @ second_axes.swapaxes(-1, -2)
    carry = np.where(turned[..., None, None], root @ inverse_root, np.eye(3))
    inertia = np.asarray(slider['inv_inertia'], np.float64)
    table['inv_inertia'] = (carry.swapaxes(-1, -2) @ inertia @ carry).astype(dtype)
    return table


def _borrow(values, rows):
    """A copy of the grid ``values`` whose rows ``rows`` ((env,) bool) are the first row not in ``rows``."""
    first = np.flatnonzero(~rows)[0]
    return grid.with_rows(values, {name: np.broadcast_to(value[first], value.shape)
                                   for name, value in values.items()}, rows)


def _stand_in(target, old):
    """Finite target and previous grids for the advance, or None when no row has one.

    A row whose target (the ``grid_`` frame) or previous grid (``old_``) holds a NaN or an Inf on a live cable has
    diverged. It takes its other grid when that one is finite (the ``old_`` grid is the last finite commit of a
    row that diverged, :func:`transact`), or else the first row whose grids are finite. What the advance and the
    exchange compute on such a row is not used.
    """
    bad_target, bad_old = grid.nonfinite_rows(target), grid.nonfinite_rows(old)
    if not (bad_target | bad_old).any():
        return target, old
    both = bad_target & bad_old
    if both.all():
        return None
    fed_target = grid.with_rows(target, old, bad_target & ~bad_old)
    fed_old = grid.with_rows(old, target, bad_old & ~bad_target)
    if both.any():
        fed_target, fed_old = _borrow(fed_target, both), _borrow(fed_old, both)
    return fed_target, fed_old


def _posed(data):
    """(env,) bool: the rows whose body pose (a field of ``contract.RIGID``) holds a NaN or an Inf."""
    bad = np.zeros(data.nenv, bool)
    for name in contract.RIGID:
        value = np.asarray(getattr(data, name))
        bad |= ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
    return bad


def transact(model, data, leaves):
    """Wire logical ports only. The selected backend owns every physics operation.

    A row whose cable diverged (a NaN or an Inf on a live cable, ``cable_step_state.nonfinite_rows``) does not
    stop the batch. A row that diverged before the step is kept as it is: its ``grid_`` frame, its ``old_`` grid,
    its link ledger and its slider coordinates stay, and it puts no load on its bodies or its cable. A row whose
    advance diverges in the step takes the diverged grid into ``grid_`` (so a read shows it and ``diverged``
    names it), keeps its last finite commit in ``old_`` and its ledger, and puts no load on its bodies.
    A row whose body pose holds a NaN or an Inf (:func:`_posed`) is kept the same way as a row that diverged
    before the step: the motion, the exchange, the slider, the merge and the projection see a finite stand-in
    for its bodies (``_joined.stand_in``; with a centre-of-mass pass and a slider its ``cinert`` too, which the
    slider reads), what they compute there is not used, and its ``qfrc_coupling`` is zero. ``Cable.diverged`` does not name it (it is the rigid state, not the cable's).
    ``Sim.reset`` of the environment recovers it.
    """
    materials, endpoints, rigid_ids = model.stat[contract.CONFIG]
    target = _snapshot(data, 'grid_')
    old = target | {name: getattr(data, 'old_' + name).copy() for name in contract.INPUT}
    posed = _posed(data)
    kept = grid.nonfinite_rows(target) | grid.nonfinite_rows(old) | posed
    if kept.all():
        # every row is kept as it is (below) and puts no load on its bodies
        return data.replace(qfrc_coupling=np.zeros_like(data.qfrc_coupling))
    fed_target, fed_old = _stand_in(target, old)
    # the body fields the operators read: a finite stand-in for a row whose pose is not finite
    body = data
    if posed.any():
        from neuron_sim.coupling.wiring import _joined

        fields = contract.RIGID
        if _com_pass(model) and model.stat.get(_SLIDER) is not None:
            # the slider reads the record inertia (cinert) of a centre-of-mass pass, which a non-finite pose
            # turns non-finite too (and an eigen-solve on it fails for the whole batch)
            fields = (*fields, 'cinert')
        body = data.replace(**{name: _joined.stand_in(getattr(data, name), posed) for name in fields})
    drive = {name: getattr(data, 'drive_' + name) for name in contract.NODES + contract.EDGES}
    step = np.float32(model.opt.timestep)
    advanced = leaves.advance(model, fed_target, dict(materials), step, fed_old, data.link_committed < 0, drive)
    # The exchange binds strictly: a row whose advance is not finite takes its finite frame for it.
    nonfinite = grid.nonfinite_rows(advanced)
    quiet = kept | nonfinite
    current = grid.with_rows(advanced, fed_target, nonfinite) if nonfinite.any() else advanced
    bodies = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), (data.nenv, model.nbody))
    valid = np.ones_like(bodies, bool)
    omega = body.cvel[..., :3]
    identity = np.zeros_like(body.xquat)
    identity[..., 0] = 1
    motion = leaves.motion(np.zeros_like(body.xipos), identity, body.subtree_com[:, model.body_rootid],
                           body.cvel[..., 3:], omega, bodies, body.xipos, valid, valid)
    frame = data.link_committed + 1
    inputs = dict(dt=step, frame=frame, arc_frame=frame, xpos=motion.point_position, xquat=body.xquat,
                  body_velocity=motion.point_velocity, omega=omega,
                  **{name: getattr(data, 'link_' + name) for name in contract.LINKS})
    bound = mounts.bind_exchange(model, current, endpoints, rigid_ids, inputs).exchange
    # Anchors are measured from the model's centre of mass; follow a drawn or overridden one.
    anchor = _record_anchor(model, body, bound.data.anchor, bound.data.body_id)
    if anchor is not bound.data.anchor:
        bound = replace(bound, data=bound.data.replace(anchor=anchor))
    order = np.arange(data.nenv)[:, None], data.link_order
    packed = bound.data.replace(**{name: getattr(bound.data, name)[order] for name in mounts.ADDRESS + contract.LINKS})
    previous = CableHistory(*(getattr(data, name) for name in contract.LEDGER))
    rigid = np.where(packed.body_id >= 0, np.asarray(rigid_ids, np.int32)[packed.body_id], -1)
    owners = (packed.target_cable, rigid, packed.target_node, packed.coordinate)
    wanted = CableHistory(frame, packed.connection_id, packed.history_impulse, *owners)
    claim = leaves.history(data.link_committed < 0, previous, wanted)
    packed = packed.replace(**dict(zip(ports.HISTORY, claim.history[:3], strict=True)))
    result = leaves.exchange(packed)
    commit = ports.commit(replace(bound, data=packed), result)
    # a diverged row puts no load on its bodies or its cable
    force, torque = (_keep(commit.loads[name], 0, quiet) for name in ('body_force', 'body_torque'))
    slider = model.stat.get(_SLIDER)
    if slider is not None:
        # Anchors from the model's centre of mass, inverse masses and inertias of the model's bodies: follow the
        # record ones of a centre-of-mass pass.
        slider = _record_slider(model, body, slider)
        slide = leaves.slider(model, slider, current, drive['inv_mass'], data.slider_arc_length, motion.point_position,
                              body.xquat, motion.point_velocity, omega, step)
        current['velocity'] = slide.velocity
        force, torque = force + _keep(slide.force, 0, quiet), torque + _keep(slide.torque, 0, quiet)
    fixed = np.broadcast_to(~body_dof_mask(model).any(axis=1), bodies.shape)
    source = Source('cable', bodies, bodies, valid, 0, step, body.xipos, force, torque)
    merged = leaves.merge(body.xipos, fixed, 0, step, (source,))
    load = leaves.project(model, body.cdof, body.subtree_com, bodies, bodies, merged.body_impulse,
                          merged.angular_impulse, body.xipos, step, merged.source_valid, fixed)
    current['velocity'] = leaves.kick(current['velocity'], _keep(commit.loads['node_force'], 0, quiet),
                                      drive['inv_mass'], current['fixed'], step)
    outputs = {'grid_' + name: value for name, value in current.items()}
    outputs.update({'old_' + name: current[name] for name in contract.INPUT})
    outputs.update({'link_' + name: value for name, value in result._asdict().items()})
    outputs.update({'link_' + name: value for name, value in zip(contract.OWNERS, owners, strict=True)})
    outputs.update(claimed_slot=np.where(result.active, claim.claimed_slot, -1),
                   qfrc_coupling=_keep(load.qfrc_coupling, 0, quiet))
    if slider is not None:
        outputs['slider_arc_length'] = slide.arc_length
    if quiet.any():
        # A row kept before the step keeps its frame; a row that diverged in it shows its diverged grid. Both
        # keep their last finite commit (old_), their ledger and their slider coordinates.
        shown = grid.with_rows(grid.with_rows(current, advanced, nonfinite & ~kept), target, kept)
        outputs.update({'grid_' + name: shown[name] for name in current})
        outputs.update({name: _keep(value, getattr(data, name), quiet) for name, value in outputs.items()
                        if not name.startswith('grid_') and name != 'qfrc_coupling'})
    updates = {name: value.astype(getattr(data, name).dtype, copy=False) for name, value in outputs.items()}
    return data.replace(**updates)

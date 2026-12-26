"""Register two independent advances on a single public Sim.

The public route is sim.attach(ns.coupling.Options(ns.coupling.Link("fem", "cloth", ...))), which
calls declare() here, and sim.solver('coupling').
"""

from dataclasses import dataclass, replace
from functools import partial
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.core import cloth_step_state as cloth
from neuron_sim.cloth.core.cloth_step_entry import host as cloth_step_entry_host
from neuron_sim.cloth.core.cloth_step_entry import reference as cloth_step_entry
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.fem.core import step_fem
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan, step_extension
from neuron_sim.types import Binding, Model

OPERATOR = Operator(
    name="step_fem_cloth",
    summary="Register independent FEM and cloth advances on one simulation and read or load either domain.",
    reference=(),
    kernel=(),
    static=(),
    host=("Ports", "ELASTIC", "HISTORY", "CLOTH", "enable", "declare", "read_state", "set_load"),
    device_entry=None,
    status="reference",
    internal=False,
    pattern="host",
)


@dataclass(frozen=True)
class Ports:
    domain: str
    local: Binding
    fields: tuple

    def name(self, key):
        return f'{self.domain}_{key}'

    @property
    def binding(self):
        segment = 'fem_cloth_advance' if self.domain == 'cloth' else 'fem_cloth_' + self.local.segment
        return replace(self.local, segment=segment,
                       reads=tuple(map(self.name, self.local.reads)), writes=tuple(map(self.name, self.local.writes)))

    def declaration(self, mesh):
        fields = tuple(replace(spec, name=self.name(spec.name), shape=layout.field_shapes(spec, mesh)[0])
                       for spec in self.fields)
        return plan.StepExtension(self.binding, 'advance', fields, exclusive=self.domain)

    def project(self, model, data, *, snapshot=False):
        cls = fem.FemData if self.domain == 'fem' else model.stat[self.local.segment][0].data_class
        values = {spec.name: getattr(data, self.name(spec.name)) for spec in self.fields}
        if snapshot:
            values = {key: value.copy() for key, value in values.items()}
        return cls(data.nenv, data.dtype, **values)

    def commit(self, data, result):
        return data.replace(**{self.name(key): getattr(result, key) for key in self.local.writes})


ELASTIC = Ports('fem', step_fem.ELASTIC.binding, fem.FIELDS)
HISTORY = Ports('fem', step_fem.HISTORY.binding, fem.FIELDS)
CLOTH = Ports('cloth', cloth_step_entry.BINDING, cloth.FIELDS)


def _register(device, ports):
    if device == 'reference':
        from neuron_sim.coupling.deformable.fem_cloth_advance import reference as implementation
        method = 'run'
    else:
        from neuron_sim.coupling.deformable.fem_cloth_advance import kernel as implementation
        method = 'build'
    role = 'reference' if device == 'reference' else 'kernel'
    module = ModuleType(ops.label(ports.binding.segment, role))
    module.BINDING = ports.binding
    setattr(module, method, partial(getattr(implementation, method), ports=ports))
    if ops.provide(ports.binding.segment, role, module).BINDING != ports.binding:
        raise ValueError(f'conflicting segment: {module.__name__}')


def enable(sim, mesh, data, panel, snapshot, *, history=False, order=('fem', 'cloth'), extra_state=None,
           **parameters):
    """Bind the FEM mesh state and the cloth snapshot once; parameters follow cloth_step_entry.host.bind_material.

    extra_state maps further real (env, ...) fields to their initial arrays; they are declared with the cloth
    state, carried unchanged by both advances and written by the options' terms.
    """
    if plan.declarations(sim._model):
        raise ValueError('Sim extensions already enabled')
    stat, items, initial, solid_ports = declare(sim, mesh, data, panel, snapshot, history=history, order=order,
                                                extra_state=extra_state, **parameters)
    model = step_extension.with_extensions(replace(sim._model, stat={**sim._model.stat, **stat}), *items)
    plan.build_plan(model)
    batch = step_extension.bind_batch(model, sim._data, **initial)
    _register(sim._device, solid_ports)
    sim._model, sim._data = model, batch


def declare(sim, mesh, data, panel, snapshot, *, history=False, order=('fem', 'cloth'), extra_state=None,
            **parameters):
    """What :func:`enable` declares, for ``Sim.attach``: ``(stat, items, initial, fem ports)``.

    ``stat`` goes into the model statics before ``items`` are declared; ``_register`` with the FEM
    ports provides the FEM segment once they are.
    """
    if sim._device not in ('reference', 'sim'):
        raise NotImplementedError('combined advancement requires device cpu or simulator')
    order = tuple(order)
    if len(order) != 2 or set(order) != {'fem', 'cloth'}:
        raise ValueError('expected fem and cloth once each')
    if not mesh.ntet or not panel.nnode or not data.nenv or any(
            batch.nenv != data.nenv or batch.dtype != np.float32 for batch in (data, snapshot, sim._data)):
        raise ValueError('expected nonempty meshes and matching float32 batches')
    fem.validate(mesh, data)
    if history:
        fem.batch_dt(data)
    if np.any(data.env_id > np.iinfo(np.int32).max):
        raise ValueError('env_id must fit int32')
    cloth.unpack(panel, snapshot)
    parameters.setdefault('dt', sim._model.opt.timestep)
    material = cloth_step_entry_host.bind_material(panel, **parameters)
    sizes = {key: getattr(mesh, key) for key in ('nnode', 'ntet', 'nmaterial')}
    arrays = {spec.name: getattr(mesh, spec.name).copy() for spec in fem.MODEL_FIELDS}
    solid = Model(sim._model.opt, sizes, arrays, {}, np.float32)
    solid_ports = HISTORY if history else ELASTIC
    domains = {'fem': (solid_ports, solid, data), 'cloth': (CLOTH, panel, snapshot)}
    initial, items = {}, []
    for domain in order:
        ports, geometry, batch = domains[domain]
        item = ports.declaration(geometry)
        if domain == 'cloth' and extra_state:
            item = replace(item, state=item.state + tuple(
                layout.FieldSpec(name, value.shape[1:], 'real', 'cloth', name) for name, value in extra_state.items()))
        items.append(item)
        keys = ports.local.reads if domain == 'cloth' else (spec.name for spec in ports.fields)
        initial.update({ports.name(key): getattr(batch, key) for key in keys})
    initial[solid_ports.name('env_id')] = data.env_id.astype(np.int32, copy=False)
    initial.update(extra_state or {})
    stat = {'fem_cloth_mesh': solid, CLOTH.local.segment: material}
    return stat, tuple(items), initial, solid_ports


def _ports(sim, domain):
    bindings = [item.binding for item in plan.declarations(sim._model)]
    for ports in (ELASTIC, HISTORY, CLOTH):
        if domain == ports.domain and ports.binding in bindings:
            return ports
    raise ValueError(f'inactive domain: {domain}')


def read_state(sim, domain):
    """Return a detached, locally named FemData or panel-specific snapshot."""
    return _ports(sim, domain).project(sim._model, sim._data, snapshot=True)


def _changed(value, current):
    """Bool mask of the entries of ``value`` that differ from ``current`` (a NaN kept as NaN is unchanged)."""
    current = np.asarray(current)
    same = value == current
    if value.dtype.kind == 'f':
        same |= np.isnan(value) & np.isnan(current)
    return ~same


def set_load(sim, domain, **fields):
    """Impose motion in either domain, or body acceleration in elastic FEM.

    Every value the load changes must be finite. A non-finite value it gives back unchanged (an environment that
    diverged, which a coupling term leaves as it is) is accepted, so one such environment does not stop the load
    of the others."""
    ports = _ports(sim, domain)
    allowed = {'position', 'velocity'}
    if ports is ELASTIC:
        allowed.add('acceleration')
    if not fields or fields.keys() - allowed:
        raise ValueError(f'invalid load for {domain}')
    updates = {}
    for key, value in fields.items():
        name = ports.name(key)
        current = getattr(sim._data, name)
        if (not isinstance(value, np.ndarray) or value.dtype != current.dtype or value.shape != current.shape
                or not np.isfinite(value[_changed(value, current)]).all()):
            raise ValueError(f'invalid load array: {name}')
        updates[name] = value.copy()
    sim._data = sim._data.replace(**updates)

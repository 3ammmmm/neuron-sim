"""Configure scalar drives once. Use reset(sim, ids) for rigid AND FIFO reset."""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.core.explicit_actuator.static import BINDING, Channel, DriveExtension, Port, sizes
from neuron_sim.types import BiasType, DisableBit, DynType, GainType, IntegratorType

OPERATOR = Operator(
    name="step_explicit_actuator",
    summary="Configure, enable and reset explicit scalar drives on a model or a running simulation.",
    reference=(),
    kernel=(),
    static=(),
    host=("configure", "enable", "reset"),
    device_entry=None,
    status="chip",
    internal=False,
)

_OUTPUTS = BINDING.writes


def configure(model, *channels: Channel):
    """Return a fresh model; each scalar actuator may be selected once."""
    if not channels or any(isinstance(item, DriveExtension) for item in plan.declarations(model)):
        raise ValueError('expected fresh model and nonempty channel list')
    if model.opt.integrator == IntegratorType.RK4:
        raise NotImplementedError('RK4 substeps cannot advance explicit history')
    tables(model)
    names = ('actuator_gainprm', 'actuator_gaintype', 'actuator_biastype', 'actuator_ctrllimited')
    updates = {name: getattr(model, name).copy() for name in names}
    ports = []
    offset = 0
    for channel in channels:
        if not isinstance(channel, Channel) or channel.actuator >= model.nactuator:
            raise ValueError('unknown actuator')
        index = channel.actuator
        control, output = int(model.actuator_ctrladr[index]), int(model.actuator_outadr[index])
        if any(port.control == control or port.output == output for port in ports):
            raise ValueError('duplicate control or force binding')
        limits = None
        if channel.drive is not None:
            if model.actuator_dyntype[index] != DynType.NONE:
                raise ValueError('explicit effort conflicts with activation dynamics')
            if model.actuator_ctrllimited[index] and not model.opt.disableflags & DisableBit.CLAMPCTRL:
                limits = tuple(map(float, model.actuator_ctrlrange[index]))
            updates['actuator_ctrllimited'][index] = False
            updates['actuator_gaintype'][index] = GainType.FIXED
            updates['actuator_gainprm'][index, 0] = 1
            updates['actuator_biastype'][index] = BiasType.NONE
        ports.append(Port(control, output, offset, channel, limits))
        offset += int(channel.delay)
    model = replace(model, arrays={**model.arrays, **updates})
    widths = dict(zip(BINDING.reads + _OUTPUTS, sizes(model, ports), strict=True))
    widths['saved_ctrl'] = widths['ctrl']
    state = tuple(FieldSpec(name, (widths[name],), 'real', 'advance', name)
                  for name in ('explicit_history', *_OUTPUTS, 'saved_ctrl'))
    return step_extension.with_extensions(model, DriveExtension(BINDING, 'advance', state, ports=tuple(ports)))


def enable(sim, *channels: Channel):
    if plan.declarations(sim._model):
        raise ValueError('extensions already enabled')
    model = configure(sim._model, *channels)
    plan.build_plan(model)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._model, sim._data = model, launcher.bind_batch(model, sim._data)


def reset(sim, env_ids=None, **kwargs):
    """Like Sim.reset, also clearing only the selected environments' FIFO and scratch."""
    drive = next((item for item in plan.declarations(sim._model) if isinstance(item, DriveExtension)), None)
    if drive is None:
        raise ValueError('explicit drives not enabled')
    ids = sim._env_ids(env_ids)
    sim.reset(ids, **kwargs)
    if sim._device == 'trn':
        return
    for spec in drive.state:
        getattr(sim._data, spec.name)[ids] = 0

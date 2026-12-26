"""Fresh queries on current world poses. No query modifies Data or other sensor channels."""

import numpy as np

from neuron_sim.runtime.device_names import canonical
from neuron_sim.sensors.core.range_scan.static import POSE, angles, grid


def scan_extension(name, pattern, nenv, dtype=np.float32):
    """Return a step declaration and its initial local beam table for step_extension.enable."""
    from neuron_sim.runtime.layout import FieldSpec
    from neuron_sim.runtime.plan import Implementation, StepExtension
    from neuron_sim.types import Binding

    table = name + '_beams'
    binding = Binding(name, (*POSE, table), (name + '_dist', name + '_geomid'))
    shape = (len(pattern.beams), 6)
    fields = (FieldSpec(table, shape, 'real', 'advance', table),
              *(FieldSpec(port, pattern.shape, kind, 'advance', port, zero=-1)
                for port, kind in zip(binding.writes, ('real', 'int'), strict=True)))

    def run(model, data):
        from neuron_sim.sensors.core.range_scan.reference import scan

        result = scan(model, data, pattern, getattr(data, table))
        return data.replace(**{port: value.reshape(data.nenv, *pattern.shape)
                               for port, value in zip(binding.writes, result, strict=True)})

    def build(model, G=1):
        from neuron_sim.sensors.core.range_scan.kernel import scan_leaf

        if G != 1:
            raise ValueError('scan requires G=1')
        return scan_leaf(model, pattern, binding)

    def resident(model, G=1):
        from neuron_sim.sensors.core.range_scan.kernel import resident_leaf

        return resident_leaf(build(model, G))

    implementation = Implementation(binding, run, build, resident)
    item = StepExtension(binding, 'advance', fields, implementation=implementation)
    return item, {table: np.broadcast_to(np.asarray(pattern.beams, dtype), (nenv, *shape))}


def rangefinder(model, data, *, device='reference'):
    """Update only site RANGEFINDER addresses, including MuJoCo's signed cutoff."""
    from neuron_sim.runtime.launcher import run_segment

    device = canonical(device)
    if device == 'trn':
        from neuron_sim.runtime import device as _device

        if not model.nsensordata:
            return data.replace(sensordata=data.sensordata.copy())
        result = run_segment(model, data, 'range_scan', device=device)
        return data.replace(sensordata=_device.read_field(result, 'sensordata'))
    return run_segment(model, data, 'range_scan', device=device)


def _query(model, data, pattern, device):
    device = canonical(device)
    if device == 'reference':
        from neuron_sim.sensors.core.range_scan.reference import scan

        result = scan(model, data, pattern)
    elif device == 'sim':
        from neuron_sim.sensors.core.range_scan.kernel import build_scan

        result = build_scan(model, pattern).query(data)
    elif device == 'trn':
        from neuron_sim.runtime import launcher, step_extension
        from neuron_sim.runtime import device as _device

        item, initial = scan_extension('scan', pattern, data.nenv)
        configured = model.cache((__name__, pattern, data.nenv), lambda: step_extension.with_extensions(model, item))
        batch = launcher.bind_batch(configured, _device.upload(model, data), **initial)
        output = launcher.run_segment(configured, batch, item.binding.segment, device=device)
        result = tuple(_device.read_field(output, port) for port in item.binding.writes)
    else:
        raise ValueError('scan device must be reference, simulator or trainium')
    return tuple(field.reshape(data.nenv, *pattern.shape) for field in result)


def height_scan(model, data, site, x, y, *, minimum=0., maximum=float('inf'), device='reference'):
    """Return (travel, geomid)[env,y,x] along site -Z, not world hit altitude.

    Clamp hits to [minimum,maximum] metres; misses remain (-1,-1).
    """
    return _query(model, data, grid(site, x, y, minimum=minimum, maximum=maximum), device)


def lidar(model, data, site, azimuth, elevation=(0.,), *, minimum=0., maximum=float('inf'), device='reference'):
    """Return clamped (travel, geomid)[env,elevation,azimuth], misses (-1,-1).

    Radians in site coordinates: azimuth +X toward +Y, elevation toward +Z.
    """
    return _query(model, data, angles(site, azimuth, elevation, minimum=minimum, maximum=maximum), device)


def depth_camera(model, data, *, device='reference'):
    """Render fresh axial -Z depths [env,camera,row,column], -1 for background."""
    from neuron_sim.runtime.launcher import run_segment

    device = canonical(device)
    result = run_segment(model, data, 'raster', device=device)
    if device == 'trn':
        from neuron_sim.runtime import device as _device

        return _device.read_field(result, 'raster_depth')
    return result.raster_depth

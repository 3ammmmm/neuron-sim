"""Public batched contact query. No forward pass or state readback."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime.device_names import canonical
from neuron_sim.sensors.contact.contact_report.static import ContactReport, outputs, query


def contact_report(model, data, *, geom_ids=None, capacity=None, device=None):
    """Report world forces on geom[1] and signed sums for geom_ids (default all).

    Pass a solved, pre-integration frame. Reduced capacity keeps the deepest
    contacts and sums only those; total_count is measured before that limit.
    Resident frames stay resident. For host frames select 'simulator' to execute NKI
    instead of the default NumPy reference.
    """
    from neuron_sim.runtime import device as _device

    resident = isinstance(data, _device.DeviceData)
    device = canonical(device)
    if device is None:
        device = 'trn' if resident else 'reference'
    if resident and device != 'trn':
        raise ValueError('resident frames require trainium')
    if device == 'reference':
        from neuron_sim.sensors.contact.contact_report.reference import run

        return run(model, data, geom_ids=geom_ids, capacity=capacity)
    if device not in ('sim', 'trn'):
        raise ValueError('expected reference, simulator or trainium')
    if data.dtype != np.float32:
        raise TypeError('NKI requires float32 data')
    from neuron_sim.sensors.contact.contact_report.kernel import build

    ids, limit = query(model, geom_ids, capacity)
    kernel = build(model, geom_ids=ids, capacity=limit)
    specs = outputs(limit, ids, data.dtype)
    result = {name: np.empty((data.nenv, *tail), dtype) for name, (tail, dtype) in specs.items()
              if device == 'sim' or name not in kernel.writes}
    if device == 'sim':
        for batch, args in enumerate(kernel.batches(data)):
            start = batch * 128
            for name, value in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
                dest = result[name][start:start + 128]
                dest[:] = value[:len(dest)].reshape(dest.shape)
    else:
        state = data if resident else _device.upload(model, data)
        if (ids, limit) != query(model, None, None):
            kernel = replace(kernel, segment='contact_report_query')
        buffers = {name: [None] * ((data.nenv + 127) // 128) for name in kernel.writes}
        private = replace(state, fields=state.fields | specs, tensors=state.tensors | buffers,
                          written=state.written.copy())
        _device._launch(model, private, kernel, [])
        for name in kernel.writes:
            result[name] = _device.read_field(private, name)
    return ContactReport(**result)

from types import SimpleNamespace

import numpy as np


def _tensor(array):
    return SimpleNamespace(tensor_ref=array, shape=array.shape, dtype=array.dtype)


def _stage(device, data, names):
    from neuron_sim.runtime import device as _device

    for name in names:
        array = getattr(data, name)
        device.fields[name] = array.shape[1:], array.dtype
        batches = device.tensors[name] = []
        for start in range(0, data.nenv, 128):
            rows = np.arange(start, start + 128)
            rows[rows >= data.nenv] = 0
            batches.append(_tensor(array[rows].astype(_device._physical_dtype(array.dtype))))


def _snapshot(device, data):
    return data.replace(**{
        name: np.concatenate([batch.tensor_ref for batch in batches])[:data.nenv].astype(device.fields[name][1])
        for name, batches in device.tensors.items()
    })

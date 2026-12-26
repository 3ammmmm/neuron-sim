"""Binds the step's body interaction or contact wrenches to view_wrench_sensor: force-torque sensor readings."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.models.view_wrench_sensor.reference import WrenchSensorResult
from neuron_sim.sensors.wiring.view_material_points import require_accelerations

NAME = 'view_wrench_sensor'
SOURCES = ('cfrc_int', 'cfrc_ext')


def run(cfrc_int, cfrc_ext, subtree_com, xpos, xquat, body_rootid, sensor_type, opt, device, *, body_id, mount_pos,
        mount_quat, matrix=None, zero=None, bounds=None, source='cfrc_int'):
    """Read force-torque sensors mounted at ``mount_pos``, ``mount_quat`` (body frame) on bodies ``body_id``.

    Each sensor reads the wrench of its own body from the last step: ``source='cfrc_int'`` the
    interaction wrench with the parent body (what a model force or torque sensor reads),
    ``'cfrc_ext'`` the external (contact and applied) wrench. Both are world-axis torque then force
    about ``subtree_com`` of the body's tree root, which is the load point given to the operator.
    ``matrix`` ``(S, 6, 6)`` defaults to the identity, ``zero`` ``(S, 6)`` to zero and ``bounds``
    ``(S, 6, 2)`` to the largest finite values of the precision (no saturation). Returns
    ``WrenchSensorResult`` (``raw``, ``calibrated``, ``saturated``, each ``(nenv, S, 6)``); nothing is
    written.
    """
    if source not in SOURCES:
        raise ValueError(f'{NAME}: source is one of {SOURCES}, not {source!r}')
    require_accelerations(opt, sensor_type, NAME)
    dtype = xpos.dtype
    loads = cfrc_int if source == 'cfrc_int' else cfrc_ext
    force, torque = np.ascontiguousarray(loads[..., 3:]), np.ascontiguousarray(loads[..., :3])
    point = np.ascontiguousarray(subtree_com[:, np.asarray(body_rootid)])
    body_id = np.asarray(body_id)
    nsensor = body_id.size
    largest = np.finfo(dtype).max
    matrix = np.broadcast_to(np.eye(6, dtype=dtype), (nsensor, 6, 6)) if matrix is None else matrix
    zero = np.zeros((nsensor, 6), dtype) if zero is None else zero
    bounds = np.broadcast_to(np.array([-largest, largest], dtype), (nsensor, 6, 2)) if bounds is None else bounds
    parameters = tuple(np.ascontiguousarray(np.asarray(value, dtype))
                       for value in (mount_pos, mount_quat, matrix, zero, bounds))
    inputs = (force, torque, point, xpos, xquat, body_id, body_id, *parameters)
    if device == 'reference':
        return ops.run(NAME, *inputs, device=device)
    data = ops.locate(NAME, 'kernel').prepare(*inputs)
    kernel = ops.build(NAME, data.dimensions)
    names = kernel.reads if kernel.input_names is None else kernel.input_names
    tiles = ops.launch(kernel, device=device, **{name: getattr(data, name) for name in names})
    shape = (len(xpos), nsensor, 6)
    return WrenchSensorResult(np.asarray(tiles['raw'], dtype).reshape(shape),
                              np.asarray(tiles['calibrated'], dtype).reshape(shape),
                              np.asarray(tiles['saturated']).reshape(shape).astype(bool))

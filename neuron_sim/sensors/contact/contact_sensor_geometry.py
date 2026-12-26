"""Inline geometry writeback for one already-selected contact per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_geometry",
    summary="Write the distance, position and normal of one selected contact into the sensor data.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_DIST, _POS, _NORMAL = 1 << 3, 1 << 4, 1 << 5


def emit(cx, dist, pos, frame, sensor_intprm, sensor_adr, sensor_dim, direction):
    """Write into resident sensordata; record components are packed scalar rows.

    Sensor metadata and the known direction per sensor are static. Frame rows
    are flattened in MuJoCo order, with the normal in the first three rows.
    """
    target = cx.fields['sensordata']
    if (dist.shape, pos.shape, frame.shape) != ((1, 1), (3, 1), (9, 1)):
        raise ValueError('expected packed dist, pos and frame for a single selected contact')
    sources = {_DIST: dist, _POS: pos, _NORMAL: frame.rows(0, 3)}
    for params, address, width, sign in zip(sensor_intprm, sensor_adr, sensor_dim, direction, strict=True):
        field = int(params[0])
        if field not in sources or sources[field].shape != (width, 1) or sign not in (-1, 1):
            raise ValueError('invalid selected geometry field, width or direction')
        op = 'neg' if field == _NORMAL and sign < 0 else 'copy'
        cx.issue(op, target.rows(int(address), int(width)), sources[field])

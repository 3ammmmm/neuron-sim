"""Model-only sensor layouts shared by the reference functions and kernel builders."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.types import Binding, ObjType, SensorType

BINDING = Binding(
    segment="sensor",
    reads=("sensordata", "xpos", "xmat", "xipos", "ximat", "xquat", "geom_xpos",
           "geom_xmat", "site_xpos", "site_xmat", "cam_xpos", "cam_xmat"),
    writes=("sensordata",),
)


FAMILIES = MappingProxyType({
    "scalar": tuple(SensorType[name] for name in (
        "JOINTPOS", "JOINTVEL", "TENDONPOS", "TENDONVEL", "ACTUATORPOS", "ACTUATORVEL",
        "ACTUATORFRC", "JOINTACTFRC", "TENDONACTFRC", "BALLQUAT", "BALLANGVEL",
        "JOINTLIMITPOS", "JOINTLIMITVEL", "JOINTLIMITFRC", "TENDONLIMITPOS",
        "TENDONLIMITVEL", "TENDONLIMITFRC")),
    "site": tuple(SensorType[name] for name in (
        "TOUCH", "ACCELEROMETER", "VELOCIMETER", "GYRO", "FORCE", "TORQUE",
        "MAGNETOMETER", "RANGEFINDER", "CAMPROJECTION")),
    "frame": tuple(SensorType[name] for name in (
        "FRAMEPOS", "FRAMEQUAT", "FRAMEXAXIS", "FRAMEYAXIS", "FRAMEZAXIS",
        "FRAMELINVEL", "FRAMEANGVEL", "FRAMELINACC", "FRAMEANGACC")),
    "subtree": (SensorType.SUBTREECOM, SensorType.SUBTREELINVEL, SensorType.SUBTREEANGMOM),
    "collision": (SensorType.INSIDESITE, SensorType.GEOMDIST, SensorType.GEOMNORMAL,
                  SensorType.GEOMFROMTO, SensorType.CONTACT, SensorType.TACTILE),
    "energy": (SensorType.E_POTENTIAL, SensorType.E_KINETIC, SensorType.CLOCK),
    "user": (SensorType.PLUGIN, SensorType.USER),
})


def _readonly(values, dtype=None):
    result = np.array(values, dtype=dtype, copy=True)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class SensorTable:
    """Per-sensor columns plus packed component addresses, all in adr order.

    Values passed to put/apply_cutoff have shape (nenv, len(address)).
    component maps each packed component to its row in the sensor columns.
    """

    sensor_id: np.ndarray
    sensor_type: np.ndarray
    sensor_objtype: np.ndarray
    sensor_objid: np.ndarray
    sensor_reftype: np.ndarray
    sensor_refid: np.ndarray
    sensor_adr: np.ndarray
    sensor_dim: np.ndarray
    sensor_cutoff: np.ndarray
    sensor_datatype: np.ndarray
    address: np.ndarray
    component: np.ndarray
    component_cutoff: np.ndarray
    cutoff_real: np.ndarray
    cutoff_positive: np.ndarray


def table(m, types, stage=None):
    """Cached layout for a set of types; stage is None or C's stage code 0..3."""
    types = tuple(sorted(set(int(kind) for kind in types)))
    if stage is not None and stage not in (0, 1, 2, 3):
        raise NotImplementedError(f"sensor stage {stage!r}")

    def build():
        selected = np.isin(m.sensor_type, types)
        if stage is not None:
            selected &= m.sensor_needstage == stage
        sensor_id = np.flatnonzero(selected)
        sensor_id = sensor_id[np.argsort(m.sensor_adr[sensor_id], kind="stable")]
        names = ("type", "objtype", "objid", "reftype", "refid", "adr", "dim", "cutoff", "datatype")
        columns = {"sensor_" + name: _readonly(getattr(m, "sensor_" + name)[sensor_id]) for name in names}
        dims = columns["sensor_dim"]
        component = np.repeat(np.arange(len(sensor_id), dtype=np.int32), dims)
        offsets = np.arange(int(np.sum(dims))) - np.repeat(np.cumsum(dims) - dims, dims)
        address = columns["sensor_adr"][component] + offsets
        cutoff = columns["sensor_cutoff"][component]
        kind = columns["sensor_type"][component]
        datatype = columns["sensor_datatype"][component]
        active = (cutoff > 0) & (kind != SensorType.CONTACT) & (kind != SensorType.GEOMFROMTO)
        return SensorTable(_readonly(sensor_id, np.int32), **columns,
                           address=_readonly(address, np.int32), component=_readonly(component, np.int32),
                           component_cutoff=_readonly(cutoff), cutoff_real=_readonly(active & (datatype == 0)),
                           cutoff_positive=_readonly(active & (datatype == 1)))

    return m.cache(("sensor", "table", types, stage), build)


def frame_groups(m, objtype, objid):
    """Cached static object groups, preserving scalar or one-dimensional shape."""
    objtype, objid = np.broadcast_arrays(np.asarray(objtype), np.asarray(objid))
    if objtype.ndim > 1 or objtype.dtype.kind not in "iu" or objid.dtype.kind not in "iu":
        raise ValueError("frame objects must be scalar or one-dimensional integer arrays")
    key = ("sensor", "frame", objtype.shape, tuple(objtype.ravel()), tuple(objid.ravel()))

    def build():
        sizes = {ObjType.BODY: m.nbody, ObjType.XBODY: m.nbody, ObjType.GEOM: m.ngeom,
                 ObjType.SITE: m.nsite, ObjType.CAMERA: m.ncam}
        groups = []
        for kind in np.unique(objtype):
            indices = np.flatnonzero(objtype.ravel() == kind)
            ids = objid.ravel()[indices]
            if kind == ObjType.UNKNOWN and np.all(ids == -1):
                pass
            elif kind not in sizes:
                raise NotImplementedError(f"frame object type {kind}")
            elif np.any((ids < 0) | (ids >= sizes[kind])):
                raise ValueError(f"frame object id out of range for type {kind}")
            groups.append((int(kind), _readonly(indices, np.int32), _readonly(ids, np.int32)))
        return objtype.shape, tuple(groups)

    return m.cache(key, build)

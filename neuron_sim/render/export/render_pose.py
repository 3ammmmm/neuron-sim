"""World poses for a renderer-independent receiver.

Call ``receiver(export_render_pose(model, data))`` after the engine has updated
kinematics and camera poses for this frame. The receiver may retain the frame.
Axis 0 is the input environment index, axis 1 the model ID within each kind
(including world body 0). Names are indexed by that ID; '' means unnamed.

Positions (..., 3) use MuJoCo right-handed world XYZ in model length units
(normally metres). Row-major (..., 3, 3) rotations are dimensionless, with
local axes in columns: world_point = xpos + xmat @ local_point. Cameras look
along local -Z with +Y up; cam_xmat is not a view matrix.
"""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Data, Model

OPERATOR = Operator(
    name="render_pose",
    summary="Snapshot of current body, geom and camera world poses for a renderer-independent receiver.",
    reference=(),
    kernel=(),
    static=(),
    host=("RenderPose", "export_render_pose"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class RenderPose:
    body_names: tuple[str, ...]
    geom_names: tuple[str, ...]
    cam_names: tuple[str, ...]
    xpos: np.ndarray
    xmat: np.ndarray
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray
    cam_xpos: np.ndarray
    cam_xmat: np.ndarray


def export_render_pose(model: Model, data: Data) -> RenderPose:
    """Snapshot only the six current pose arrays, preserving their precision."""
    names = model.names.tobytes()

    def labels(offsets):
        return tuple(names[start:names.index(b"\0", start)].decode() for start in offsets)

    return RenderPose(
        body_names=labels(model.name_bodyadr),
        geom_names=labels(model.name_geomadr),
        cam_names=labels(model.name_camadr),
        xpos=data.xpos.copy(),
        xmat=data.xmat.copy(),
        geom_xpos=data.geom_xpos.copy(),
        geom_xmat=data.geom_xmat.copy(),
        cam_xpos=data.cam_xpos.copy(),
        cam_xmat=data.cam_xmat.copy(),
    )

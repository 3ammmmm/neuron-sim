"""Device gather of selected body, geom and camera world poses of the simulation for a receiver."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, device, xpos, xmat, geom_xpos, geom_xmat, cam_xpos, cam_xmat, body_ids=None, geom_ids=None,
        cam_ids=None, G=1):
    """Return the ``RenderPose`` of the selected objects, gathered by the unit's kernel on ``device``.

    ``body_ids``, ``geom_ids`` and ``cam_ids`` are as ``render_world_pose.build`` takes them: None selects
    model order, -1 reserves a zero slot with mask False. The unit is a kernel without a NumPy
    reference, so a simulation on ``"reference"`` raises ``DeviceUnavailable``.
    """
    if device == 'reference':
        raise ops.DeviceUnavailable('render_world_pose: the gather is a kernel and has no NumPy reference; '
                                    'on device "cpu" use sim.tool("render_pose")')
    from neuron_sim.runtime import executor

    kernel = ops.build('render_world_pose', sim._model, G, body_ids=body_ids, geom_ids=geom_ids, cam_ids=cam_ids)
    poses = SimpleNamespace(nenv=len(xpos), dtype=xpos.dtype, xpos=xpos, xmat=xmat, geom_xpos=geom_xpos,
                            geom_xmat=geom_xmat, cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    with executor.using(device):
        return kernel.simulate(poses)

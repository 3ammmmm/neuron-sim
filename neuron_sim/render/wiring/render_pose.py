"""Current body, geom and camera world poses with their names, taken from the simulation for a receiver."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, xpos, xmat, geom_xpos, geom_xmat, cam_xpos, cam_xmat):
    """Return the ``RenderPose`` of the poses ``sim.read`` gives after the last step or forward."""
    poses = SimpleNamespace(xpos=xpos, xmat=xmat, geom_xpos=geom_xpos, geom_xmat=geom_xmat,
                            cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    return ops.locate('render_pose', 'host').export_render_pose(sim._model, poses)

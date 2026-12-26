"""Linear blend skinning of an external bind mesh from the simulation's current body poses."""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, device, xpos, xmat, bodyid, inverse_bind, position, normal, jointid, weight):
    """Return ``RenderSkinning`` (palette, position, normal, world_aabb) for the current body poses.

    The unit's kernel has no array entry: on a device it is built for the mesh and run on the
    poses through its own ``simulate``.
    """
    if device == 'reference':
        return ops.run('render_skinning', xpos, xmat, bodyid, inverse_bind, position, normal, jointid, weight,
                       device=device)
    from neuron_sim.runtime import executor

    mesh = ops.locate('render_skinning', 'kernel').Mesh(bodyid, inverse_bind, position, normal, jointid, weight)
    kernel = ops.build('render_skinning', sim._model, mesh=mesh)
    with executor.using(device):
        return kernel.simulate(SimpleNamespace(nenv=len(xpos), dtype=xpos.dtype, xpos=xpos, xmat=xmat))

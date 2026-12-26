"""Screen-space ambient occlusion of the published frame after the step."""

from neuron_sim import ops


def run(raster_depth, raster_normal, cam_fovy, cam_xmat, device, radius, bias):
    """Filtered occluded fraction per pixel (E,C,H,W) of the published depth and world normals."""
    result = ops.run('screen_occlusion', raster_depth, raster_normal, cam_fovy, cam_xmat, radius=radius, bias=bias,
                     device=device)
    return result.filtered.astype(raster_depth.dtype, copy=False)

"""Path tracing settings, materials, lights and images, and the scene tables built on the host: geoms, mesh tiles,
materials, textures, lights and the environment.
"""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_scene',
    summary='Path tracing settings, materials, lights, environment, images and denoising, and the scene tables '
            'built on the host: visible geoms, mesh bounding-box tiles, materials, textures, lights and the '
            'environment.',
    static=('MISS', 'TILE', 'MAX_LIGHTS', 'MATERIAL', 'SPOT', 'DIRECTIONAL', 'POINT', 'SPHERE', 'RECT', 'BOX',
            'SUN', 'ENVIRONMENT', 'VISUAL_GROUPS', 'TEXTURE_SLOTS', 'OUTPUTS', 'TONEMAPS', 'ENV_TEXELS',
            'PathImage', 'PathMaterial', 'PathLight', 'PathEnvironment', 'Denoise', 'PathTrace', 'Lights',
            'Scene'),
    host=('decode_srgb', 'resolution', 'scene', 'light_frames', 'geom_name', 'texture_image'),
    status='reference',
    internal=True,
)

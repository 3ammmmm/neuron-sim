"""Rendering: rasterisation, rays, textures, shadows, lighting, path tracing and cameras.

``Options``, ``Solver`` and ``export_pose`` are defined in ``neuron_sim.render.solver``. It also exports the path
tracing settings: ``PathTrace`` (for ``Options.pathtrace`` and ``sim.query('pathtrace')``; ``every=N`` renders a
frame after every N-th step), ``PathMaterial`` (surface overrides), ``PathLight`` (suns, point and spot lights,
overrides of model lights), ``PathEnvironment`` (environment light, a constant colour or an image), ``PathImage``
(a texture or environment image) and ``Denoise`` (the denoising filter). All are loaded on first use.
"""

__all__ = ["Denoise", "Options", "PathEnvironment", "PathImage", "PathLight", "PathMaterial", "PathTrace", "Solver",
           "export_pose"]


def __getattr__(name):
    if name in __all__:
        from neuron_sim.render import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

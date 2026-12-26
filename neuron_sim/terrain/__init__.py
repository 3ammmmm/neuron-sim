"""Terrains: height grids for rough ground, made by kind or tiled by difficulty, and added as height fields.

A terrain is a grid of heights in metres. Nine kinds of tile are built in (:data:`KINDS`): ``flat``,
``random_uniform``, ``slope``, ``pyramid_slope``, ``stairs``, ``pyramid_stairs``, ``stepping_stones``,
``discrete_obstacles`` and ``wave``. Every random choice comes from a seed, so the same arguments give
the same terrain.

- :func:`generate` makes one tile of a kind, :func:`from_heights` wraps a height array, and :func:`grid`
  lays out one column of tiles per kind and one row per difficulty level.
- :func:`heights` and the kind functions return plain arrays; :func:`difficulty_params` maps a
  difficulty in ``[0, 1]`` to a kind's parameters.
- :meth:`Terrain.to_mjcf`, :func:`to_mjcf` and :func:`add_to_spec` turn a terrain into a MuJoCo height
  field; :func:`hfield_arrays` gives the arrays behind it. ``Scene.add_terrain`` adds one to a scene.

Conventions
-----------
- ``heights[i, j]``: row ``i`` runs along +Y and column ``j`` along +X; neighbouring samples are
  ``horizontal_scale`` metres (``h``) apart.
- The grid is centred on its placement point: sample ``[i, j]`` sits at ``x = -size_x / 2 + j * h`` and
  ``y = -size_y / 2 + i * h``, with ``size_x = (cols - 1) * h`` and ``size_y = (rows - 1) * h``.
  Heights are in metres, relative to the placement height.
- As a MuJoCo height field: ``nrow = rows``, ``ncol = cols``, ``size = (size_x / 2, size_y / 2, top, base)``,
  elevation data row-major with the first row at ``-size_y / 2``. The loader rescales the data to
  ``[0, 1]`` and multiplies it by ``size[2]``, so ``data = (heights - lo) / (hi - lo)``,
  ``size[2] = hi - lo`` (``1e-3`` for a flat terrain, whose data is all zero), ``size[3] = base`` (the
  thickness below the lowest point, 1 m by default), and the geom is placed at ``pos + (0, 0, lo)``.
- ``Terrain.origins[r, c]`` is the centre of tile ``(r, c)`` in terrain-centred coordinates, with the
  height there; :meth:`Terrain.height_at` gives the bilinear height anywhere.

Contact by device
-----------------
Collision uses the engine's height-field contact. Spheres, capsules, boxes and meshes collide with a
height field on every device: no device refuses a shape that has a height-field routine. The table
lists, for each shape, the devices on which its routine is verified:

=========================  ===============================  ============================================
shape                      verified on                      note
=========================  ===============================  ============================================
sphere                     cpu, simulator, trainium
capsule                    cpu, simulator                   runs on every device
box, mesh                  cpu, simulator                   runs on every device
ellipsoid, cylinder        none                             no contact: the build refuses the model;
                                                            set those geoms' contype and conaffinity
                                                            to 0 or exclude the pair
plane                      none                             a plane never touches a height field
=========================  ===============================  ============================================

:func:`contact_shapes` computes the "verified on" column from the status of the contact operators, so it
stays right as they are verified on more devices.

Example
-------
::

    import neuron_sim as ns

    terrain = ns.terrain.grid(levels=4, seed=1)
    scene = ns.Scene()
    scene.add_terrain(terrain)
    # world=False keeps out the file's own height-field floor, so the robot stands on this terrain
    dog = scene.add_robot("quadruped", name="dog", pos=terrain.origins[0, 2] + (0, 0, 0.05), world=False)
    sim = scene.build(nenv=4)
    dog.set_qpos(dog.keyframe("standing")["qpos"], zero_velocity=True)   # chassis 0.21 m above pos
    sim.forward()

    stairs = ns.terrain.generate("stairs", size=(6, 4), difficulty=0.5)
    text = stairs.to_mjcf()                  # a complete MJCF model with one height-field geom
    ns.terrain.contact_shapes()["capsule"]   # verified on ('cpu', 'simulator'); runs on every device
"""

__all__ = [
    "KINDS",
    "flat",
    "random_uniform",
    "slope",
    "pyramid_slope",
    "stairs",
    "pyramid_stairs",
    "stepping_stones",
    "discrete_obstacles",
    "wave",
    "difficulty_params",
    "heights",
    "Terrain",
    "from_heights",
    "generate",
    "grid",
    "HField",
    "hfield_arrays",
    "add_to_spec",
    "to_mjcf",
    "contact_shapes",
]


def __getattr__(name):
    if name in ("KINDS", "flat", "random_uniform", "slope", "pyramid_slope", "stairs", "pyramid_stairs",
                "stepping_stones", "discrete_obstacles", "wave", "difficulty_params", "heights"):
        from neuron_sim.terrain import terrain_heights

        return getattr(terrain_heights, name)
    if name in ("Terrain", "from_heights", "generate", "grid"):
        from neuron_sim.terrain import terrain_grid

        return getattr(terrain_grid, name)
    if name in ("HField", "hfield_arrays", "add_to_spec", "to_mjcf", "contact_shapes"):
        from neuron_sim.terrain import terrain_hfield

        return getattr(terrain_hfield, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)

# Contact

This page covers the contact topic, `ns.contact`: collision detection between geoms, height fields and
meshes, the contact materials and cones you can add, and the queries that read the contacts of a step.

## What it simulates

- Broadphase and narrowphase in every step, with one routine per geom pair family: planes, spheres,
  capsules, ellipsoids, cylinders, boxes and convex meshes.
- Height-field contact for spheres, capsules, boxes and meshes, with a window of prisms that follows the
  solid and at most 50 contacts per pair.
- Convex mesh contact against planes, boxes, spheres, capsules and other meshes, and box against box.
- Non-convex meshes, split into convex pieces when the model is built.
- Contact materials with restitution, mixed per contact from a per-geom table.
- Analytic cones declared on box carriers.

## Switching it on

Collision detection runs in every rigid step from the model's geoms, `contype` and `conaffinity` bits and
explicit pairs; no option is needed. `ns.contact.Options` adds to it:

```python
import neuron_sim as ns

scene = ns.Scene(dt=0.002, options=[ns.contact.Options(nonconvex=True)])   # needs scipy
scene.add_plane()
# run from the repository root: an L-shaped bracket, 0.2 m legs, concave, so nonconvex splits it
part = scene.add_mesh("examples/assets/l_bracket.obj", name="part", pos=(0.0, 0.0, 0.3), mass=0.3)
sim = scene.build(nenv=4, device="cpu")
sim.step(300)
```

| Field | Default | What it does |
|---|---|---|
| `material` | `None` | A per-environment `(nenv, ngeom, 2)` table in the Sim's dtype: restitution (0 to 1) and the minimum closing speed of each geom. Declares the material phase and the normal-row response, with the table as the initial state `geom_material`. With `nonconvex`, see the note under this table. |
| `restitution_rule` | `"mean"` | How the restitution of two geoms mixes: `"min"`, `"max"`, `"mean"` or `"product"`. Another value than `"mean"` needs `material`. |
| `cones` | `()` | `ns.contact.Cone(geom, radius, height, axis=3)` declarations on box carriers, attached to the model before the step is planned. They join the cones the model declares in the MJCF numeric `neuron_sim_cones`; a different cone on a declared box raises `ValueError`. `geom` here and in the numeric is the MJCF geom id, also with `nonconvex`. |
| `nonconvex` | `False` | `True`, or a mapping of `meshes`, `max_parts` and `max_vertices`: split the mesh geoms into convex pieces when the model is built. Contacts are reported on the source geoms (`sim.read("contact_geom")`, contact pair events, wrench views, batch views and `sim.query("contact_report")`). The pair keys of `contact_slip_view` and the `origin_geom` of `resident_contact_origin` are MJCF geom ids too (camera segmentation too: see below). A contact sensor that names a split mesh by geom matches every piece of it. The `material` table is stored with one row per piece (see the note under this table). |
| `terms` | `()` | Operators to run before or after every step or after a reset; the contact topic has none yet. |

With `nonconvex` the model has more geoms than the MJCF: one per convex piece (the model's `ngeom`), while
the MJCF count is kept as `nsourcegeom`. A `material` table may have one row per MJCF geom: every piece then
takes the row of its source geom. A table with one row per piece is used as given. Either way the stored
`geom_material` has one row per piece, so `sim.solver("contact").read()`, `write(geom_material=...)` and
`sim.tool("material_override_step", ...)` work on piece rows; `sim.solver("contact").fields["geom_material"]`
gives that shape.

A named geom covers every convex piece of its split mesh in `ns.randomize.material(geoms=...)`, and
`ns.randomize.Options(groups=...)` may have one entry per MJCF geom (every piece takes its row) or one per
piece. Camera segmentation (`camera.render`, `ns.camera.render_all`, `camera.published`,
`sim.read("raster_geomid")`, the geom id fields of `sim.solver("render").read` (`render_geomid`,
`render_history_geomid`, `shadow_geomid`, `shadow_ray_geomid`), and path-traced segmentation through a
camera or `sim.query("pathtrace")`) and `render_pick` report MJCF geom ids. The `label_to_instance` table of
`sim.query("instance_pixel_view")` may have one entry per MJCF geom (every piece takes its entry) or one per piece.

Each split mesh, with every geom its pieces can touch, adds cross-piece seam comparisons; a model may need at
most 4096. More raise `ValueError` when the model is built, naming the mesh: lower `max_parts`, split fewer
meshes with `meshes=`, or remove contacts with contype/conaffinity bits or `<exclude>`. A robot with detailed
collision meshes (the shipped arm's fingertips) usually exceeds the decomposition budget: pass
`nonconvex={"meshes": ["<entity>/<mesh>", ...]}` naming only the meshes to split, for example the grasped
object's asset.

`nonconvex` acts when the model is built: give the options to `ns.Scene(options=...)`, `scene.add_options`
or `ns.Sim(source, options=...)` with an MJCF path, MJCF text or a `mujoco.MjSpec`. Attached to a Sim that is
already built, it only checks that the model has split meshes, and raises `ValueError` when it has not. It
needs `scipy` (`pip install ".[mesh]"`).

`ns.contact.pair_devices()` gives, for every pair of geom shapes, the devices on which its narrowphase
operator is verified. The keys are the 36 unordered pairs of `"plane"`, `"hfield"`, `"sphere"`,
`"capsule"`, `"ellipsoid"`, `"cylinder"`, `"box"` and `"mesh"`, in that order. A status of "verified on
Trainium" lists `cpu`, `simulator` and `trainium`; "verified in the NKI simulator" lists `cpu` and
`simulator`; "reference only" lists `cpu`. An empty tuple means no contact: a plane never touches a plane or a
height field, and a model whose geoms of any other such pair can touch is refused when it is built.

```python
import neuron_sim as ns

table = ns.contact.pair_devices()
table["sphere", "box"]                  # the devices of the sphere-box routine
table["ellipsoid", "box"]               # (): no routine
```

`ns.terrain.contact_shapes()` gives the height-field rows of the same table, one entry per geom shape.
Ellipsoids, cylinders and planes get an empty tuple: they have no height-field contact.

## State

The contacts of the last step are simulation fields, read with `sim.read`: `contact_cand` (a negative value
marks an empty slot), `contact_geom`, `contact_pos`, `contact_frame` and `contact_dist`. The contact slots of a
model are fixed when the Sim is made. `sim.flags()["decoded"]["CONTACT_OVERFLOW"]` is true in an environment
whose contacts did not fit, and `sim.flags()["counters"]["contact_overflow"]` counts them.

`sim.solver("contact")` holds state only when a material table is attached:

- `read()` returns `geom_material` and the fields the material phase computes in every step;
- `write(geom_material=...)` replaces the table of the whole batch for the following steps (one row per
  piece on a Sim built with `nonconvex`); the other
  fields are not writable, and `env_ids` is not available;
- `reset(env_ids)` restores the selected environments, the material state included.

The material table is checked at attach and at `write`: every value finite, restitution from 0 to 1 and the
minimum closing speed at least 0. A bad table raises `ValueError` naming the first bad environment and geom,
and nothing is written.

## Terms, queries and tools

The contact topic has no terms yet. Queries work on the current contacts and need no option:

- `sim.query("contact_pair_events", previous=None, generation=None)`: start, stay and end events per geom
  pair. Pass the returned frame back as `previous` on the next call to continue the events.
- `sim.query("contact_slip_view", previous=None, reset=None, generation=None, local_force=None)`: slip,
  approach, spin and friction work per contact. Pass the returned `pairs` back as `previous` on the next call
  to add up the work over a contact; `reset`, a boolean `(nenv,)` array, drops the history of those
  environments. `generation` is the `(nenv,)` contact generation, zeros by default. `local_force`, an
  `(nenv, ncon_max, 6)` array, replaces the load taken from the solved contact rows.
- `sim.query("contact_wrench_view", body_pairs=..., reference=...)`: the net force, torque and impulse one
  body exerts on another; `body_pairs` is `(Q, 2)` (source, receiver) and `reference` the `(Q, 3)` world
  point the torque is taken about. Ids must be integers in range (`body_pairs` in `[0, nbody)`, `geom_pairs`
  in `[-1, ngeom)`); a boolean or float id raises `TypeError` and an id out of range raises `IndexError`.
- `sim.query("shape_query", shape=..., start=..., rotation=..., displacement=0.0, candidates=None)`: sweep a
  model geom (sphere, capsule, box or convex mesh), used as a template, through the scene; returns `hit`,
  `fraction`, `geom`, `point`, `normal`, `overlaps` and `count`. Targets are spheres, capsules, boxes, convex
  meshes and planes; other geoms (ellipsoids, cylinders, height fields, SDF) are skipped. `candidates` limits
  the targets to the given geom ids; naming an unsupported geom there raises `ValueError`. On a Sim built
  with `Options(nonconvex=...)` the ids are the MJCF geom ids and `overlaps` has one column per MJCF geom;
  a decomposed mesh cannot be the moving shape (`ValueError`), and the step extension form of the query is
  refused on such models (`NotImplementedError`). A non-finite `start`, `rotation` or `displacement` raises
  `ValueError` naming it. An environment whose geom poses are not finite is reported as a miss; the other
  environments get their normal answer.
- `sim.tool("material_override_step", ...)`: install committed material records into the table attached
  with `Options(material=...)` for the given environments.

The full list, with the status of each operator: [operator catalogue](../operators/contact.md).

## Devices

`device="cpu"` is the reference device (NumPy on the host; `"reference"` is also accepted). `"simulator"`
runs the NKI kernels in the NKI simulator and `"trainium"` on a NeuronCore. See [devices](../devices.md).

- Every contact family that a model can use has an NKI kernel, and the trainium step reaches it. No contact
  family is refused by device; the status of each operator in the catalogue says where it is verified, and
  `ns.contact.pair_devices()` gives the same facts per pair of shapes. Some pairs are refused with a nonzero
  margin on every device; see Limits.
- The height-field kernels hold the window of a pair in on-chip memory, so on `"simulator"` and `"trainium"`
  the window must fit; fewer slots fit as more environments share a partition. A box or mesh window that
  does not fit raises `CapacityError` (a `ValueError`) naming the pair, the two geoms and the window; a
  coarser field, a smaller solid or the reference device are the ways out. A sphere window above 50 slots raises
  `CapacityError` too. On the reference device any field size works.
- `contact_pair_events`, `contact_slip_view`, `contact_wrench_view` and `shape_query` run on every device.
- `contact_without_force_rows`, `contact_adhesion_body_force`, `double_contact_body_wrench` and
  `resident_contact_origin` run on `"simulator"` and `"trainium"` only; on the reference device they raise
  `ns.ops.DeviceUnavailable`.

## Examples

- `examples/contact/meshes_on_terrain.py`: spheres, capsules, boxes and a concave mesh on a stairs terrain;
  the example keeps the shapes whose height-field contact is verified on the device, from
  `ns.terrain.contact_shapes()`.
  `python examples/contact/meshes_on_terrain.py --nonconvex`
- `examples/terrain/terrain_grid.py`: `ns.terrain.grid` with four terrain kinds, a ball on every tile.
  `python examples/terrain/terrain_grid.py --nenv 4 --steps 500`
- `examples/rigid/falling_shapes.py`: primitive shapes falling on a plane, with the
  `ns.contact.pair_devices()` rows of the shapes used.
  `python examples/rigid/falling_shapes.py --nenv 8 --steps 800`

## Limits

- A geom pair with no contact routine raises `UnsupportedPairError` (from
  `neuron_sim.runtime.layout_contact`; an `ns.errors.UnsupportedModelError`, so also a `NotImplementedError`)
  when the Sim is made. The message names both geoms; remove any explicit pair and use
  `contype`/`conaffinity` bits or a body exclude. The pairs without a routine:
  cylinder or ellipsoid against a box, a mesh or a height field, a height field against another height
  field, and any SDF geom. Apart from a plane against a plane or a height field (which never touch and are
  skipped), they are the empty rows of `ns.contact.pair_devices()`.
- MuJoCo's speculative collision detection and the `override` enable flag are refused when the Sim is made.
- A height field against a box or mesh needs a zero margin plus gap (`NotImplementedError` otherwise).
- Two ellipsoids, or an ellipsoid and a cylinder, need a zero margin and gap on every device
  (`NotImplementedError` otherwise).
- Contact slots have a fixed capacity per model; contacts beyond it set the `CONTACT_OVERFLOW` flag.
- A mesh collides through its convex hull unless `nonconvex` splits it; that needs `scipy`.
- `nonconvex` acts only when the model is built from an MJCF path, MJCF text or `mujoco.MjSpec`, not from a
  compiled model.

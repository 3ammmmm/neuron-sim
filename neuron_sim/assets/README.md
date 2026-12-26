# Model files

The models that ship with `neuron_sim`. They are MuJoCo MJCF files with the meshes and the height-field
image they refer to. Load one by short name:

```python
import neuron_sim as ns

ns.asset("humanoid")                  # models/humanoid/humanoid.xml
ns.asset("tendon", 3)                 # the fourth file of a name that has several
ns.asset("props/energy.xml")          # a path relative to models/
ns.assets.names()                     # every short name
ns.assets.files("tendon")             # every file of one name
```

`models/index.json` maps the short names to files. The folder holds 33 XML files, 5 STL meshes, 2 OBJ
meshes and 1 PNG image, 472 KB in all.

## Where the files come from

Three groups. The first two come from the MuJoCo 4.1.0 source tree, folder `mjx/mujoco/mjx/test_data/`.
For those files:

Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.

Three of them (`actuator/arm21.xml`, `actuator/arm26.xml`, `humanoid/humanoid.xml`) carry the line
`Copyright 2021 DeepMind Technologies Limited`, which is kept in the file. The other files, as they came,
carry no copyright line of their own.

### 1. Copied from MuJoCo, model content unchanged

| Short name | Files here | Upstream path under `mjx/mujoco/mjx/test_data/` |
|---|---|---|
| `humanoid` | `humanoid/humanoid.xml` | `humanoid/humanoid.xml` |
| `pendula` | `pendula/pendula.xml` | `pendula.xml` |
| `constraints` | `constraints/constraints.xml` | `constraints.xml` |
| `convex` | `convex/convex.xml`, `convex/meshes/{pyramid,tetrahedron,dodecahedron}.stl` | `convex.xml`, `meshes/` |
| `ray` | `ray/ray.xml`, `ray/meshes/{tetrahedron,dodecahedron}.stl` | `ray.xml`, `meshes/` |
| `tendon` | `tendon/tendon.xml` | `tendon.xml` |
| `tendon` | the other 12 files in `tendon/` | files of the same name in `tendon/` |
| `actuator` | `actuator/arm21.xml`, `actuator/arm26.xml`, `actuator/tendon_force_clamp.xml` | same names in `actuator/` |
| `sensor` | `sensor/sensor.xml`, `sensor/model.xml` | same names in `sensor/` |
| `quadratic_frictionloss` | `quadratic_frictionloss/quadratic_frictionloss.xml` | `quadratic_frictionloss.xml` |

In `arm21.xml`, `arm26.xml` and `humanoid.xml` the leading comment was shortened to the copyright line and
the sentence above. Every other file in this group is a byte-for-byte copy.

### 2. Adapted from MuJoCo, changed

| Short name | Files here | Upstream path under `mjx/mujoco/mjx/test_data/` | What was changed |
|---|---|---|---|
| `actuator` | `actuator/general_dyntype.xml` | `actuator/general_dyntype.xml` | Joint armature 0.1 added. The four slide axes of the original are linearly dependent, so its mass matrix is singular. |
| `quadruped` | `quadruped/quadruped.xml`, `quadruped/hfield_240_280.png` | `barkour_v0/assets/barkour_v0_mjx.xml` and the height-field image beside it | The 29 display-only mesh geoms and all mesh files were removed; the file was written out again by MuJoCo's XML writer; `texturedir` points at the model's own folder. Degrees of freedom, masses, collision geometry and actuators are unchanged. |
| `arm` | `arm/arm.xml`, `arm/assets/f_distal_pst_214.obj`, `arm/assets/th_distal_pst_190.obj` | `shadow_hand/scene_right.xml` and its `assets/` folder | The 25 display-only mesh geoms were removed; the two collision meshes are kept. The model is a forearm with a hand. |

Each of the three XML files states its origin and the change in its leading comment. The image and the two
meshes are unchanged copies.

### 3. Written for neuron_sim

Not derived from any other model.

| Short name | File | Scene |
|---|---|---|
| `boxstack` | `boxstack/boxstack.xml` | Three boxes stacked on a plane and one loose box: plane-box and box-box contact, resting contact, friction. |
| `boxstack` | `boxstack/boxstack_elliptic.xml` | The same stack with an elliptic friction cone, torsional friction and rolling friction (contact dimensions 4 and 6). |
| `primitives` | `primitives/primitives.xml` | Two each of sphere, capsule, ellipsoid, cylinder and box dropped into a walled pit, so that the pairs of primitive shapes meet. Ellipsoid-box and cylinder-box pairs are excluded. |
| `drone` | `drone/quadrotor.xml` | A 27 g quadrotor in X configuration on a free joint, with four rotor thrust sites, an IMU site and site actuators whose control is rotor thrust in newtons (gyro, accelerometer and orientation sensors). |
| `energy` | `props/energy.xml` | A chain of pendulum links and a sprung slider without friction, contact or damping: total energy is conserved. |
| `momentum` | `props/momentum.xml` | A free-floating articulated body and a free sphere without gravity or contact: linear and angular momentum are conserved. |

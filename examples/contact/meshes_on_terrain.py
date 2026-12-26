"""Contact on a terrain: spheres, capsules, boxes and a concave mesh dropped on pyramid stairs.

The ground is a height field made with ``ns.terrain.generate('pyramid_stairs', ...)``: a 3 m square of
concentric steps (about 14 cm each at difficulty 0.5) up to a flat top, added with ``Scene.add_terrain``.
Above it sits a grid of drop points, one row per shape kind and three points per row, some over the flat
top and some over the steps. The shapes are spheres, capsules lying on their side, boxes, and an
L-shaped bracket read from ``examples/assets/l_bracket.obj`` with ``Scene.add_mesh``.

``ns.terrain.contact_shapes()`` gives, for each shape, the devices on which its height-field contact routine
is verified: spheres on every device; capsules, boxes and meshes on cpu and simulator today. Before adding a
kind the example looks it up there and leaves the kind out when this device is not listed, printing
``<kind>: height-field contact not verified on <device>; left out``. Cylinders and ellipsoids are not used:
they have no height-field contact, and a scene where they can touch a height field is refused when it is
built.

A mesh collides through its convex hull, which fills in the inside corner of the bracket. With
``--nonconvex`` the scene gets ``ns.contact.Options(nonconvex=True)``: the build splits every mesh into
convex pieces, so the bracket can rest in its real shape. That needs ``scipy`` (``pip install scipy``).

What ``main()`` does:

1. Make the terrain and the scene, and add the shape kinds of ``--kinds`` (default: all four) whose
   height-field contact is verified on this device.
2. Build; give every environment its own drop height with ``Entity.set_pos`` (0.2 m to 0.35 m above the
   ground under each drop point).
3. Step ``--steps`` times; every 100 steps print the lowest clearance (body height minus the terrain height
   under it) per kind in environment 0.
4. Write ``summary.json``: for every shape its final position per environment, the terrain height under it
   (``terrain.height_at``), the clearance, and the kinds left out.

Run it:

    python examples/contact/meshes_on_terrain.py
    python examples/contact/meshes_on_terrain.py --nonconvex
    python examples/contact/meshes_on_terrain.py --device trainium --nenv 16 --steps 800
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ASSETS = Path(__file__).resolve().parents[1] / 'assets'
KINDS = ('sphere', 'capsule', 'box', 'mesh')
ROWS_Y = {'sphere': -0.725, 'capsule': -0.25, 'box': 0.25, 'mesh': 0.725}   # one row of drop points per kind
COLUMNS_X = (-0.725, 0.0, 0.725)      # drop points along x (m); the flat top is where |x| and |y| < 0.55
LOW_DROP, HIGH_DROP = 0.2, 0.35       # drop height above the ground (m), first and last environment
SIDEWAYS = (np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0)   # quaternion (w, x, y, z): 90 degrees about x
PRINT_EVERY = 100


def add_shape(scene, kind, name, pos):
    """Add one free shape of ``kind`` at ``pos``; return its entity handle."""
    if kind == 'sphere':
        return scene.add_sphere(0.06, name=name, pos=pos, mass=0.3, rgba=(0.2, 0.5, 0.8, 1))
    if kind == 'capsule':
        return scene.add_capsule(0.04, 0.12, name=name, pos=pos, quat=SIDEWAYS, mass=0.3, rgba=(0.3, 0.7, 0.3, 1))
    if kind == 'box':
        return scene.add_box((0.1, 0.1, 0.1), name=name, pos=pos, mass=0.3, rgba=(0.8, 0.3, 0.2, 1))
    return scene.add_mesh(ASSETS / 'l_bracket.obj', scale=0.5, name=name, pos=pos, mass=0.3,
                          rgba=(0.7, 0.7, 0.75, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=400, help='simulation steps (0.002 s each)')
    parser.add_argument('--out', default='meshes_on_terrain_out', help='folder for summary.json')
    parser.add_argument('--nonconvex', action='store_true',
                        help='split meshes into convex pieces when the scene is built (needs scipy)')
    parser.add_argument('--kinds', default=','.join(KINDS),
                        help=f'comma-separated shape kinds to drop, of {",".join(KINDS)} (default: all)')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    chosen = [kind for kind in args.kinds.split(',') if kind]
    if not chosen or set(chosen) - set(KINDS):
        parser.error(f'--kinds takes a comma-separated list of {",".join(KINDS)}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Terrain, then the shape kinds whose height-field contact is verified on this device.
    terrain = ns.terrain.generate('pyramid_stairs', size=(3.0, 3.0), difficulty=0.5, seed=1)
    print(terrain, f'heights {terrain.heights.min():.3f} m to {terrain.heights.max():.3f} m')
    table = ns.terrain.contact_shapes()
    kinds, skipped = [], []
    for kind in KINDS:
        if kind not in chosen:
            skipped.append(f'{kind}: not in --kinds')
        elif args.device in table[kind]:
            kinds.append(kind)
        else:
            print(f'{kind}: height-field contact not verified on {args.device}; left out')
            skipped.append(f'{kind}: height-field contact not verified on {args.device}')

    options = []
    if args.nonconvex:
        if 'mesh' not in kinds:
            print('--nonconvex: no mesh in this scene; option not used')
            skipped.append('nonconvex: no mesh in this scene')
        elif importlib.util.find_spec('scipy') is None:
            parser.error('--nonconvex needs scipy: pip install scipy')
        else:
            options.append(ns.contact.Options(nonconvex=True))
    scene = ns.Scene(dt=0.002, options=options)
    scene.add_terrain(terrain)
    shapes = {}                         # name -> (kind, entity, x, y)
    for kind in kinds:
        y = ROWS_Y[kind]
        for column, x in enumerate(COLUMNS_X):
            name = f'{kind}_{column}'
            ground = float(terrain.height_at(x, y))
            shapes[name] = (kind, add_shape(scene, kind, name, (x, y, ground + HIGH_DROP)), x, y)

    # 2. Build, then one drop height per environment.
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)
    extra = np.linspace(LOW_DROP, HIGH_DROP, args.nenv) if args.nenv > 1 else np.array([LOW_DROP])
    for _, entity, x, y in shapes.values():
        start = np.zeros((args.nenv, 3))
        start[:, 0], start[:, 1] = x, y
        start[:, 2] = float(terrain.height_at(x, y)) + extra
        entity.set_pos(start, zero_velocity=True)

    # 3. Step; print the lowest clearance of each kind in environment 0.
    def clearances():
        result = {}
        for name, (_, entity, _, _) in shapes.items():
            pos = entity.get_pos()
            result[name] = pos[:, 2] - terrain.height_at(pos[:, 0], pos[:, 1])
        return result

    log = []
    done = 0
    while done < args.steps:
        count = min(PRINT_EVERY, args.steps - done)
        sim.step(count)
        done += count
        gaps = clearances()
        lowest = {kind: min(float(gaps[name][0]) for name, item in shapes.items() if item[0] == kind)
                  for kind in kinds}
        log.append({'step': done, 'lowest_clearance_env0': lowest})
        text = '  '.join(f'{kind} {value:.3f}' for kind, value in lowest.items()) or 'no shapes'
        print(f'step {done:4d}  lowest clearance in env 0 (m): {text}')

    # 4. Final positions against the terrain under each shape.
    gaps = clearances()
    results = {}
    for name, (kind, entity, x, y) in shapes.items():
        pos = entity.get_pos()
        results[name] = {
            'kind': kind, 'drop_point': [x, y], 'final_pos': pos.tolist(),
            'ground': np.asarray(terrain.height_at(pos[:, 0], pos[:, 1])).tolist(),
            'clearance': gaps[name].tolist(),
        }
    summary = dict(
        example='contact/meshes_on_terrain.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dt=sim.timestep, terrain='pyramid_stairs', terrain_size=list(terrain.size), nonconvex=bool(options),
        contact_shapes={kind: list(table[kind]) for kind in KINDS}, kinds=kinds, shapes=results, log=log,
        skipped=skipped,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

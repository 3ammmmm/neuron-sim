"""Rigid bodies: a box, a sphere, a capsule and a cylinder fall onto a plane and come to rest.

The scene is a plane and four free shapes made with ``Scene.add_box``, ``add_sphere``, ``add_capsule`` and
``add_cylinder``, side by side so that they only touch the floor. Each shape lands in a resting pose with a
known height of its centre above the floor:

- the box (edge 0.16 m) on a face: half its edge;
- the sphere (radius 0.08 m): its radius;
- the capsule (radius 0.05 m), laid on its side by its start orientation: its radius;
- the cylinder (radius 0.06 m, length 0.16 m), standing on an end face: half its length.

What ``main()`` does:

1. Look up, in ``ns.contact.pair_devices()``, the devices on which the plane contact of each of the four
   shapes is verified (the rows ``('plane', 'box')``, ``('plane', 'sphere')``, ...) and print them; then
   exclude contact between the box and the cylinder and build the scene for ``--nenv`` environments.
2. Give every environment its own drop height with ``Entity.set_pos`` (from 0.2 m to 0.5 m above the rest
   height), so the batch holds ``nenv`` different falls.
3. Step ``--steps`` times. Every 100 steps print the height of each shape in environment 0 and a kinetic
   energy measure, the sum of ``|get_vel()|^2`` over every shape and environment, which goes to zero as
   the shapes settle.
4. Write ``summary.json``: the final height of every shape in every environment, the expected rest height
   and the difference, the kinetic energy measure at each print, and the four contact-pair rows.

Devices: all three. Every shape collides with the plane on every device; the contact-pair rows say where
each routine is verified, which is not every device for every row. In this release plane-box uses the
convex routine, verified on cpu and the simulator only, so a trainium run prints a note for that row. The
shapes need about half a second (250 steps) to land and settle; a shorter run still writes every number, only
far from the expected heights.

A cylinder has no contact routine against a box: the row ``ns.contact.pair_devices()[('cylinder', 'box')]``
is empty. The engine makes a contact slot for every pair of geoms whose ``contype``/``conaffinity`` bits
match, however far apart they start, so without the exclude ``scene.build`` raises ``UnsupportedPairError``
(see the Limits section of docs/topics/contact.md). The example adds a body exclude for that pair with
``scene.spec.add_exclude``; the two shapes start 0.9 m apart and never touch, so the exclude changes no
motion.

Run it:

    python examples/rigid/falling_shapes.py
    python examples/rigid/falling_shapes.py --device simulator --nenv 8 --steps 800
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
PRINT_EVERY = 100
LOW_DROP, HIGH_DROP = 0.2, 0.5      # extra drop height above the rest height (m), first and last environment
SIDEWAYS = (np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0)   # quaternion (w, x, y, z): 90 degrees about x


def add_shapes(scene):
    """Add the four shapes; return ``{name: (entity, x, expected rest height)}``."""
    box_edge, sphere_radius = 0.16, 0.08
    capsule_radius, capsule_length = 0.05, 0.16
    cylinder_radius, cylinder_length = 0.06, 0.16
    shapes = {}
    box = scene.add_box((box_edge,) * 3, name='box', pos=(-0.45, 0.0, 1.0), mass=0.5, rgba=(0.8, 0.3, 0.2, 1))
    shapes['box'] = (box, -0.45, box_edge / 2)
    sphere = scene.add_sphere(sphere_radius, name='sphere', pos=(-0.15, 0.0, 1.0), mass=0.5,
                              rgba=(0.2, 0.5, 0.8, 1))
    shapes['sphere'] = (sphere, -0.15, sphere_radius)
    capsule = scene.add_capsule(capsule_radius, capsule_length, name='capsule', pos=(0.15, 0.0, 1.0),
                                quat=SIDEWAYS, mass=0.5, rgba=(0.3, 0.7, 0.3, 1))
    shapes['capsule'] = (capsule, 0.15, capsule_radius)
    cylinder = scene.add_cylinder(cylinder_radius, cylinder_length, name='cylinder', pos=(0.45, 0.0, 1.0),
                                  mass=0.5, rgba=(0.8, 0.7, 0.2, 1))
    shapes['cylinder'] = (cylinder, 0.45, cylinder_length / 2)
    return shapes


def kinetic_measure(shapes):
    """Sum of the squared linear speeds of every shape in every environment (m^2/s^2)."""
    return float(sum(np.sum(entity.get_vel() ** 2) for entity, _, _ in shapes.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=500, help='simulation steps (0.002 s each)')
    parser.add_argument('--out', default='falling_shapes_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Where the plane contact of each shape is verified; then a plane and four free shapes (the start
    #    heights are replaced per environment after build).
    table = ns.contact.pair_devices()
    pairs = {f'plane-{name}': list(table['plane', name]) for name in ('box', 'sphere', 'capsule', 'cylinder')}
    for pair, devices in pairs.items():
        print(f'{pair:<15} verified on: {", ".join(devices) or "no device"}')
        if devices and args.device not in devices:
            print(f'note: {pair} runs on {args.device}, but its routine is not verified there yet')
    scene = ns.Scene(dt=0.002)
    scene.add_plane()
    shapes = add_shapes(scene)
    # No box-cylinder contact routine exists, and every matching geom pair gets a slot whatever the distance,
    # so turn that pair off with a body exclude (the two never touch here).
    scene.spec.add_exclude(bodyname1='box', bodyname2='cylinder')
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)

    # 2. One drop height per environment.
    extra = np.linspace(LOW_DROP, HIGH_DROP, args.nenv) if args.nenv > 1 else np.array([LOW_DROP])
    for entity, x, rest_height in shapes.values():
        start = np.zeros((args.nenv, 3))
        start[:, 0] = x
        start[:, 2] = rest_height + extra
        entity.set_pos(start, zero_velocity=True)

    # 3. Step and watch the shapes settle.
    log = []
    done = 0
    while done < args.steps:
        count = min(PRINT_EVERY, args.steps - done)
        sim.step(count)
        done += count
        heights = {name: float(entity.get_pos()[0, 2]) for name, (entity, _, _) in shapes.items()}
        energy = kinetic_measure(shapes)
        log.append({'step': done, 'height_env0': heights, 'kinetic_measure': energy})
        text = '  '.join(f'{name} {value:.3f}' for name, value in heights.items())
        print(f'step {done:4d}  heights in env 0 (m): {text}  sum |v|^2: {energy:.4f}')

    # 4. Rest heights against the expected ones.
    rest = {}
    for name, (entity, _, expected) in shapes.items():
        final = entity.get_pos()[:, 2]
        rest[name] = {'expected': expected, 'final': final.tolist(), 'error': (final - expected).tolist()}
        print(f'{name:<9} expected {expected:.3f} m  final {np.round(final, 3)}  '
              f'largest |error| {np.max(np.abs(final - expected)):.4f} m')
    summary = dict(
        example='rigid/falling_shapes.py', device=args.device, nenv=args.nenv, steps=args.steps,
        dt=sim.timestep, drop_height_above_rest=extra.tolist(), rest_height=rest,
        largest_rest_error=max(float(np.max(np.abs(item['error']))) for item in rest.values()),
        log=log, pair_devices=pairs,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

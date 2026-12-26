"""Terrain grid: tiles of four terrain kinds by difficulty, with a ball dropped on every tile.

``ns.terrain.grid`` lays out one column of tiles per kind (flat, random_uniform, pyramid_stairs,
stepping_stones) and one row per difficulty level, and ``Scene.add_terrain`` adds the grid as a height
field. One ball starts above the centre of every tile (``terrain.origins``). Every environment drops
every ball, each environment with its own small sideways (x) offset, so the batch samples a few spots
per tile.

What main() does:

1. Make the terrain and write its height grid as a gray PNG (``terrain_heights.png``: low is black,
   high is white, +y points up in the image).
2. Add the terrain and one free ball per tile, keep at most four contacts per ball (the deepest; the
   ``max_contact_points`` numeric of the model); build the scene on the chosen device.
3. Move every ball by its environment's x offset, then run ``--steps`` simulation steps.
4. Print, per tile, the final ball height of every environment and the terrain height under it plus the
   radius (where a resting ball's centre would be on a smooth patch), and the table of
   ``ns.terrain.contact_shapes()``: the devices on which each shape's height-field contact is verified.

The sphere's height-field contact is verified on every device, so all three devices run this example.
Outputs go to ``--out``: ``terrain_heights.png`` and ``summary.json``.

    python examples/terrain/terrain_grid.py
    python examples/terrain/terrain_grid.py --device simulator --nenv 8 --steps 1000
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
KINDS = ('flat', 'random_uniform', 'pyramid_stairs', 'stepping_stones')
LEVELS = 3                 # difficulty levels (tile rows), from easy to hard
TILE = (2.0, 2.0)          # metres, x and y extent of one tile
SPACING = 0.1              # metres between height samples
RADIUS = 0.1               # ball radius in metres
DROP = 0.3                 # metres of free fall above the tile centre
SPREAD = 0.3               # metres: the x offsets of the environments span [-SPREAD, SPREAD]
CONTACTS_PER_BALL = 4      # contact slots kept per ball (the deepest), so the constraint rows of all 12 balls fit
                           # one SBUF partition of the simulator and trainium kernels


def height_image(terrain):
    """The height grid as uint8 gray levels, lowest point black, highest white, +y up."""
    heights = np.asarray(terrain.heights, dtype=np.float64)
    low, high = float(heights.min()), float(heights.max())
    if high > low:
        scaled = (heights - low) / (high - low)
    else:
        scaled = np.zeros_like(heights)
    # Row i of the grid runs along +y; image row 0 is the top, so flip to put +y up.
    return np.flipud(np.round(scaled * 255.0)).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments (x offsets per tile)')
    parser.add_argument('--steps', type=int, default=500, help='simulation steps after the drop')
    parser.add_argument('--out', default='terrain_grid_out', help='folder for terrain_heights.png and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=3, suppress=True)

    # 1. The terrain and a picture of its heights.
    terrain = ns.terrain.grid(KINDS, levels=LEVELS, tile_size=TILE, horizontal_scale=SPACING, seed=1)
    print('terrain:', terrain, 'size (m):', terrain.size)
    ns.write_png(out / 'terrain_heights.png', height_image(terrain))

    # 2. The scene: the terrain at the origin and one ball above the centre of every tile.
    scene = ns.Scene()
    scene.add_terrain(terrain)
    rows, cols = terrain.origins.shape[:2]
    balls = {}
    for r in range(rows):
        for c in range(cols):
            start = terrain.origins[r, c] + (0.0, 0.0, RADIUS + DROP)
            balls[r, c] = (start, scene.add_sphere(RADIUS, name=f'ball_{r}_{c}', pos=start))
    # Without a cap every ball gets the whole contact window of the height field (1,800 constraint rows for the
    # 12 balls), more than the simulator and trainium hold; the cap keeps the same deepest contacts on every device.
    scene.spec.add_numeric(name='max_contact_points', data=[CONTACTS_PER_BALL * len(balls)])
    sim = scene.build(nenv=args.nenv, device=args.device)
    print(sim)

    # 3. Every environment drops every ball, shifted along x by its own offset; then simulate.
    offsets = np.linspace(-SPREAD, SPREAD, args.nenv) if args.nenv > 1 else np.zeros(1)
    for start, ball in balls.values():
        pos = np.tile(start, (args.nenv, 1))
        pos[:, 0] += offsets
        ball.set_pos(pos, zero_velocity=True)
    sim.step(args.steps)

    # 4. Where every ball ended, against the terrain height under it.
    tiles = []
    print(f'{"tile":<26} {"difficulty":>10}  final ball height per env, then ground + radius under it')
    for (r, c), (start, ball) in balls.items():
        final = np.asarray(ball.get_pos(), dtype=np.float64)                 # (nenv, 3)
        ground = np.asarray(terrain.height_at(final[:, 0], final[:, 1]), dtype=np.float64)
        label = f'{terrain.kinds[r][c]} ({r}, {c})'
        print(f'{label:<26} {terrain.difficulties[r][c]:>10.2f}  z: {final[:, 2]}')
        print(f'{"":<26} {"":>10}  g: {ground + RADIUS}')
        tiles.append(dict(row=r, col=c, kind=terrain.kinds[r][c], difficulty=float(terrain.difficulties[r][c]),
                          start=[float(v) for v in start], final_pos=final.tolist(),
                          ball_height=final[:, 2].tolist(), ground_height=ground.tolist(),
                          above_ground=(final[:, 2] - ground - RADIUS).tolist()))

    shapes = ns.terrain.contact_shapes()
    print('height-field contact, the devices on which it is verified, by shape:')
    for shape, devices in shapes.items():
        print(f'  {shape:<10}', ', '.join(devices) if devices else 'none')

    summary = dict(example='terrain/terrain_grid.py', device=args.device, nenv=args.nenv, steps=args.steps,
                   timestep=sim.timestep, kinds=list(KINDS), levels=LEVELS, radius=RADIUS,
                   x_offsets=offsets.tolist(), terrain_shape=list(terrain.shape),
                   terrain_size=[float(v) for v in terrain.size], tiles=tiles,
                   contact_shapes={shape: list(devices) for shape, devices in shapes.items()})
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

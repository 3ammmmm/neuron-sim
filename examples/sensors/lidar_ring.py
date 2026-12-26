"""Lidar ring: a spinning head casts a ring of beams and scans the obstacles around it.

The lidar is a robot written as MJCF text in this file: a fixed post and a head that turns about z on a
hinge joint. The head carries one site, ``scan``, at its centre. ``sim.query('range_scan', scan='lidar',
site='scan', azimuth=angles)`` casts one beam from that site per angle, in the site's XY plane (angle 0 along
the site's +x, growing towards +y), and returns the distance to the first geom each beam hits (geoms of the
head itself are skipped), or -1 when it hits nothing, with the id of the geom hit. The beams are
``--beams`` angles ``2 pi k / beams``. The site name is the short one: the scene calls it ``lidar/scan``, and
the query finds it because exactly one site ends with ``/scan``. Boxes and cylinders stand around the post;
the head of environment ``e`` spins at its own rate under a velocity servo
(``Scene.add_robot(..., control="velocity", kv=...)``). The head turns in place and never touches anything,
so its geom takes no contacts (``contype`` and ``conaffinity`` 0): a cylinder and a box have no contact
routine, and a model whose moving cylinder could meet a box is refused when it is built. The beams do not
read those bitmasks, so the scan is the same.

What main() does:

1. Build the scene: a plane, the lidar, three fixed boxes and two fixed cylinders.
2. Make the beam angles and find the model id of the head's site with ``lidar.site('scan')``.
3. Command one spin rate per environment with ``control_dofs_velocity`` and run ``--steps`` steps. After
   every step scan with ``sim.query('range_scan', ...)`` and read the site's world pose with ``sim.read``
   (both belong to the start of that step), and keep the hit points of environment 0.
4. Every ``--steps // 5`` steps print how many beams of each environment hit something and the nearest
   distance, and keep the scan of environment 0 (beam angles in the world and distances).
5. Write ``scan.json`` (the kept scans), ``hits_env0.png`` (a top-down 128 x 128 picture of every hit
   point of environment 0, +y up, the post in the middle) and ``summary.json`` to ``--out``.

    python examples/sensors/lidar_ring.py
    python examples/sensors/lidar_ring.py --device simulator --nenv 8 --steps 400 --beams 72
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
HEAD_Z = 0.4               # m, height of the beams above the ground
KV = 0.05                  # N m s/rad, gain of the spin servo; with the armature below its time constant is ~40 ms
ARMATURE = 0.002           # kg m^2, added rotor inertia of the spin joint, keeps the servo smooth at dt = 2 ms
SPIN = (2.0, 6.0)          # rad/s, spin rate of environment 0 and of the last environment
VIEW = 1.6                 # m, the picture spans [-VIEW, VIEW] in x and y
PIXELS = 128
# Fixed obstacles: (kind, name, (x, y), size); boxes take full edge lengths, cylinders (radius, length).
OBSTACLES = (
    ('box', 'crate', (1.0, 0.0), (0.3, 0.6, 1.0)),
    ('box', 'shelf', (-0.5, 0.9), (0.8, 0.2, 1.0)),
    ('box', 'block', (0.1, -1.1), (0.4, 0.4, 1.0)),
    ('cylinder', 'pillar', (0.7, 0.8), (0.15, 1.0)),
    ('cylinder', 'column', (-1.0, -0.5), (0.2, 1.0)),
)


LIDAR_MJCF = f"""
<mujoco model="lidar">
  <worldbody>
    <body name="post">
      <geom name="post" type="cylinder" size="0.03 {HEAD_Z / 2 - 0.02:.4f}" pos="0 0 {HEAD_Z / 2 - 0.02:.4f}"/>
      <body name="head" pos="0 0 {HEAD_Z}">
        <joint name="spin" type="hinge" axis="0 0 1" armature="{ARMATURE}"/>
        <geom name="head" type="cylinder" size="0.04 0.015" mass="0.1" contype="0" conaffinity="0"/>
        <site name="scan" size="0.005"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def picture(points):
    """A top-down uint8 gray image of world ``(x, y)`` points: black ground, white hits, gray post, +y up."""
    image = np.zeros((PIXELS, PIXELS), dtype=np.uint8)
    middle = PIXELS // 2
    image[middle - 1:middle + 2, middle - 1:middle + 2] = 128
    if len(points):
        points = np.asarray(points, dtype=np.float64)
        column = np.floor((points[:, 0] + VIEW) / (2 * VIEW) * PIXELS).astype(int)
        row = np.floor((VIEW - points[:, 1]) / (2 * VIEW) * PIXELS).astype(int)
        inside = (column >= 0) & (column < PIXELS) & (row >= 0) & (row < PIXELS)
        image[row[inside], column[inside]] = 255
    return image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments (one spin rate each)')
    parser.add_argument('--steps', type=int, default=100, help='simulation steps (2 ms each)')
    parser.add_argument('--beams', type=int, default=36, help='beams of the ring (one azimuth angle each)')
    parser.add_argument('--out', default='lidar_ring_out', help='folder for scan.json, the picture and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.beams < 1 or args.steps < 1:
        parser.error('--nenv, --beams and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Scene: ground, the lidar with a velocity servo on its spin joint, and the fixed obstacles.
    scene = ns.Scene()
    scene.add_plane()
    lidar = scene.add_robot(LIDAR_MJCF, name='lidar', fixed_base=True, control='velocity', kv=KV)
    for kind, name, (x, y), size in OBSTACLES:
        if kind == 'box':
            scene.add_box(size, name=name, pos=(x, y, size[2] / 2), fixed=True, rgba=(0.6, 0.4, 0.2, 1))
        else:
            scene.add_cylinder(size[0], size[1], name=name, pos=(x, y, size[1] / 2), fixed=True,
                               rgba=(0.3, 0.5, 0.7, 1))
    sim = scene.build(nenv=args.nenv, device=args.device)

    # 2. The beam angles in the site frame, and the model id of the scan site (for its world pose).
    azimuth = 2.0 * math.pi * np.arange(args.beams) / args.beams
    beam = np.stack([np.cos(azimuth), np.sin(azimuth), np.zeros(args.beams)], axis=1)   # (beams, 3), site frame
    site = lidar.site('scan')

    # 3. One spin rate per environment; the servo holds it.
    rates = np.linspace(SPIN[0], SPIN[1], args.nenv)
    lidar.control_dofs_velocity(rates[:, None])
    every = max(1, args.steps // 5)
    scans, hits_env0 = [], []
    for step in range(args.steps):
        sim.step()
        scan = sim.query('range_scan', scan='lidar', site='scan', azimuth=azimuth)
        distance = np.asarray(scan['distance'], dtype=np.float64)[:, 0]                   # (nenv, beams), one ring
        geom = np.asarray(scan['geom'])[:, 0]                                             # id of the geom hit, or -1
        state = sim.read('site_xpos', 'site_xmat')
        origin = np.asarray(state['site_xpos'], dtype=np.float64)[:, site]                # (nenv, 3)
        frame = np.asarray(state['site_xmat'], dtype=np.float64).reshape(args.nenv, -1, 3, 3)[:, site]
        axis = np.einsum('eij,bj->ebi', frame, beam)                                      # beams in the world
        hit = distance >= 0                                                               # -1: no hit
        points = origin[:, None] + distance[..., None] * axis
        hits_env0.extend(points[0, hit[0], :2].tolist())

        # 4. A short report and the scan of environment 0 every few steps.
        if (step + 1) % every == 0 or step + 1 == args.steps:
            angles = np.arctan2(axis[0, :, 1], axis[0, :, 0])
            scans.append(dict(step=step + 1, time=(step + 1) * sim.timestep, angles=angles.tolist(),
                              distances=distance[0].tolist()))
            nearest = np.where(hit, distance, np.inf).min(axis=1)
            print(f'step {step + 1:4d}  beams hitting per env {hit.sum(axis=1).tolist()}  nearest (m) '
                  f'{np.round(np.where(np.isfinite(nearest), nearest, -1.0), 3).tolist()}')

    # 5. Outputs: the scans, the picture of environment 0 and the summary.
    spin = lidar.get_dofs_velocity()[:, 0]
    geom_names = sim.names('geom')
    seen = sorted({geom_names[index] or f'geom{index}' for index in map(int, geom[0]) if index >= 0})
    (out / 'scan.json').write_text(json.dumps(dict(env=0, beams=args.beams, no_hit=-1.0, scans=scans), indent=2))
    ns.write_png(out / 'hits_env0.png', picture(hits_env0))
    summary = dict(
        example='sensors/lidar_ring.py', device=args.device, nenv=args.nenv, steps=args.steps, beams=args.beams,
        spin_rate_command=rates.tolist(), spin_rate_final=[float(value) for value in spin],
        hits_final=hit.sum(axis=1).tolist(),
        nearest_final=[float(value) if np.isfinite(value) else -1.0 for value in nearest],
        hit_points_env0=len(hits_env0), geoms_hit_env0_final=seen, obstacles=[name for _, name, _, _ in OBSTACLES],
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'geoms the last scan of environment 0 hit: {seen}')
    print(f'commanded spin (rad/s) {np.round(rates, 2).tolist()}, reached {np.round(spin, 2).tolist()}')
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

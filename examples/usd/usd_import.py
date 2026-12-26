"""USD import: a rigid USDA stage as a Sim, joint limits traced back to USD, and deformable bodies from USDA.

The rigid stage is ``examples/assets/slider_pendulum.usda``: a 1 kg ball on a vertical prismatic joint
(``/Slider``, limited from 0.3 m below its start to 0.1 m above it) and a 0.5 kg paddle on a revolute joint
about Y (``/Hinge``, no limits) that pivots at the ball centre. Gravity and the 2 ms step come from the
stage's physics scene. The ball falls onto its lower limit while the paddle swings below it.

What main() does:

1. ``ns.usd.compile(path)`` gives the ``mujoco.MjModel`` of the stage. Prim paths become the names, and
   joint names carry an axis suffix (``/Slider:transZ``, ``/Hinge:rotY``). The bodies, joints and joint
   limits are printed; a limit side the stage leaves out is infinite in this model (``null`` in the summary).
2. ``ns.Sim(path, nenv, device)`` builds the batch straight from the file (``ns.usd.load`` does the same);
   there the missing limit sides become the largest float32 value. Every environment starts its paddle at
   its own angle, written into the ``qpos`` column of the hinge that ``sim.joint('/Hinge:rotY').qpos``
   names.
3. ``--steps`` steps; every 50 steps (and at the end) the ball height and the paddle angle are printed. The
   heights come from ``xpos`` after ``sim.forward()``, which brings the kinematics up to date.
4. ``ns.usd.limit_sources(sim, env)`` names the USD joint and side behind every active joint-limit row of
   an environment. Once the ball rests on its limit this is ``('/Slider:transZ', 'lower')``; before that
   (a short run) there is no active row, and the example says so.
5. Deformable inputs: two short USDA stages written below, a ``TetMesh`` (two tetrahedra) and a ``Points``
   prim (four particles in metres), read with ``ns.usd.tet_meshes`` and ``ns.usd.particles`` into plain
   arrays. Their array shapes are printed.
6. Deformable bodies from them: a new ``ns.Scene`` takes the tetrahedral layout as an FEM body
   (``add_deformable('fem', tets=layout, ...)``, placed 1 m up) and the particle sets as an SPH liquid
   (``add_deformable('sph', points=particles, ...)``, in a small box container on cpu). The FEM body has one
   material, so the stage's per-tetrahedron material ids are not used; each particle stands for a cube of
   the stage's point width. The stage's per-point velocities are not used either, so their mean is given as
   ``velocity=``. The scene is built and stepped a few steps (at most 20, of 0.1 ms) and the height of
   each body's centre is printed before and after: both fall freely in that time. On the simulator and
   trainium the SPH step keeps one environment, boundary pairs included, in one SBUF partition (212,984
   bytes), and the box walls at the 0.01 m spacing hold thousands of samples, which the build refuses there.
   So on those devices the liquid gets no container (``walls='none'``) and a domain lifted above the ground
   plane, so that the plane gives no samples either; in 2 ms the particles fall about 2 mm and meet nothing.

A rigid stage holds Cube, Sphere and Cylinder bodies, physics joints with limits and at most one physics
scene; only USDA text is read (export binary ``.usd`` / ``.usdc`` / ``.usdz`` stages as ``.usda`` first).
All three devices run the rigid stage and the two deformable bodies; the readers run on the host.

Outputs go to ``--out``: ``summary.json`` with the names, limits, heights, angles, limit sources, shapes and
the heights of the two deformable bodies.

    python examples/usd/usd_import.py
    python examples/usd/usd_import.py --device simulator --nenv 8 --steps 400
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import neuron_sim as ns
from neuron_sim import deformables as nd

DEVICES = ('cpu', 'simulator', 'trainium')
STAGE = Path(__file__).resolve().parents[1] / 'assets' / 'slider_pendulum.usda'
BALL, PADDLE = '/Ball', '/Paddle'
SLIDER, HINGE = '/Slider:transZ', '/Hinge:rotY'
EVERY = 50               # steps between two printed lines
TILT = 0.6               # start angle of the paddle in the last environment (rad); the first starts level
SOFT_DT = 1e-4           # s, time step of the deformable scene (below; the explicit limits it respects)
SOFT_STEPS = 20          # most steps of the deformable scene
# FEM: E = 2e5 Pa, density 500 kg/m^3 give a sound speed of about 23 m/s; it crosses the shortest 0.1 m edge
# in about 4 ms, far above SOFT_DT. SPH: stiffness 400 m^2/s^2 is a 20 m/s sound speed; at the 0.01 m particle
# spacing the acoustic bound 0.25 h / c is above 1e-4 s.
TET_MATERIAL = dict(youngs_modulus=2e5, poisson_ratio=0.3, density=500.0)
LIQUID = dict(rest_density=1000.0, stiffness=400.0, viscosity=0.2)
CONTAINER = ((-0.1, -0.1, 0.0), (0.12, 0.12, 0.3))   # m, the SPH box around the four particles (cpu)
DEVICE_DOMAIN = ((-0.1, -0.1, 0.1), (0.12, 0.12, 0.3))  # m, simulator and trainium: no walls, above the ground

# Two tetrahedra sharing a face; the second is authored with negative orientation, which the reader turns.
TET_STAGE = """#usda 1.0

def TetMesh "Block"
{
    point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1), (0, 0, -0.1)]
    int4[] tetVertexIndices = [(0, 1, 2, 3), (0, 1, 2, 4)]
    int[] materialIds = [0, 1]
}
"""

# Four particles 0.2 m up, falling at 1 m/s; metersPerUnit = 1 (the reader's default unit is the centimetre).
POINTS_STAGE = """#usda 1.0
(
    metersPerUnit = 1
)

def Points "Sand"
{
    point3f[] points = [(0, 0, 0.2), (0.02, 0, 0.2), (0, 0.02, 0.2), (0.02, 0.02, 0.2)]
    vector3f[] velocities = [(0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1)]
    float[] widths = [0.01, 0.01, 0.01, 0.01]
}
"""


def finite_or_none(value):
    """A float, or None for an infinite limit side (JSON has no infinity)."""
    value = float(value)
    return value if math.isfinite(value) else None


def joint_limits(model, names):
    """``{joint: [lower, upper] or None}`` of a ``mujoco.MjModel``; None for a joint without limits."""
    return {name: ([finite_or_none(low), finite_or_none(high)] if model.jnt_limited[index] else None)
            for index, (name, (low, high)) in enumerate(zip(names, model.jnt_range))}


def ball_and_angle(sim, ball, hinge):
    """Ball height ``(nenv,)`` from ``xpos`` and paddle angle ``(nenv,)`` from ``qpos``."""
    sim.forward()
    values = sim.read('xpos', 'qpos')
    return values['xpos'][:, ball, 2], values['qpos'][:, hinge]


def soft_bodies(args, layout, particles):
    """Build a scene with an FEM body from ``layout`` and an SPH liquid from ``particles``; step it a little.

    Returns ``{body: {count, centre_height_start, centre_height_end}}`` with heights ``(nenv,)`` in metres,
    and the number of steps run.
    """
    scene = ns.Scene(dt=SOFT_DT)
    scene.add_plane()
    block = scene.add_deformable('fem', tets=layout, name='block', material=nd.FemElastic(**TET_MATERIAL),
                                 pos=(0.0, 0.0, 1.0))
    stage_velocity = np.concatenate([record.velocity for record in particles]).mean(axis=0)
    # cpu: a box container; simulator and trainium: no walls and no ground samples, so the SPH tables fit
    domain, walls = (CONTAINER, 'box') if args.device == 'cpu' else (DEVICE_DOMAIN, 'none')
    sand = scene.add_deformable('sph', points=particles, name='sand', material=nd.SphLiquid(**LIQUID),
                                domain=domain, walls=walls, velocity=tuple(float(v) for v in stage_velocity))
    print(f'6. FEM body {block.name!r}: {block.count} nodes, {len(block.tets)} tetrahedra; SPH body '
          f'{sand.name!r}: {sand.count} particles, start velocity {np.round(stage_velocity, 3).tolist()} m/s')
    soft = scene.build(nenv=args.nenv, device=args.device)
    count = min(args.steps, SOFT_STEPS)
    start = {body.name: body.get_positions()[:, :, 2].mean(axis=1) for body in (block, sand)}
    soft.step(count)
    result = {'steps': count, 'dt': SOFT_DT}
    for body in (block, sand):
        end = body.get_positions()[:, :, 2].mean(axis=1)
        result[body.name] = {'count': int(body.count), 'centre_height_start': start[body.name].tolist(),
                             'centre_height_end': end.tolist()}
        print(f'   {body.name}: centre height (m) {np.round(start[body.name], 5)} -> {np.round(end, 5)} after '
              f'{count} steps')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=200, help='simulation steps (2 ms each, from the stage)')
    parser.add_argument('--out', default='usd_import_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The compiled model of the stage: names and limits.
    model = ns.usd.compile(STAGE)
    bodies = tuple(model.body(index).name for index in range(model.nbody))
    joints = tuple(model.joint(index).name for index in range(model.njnt))
    limits = joint_limits(model, joints)
    print(f'1. bodies {bodies}; joints {joints}; time step {model.opt.timestep:g} s')
    for name, limit in limits.items():
        print(f'   {name}: limits {limit if limit else "none"}')

    # 2. The batch straight from the file; every environment starts its paddle at its own angle.
    sim = ns.Sim(STAGE, nenv=args.nenv, device=args.device)
    print(sim)
    ball = sim.names('body').index(BALL)
    slider = sim.joint(SLIDER).qpos[0]       # the qpos column of each one-coordinate joint
    hinge = sim.joint(HINGE).qpos[0]
    start = sim.read('qpos')['qpos']
    start[:, hinge] = np.linspace(0.0, TILT, args.nenv) if args.nenv > 1 else 0.0
    sim.write(qpos=start)

    # 3. Step and print the ball height and the paddle angle.
    heights, angles, at = [], [], []
    done = 0
    while done < args.steps:
        count = min(EVERY, args.steps - done)
        sim.step(count)
        done += count
        height, angle = ball_and_angle(sim, ball, hinge)
        heights.append(height.tolist())
        angles.append(angle.tolist())
        at.append(done)
        print(f'3. step {done:4d}: ball height (m) {np.round(height, 3)}  paddle angle (deg) '
              f'{np.round(np.degrees(angle), 1)}')
    slide = sim.read('qpos')['qpos'][:, slider]

    # 4. The USD joint and side behind every active limit row.
    sources = []
    for env in range(args.nenv):
        found = ns.usd.limit_sources(sim, env)
        rows = [{'row': row, 'joint': source.name, 'side': source.side} for row, source in sorted(found.by_row.items())]
        sources.append(rows)
        if rows:
            print(f'4. env {env}: active limit rows ' + ', '.join(f'{row["row"]}: {row["joint"]} {row["side"]}'
                                                                   for row in rows))
        else:
            print(f'4. env {env}: no active limit row (the ball has not reached a limit; run more steps)')
    paths = sorted(ns.usd.limit_sources(sim, 0).by_path)

    # 5. Deformable inputs from USDA text: plain arrays.
    layout = ns.usd.tet_meshes(TET_STAGE)
    particles = ns.usd.particles(POINTS_STAGE)
    tets = {'points': list(layout.points.shape), 'tets': list(layout.tets.shape),
            'boundary_faces': list(layout.faces.shape), 'material_ids': layout.material_ids.tolist()}
    print(f'5. TetMesh: points {layout.points.shape}, tets {layout.tets.shape}, boundary faces '
          f'{layout.faces.shape}, materials {layout.material_ids.tolist()}')
    points = []
    for record in particles:
        widths = None if record.widths is None else list(np.shape(record.widths))
        points.append({'path': record.path, 'position': list(record.position.shape),
                       'velocity': list(record.velocity.shape), 'widths': widths})
        print(f'   Points {record.path}: position {record.position.shape}, velocity {record.velocity.shape}, '
              f'widths {widths}')

    # 6. The two USDA inputs as deformable bodies of one scene, stepped a few steps.
    soft = soft_bodies(args, layout, particles)

    summary = dict(
        example='usd/usd_import.py', device=args.device, nenv=args.nenv, steps=args.steps,
        bodies=list(bodies), joints=list(joints), limits=limits, timestep=sim.timestep,
        printed_at_steps=at, ball_height=heights, paddle_angle=angles, final_slider_position=slide.tolist(),
        limit_sources=sources, usd_joint_paths=paths, tet_mesh=tets, particles=points, deformables=soft,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

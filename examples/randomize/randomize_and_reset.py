"""Randomization and reset policies: per-environment masses, friction and start poses.

The scene: a ground plane, two free 0.1 m boxes of 1 kg (``box0``, ``box1``) and a lever on a hinge
(``lever``, a rod that swings about the y axis), built twice:

- Sim A with ``ns.rigid.Options(body_override=True)``, which gives every environment its own body mass,
  centre of mass and inertia tables, for the host functions of ``ns.randomize``;
- Sim B with the step switch ``ns.randomize.Options(mass=..., friction=..., seed=...)``, which draws masses
  and contact friction on the host when it is attached and again on every reset; the step program installs
  them.

The two cannot share one Sim: both replace the centre-of-mass pass, so ``attach`` refuses the pair.

What main() does:

1. Host draws on Sim A: ``ns.randomize.mass(sim, (0.8, 1.2), seed=7)`` scales every body mass per
   environment, and ``ns.randomize.payload(sim, 'box1', ...)`` mounts a point mass on top of ``box1`` (a
   different payload per environment; it replaces the mass draw of that body). The masses are read back
   with ``sim.solver('rigid').read('body_mass')`` and printed. ``ns.randomize.material(sim, friction=...)``
   draws per-environment contact material tables and returns them without changing the Sim. The step reads
   per-environment material only with ``ns.randomize.Options`` attached, which Sim A cannot carry, so the
   tables are installed on Sim B in part 2. The written masses persist through ``sim.reset``. Then
   ``--steps`` steps.
2. The step switch on Sim B: every row draws episode 0 when it is attached.
   ``ns.randomize.apply_material(sim, tables)`` then installs the tables drawn in part 1 on every row
   (they also become what a reset restores, unless the Options draw anew on reset, as these do).
   ``sim.reset(ids)`` on the even rows draws a new episode for them, over the installed tables; the odd
   rows keep them. ``sim.solver('randomize').read('body_mass', 'geom_friction', 'episodes')`` shows the
   values at each stage. Then ``--steps`` steps.
3. Reset policies on Sim B: ``sim.reset(ids, policy=ns.reset.Chain(ns.reset.FreeBody(...),
   ns.reset.JointUniform(...)))`` moves and turns the boxes and swings the lever by a random amount per
   environment and reset; then a custom policy, a plain function ``policy(sim, env_ids, start, episodes)``
   that returns new ``qpos``, lifts the boxes by an amount that depends on how often the row was reset; it
   finds the height column of each box's free joint with ``sim.joint(name).qpos``.
   The start poses are printed, then ``--steps`` steps run after each reset. These resets also draw new
   masses and friction, because the switch redraws on every reset.

Every draw is addressed by (seed, environment row, episode), so the same seed gives the same numbers on
every device. The draws run on the host and the switch runs inside the step, on all three devices.

Outputs go to ``--out``: ``summary.json`` with the masses, friction values, start poses and final poses.

    python examples/randomize/randomize_and_reset.py
    python examples/randomize/randomize_and_reset.py --device simulator --nenv 8 --steps 400
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
BOXES = ('box0', 'box1')
BOX = 0.1                # box edge (m)
PAYLOAD = (0.1, 0.5)     # payload mass on box1 (kg), from the first to the last environment

# A 0.25 m rod hinged about the y axis 0.3 m above the floor; it swings clear of the floor and the boxes.
LEVER = """<mujoco model="lever">
  <worldbody>
    <body name="arm" pos="0 0 0.3">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.02" mass="0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


def build(option, nenv, device):
    """The scene with one topic Options attached at build; return the Sim."""
    scene = ns.Scene()
    scene.add_plane()
    for index, name in enumerate(BOXES):
        scene.add_box((BOX, BOX, BOX), name=name, pos=(-0.3 + 0.3 * index, 0.0, BOX / 2 + 0.01), mass=1.0)
    scene.add_robot(LEVER, name='lever', pos=(0.6, 0.0, 0.0))
    scene.add_options(option)
    return scene.build(nenv=nenv, device=device)


def ramp(nenv, low, high):
    """``nenv`` values from ``low`` to ``high`` (just ``low`` for one environment)."""
    return np.linspace(low, high, nenv) if nenv > 1 else np.full(1, low)


def poses(sim):
    """Box positions ``{name: (nenv, 3)}`` and the lever angle ``(nenv,)`` as lists."""
    result = {name: sim.entity(name).get_pos().tolist() for name in BOXES}
    result['lever_angle'] = sim.entity('lever').get_dofs_position()[:, 0].tolist()
    return result


def raise_boxes(sim, env_ids, start, episodes):
    """A custom reset policy: lift both boxes by 2 cm per earlier reset of the row, counted modulo 5 (0 to 8 cm)."""
    qpos = start['qpos'].copy()
    lift = (0.02 * (episodes % 5)).astype(qpos.dtype)
    for name in BOXES:
        height = sim.joint(name).qpos[2]          # the box's free joint: x, y, z, then the quaternion
        qpos[:, height] += lift
    return {'qpos': qpos}


def host_draws(args):
    """Part 1: host functions on a Sim with per-environment body tables."""
    # 1. Per-environment body tables written by the host functions; material tables drawn for part 2.
    sim = build(ns.rigid.Options(body_override=True), args.nenv, args.device)
    bodies = sim.names('body')
    ns.randomize.mass(sim, (0.8, 1.2), seed=7)
    ns.randomize.payload(sim, 'box1', ramp(sim.nenv, *PAYLOAD), pos=(0.0, 0.0, BOX / 2))
    masses = sim.solver('rigid').read('body_mass')['body_mass']
    for index, name in enumerate(bodies[1:], start=1):
        print(f'   mass of {name:<10} per environment (kg): {np.round(masses[:, index], 3)}')
    material = ns.randomize.material(sim, friction=(-0.2, 0.2), seed=7)
    geom = sim.names('geom').index('box0')
    friction = material['geom_friction'][:, geom, 0]
    print(f'   drawn sliding friction of box0 (installed on Sim B in part 2): {np.round(friction, 3)}')
    sim.reset()
    kept = sim.solver('rigid').read('body_mass')['body_mass']
    sim.step(args.steps)
    return {
        'bodies': list(bodies), 'body_mass': masses.tolist(),
        'body_mass_after_reset': kept.tolist(), 'drawn_friction_box0': friction.tolist(),
        'final': poses(sim),
    }, material


def step_switch(args, material):
    """Parts 2 and 3: the randomization switch with the tables of part 1 installed, then reset policies."""
    sim = build(ns.randomize.Options(mass=(0.8, 1.2), friction=(-0.2, 0.2), seed=3), args.nenv, args.device)
    handle = sim.solver('randomize')
    box0 = sim.names('body').index('box0')
    geom = sim.names('geom').index('box0')

    def show(when):
        values = handle.read('body_mass', 'geom_friction', 'episodes')
        print(f'   {when}: episodes {values["episodes"].tolist()}; box0 mass '
              f'{np.round(values["body_mass"][:, box0], 3)}; box0 friction '
              f'{np.round(values["geom_friction"][:, geom, 0], 3)}')
        return {'episodes': values['episodes'].tolist(), 'box0_mass': values['body_mass'][:, box0].tolist(),
                'box0_friction': values['geom_friction'][:, geom, 0].tolist()}

    # 2. Every row starts at episode 0; the host-drawn tables replace its material; resetting the even rows
    #    draws new values for them only.
    switch = {'attached': show('attached')}
    ns.randomize.apply_material(sim, material)
    switch['after_apply_material'] = show('after apply_material')
    even = np.arange(0, sim.nenv, 2)
    sim.reset(even)
    switch['after_reset_of_even_rows'] = show('after reset of the even rows')
    sim.step(args.steps)
    switch['final'] = poses(sim)

    # 3. Reset policies: a chain of library policies, then a custom function.
    print('3. reset policies')
    every = np.arange(sim.nenv)
    chain = ns.reset.Chain(
        ns.reset.FreeBody(pos=(0.05, 0.05, 0.0), rot=(0.0, 0.0, 0.5), seed=11),   # every free joint
        ns.reset.JointUniform(pos=0.3, seed=12),                                     # every hinge and slide
    )
    policies = {}
    for label, policy in (('chain', chain), ('raise_boxes', raise_boxes)):
        sim.reset(every, policy=policy)
        start = poses(sim)
        print(f'   {label}: box0 start x {np.round(np.asarray(start["box0"])[:, 0], 3)}, box1 start z '
              f'{np.round(np.asarray(start["box1"])[:, 2], 3)}, lever start angle '
              f'{np.round(start["lever_angle"], 3)}')
        sim.step(args.steps)
        policies[label] = {'start': start, 'final': poses(sim)}
    switch['episodes_after_policies'] = show('after the policy resets')['episodes']
    return switch, policies


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=4, help='number of environments')
    parser.add_argument('--steps', type=int, default=200, help='simulation steps after each reset (2 ms each)')
    parser.add_argument('--out', default='randomize_and_reset_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print('1. host draws on a Sim with per-environment body tables')
    host, material = host_draws(args)
    print('2. the randomization switch, drawn on the host at attach and on every reset, installed by the step')
    switch, policies = step_switch(args, material)

    summary = dict(
        example='randomize/randomize_and_reset.py', device=args.device, nenv=args.nenv, steps=args.steps,
        host=host, switch=switch, policies=policies,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

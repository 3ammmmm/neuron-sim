"""Tutorial 2: parallel environments and a reinforcement-learning loop with GymBatch, built from a Scene.

A six-joint arm moves its hand to a target. The environments of one batch are the population of an
evolution-strategies learner: each runs the same task with its own perturbed copy of the policy, and the
returns of the whole batch make one update.

1. Scene: a ground plane (the arm does not touch it) and the arm of ``examples/assets/arm6.xml`` with a
   fixed base and one position servo per joint (``kp=20``, ``kv=2``).
2. ``ns.GymBatch`` builds the scene for ``--nenv`` environments on ``--device``. The action is a batch of
   joint targets handed to ``arm.control_dofs_position``; the observation is joint positions, joint
   velocities and the target; the reward is minus the distance from the arm's ``hand_tip`` site (a point
   2 cm beyond the hand) to the target, read with ``arm.get_sites_pos('hand_tip')``.
3. Policy: joint targets ``q = W @ [target, 1]`` with ``W`` of shape ``(6, 4)``. Environment ``e`` uses
   ``theta + sigma * eps_e``; the noise comes in mirrored pairs (``eps`` and ``-eps``).
4. For ``--iterations`` rounds: draw a target, reset the batch, run one episode of ``--steps`` steps, sum
   the rewards per environment and move ``theta`` towards the better perturbations. Print the mean and best
   return.
5. Run the learned ``theta`` without noise once, close the batch and write ``summary.json``: the return
   curve and the final distance from the hand tip to the target.

The update is plain NumPy. Any learner can take the ``(nenv, obs)`` arrays that ``reset`` and ``step``
return instead.

Run it:

    python examples/tutorials/02_parallel_rl.py
    python examples/tutorials/02_parallel_rl.py --device simulator --nenv 16 --iterations 10
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ARM6 = Path(__file__).resolve().parents[1] / 'assets' / 'arm6.xml'
START = np.array([0.0, 0.4, 0.9, 0.0, 0.6, 0.0])   # a bent arm reaching forward; straight up the hand cannot aim
SIGMA = 0.1     # noise scale of the perturbed policies (rad per unit of input)
LEARNING_RATE = 0.05


def draw_target(rng):
    """A hand target in front of the arm: 0.3 to 0.45 m out, within 0.5 rad of the x axis, 0.4 to 0.6 m up."""
    angle, radius, height = rng.uniform(-0.5, 0.5), rng.uniform(0.3, 0.45), rng.uniform(0.4, 0.6)
    return np.array([radius * np.cos(angle), radius * np.sin(angle), height])


def run_episode(env, weights, target, new_target):
    """Reset the batch, run one episode with one weight matrix per environment and return the summed rewards."""
    target[:] = new_target                     # the callbacks read this array
    obs, _ = env.reset()
    total = np.zeros(env.nenv)
    truncated = np.zeros(env.nenv, dtype=bool)
    while not truncated.all():
        features = np.concatenate([obs[:, -3:], np.ones((env.nenv, 1))], axis=1)   # [target, 1] per env
        action = np.einsum('eij,ej->ei', weights, features)
        obs, reward, _, truncated, _ = env.step(action)
        total += reward
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=8, help='number of environments (the population size)')
    parser.add_argument('--steps', type=int, default=100, help='simulation steps per episode (0.002 s each)')
    parser.add_argument('--iterations', type=int, default=4, help='learning rounds, one episode each')
    parser.add_argument('--out', default='02_parallel_rl_out', help='folder for summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # 1. Scene: plane and arm with position servos on all six joints.
    scene = ns.Scene(dt=0.002)
    scene.add_plane()
    arm = scene.add_robot(ARM6, name='arm', fixed_base=True, kp=20.0, kv=2.0)

    # 2. The batch. Callbacks get the fields read after every reset and step. The reward reads the hand tip
    #    from the arm itself; site positions are from the start of the step, one step behind qpos, which is
    #    close enough for a reward.
    target = np.zeros(3)

    def observe(state):
        goal = np.broadcast_to(target, (state['qpos'].shape[0], 3))
        return np.concatenate([state['qpos'], state['qvel'], goal], axis=1)

    def reward(state):
        return -np.linalg.norm(arm.get_sites_pos('hand_tip')[:, 0] - target, axis=1)

    env = ns.GymBatch(scene, nenv=args.nenv, device=args.device, fields=('qpos', 'qvel'),
                      observation=observe, reward=reward, max_episode_steps=args.steps,
                      action=arm.control_dofs_position, action_width=lambda: arm.n_dofs, seed=0, reset_noise=0.02)
    print(env)                                 # the scene is built now
    print('sites of the arm:', arm.sites)
    print('action space', env.action_space.shape, 'observation space', env.observation_space.shape)

    # 3. Policy parameters: zero gains on the target, the bent start pose as the constant term.
    theta = np.zeros((arm.n_dofs, 4))
    theta[:, 3] = START

    # 4. Evolution strategies: one perturbed policy per environment, one update per episode.
    curve = []
    for iteration in range(args.iterations):
        half = rng.standard_normal(((args.nenv + 1) // 2, *theta.shape))
        eps = np.concatenate([half, -half])[:args.nenv]
        returns = run_episode(env, theta + SIGMA * eps, target, draw_target(rng))
        if args.nenv > 1:                      # centred ranks in [-0.5, 0.5]; one environment cannot rank
            ranks = np.argsort(np.argsort(returns)) / (args.nenv - 1) - 0.5
            theta += LEARNING_RATE / (args.nenv * SIGMA) * np.einsum('e,eij->ij', ranks, eps)
        curve.append({'iteration': iteration, 'mean_return': float(returns.mean()),
                      'best_return': float(returns.max())})
        print(f'iteration {iteration}: mean return {returns.mean():8.3f}  best {returns.max():8.3f}')

    # 5. The learned policy without noise, on a new target.
    final_target = draw_target(rng)
    returns = run_episode(env, np.broadcast_to(theta, (args.nenv, *theta.shape)), target, final_target)
    distance = np.linalg.norm(arm.get_sites_pos('hand_tip')[:, 0] - final_target, axis=1)
    print(f'learned policy: return {returns.mean():.3f}, final hand tip distance (m) {np.round(distance, 3)}')
    env.close()

    summary = dict(
        example='tutorials/02_parallel_rl.py', device=args.device, nenv=args.nenv, steps=args.steps,
        iterations=args.iterations, sigma=SIGMA, learning_rate=LEARNING_RATE, curve=curve,
        final_target=final_target.tolist(), final_return=float(returns.mean()),
        final_distance=distance.tolist(), theta=theta.tolist(),
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {out.resolve()}')


if __name__ == '__main__':
    main()

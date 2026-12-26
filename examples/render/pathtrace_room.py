"""Path trace a small room in a batch of environments and write one PNG per environment and camera.

The scene is ``examples/assets/pathtrace_room.xml``: a closed room with a red and a green wall, a glass
sphere, a metal sphere, an octahedron and a free ball. The ceiling panel becomes a bright emitter, one
sphere becomes glass and one becomes metal, through ``ns.render.PathMaterial`` overrides keyed by the
material names of the file. ``ns.render.Options(pathtrace=...)`` keeps these settings with the Sim;
``sim.query("pathtrace")`` renders every camera of every environment from the current poses.

What main() does:

1. Load the room with the path tracing settings (``--spp`` samples per pixel, ``--bounces`` scattering
   events per path).
2. Place the free ball somewhere else in each environment and run ``--steps`` simulation steps, so the
   ball falls for a moment before the picture is taken.
3. Compute the kinematics of the current state (``sim.forward``) and path trace every camera.
4. Write ``env<e>_cam<c>.png`` (8-bit sRGB) and print the mean linear radiance of each environment and
   camera; write ``summary.json``.

What runs where:

- cpu: every stage of the path tracer is its NumPy implementation, on the host.
- simulator: every stage runs as its NKI kernel in the NKI simulator. Without ``--resident`` the host gathers
  the live paths between stages; with ``--resident`` the path state and the film stay in the kernels' buffers
  for every bounce and sample, and only the finished images come back.
- trainium: the same kernels run on a NeuronCore, with or without ``--resident``. This needs a Trainium
  machine with the Neuron toolchain.

The checker texture of the room is 32 x 32 texels, small enough for the kernels to hold in each lane. The
noise falls with more samples per pixel: ``--spp 64 --bounces 4`` gives a clean picture.
``render/pathtrace_materials.py`` shows the other path tracer settings: more materials, a sun, a sky,
denoising, extra image passes and frames made inside the step loop.

    python examples/render/pathtrace_room.py
    python examples/render/pathtrace_room.py --device simulator --resident --spp 16 --bounces 4 --nenv 4
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'pathtrace_room.xml'


def ball_positions(nenv):
    """A different position of the free ball for each environment, inside the room."""
    phase = np.linspace(0.0, 2.0 * np.pi, nenv, endpoint=False)
    return np.stack([0.55 * np.cos(phase), -0.25 + 0.2 * np.sin(phase),
                     np.linspace(0.3, 1.2, nenv)], axis=-1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=2, help='number of environments')
    parser.add_argument('--steps', type=int, default=10, help='simulation steps run before the render')
    parser.add_argument('--spp', type=int, default=4, help='samples per pixel')
    parser.add_argument('--bounces', type=int, default=2, help='most scattering events per path')
    parser.add_argument('--resident', action='store_true',
                        help='keep the path state on the device for the whole render (simulator, trainium)')
    parser.add_argument('--out', default='pathtrace_room_out', help='folder for the PNG files and summary.json')
    args = parser.parse_args(argv)
    if args.nenv < 1 or args.steps < 1:
        parser.error('--nenv and --steps must be at least 1')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The room, with the path tracing settings kept by the Sim.
    settings = ns.render.PathTrace(spp=args.spp, bounces=args.bounces, resident=args.resident, materials={
        'light': ns.render.PathMaterial.emitter((12.0, 12.0, 10.0)),
        'glass': ns.render.PathMaterial.glass(1.5),
        'metal': ns.render.PathMaterial.metal((0.9, 0.8, 0.6), 0.25),
    })
    sim = ns.Sim(str(ASSET), nenv=args.nenv, device=args.device,
                 options=(ns.render.Options(pathtrace=settings),))

    # 2. One ball position per environment (the free joint comes first in qpos), then a few steps of fall.
    qpos = sim.read('qpos')['qpos']                       # (nenv, nq)
    qpos[:, :3] = ball_positions(args.nenv).astype(qpos.dtype)
    sim.write(qpos=qpos)
    sim.step(args.steps)

    # 3. World poses of the current state, then the path traced images of every camera.
    sim.forward()
    images = sim.query('pathtrace')                       # 'linear' float32 and 'srgb' uint8
    srgb = images['srgb']                                 # (nenv, ncam, H, W, 3)
    linear = np.asarray(images['linear'], dtype=np.float64)

    # 4. One PNG per environment and camera, and the mean linear radiance of each.
    radiance = linear.mean(axis=(2, 3, 4))                # (nenv, ncam)
    for env in range(srgb.shape[0]):
        for cam in range(srgb.shape[1]):
            ns.write_png(out / f'env{env}_cam{cam}.png', srgb[env, cam])
        print(f'environment {env}: mean linear radiance per camera',
              ' '.join(f'{value:.4f}' for value in radiance[env]))
    summary = dict(
        example='render/pathtrace_room.py', device=args.device, nenv=args.nenv, steps=args.steps,
        spp=args.spp, bounces=args.bounces, resident=args.resident, cameras=list(sim.names('camera')),
        image_shape=list(srgb.shape[2:]), ball_height=[float(value) for value in sim.read('qpos')['qpos'][:, 2]],
        mean_linear_radiance=radiance.tolist(),
        images=[f'env{env}_cam{cam}.png' for env in range(srgb.shape[0]) for cam in range(srgb.shape[1])],
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {srgb.shape[0] * srgb.shape[1]} images to {out.resolve()}')


if __name__ == '__main__':
    main()

"""Path trace a materials scene inside the step loop, with a sun, a sky, a denoiser and extra image passes.

The scene is ``examples/assets/pathtrace_materials.xml``: a row of diffuse, rough metal, polished metal,
glass and frosted glass spheres, a wall with a normal map, a screen with cutout holes, an emissive panel and
a free ball that falls while the simulation steps. ``ns.render.PathMaterial`` overrides keyed by the
material names give each sphere its material. ``ns.render.PathLight.sun`` adds a soft sun and
``ns.render.PathEnvironment`` a sky image; the model has no light of its own.

What main() does:

1. Load the scene with ``ns.render.PathTrace(every=--every)`` in ``ns.render.Options``: the step loop path
   traces every camera of every environment after every ``--every``-th step and keeps the frame.
2. Start the ball somewhere else in each environment and run ``--steps`` steps.
3. Read the last frame the step loop made with ``sim.query('pathtrace', latest=True)``. It holds the beauty
   image (linear radiance, and sRGB bytes with a filmic tone curve), the albedo, the world normal, the
   depth, the geom ids and, with ``--denoise``, the denoised image (``ns.render.Denoise``). Write
   ``env<e>_cam<c>_<image>.png`` for the beauty, albedo, normal and depth images (and the denoised one).
4. Ask the camera handle for the depth and geom ids, ``sim.camera(name).render(mode='pathtrace')``. When the
   last step made a frame it is returned as is; otherwise the camera renders the current state (with the
   default ``--steps 4 --every 2`` the last step made one).
5. Write ``summary.json``.

What runs where:

- cpu: every stage of the path tracer is its NumPy implementation, on the host.
- simulator: every stage runs as its NKI kernel in the NKI simulator. Without ``--resident`` the host gathers
  the live paths between stages; with ``--resident`` the path state and the film stay in the kernels' buffers
  for every bounce and sample, and only the finished images come back.
- trainium: the same kernels run on a NeuronCore, with or without ``--resident``. This needs a Trainium
  machine with the Neuron toolchain.

The textures of the scene are 32 x 32 texels, small enough for the kernels to hold in each lane. A model with
larger textures runs on cpu, or needs smaller texture images: the kernels raise ``CapacityError`` when the
textures do not fit.

    python examples/render/pathtrace_materials.py
    python examples/render/pathtrace_materials.py --spp 32 --bounces 4 --denoise
    python examples/render/pathtrace_materials.py --device simulator --resident --spp 4
"""

import argparse
import json
from pathlib import Path

import numpy as np

import neuron_sim as ns

DEVICES = ('cpu', 'simulator', 'trainium')
ASSET = Path(__file__).resolve().parents[1] / 'assets' / 'pathtrace_materials.xml'
OUTPUTS = ('linear', 'srgb', 'albedo', 'normal', 'depth', 'segmentation')


def sky(height=32, width=64):
    """An equirectangular sky in linear radiance: blue at the top, bright at the horizon, dim ground below."""
    z = np.cos(np.pi * (np.arange(height) + 0.5) / height)[:, None, None]    # row 0 looks straight up
    up = np.clip(z, 0.0, 1.0) ** 0.5
    air = (1 - up) * np.array([1.0, 0.95, 0.9]) + up * np.array([0.25, 0.45, 1.0])
    pixels = np.where(z > 0, air, np.array([0.3, 0.27, 0.24]))
    return ns.render.PathImage(np.broadcast_to(pixels, (height, width, 3)).astype(np.float32))


def materials():
    """The PathMaterial overrides of the scene, keyed by the material names of the file."""
    material = ns.render.PathMaterial
    return {
        'diffuse': material.diffuse((0.8, 0.25, 0.2)),
        'rough_metal': material.metal((0.95, 0.75, 0.45), 0.45),
        'polished_metal': material.metal((0.95, 0.95, 0.95), 0.03),
        'glass': material.glass(1.5),
        'frosted_glass': material.glass(1.5, (0.85, 0.95, 1.0), roughness=0.35),
        'wall': material(normal_texture='bumps', roughness=0.6),
        'screen': material.cutout('holes', 0.5),
        'lamp': material.emitter((8.0, 6.5, 4.5)),
    }


def ball_positions(nenv):
    """A different start of the free ball for each environment, above the row of spheres."""
    phase = np.linspace(0.0, 2.0 * np.pi, nenv, endpoint=False)
    return np.stack([1.6 * np.cos(phase), -1.0 + 0.2 * np.sin(phase), np.linspace(0.6, 1.2, nenv)], axis=-1)


def display(values):
    """A float image in [0, 1] as display bytes (gamma 2.2)."""
    return (np.clip(values, 0.0, 1.0) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def depth_bytes(depth):
    """Depth as a grayscale image: near is bright, far is dark, pixels that hit nothing are black."""
    hit = depth >= 0
    if not hit.any():
        return np.zeros(depth.shape, dtype=np.uint8)
    near, far = depth[hit].min(), depth[hit].max()
    level = 1 - (depth - near) / max(far - near, 1e-6)
    return np.where(hit, 40 + 215 * level, 0).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--device', default=DEVICES[0], choices=DEVICES)
    parser.add_argument('--nenv', type=int, default=2, help='number of environments')
    parser.add_argument('--steps', type=int, default=4, help='simulation steps; at least --every')
    parser.add_argument('--every', type=int, default=2, help='the step loop makes a frame after every N-th step')
    parser.add_argument('--spp', type=int, default=4, help='samples per pixel')
    parser.add_argument('--bounces', type=int, default=2, help='most scattering events per path')
    parser.add_argument('--resident', action='store_true',
                        help='keep the path state on the device for the whole render (simulator, trainium)')
    parser.add_argument('--denoise', action='store_true', help='also write a denoised image')
    parser.add_argument('--out', default='pathtrace_materials_out', help='folder for the PNG files and summary.json')
    args = parser.parse_args(argv)
    if args.every < 1:
        parser.error('--every must be at least 1')
    if args.steps < args.every:
        parser.error(f'--steps ({args.steps}) must be at least --every ({args.every}) to make a frame')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. The scene, with a frame made inside the step loop after every --every steps.
    denoise = ns.render.Denoise() if args.denoise else None
    settings = ns.render.PathTrace(
        spp=args.spp, bounces=args.bounces, materials=materials(),
        lights=(ns.render.PathLight.sun(direction=(-0.3, 0.5, -0.8), irradiance=(3.0, 2.8, 2.5), angle=2.0),),
        environment=ns.render.PathEnvironment(image=sky(), strength=0.8),
        outputs=OUTPUTS + (('denoised', 'denoised_srgb') if denoise else ()), denoise=denoise,
        tonemap='filmic', every=args.every, resident=args.resident)
    sim = ns.Sim(str(ASSET), nenv=args.nenv, device=args.device,
                 options=(ns.render.Options(pathtrace=settings),))

    # 2. One ball start per environment (the free joint comes first in qpos), then the steps.
    qpos = sim.read('qpos')['qpos']                       # (nenv, nq)
    qpos[:, :3] = ball_positions(args.nenv).astype(qpos.dtype)
    sim.write(qpos=qpos)
    sim.step(args.steps)

    # 3. The last frame of the step loop: every output of the settings, for every environment and camera.
    frame = sim.query('pathtrace', latest=True)
    images = []
    for env in range(args.nenv):
        for cam in range(frame['srgb'].shape[1]):
            passes = {'beauty': frame['srgb'][env, cam], 'albedo': display(frame['albedo'][env, cam]),
                      'normal': (np.clip(frame['normal'][env, cam], -1, 1) * 127.5 + 127.5).astype(np.uint8),
                      'depth': depth_bytes(frame['depth'][env, cam])}
            if denoise:
                passes['denoised'] = frame['denoised_srgb'][env, cam]
            for name, image in passes.items():
                ns.write_png(out / f'env{env}_cam{cam}_{name}.png', image)
                images.append(f'env{env}_cam{cam}_{name}.png')
    radiance = np.asarray(frame['linear'], dtype=np.float64).mean(axis=(2, 3, 4))   # (nenv, ncam)
    for env in range(args.nenv):
        print(f'environment {env}: mean linear radiance per camera', ' '.join(f'{v:.4f}' for v in radiance[env]))

    # 4. The camera handle: the stored frame when the last step made one, else a render of the current state.
    camera = sim.cameras()[0]
    view = sim.camera(camera).render(rgb=False, depth=True, segmentation=True, mode='pathtrace')
    geoms_seen, nearest = [], []
    for env in range(args.nenv):
        seen = np.unique(view['segmentation'][env])
        hit = view['depth'][env] >= 0
        geoms_seen.append(int((seen >= 0).sum()))
        nearest.append(float(view['depth'][env][hit].min()) if hit.any() else -1.0)
        print(f'camera {camera!r}, environment {env}: {geoms_seen[-1]} geoms seen, nearest hit {nearest[-1]:.3f}')

    # 5. Summary.
    summary = dict(
        example='render/pathtrace_materials.py', device=args.device, nenv=args.nenv, steps=args.steps,
        every=args.every, frame_step=int(frame['step']), spp=args.spp,
        bounces=args.bounces, resident=args.resident, denoise=args.denoise, cameras=list(sim.cameras()),
        image_shape=list(frame['srgb'].shape[2:]), mean_linear_radiance=radiance.tolist(),
        geoms_seen=geoms_seen, nearest_hit=nearest, images=images,
    )
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'wrote {len(images)} images to {out.resolve()}')


if __name__ == '__main__':
    main()

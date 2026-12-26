# Tutorial 2: Look at a simulation

**Goal:** draw camera images of every environment, save them as PNG files and record a video from a
moving camera.

What you will learn:

- how to add cameras to a scene, and why they all share one resolution;
- how one `render` call gives rgb, depth and segmentation images for every environment;
- how to save images with `ns.write_png` and videos with `ns.VideoWriter` or a camera recording;
- how to move a camera while the simulation runs;
- how to get a second opinion from `ns.preview`.

The program runs on the reference device (`device="cpu"`), which needs only the base install. Rendering runs
on the Sim's own device, so `"simulator"` and `"trainium"` work too (see [Devices](../devices.md)).

## The full program

Save it as `visualize.py` and run `python visualize.py`. It writes everything into the folder
`visualize_out/`.

```python
from pathlib import Path

import numpy as np

import neuron_sim as ns

NENV = 4                    # environments
STEPS = 60                  # simulation steps, one video frame each
LOOKAT = (0.0, 0.0, 0.2)    # the point both cameras look at, m

out = Path("visualize_out")
out.mkdir(exist_ok=True)

# 1. A scene: a plane, a light, three bodies in the air and two cameras.
scene = ns.Scene(dt=0.005)
scene.add_plane(rgba=(0.85, 0.85, 0.8, 1.0))
scene.add_light("sun", direction=(0.4, 0.3, -1.0))
scene.add_box((0.2, 0.2, 0.2), name="box", pos=(-0.3, 0.35, 0.35), rgba=(0.8, 0.3, 0.2, 1.0))
sphere = scene.add_sphere(0.1, name="sphere", pos=(0.2, 0.0, 0.5), rgba=(0.2, 0.5, 0.9, 1.0))
scene.add_capsule(0.06, 0.2, name="capsule", pos=(-0.3, -0.35, 0.5), rgba=(0.3, 0.8, 0.3, 1.0))
front = scene.add_camera("front", pos=(1.5, 0.0, 0.8), lookat=LOOKAT, resolution=(128, 96))
orbit = scene.add_camera("orbit", pos=(1.8, 0.0, 0.9), lookat=LOOKAT)    # takes 128 x 96 too

# 2. Build, then move the sphere sideways by a different amount in each environment.
sim = scene.build(nenv=NENV, device="cpu")
start = np.tile((0.2, 0.0, 0.5), (NENV, 1))
start[:, 1] += np.linspace(-0.3, 0.3, NENV)
sphere.set_pos(start, zero_velocity=True)

# 3. Every image of the front camera, for every environment, in one call.
images = front.render(rgb=True, depth=True, segmentation=True, refresh=True)
rgb, depth, seg = images["rgb"], images["depth"], images["segmentation"]
print(rgb.shape, depth.shape, seg.shape)       # (4, 96, 128, 3) (4, 96, 128) (4, 96, 128)

for env in range(NENV):
    ns.write_png(out / f"rgb_env{env}.png", rgb[env])

near, far = 1.0, 3.0                           # m: white at 1 m, dark gray at 3 m and beyond
d = np.clip(depth[0], near, far)
gray = 55 + 200 * (far - d) / (far - near)
gray = np.where(depth[0] > 0, gray, 0).astype(np.uint8)    # depth is -1 where nothing is hit: black
ns.write_png(out / "depth_env0.png", gray)

palette = np.array([(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200)], dtype=np.uint8)
colours = palette[np.maximum(seg[0], 0) % len(palette)]
colours[seg[0] < 0] = 0                        # nothing hit: black
ns.write_png(out / "seg_env0.png", colours)
geoms = sim.names("geom")
print("geoms seen in env 0:", sorted({geoms[g] for g in np.unique(seg[0]) if g >= 0}))

# 4. A video of environment 0 from the orbit camera, which circles the bodies while they fall.
orbit.start_recording(env=0)
for step in range(STEPS):
    angle = 2.0 * np.pi * step / STEPS
    orbit.set_pose(pos=(1.8 * np.cos(angle), 1.8 * np.sin(angle), 0.9), lookat=LOOKAT)
    sim.step()
    orbit.render(env_ids=[0], refresh=True)    # each render adds one frame
video = orbit.stop_recording(out / "orbit.mp4", fps=30)
print("wrote", video)

# 5. A video of every environment side by side, written frame by frame.
with ns.VideoWriter(out / "front_all.mp4", fps=30) as writer:
    for _ in range(STEPS):
        sim.step()
        frames = front.render(refresh=True)["rgb"]           # (4, 96, 128, 3)
        writer.add(np.concatenate(list(frames), axis=1))    # (96, 512, 3)
print("wrote", writer.path)

# 6. MuJoCo's own picture of environment 0, as a cross-check. Needs OpenGL.
ns.write_png(out / "preview_env0.png", ns.preview(sim, env=0, camera="front", width=320, height=240))
```

<!-- figure: the four files visualize_out/rgb_env0.png .. rgb_env3.png in a row, then depth_env0.png and
seg_env0.png; capture on the first run of `python visualize.py` (the program above) -->

## The program, part by part

### 1. Cameras are part of the scene

- `scene.add_camera(name, pos=..., lookat=..., resolution=(width, height))` adds a camera before `build`.
  It returns a camera handle that works once the scene is built.
- All cameras of a scene share one resolution. `orbit` gives none, so it takes the `128 x 96` of `front`.
  A different `resolution` would raise `SceneError`.
- Every camera from `add_camera` sits on a mocap body, so it can be moved later with `set_pose`.
- `dt=0.005` is a larger step than the default `0.002`, so the bodies land within 60 steps.
- The light matters: the camera shades each pixel by the direction of the model's first light.

### 2. A different picture in every environment

- `scene.build(nenv=4, device="cpu")` makes four copies of the world that step together.
- `sphere.set_pos(start, zero_velocity=True)` takes one row per environment, `(4, 3)`. Each environment gets
  its own sphere position, so each picture is different.

### 3. Stills: rgb, depth and segmentation

`front.render(rgb=True, depth=True, segmentation=True, refresh=True)` returns a dict with only the keys you
asked for:

| Key | dtype | Shape | What each pixel holds |
|---|---|---|---|
| `"rgb"` | `uint8` | `(nenv, height, width, 3)` | the shaded colour |
| `"depth"` | `float32` | `(nenv, height, width)` | distance along the camera's viewing axis, `-1` where nothing is hit |
| `"segmentation"` | `int32` | `(nenv, height, width)` | the geom id, `-1` where nothing is hit |

- One call draws every environment at once. `env_ids=[0, 2]` returns only those rows.
- `normal=True` adds a fourth image: world surface normals, `float32 (nenv, height, width, 3)`.
- Images show the poses of the last `step` or `forward`. `refresh=True` runs `sim.forward()` first, so the
  images show the moved spheres. No step has run yet, so the bodies are still in the air.
- `ns.write_png(path, image)` writes one `uint8` image, `(height, width, 3)` or `(height, width)`. Its folder
  must exist. It needs only the standard library.
- Depth and segmentation are not colours, so the program turns them into pictures first: depth becomes gray
  levels, and each geom id picks a colour from a small palette.
- Depth uses a fixed range, 1 m to 3 m. The plane has no edge, so pixels near the horizon see it very far
  away. Scaling by the farthest hit would turn the bodies and the near ground the same white.
- `sim.names("geom")` turns geom ids back into names, such as `"box"` and `"sphere"`.

### 4. A moving camera and a recording

- `orbit.start_recording(env=0)` starts collecting the rgb image of environment 0.
- Every `render` of the camera then adds one frame, whatever images and environments it returns.
- `orbit.set_pose(pos=..., lookat=...)` moves the camera in every environment. Pass `env_ids=` to move it in
  some only, or `quat=` in place of `lookat=`.
- A new pose takes effect at the next `step` or `forward`. `render(refresh=True)` shows it at once.
- `orbit.stop_recording(path, fps=30)` writes the frames and returns the path of what it wrote.

<!-- figure: an animated GIF of visualize_out/orbit.mp4 (the camera circling the falling bodies); capture
on the first run of `python visualize.py`, then convert the MP4 to a GIF -->

### 5. Your own frames with `ns.VideoWriter`

- `ns.VideoWriter(path, fps=30)` writes `uint8` frames of shape `(height, width, 3)`, one `add` at a time.
  Every frame of one writer must have the same size.
- Use it as a context manager (`with`), or call `close()` yourself.
- Here each frame puts the four environments side by side, so you can compare them in one video.
- `writer.path` is what was written; `writer.count` is the number of frames.

!!! note "MP4 needs an extra package"
    A path ending in `.mp4`, `.mov` or `.gif` needs the optional `imageio` package
    (`pip install imageio[ffmpeg]` for MP4). Without it the frames go to the folder `<stem>_frames` next to
    the path, as `frame_00000.png`, `frame_00001.png`, ..., with one warning. That is why the program prints
    the returned path: it tells you which one you got.

### 6. A second opinion: `ns.preview`

- `ns.preview(sim, env=0, camera="front", width=320, height=240)` draws one environment with MuJoCo's own
  renderer and returns a `uint8 (height, width, 3)` image. `camera=None` uses MuJoCo's free camera.
- It is a debugging aid, not part of this engine. It uses MuJoCo's lights, textures and shadows, so it
  looks different from the flat shaded `render` image. Use it to check that bodies and cameras are where
  you expect.
- It shows rigid bodies only: no particles, cloth or other deformable bodies.
- It needs OpenGL. On a machine without a display, set `MUJOCO_GL=egl` or `MUJOCO_GL=osmesa` before MuJoCo
  is imported. It is the last step of the program, so everything else is already saved if it fails.
- The image may not be larger than the model's offscreen buffer, 640 x 480 by default.
- There is no interactive viewer. Look at a simulation through camera images, videos and the preview.

<!-- figure: visualize_out/preview_env0.png next to visualize_out/rgb_env0.png scaled to the same size;
capture on the first run of `MUJOCO_GL=egl python visualize.py` -->

## The same thing as a ready script

`examples/tutorials/04_cameras.py` does steps 1 to 4 with command line options and writes a `summary.json`:

```bash
python examples/tutorials/04_cameras.py
python examples/tutorials/04_cameras.py --device simulator --nenv 8 --steps 120 --width 160 --height 120
```

## Try next

- [Rendering guide](../guide/rendering.md): every camera rule, lights, colour spaces and limits.
- [A lit image on every step](../guide/rendering.md#a-lit-image-on-every-step): let every `sim.step` render
  and light a frame, then read it with `camera.published()`.
- [The path tracer](../guide/rendering.md#the-path-tracer): materials, area lights, glass and metal.
- API pages: [`ns.Camera`](../api/camera.md), [`ns.write_png`](../api/write-png.md),
  [`ns.VideoWriter`](../api/video-writer.md), [`ns.preview`](../api/preview.md),
  [`ns.to_rgb8`](../api/to-rgb8.md) (float colours to `uint8`, for your own images).
- [Examples](../examples.md): `examples/render/raster_lighting.py` and the path tracer examples.
- [Known limits](../known-limits.md): what the cameras do not draw yet.

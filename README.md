# Metric Depth + 3D Point Clouds from Any Photo or Video

**Drop a photo or a short video, get depth in metres and a 3D point cloud you can orbit, in the browser on a free GPU.**

![demo](docs/media/depth_demo.gif)

*My own head-camera recording. Left: RGB. Right: [MoGe-2](https://github.com/microsoft/MoGe) metric depth
(near = red, far = blue) with a metre scale bar. The whole 10 s clip uses one camera model and a smoothed scale, so the
colours mean the same distance in every frame.*

### ▶ [Try it live on Hugging Face](https://huggingface.co/spaces/MayankDn/moge2-depth-3d)

*No install. Drop any image or video (the first 10 s are used). A 10 s clip takes about 1.5 min, a photo about 30 s.*

This repo is a Hugging Face Space (ZeroGPU) built around **MoGe-2** (Microsoft, 2025), a monocular geometry model that
predicts **metric** depth and the camera's field of view from a single image. The app turns it into a usable video
tool: one consistent camera per clip, flicker-free scale, a side-by-side depth video, and a clean single-view point
cloud of any frame, shown in Gradio's own 3D viewer and downloadable as `.ply`.

It is the browser-sized sibling of [egocentric-hand-tracking](https://github.com/Mayank-dn-max/egocentric-hand-tracking)
and of my offline 3D reconstruction pipeline (stereo depth, SLAM, fusion), where depth is the first step from
ordinary video to 3D data for robot learning.

![point cloud](docs/media/pointcloud_orbit.gif)

*The 3D view of one frame (5 s into the clip), back-projected from its depth: 509k points, orbiting ±28°. The black
gaps behind the hands, the box and the bag are real: a single view cannot see behind objects.*

## Results on the live Space

Measured on the Space's ZeroGPU hardware with the example clip from my head camera:

| | Video (10 s, 960×540) | Photo (960×540) |
|---|---|---|
| GPU time (MoGe-2, fp16) | **14–16 s** for 150 frames | **3 s** |
| Whole request, upload to result | ~90–105 s | ~30–40 s |
| Estimated camera FOV | 81° (median of 8 frames) | 81° |
| Depth range on the desk scene | 0.8–2.2 m | 0.7–2.0 m, median 1.04 m |
| 3D points after cleaning | ~509k | ~508k |

Outputs: RGB | depth video (`.mp4`) or image (`.png`), 16-bit depth in millimetres (`.png`, photos) and a coloured
point cloud (`.ply`: MeshLab, CloudCompare, Blender).

## How it works

```mermaid
flowchart LR
  I[Photo or video] --> F[frames<br/>first 10 s at 15 fps<br/>≤ 960 px, left eye if SBS]
  F --> K[camera FOV<br/>median of MoGe-2 estimates<br/>on 8 frames]
  K --> D[MoGe-2 metric depth<br/>batched fp16, one FOV<br/>ZeroGPU]
  D --> S[scale smoothing<br/>log-median, Gaussian ±4 frames]
  S --> V[RGB / depth video<br/>+ metre colour bar]
  S --> P[point cloud of a frame<br/>flying pixels removed<br/>.ply + Model3D viewer]
```

### Engineering decisions worth reading

**1. One camera for the whole clip.** MoGe-2 estimates the field of view per image, and on video that estimate wobbles
by a few degrees from frame to frame. Because metric depth and the 3D shape both depend on the focal length, that
wobble shows up as the scene breathing in and out. The app estimates the FOV on 8 frames spread over the clip, takes
the median, and then runs every frame with that fixed FOV (`fov_x`). You can also type in your camera's real FOV.

**2. Flicker-free metric scale.** Even with a fixed FOV, the absolute scale of single-image depth drifts slightly. The
app smooths each frame's median depth over time (Gaussian on its log, ±4 frames) and rescales the frame to match. The
shape inside a frame is untouched, but the colour of the table stays the same colour.

**3. Clean point clouds from single-view depth.** Back-projecting depth naively creates "flying pixels": streaks of
points between a foreground edge and the background behind it. Points are dropped where the depth jumps by more than
3 % per pixel, relative to the depth itself, and the valid-depth mask is eroded by one pixel. Relative rather than
absolute thresholds make the same rule work on a desk (1 m) and a street (70 m).

**4. Spending GPU seconds carefully.** ZeroGPU gives each visitor a small daily GPU quota, so only MoGe-2 inference
runs inside the `@spaces.GPU` function, with a duration that scales with the clip (25 s + 0.25 s per frame, capped at
120 s). Frame extraction, the video encode (H.264 via ffmpeg) and the point cloud all run on the CPU afterwards.
Frames go through the model in batches of 8 in fp16.

**5. A 3D viewer that needs no plugin.** The first version used a Rerun recording. The current one shows a plain
coloured point-cloud `.ply` in Gradio's built-in `Model3D` viewer (Babylon.js) in point-cloud mode. A Gaussian-splat
`.splat` rendered black in that viewer, and the default camera looked at the cloud from behind (mirrored), so the
camera is set to a slightly side-on view at 1.5× the scene's median depth, which makes the depth readable at once.

**6. A depth scale bar that fits any scene.** Tick spacing is picked from 0.1, 0.2, 0.25, 0.5 m up to 1000 m so there
are at most 6 labels, whether the scene spans 1 m of desk or 60 m of traffic.

## Run it locally

Tested with Python 3.12 and Gradio 6.32.

```bash
git clone https://github.com/Mayank-dn-max/moge2-depth-3d.git && cd moge2-depth-3d/space
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt gradio==6.32.0 spaces
python app.py                                           # opens http://127.0.0.1:7860
```

The MoGe-2 weights ([Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal), MIT) download
on the first run. On an NVIDIA GPU it runs as on the Space. Without one it falls back to the CPU, where MoGe-2 takes
about 30 s per frame. For a quick CPU test, use a lower resolution and a shorter clip:

```bash
MOGE_TOKENS=1200 MAX_SECONDS=1 python app.py              # PowerShell: $env:MOGE_TOKENS=1200; $env:MAX_SECONDS=1
```

`ffmpeg` on the PATH is used to write browser-friendly H.264. Without it the app writes an `mp4v` file instead.

To deploy your own copy, create a Gradio Space with ZeroGPU hardware and upload the contents of `space/`.

## Limitations

- **Single-view 3D, not a map.** Each point cloud comes from one frame. Nothing is fused across frames, so you cannot
  see behind objects, and there is no camera trajectory. My offline pipeline does the multi-frame version.
- **Metric depth is a prediction.** MoGe-2's scale is learned, not measured. On my desk scenes it is plausible
  (0.8–2.2 m), but expect errors of several percent and more on unusual scenes.
- **Camera model.** MoGe-2 assumes a pinhole camera. Strong fisheye lenses, like my own head camera, are only
  approximated: it estimates 81° on my clip, where the rig is closer to 87°. Enter the real horizontal FOV if you
  know it.
- **Video length.** Only the first 10 s are used, at 15 fps, to stay within the free GPU quota.

## Licence and credits

- **Code:** Apache-2.0 (this repo). See [NOTICE](NOTICE).
- **MoGe-2:** Ruicheng Wang et al., Microsoft,
  *MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details*. Code
  [microsoft/MoGe](https://github.com/microsoft/MoGe) and weights
  [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal), both MIT. **No weights are
  stored in this repo.** They are downloaded from Hugging Face at run time.
- [Gradio](https://gradio.app) and Hugging Face [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu).
- Example clip and photo: my own recordings.

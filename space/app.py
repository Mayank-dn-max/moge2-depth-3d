"""Hugging Face Space: video (first 10 s) -> metric depth video (RGB | depth) + single-view 3D point cloud of any frame.

Depth: MoGe-2 (Microsoft, MIT licence; Wang et al., "MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp
Details") on the ZeroGPU GPU. As in my offline pipeline, the whole clip uses ONE camera FOV (median of MoGe-2's own
estimates over several frames) and the metric scale is smoothed over time, so colours and sizes don't flicker.
The 3D view of a frame is that frame's depth back-projected with the clip FOV (single view, not a fused map), shown
as a coloured point cloud in Gradio's own 3D viewer (Model3D, Babylon.js) and offered as a .ply download.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import gradio as gr
import numpy as np
import spaces
import torch
import cv2
from moge.model.v2 import MoGeModel

MAX_SECONDS = float(os.environ.get("MAX_SECONDS", 10))   # only the first 10 s of a video are used
FPS = 15.0                                               # frames sampled per second
MAX_W = 960                                              # frames are downscaled to this width
TOKENS = int(os.environ.get("MOGE_TOKENS", 0)) or None    # None = MoGe-2 default resolution (GPU)
BATCH = 8
ROOT = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "depth3d_runs"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").eval().to(DEVICE)


# ----------------------------------------------------------------------------------------------------- frames
def read_frames(video: str, stereo: bool, run: Path) -> tuple[int, float]:
    """First MAX_SECONDS of the video at FPS, left eye if side-by-side stereo, <= MAX_W wide -> run/frames/*.jpg."""
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (0 < src_fps < 240):
        src_fps = 30.0
    (run / "frames").mkdir(parents=True, exist_ok=True)
    n, k, next_t = 0, 0, 0.0
    while n < int(MAX_SECONDS * FPS):
        ok, f = cap.read()
        if not ok:
            break
        t = k / src_fps
        k += 1
        if t + 1e-6 < next_t:
            continue
        next_t += 1.0 / FPS
        if stereo:
            f = f[:, : f.shape[1] // 2]
        if f.shape[1] > MAX_W:
            f = cv2.resize(f, (MAX_W, round(f.shape[0] * MAX_W / f.shape[1] / 2) * 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(run / "frames" / f"{n:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    cap.release()
    return n, src_fps


# ----------------------------------------------------------------------------------------------------- depth (GPU)
def gpu_seconds(frames_dir, *_):
    return int(min(120, 25 + 0.25 * len(list(Path(frames_dir).glob("*.jpg")))))


@spaces.GPU(duration=gpu_seconds)
def estimate_depth(frames_dir: str, fov_given: float):
    """MoGe-2 on every frame with one clip FOV. Saves depth (float16, metres, 0 = invalid) to frames_dir/../depth.npy."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    fp16 = dev == "cuda"
    files = sorted(Path(frames_dir).glob("*.jpg"))

    def batch(paths):
        x = np.stack([cv2.imread(str(p))[..., ::-1] for p in paths]).astype(np.float32) / 255
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(dev)

    t0 = time.perf_counter()
    with torch.inference_mode():
        if fov_given > 0:
            fov = float(fov_given)
        else:   # MoGe-2's own focal estimate, median over up to 8 frames spread over the clip
            idx = np.unique(np.linspace(0, len(files) - 1, min(8, len(files))).round().astype(int))
            out = model.infer(batch([files[i] for i in idx]), num_tokens=TOKENS, use_fp16=fp16)
            fx_n = out["intrinsics"][:, 0, 0].float().cpu().numpy()   # focal / image width
            fov = float(np.median(np.degrees(2 * np.arctan(0.5 / fx_n))))
        depth = []
        for s in range(0, len(files), BATCH):
            out = model.infer(batch(files[s:s + BATCH]), num_tokens=TOKENS, use_fp16=fp16, fov_x=fov)
            d = out["depth"].float()
            d = torch.where(out["mask"].bool() & torch.isfinite(d), d, torch.zeros_like(d))
            depth.append(d.cpu().numpy().astype(np.float16))
    depth = np.concatenate(depth)
    np.save(Path(frames_dir).parent / "depth.npy", depth)
    print(f"MoGe-2 ({dev}): {len(files)} frames in {time.perf_counter() - t0:.1f} s, fov_x {fov:.1f}", flush=True)
    return fov


# ----------------------------------------------------------------------------------------------------- CPU post
def smooth_scale(depth: np.ndarray, hw: int = 4) -> np.ndarray:
    """Per-frame metric scale smoothed over +-hw frames (Gaussian on the log of the median depth)."""
    med = np.array([np.median(d[d > 0]) if (d > 0).any() else np.nan for d in depth.astype(np.float32)])
    ok = np.isfinite(med)
    if ok.sum() < 2:
        return depth
    lm = np.interp(np.arange(len(med)), np.flatnonzero(ok), np.log(med[ok]))
    w = np.exp(-0.5 * (np.arange(-hw, hw + 1) / max(hw / 2, 1e-6)) ** 2)
    sm = np.convolve(np.pad(lm, hw, mode="edge"), w / w.sum(), mode="valid")
    return (depth.astype(np.float32) * np.exp(sm - lm)[:, None, None]).astype(np.float16)


def nice_range(depth: np.ndarray):
    v = depth[::2, ::4, ::4].astype(np.float32)
    v = v[v > 0]
    lo, hi = (np.percentile(v, [2, 98]) if v.size else (0.3, 3.0))
    lo, hi = max(0.05, math.floor(lo * 10) / 10), math.ceil(hi * 10) / 10
    return lo, max(hi, lo + 0.2)


def colorize(d, dmin, dmax):
    t = np.clip((dmax - d) / (dmax - dmin), 0, 1)   # near = warm, far = blue
    c = cv2.applyColorMap((t * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[d <= 0] = 0
    return c


def colorbar(h, dmin, dmax):
    bar = np.zeros((h, 96, 3), np.uint8)
    bar[:, 6:24] = cv2.applyColorMap((np.linspace(1, 0, h) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)
    # tick spacing 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, ... so any range (desk or street) gets <= 6 ticks
    steps = [m * 10 ** e for e in range(-1, 4) for m in (1, 2, 2.5, 5)]
    step = next((s for s in steps if (dmax - dmin) / s <= 6), steps[-1])
    for m in np.arange(math.ceil(dmin / step) * step, dmax + 1e-6, step):
        y = int(round((m - dmin) / (dmax - dmin) * (h - 1)))
        cv2.line(bar, (24, y), (31, y), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{m:g} m", (35, int(np.clip(y + 5, 12, h - 4))), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def label(img, text, x, y, scale=0.6):
    """White text on a dark box (readable on any depth colour)."""
    (tw, th), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0, x1, y1 = x - 6, y - th - 6, x + tw + 6, y + b + 4
    img[max(0, y0):y1, max(0, x0):x1] = (img[max(0, y0):y1, max(0, x0):x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def side_by_side(rgb, d, dmin, dmax, cb, corner=""):
    """RGB | coloured depth with a metre colour bar (BGR in, BGR out)."""
    H, W = d.shape
    rgb = rgb.copy()
    dc = colorize(d, dmin, dmax)
    y0, x0 = 50, W - cb.shape[1] - 8
    if y0 + cb.shape[0] <= H and x0 >= 0:
        roi = dc[y0:y0 + cb.shape[0], x0:x0 + cb.shape[1]]
        roi[:] = np.where(cb > 0, cb, roi)
    label(rgb, "RGB", 14, 30)
    label(dc, "MoGe-2 metric depth", 14, 30)
    if corner:
        label(rgb, corner, 14, H - 14, 0.5)
    if (d > 0).any():
        label(dc, f"median {np.median(d[d > 0]):.2f} m", 14, H - 14, 0.5)
    return np.hstack([rgb, dc])


def write_video(run: Path, depth, dmin, dmax) -> Path:
    files = sorted((run / "frames").glob("*.jpg"))
    H, W = depth.shape[1:]
    raw = run / "depth_mp4v.mp4"
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (2 * W, H))
    cb = colorbar(max(40, H - 100), dmin, dmax)
    for i, f in enumerate(files):
        wr.write(side_by_side(cv2.imread(str(f)), depth[i].astype(np.float32), dmin, dmax, cb, f"{i / FPS:4.1f} s"))
    wr.release()
    exe = shutil.which("ffmpeg")
    if not exe:   # local Windows test without ffmpeg
        return raw
    out = run / "rgb_depth.mp4"
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    raw.unlink(missing_ok=True)
    return out


def point_cloud(run: Path, i: int, fov: float):
    """Frame i back-projected with the clip FOV; drops 'flying pixels' on depth edges. -> (N,3) RDF metres, (N,3) RGB."""
    depth = np.load(run / "depth.npy", mmap_mode="r")
    d = depth[i].astype(np.float32)
    rgb = cv2.imread(str(sorted((run / "frames").glob("*.jpg"))[i]))[..., ::-1]
    H, W = d.shape
    f = W / (2 * math.tan(math.radians(fov) / 2))
    gy, gx = np.gradient(d)
    keep = (d > 0) & (np.hypot(gx, gy) < 0.03 * np.maximum(d, 1e-3))   # relative depth jump per pixel
    keep &= cv2.erode((d > 0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    v, u = np.nonzero(keep)
    z = d[v, u]
    P = np.stack([(u - W / 2 + 0.5) / f * z, (v - H / 2 + 0.5) / f * z, z], 1).astype(np.float32)
    return P, rgb[v, u], f, (H, W), rgb


def write_ply(path: Path, P, C):
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                  "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(P), [("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = P * np.array([1, -1, -1], np.float32), C   # PLY: y up, z towards the viewer (OpenGL)
        fh.write(rec.tobytes())


def frame_3d(run: Path, i: int, fov: float):
    """-> Model3D update (point cloud .ply, camera framed on this frame), .ply path, number of points."""
    P, C, *_ = point_cloud(run, i, fov)
    ply = run / f"frame_{i:04d}.ply"
    write_ply(ply, P, C)
    r = 1.5 * float(np.median(P[:, 2])) if len(P) else 2.0   # orbit radius in metres: scales with the scene
    view = gr.Model3D(value=str(ply), camera_position=(110, 70, r))   # slightly from the side: depth is visible at once
    return view, ply, len(P)


def prune(max_age_s=3600):
    WORK.mkdir(parents=True, exist_ok=True)
    for d in WORK.iterdir():
        if time.time() - d.stat().st_mtime > max_age_s:
            shutil.rmtree(d, ignore_errors=True)


# ----------------------------------------------------------------------------------------------------- UI handlers
def process(video, layout, fov_in, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video first.")
    prune()
    run = Path(tempfile.mkdtemp(prefix="run_", dir=WORK))
    progress(0.05, desc="Reading frames (first 10 s)")
    n, _ = read_frames(video, layout.startswith("Side"), run)
    if n == 0:
        raise gr.Error("Could not read any frames from this video.")
    progress(0.2, desc=f"MoGe-2 depth on {n} frames (GPU)")
    t0 = time.perf_counter()
    fov = estimate_depth(str(run / "frames"), float(fov_in or 0))
    t_gpu = time.perf_counter() - t0
    depth = smooth_scale(np.load(run / "depth.npy"))
    np.save(run / "depth.npy", depth)
    dmin, dmax = nice_range(depth)
    progress(0.6, desc="Writing the RGB | depth video")
    vid = write_video(run, depth, dmin, dmax)
    mid = n // 2
    progress(0.85, desc="Building the 3D view")
    view, ply, npts = frame_3d(run, mid, fov)
    state = dict(run=str(run), fov=fov, n=n)
    stats = cards([("Input", f"{n / FPS:.1f} s video"), ("Frames", f"{n} @ {FPS:.0f} fps"),
                   ("GPU time", f"{t_gpu:.0f} s"), ("Camera FOV", f"{fov:.0f}°" + ("" if fov_in else " (est.)")),
                   ("Depth range", f"{dmin:g}–{dmax:g} m"), ("3D points", f"{npts / 1e3:.0f}k")])
    return (gr.Image(value=None, visible=False), gr.Video(value=str(vid), visible=True), view,
            [str(vid), str(ply)], stats, state, gr.Row(visible=True),
            f"Showing the frame at **{mid / FPS:.1f} s**. Pick another time below.",
            gr.Slider(minimum=0, maximum=round((n - 1) / FPS, 2), value=round(mid / FPS, 2), step=1 / FPS,
                      interactive=True), gr.Tabs(selected="tabvid"))


def process_image(image, layout, fov_in, progress=gr.Progress()):
    if not image:
        raise gr.Error("Upload an image first.")
    prune()
    run = Path(tempfile.mkdtemp(prefix="img_", dir=WORK))
    (run / "frames").mkdir()
    bgr = cv2.imread(image, cv2.IMREAD_COLOR)
    if bgr is None:
        raise gr.Error("Could not read this image.")
    if layout.startswith("Side"):
        bgr = bgr[:, : bgr.shape[1] // 2]
    if bgr.shape[1] > MAX_W:
        bgr = cv2.resize(bgr, (MAX_W, round(bgr.shape[0] * MAX_W / bgr.shape[1] / 2) * 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(run / "frames" / "00000.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    progress(0.2, desc="MoGe-2 depth (GPU)")
    t0 = time.perf_counter()
    fov = estimate_depth(str(run / "frames"), float(fov_in or 0))
    t_gpu = time.perf_counter() - t0
    depth = np.load(run / "depth.npy")
    d = depth[0].astype(np.float32)
    dmin, dmax = nice_range(depth)
    H = d.shape[0]
    sbs = side_by_side(cv2.imread(str(run / "frames" / "00000.jpg")), d, dmin, dmax, colorbar(max(40, H - 100), dmin, dmax))
    cv2.imwrite(str(run / "rgb_depth.png"), sbs)
    cv2.imwrite(str(run / "depth_mm.png"), np.clip(d * 1000, 0, 65535).astype(np.uint16))   # 16-bit, millimetres
    progress(0.8, desc="Building the 3D view")
    view, ply, npts = frame_3d(run, 0, fov)
    med = float(np.median(d[d > 0])) if (d > 0).any() else 0.0
    stats = cards([("Input", f"image {bgr.shape[1]}×{bgr.shape[0]}"), ("GPU time", f"{t_gpu:.0f} s"),
                   ("Camera FOV", f"{fov:.0f}°" + ("" if fov_in else " (est.)")), ("Median depth", f"{med:.2f} m"),
                   ("Depth range", f"{dmin:g}–{dmax:g} m"), ("3D points", f"{npts / 1e3:.0f}k")])
    return (gr.Image(value=str(run / "rgb_depth.png"), visible=True), gr.Video(value=None, visible=False), view,
            [str(run / "rgb_depth.png"), str(run / "depth_mm.png"), str(ply)], stats, None, gr.Row(visible=False),
            "", gr.Slider(0, 1, value=0, interactive=False), gr.Tabs(selected="tab3d"))


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".avif"}


def run_any(path, layout, fov_in, progress=gr.Progress()):
    """One drop zone: images go to the single-frame path, everything else is treated as a video."""
    if not path:
        raise gr.Error("Drop an image or a video first.")
    if Path(path).suffix.lower() in IMAGE_EXT:
        return process_image(path, layout, fov_in, progress)
    return process(path, layout, fov_in, progress)


def cards(items):
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in items) + "</div>"


def show_frame(t, state):
    if not state:
        raise gr.Error("Run a video first: frame picking is for videos.")
    run = Path(state["run"])
    if not (run / "depth.npy").exists():
        raise gr.Error("This result has expired (results are kept for an hour). Please run the video again.")
    i = int(np.clip(round(t * FPS), 0, state["n"] - 1))
    view, ply, npts = frame_3d(run, i, state["fov"])
    return (view, str(ply), f"Showing the frame at **{i / FPS:.1f} s** ({npts / 1e3:.0f}k points).",
            gr.Tabs(selected="tab3d"))


HEADER = """
<div class="hero">
  <h1>MoGe-2 Depth &amp; 3D Point Cloud</h1>
  <p>Drop a photo or a short video. Get depth in <b>metres</b> and a 3D point cloud you can orbit.</p>
  <div class="badges">
    <span>MoGe-2 &middot; Microsoft</span><span>ZeroGPU</span><span>videos: first 10 s</span><span>single-view 3D</span>
  </div>
</div>
"""

ABOUT = """
**How it works.** [MoGe-2](https://github.com/microsoft/MoGe) predicts metric depth for each frame on a GPU. For
videos the whole clip uses one camera field of view (the median of MoGe-2's own estimates) and the metric scale is
smoothed over time, so the colours don't flicker. Each 3D view is that frame's depth back-projected into a point cloud:
**single-view 3D, not a fused multi-frame map.** My full reconstruction pipeline (stereo depth, SLAM, bundle
adjustment, loop closure, 5 mm fusion) runs offline at about 1.5 h per minute of video:
[github.com/Mayank-dn-max](https://github.com/Mayank-dn-max).

**Tips.** Scenes with things at different distances (rooms, desks, kitchens) work best. Enter your camera's horizontal
field of view if you know it, for more accurate metric depth.

**Credits.** MoGe-2 by Ruicheng Wang et al., Microsoft ([code](https://github.com/microsoft/MoGe),
[weights](https://huggingface.co/Ruicheng/moge-2-vitl-normal), MIT). App by Mayank, Apache-2.0. Uploads are used only
to make your result and are deleted within an hour.
"""

CSS = """
.gradio-container .main.app, .gradio-container main.contain {max-width: 1280px !important; width: 100% !important; margin: 0 auto;}
.hero {text-align: center; padding: 18px 8px 6px;}
.hero h1 {font-size: 2.1rem; font-weight: 800; margin: 0;
          background: linear-gradient(90deg, #ef4444, #f59e0b, #22c55e, #3b82f6, #6366f1);
          -webkit-background-clip: text; background-clip: text; color: transparent;}
.hero p {font-size: 1.05rem; opacity: .85; margin: 8px 0 10px;}
.badges span {display: inline-block; font-size: .78rem; padding: 3px 10px; margin: 2px; border-radius: 999px;
              border: 1px solid var(--border-color-primary); opacity: .9;}
.cards {display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 4px;}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 8px 10px;
       background: var(--background-fill-secondary);}
.card .k {font-size: .72rem; text-transform: uppercase; letter-spacing: .04em; opacity: .65;}
.card .v {font-size: 1.05rem; font-weight: 700;}
#run-btn {font-size: 1.05rem; min-height: 46px;}
footer {display: none !important;}
"""

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

with gr.Blocks(title="MoGe-2 Depth & 3D Point Cloud", fill_width=True) as demo:
    state = gr.State()
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=320):
            inp = gr.File(label="Drop an image or a video", file_count="single", height=190,
                          file_types=["image", "video", ".heic", ".avif"])
            with gr.Accordion("Advanced", open=False):
                layout = gr.Radio(["Normal", "Side-by-side stereo (left eye used)"], value="Normal",
                                  label="Layout", info="For side-by-side stereo input, only the left half is used.")
                fov = gr.Number(value=0, precision=1, label="Horizontal field of view (degrees)",
                                info="0 = let MoGe-2 estimate it")
            btn = gr.Button("Estimate depth", variant="primary", elem_id="run-btn")
            stats = gr.HTML()
            ex = sorted(p for e in ("*.mp4", "*.jpg", "*.png") for p in (ROOT / "examples").glob(e))
            if ex:
                gr.Examples([[str(p)] for p in ex], inputs=[inp], label="Examples from my head camera")
        with gr.Column(scale=7):
            with gr.Tabs() as tabs:
                with gr.Tab("Depth", id="tabvid"):
                    out_video = gr.Video(label="RGB | metric depth (near = red, far = blue)", autoplay=True,
                                         show_label=False)
                    out_image = gr.Image(label="RGB | metric depth", visible=False, show_label=False)
                with gr.Tab("3D view", id="tab3d"):
                    viewer = gr.Model3D(label="Drag to orbit · scroll to zoom · right-drag to pan", height=540,
                                        display_mode="point_cloud", clear_color=(0.06, 0.07, 0.09, 1))
                    frame_info = gr.Markdown()
                    with gr.Row(visible=False, equal_height=True) as frame_row:
                        t = gr.Slider(0, 1, value=0, step=1 / FPS, label="Frame (seconds)", interactive=False, scale=5)
                        btn3d = gr.Button("Show in 3D", scale=1)
            with gr.Accordion("Downloads", open=False):
                files = gr.File(show_label=False, file_count="multiple")
                gr.Markdown("RGB | depth (.mp4 / .png) · 16-bit depth in millimetres (.png, images) · point cloud "
                            "(.ply: MeshLab, CloudCompare, Blender)")
            ply_file = gr.File(visible=False)
    with gr.Accordion("About this demo", open=False):
        gr.Markdown(ABOUT)
    outs = [out_image, out_video, viewer, files, stats, state, frame_row, frame_info, t, tabs]
    btn.click(run_any, [inp, layout, fov], outs, concurrency_limit=1,
              show_progress_on=[out_video, out_image])   # progress bar only in the result panel, not under the button
    btn3d.click(show_frame, [t, state], [viewer, ply_file, frame_info, tabs]).then(
        lambda f, fs: (fs or [])[:1] + [f], [ply_file, files], files)

if __name__ == "__main__":
    demo.queue(max_size=8).launch(theme=THEME, css=CSS)

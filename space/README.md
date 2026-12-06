---
title: MoGe2 Video to Metric Depth + 3D
emoji: 📏
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: true
license: apache-2.0
short_description: Metric depth video + 3D point cloud of any frame (MoGe-2)
models:
- Ruicheng/moge-2-vitl-normal
---

# Video to Metric Depth + 3D

Upload a video and get, for its first 10 seconds, an RGB | metric depth video (metres) and an interactive 3D point
cloud of any frame (downloadable as .ply).

- Depth: [MoGe-2](https://github.com/microsoft/MoGe) by Ruicheng Wang et al., Microsoft (MIT), on a ZeroGPU GPU.
  One camera FOV for the whole clip (median of MoGe-2's estimates) and a temporally smoothed metric scale.
- Single-view 3D: each frame's point cloud comes from that frame alone; it is not a fused multi-frame map.
- Author: [Mayank](https://github.com/Mayank-dn-max). App code Apache-2.0.
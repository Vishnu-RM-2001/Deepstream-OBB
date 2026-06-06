# YOLO11-OBB on NVIDIA DeepStream 9.0

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![DeepStream](https://img.shields.io/badge/DeepStream-9.0-76b900.svg)
![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11--OBB-blue.svg)

Run **YOLO11 Oriented Bounding Box (OBB)** detection on NVIDIA **DeepStream 9.0**, end to end — DeepStream 9.0 already ships the OBB parser, and `nvdsosd` draws the
rotated boxes for you. You bring an ONNX model + a config, and you get rotated detection boxes on video.

![dota](assets/demo_dota_obb.jpg)

> Clean multi-class detection on real **DOTA** imagery (tennis courts, swimming pool, vehicles shown).
> Each box is **oriented** (rotated to the object's heading), not axis-aligned. The demo runs on 5 real
> DOTA tiles spanning ships, planes, vehicles, courts, harbors, and pool.

---

## How it works

### Pipeline

```
┌─────────────────────────────────────────┐
│           Input (file / RTSP)           │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│              nvstreammux                │
│        Batches decoded frames           │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│                nvinfer                  │
│   YOLO11-OBB ONNX → TensorRT (FP16)    │
│                                         │
│  NvDsInferParseCustomYoloV11OBB:        │
│   • Decodes output tensor [1, 20, N]    │
│   • Applies confidence filter + NMS     │
│   • Sets bbox + rotation_angle (rad)    │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│               nvtiler                   │
│   Tiles streams into one canvas         │
│   (single stream in this config)        │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│               nvdsosd                   │
│  Draws oriented (rotated) boxes+labels  │
│  rotation_angle → NvOSD_RectParams      │
└──────────────────┬──────────────────────┘
                   │
          ┌────────┴────────┐
          ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│  [sink0] File    │  │  [sink1] Display  │
│  H.264 MP4/NVENC │  │  Live X11 window  │
│  out_obb.mp4     │  │  (optional)       │
│  (default)       │  │                  │
└──────────────────┘  └──────────────────┘
```

### OBB CustomParser and Rendering

DeepStream 9.0 ships two things that make this entirely config-driven:

1. **Prebuilt OBB parser** — `NvDsInferParseCustomYoloV11OBB` is compiled into
   `libnvds_infercustomparser.so` inside the container. The pgie config points at it with
   `parse-bbox-func-name` and `custom-lib-path`; no source code or build step required.

2. **Automatic OBB rendering** — `gstnvinfer` copies the parser’s per-object `rotation_angle`
   (radians) into `NvOSD_RectParams.rotation_angle` (degrees), and `nvdsosd` renders the rotated
   rectangle natively. No application code is needed.

### Model output format

The YOLO11-OBB head produces a single output tensor of shape
`[1, 20, 21504]` where:
- `20` channels = 4 bbox coords + 15 class scores + 1 rotation angle
- `21504` anchors = grid cells at strides 8, 16, 32 over the 1024×1024 input

The parser reads this tensor directly, applies confidence filtering and NMS, and emits
`NvDsObjectMeta` with the rotation angle set.

---

## Repository layout

```
deepstream-yolo11-obb/
├── README.md
├── configs/
│   ├── config_deepstream_app.txt      # the deepstream-app pipeline
│   ├── config_pgie_yolo11_obb.txt     # the nvinfer (primary GIE) config
│   └── labels_dota.txt                # 15 DOTA class names
├── assets/                 # sample annotated frames (committed, for the README)
├── data/                   # input videos (tracked; update [source0] uri to point at your file)
├── models/                 # ONNX + TensorRT engine (gitignored; generated on first run)
└── output/                 # annotated mp4 results (gitignored)
```

---

## Prerequisites

**DeepStream 9.0 requirements** ([source](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Installation.html))
- Ubuntu 24.04
- NVIDIA driver 590.48.01
- CUDA 13.1
- TensorRT 10.14.1.48
- GStreamer 1.24.2

> This project uses the **Docker image** (`nvcr.io/nvidia/deepstream:9.0-samples-multiarch`) which
> bundles all of the above — only the host driver needs to meet the minimum version.

**Host requirements**
- NVIDIA GPU
- NVIDIA driver ≥ 590.48.01
- Docker + **NVIDIA Container Toolkit** (`--gpus all` must work):
  ```bash
  docker run --rm --gpus all nvcr.io/nvidia/deepstream:9.0-samples-multiarch nvidia-smi
  ```
- For model export on the host: `python3` with `pip install ultralytics`.

> **What is NOT in this repo** (gitignored — generate locally per the steps below):
> - `models/` — ONNX and TensorRT engine files
> - `output/` — pipeline results

---

## Quick start

From the repo root:

```bash
# 1) (once) pull the DeepStream image
docker pull nvcr.io/nvidia/deepstream:9.0-samples-multiarch

# 2) export the YOLO11n-OBB model to ONNX  -> models/yolo11n-obb.onnx
pip install ultralytics
mkdir -p models && cd models
python3 -c "from ultralytics import YOLO; YOLO('yolo11n-obb.pt').export(format='onnx', imgsz=1024, opset=20)"
cd ..

# 3) run the pipeline  -> output/out_obb.mp4
#    (first run builds the TensorRT engine: a few minutes; cached afterwards)
docker run --rm --gpus all \
  -v "$PWD":/workspace -w /workspace/configs \
  -e LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib \
  nvcr.io/nvidia/deepstream:9.0-samples-multiarch \
  deepstream-app -c config_deepstream_app.txt
```

Open `output/out_obb.mp4` — a slideshow of 5 real DOTA tiles with clean oriented boxes per scene
(ships + harbors, planes, tennis & basketball courts, small/large vehicles, swimming pool).

To run on your own footage, drop a file in `data/` and point `configs/config_deepstream_app.txt`
→ `[source0] uri` at it.

---

## Step by step

### 1. Pull the DeepStream image (once)
```bash
docker pull nvcr.io/nvidia/deepstream:9.0-samples-multiarch
```
Verify GPU access works:
```bash
docker run --rm --gpus all nvcr.io/nvidia/deepstream:9.0-samples-multiarch nvidia-smi
```

### 2. Export the model
Download and export `yolo11n-obb.pt` to ONNX on the host:
```bash
pip install ultralytics
mkdir -p models && cd models
python3 -c "from ultralytics import YOLO; YOLO('yolo11n-obb.pt').export(format='onnx', imgsz=1024, opset=20)"
cd ..
```

### 3. Run
Place your input video in `data/` and update `[source0] uri` in
`configs/config_deepstream_app.txt` to point at it (e.g. `file:///workspace/data/your_video.mp4`).
Also set `[streammux] width`/`height` to your video's resolution, then run from the repo root:
```bash
docker run --rm --gpus all \
  -v "$PWD":/workspace -w /workspace/configs \
  -e LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib \
  nvcr.io/nvidia/deepstream:9.0-samples-multiarch \
  deepstream-app -c config_deepstream_app.txt
```
The TensorRT engine is written into `models/` (mounted), so it is reused on subsequent runs.
Output is saved to `output/out_obb.mp4`.

---

## Configuration reference

Key settings in [`configs/config_pgie_yolo11_obb.txt`](configs/config_pgie_yolo11_obb.txt):

| Property | Value | Why |
|---|---|---|
| `net-scale-factor` | `0.0039215697` | 1/255 — YOLO expects 0–1 RGB input |
| `model-color-format` | `0` | RGB |
| `num-detected-classes` | `15` | DOTAv1 classes |
| `network-mode` | `2` | FP16 (use `0` for FP32) |
| `maintain-aspect-ratio` | `0` | frame is **stretched** to fill the network input |
| `cluster-mode` | `4` | **No clustering** — the parser does its own NMS and sets the angle; DeepStream clustering would drop it |
| `parse-bbox-func-name` | `NvDsInferParseCustomYoloV11OBB` | the prebuilt OBB parser |
| `custom-lib-path` | `…/libnvds_infercustomparser.so` | where that parser lives in the image |
| `[class-attrs-all] pre-cluster-threshold` | `0.25` | **global** confidence threshold (see note below) |

> **Not a class filter — all 15 classes are shown.** `0.25` is the standard YOLO confidence; every
> class above it is detected and drawn (distinct colors set per class in the app config). Note the
> prebuilt parser applies ONE global threshold (hardcoded to `perClassPreclusterThreshold[0]`) and
> axis-aligned NMS — per-class `[class-attrs-N]` thresholds are ignored, so you tune all classes
> together: lower to surface more, raise to cut false positives.

Pipeline / I/O is in [`configs/config_deepstream_app.txt`](configs/config_deepstream_app.txt) — source,
streammux resolution, OSD, and the file/EGL sink.

---

## Use your own input video

Edit [`configs/config_deepstream_app.txt`](configs/config_deepstream_app.txt):
```ini
[source0]
uri=file:///workspace/data/your_video.mp4     # put the file in ./data
# or an RTSP camera:
# type=4
# uri=rtsp://user:pass@host:554/stream

[streammux]
width=1920      # set to your video's resolution for best box alignment
height=1080
```
Put the file in `./data/` (mounted to `/workspace/data`), then run the `docker run` command above.

> The model is **DOTA = aerial / top-down**. It detects well on nadir scenes (marinas, ports, parking
> lots, airports from above) and finds little on street-level or strongly oblique footage. That is the
> domain, not a bug.

## Use a different / custom YOLO11-OBB model

- Bigger pretrained variant (more accurate, slower):
  ```bash
  cd models
  python3 -c "from ultralytics import YOLO; YOLO('yolo11s-obb.pt').export(format='onnx', imgsz=1024, opset=20)"
  # or yolo11m/l/x-obb
  ```
  then set `onnx-file=/workspace/models/yolo11s-obb.onnx` in the pgie config.
- **Custom classes:** train/export your own YOLO11-OBB, then set
  `num-detected-classes` to your class count and replace `configs/labels_dota.txt`. The parser is
  generic: `num_classes = channels − 5`.

---

## Interactive shell in the container (for debugging)

To poke around inside the container (run `gst-inspect-1.0`, `deepstream-app --help`, etc.):
```bash
docker run --gpus all -it --rm \
  -v "$PWD":/workspace -w /workspace \
  -e LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib \
  nvcr.io/nvidia/deepstream:9.0-samples-multiarch bash
```

## Live display instead of a file (optional)

By default `[sink0]` (file sink) is active and `[sink1]` (display) is disabled. To enable live display:
1. Open `configs/config_deepstream_app.txt` and set `enable=1` under `[sink1]` (and optionally `enable=0` under `[sink0]` to suppress the file output).
2. Pass the X server and DRI device into the container:
```bash
xhost +local:root
docker run --rm --gpus all \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  --device /dev/dri \
  -v "$PWD":/workspace -w /workspace/configs \
  -e LD_LIBRARY_PATH=/opt/nvidia/deepstream/deepstream/lib \
  nvcr.io/nvidia/deepstream:9.0-samples-multiarch \
  deepstream-app -c config_deepstream_app.txt
```

---

## License

The files in this repository (configs, documentation) are released under the **MIT License** — see [LICENSE](LICENSE).

This project depends on third-party components with separate licenses — see [NOTICE](NOTICE) for full details:

| Component | License | Notes |
|---|---|---|
| NVIDIA DeepStream SDK 9.0 | NVIDIA Proprietary | Runs inside the Docker container; not distributed here |
| Ultralytics YOLO11 weights | **AGPL-3.0** | Commercial license available from Ultralytics; ONNX/engine is gitignored |
| DOTA dataset (demo imagery) | DOTA Academic License | `assets/` images derived from DOTA tiles; academic use only |

> **Commercial use:** if you deploy the YOLO11 weights (or a derived ONNX/TensorRT engine) in a
> commercial product, you must obtain a commercial license from Ultralytics.
> The configs and documentation in this repo are MIT and have no such restriction.

## References
- DeepStream SDK docs — https://docs.nvidia.com/metropolis/deepstream/dev-guide/
- Ultralytics YOLO11 OBB — https://docs.ultralytics.com/tasks/obb/
- DOTA dataset — https://captain-whu.github.io/DOTA/
